use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, Write};
use std::sync::atomic::AtomicU32;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use mongreldb_core::{EmbeddingProvider, Snapshot};
use serde_json::{json, Value};

use crate::embedder::EmbedCacheStats;
use crate::error::{MindfallError, Result};
use crate::explore::{explore_codebase, ExploreRequest};
use crate::ledger::TurnLedger;
use crate::protocol::{
    HybridSearchOptions, LoadMode, MemLoadOp, MemQueryOp, MemSupersedeOp, MemWriteOp,
    MemoryControlOp, ProtocolContext, ProtocolExecutor, ProtocolOutcome, QueryMode,
};
use crate::service::{ConcurrencySemaphore, TurnIdAllocator};
use crate::store::MindfallStore;
use crate::temporal::parse_temporal_expr;

pub const MAX_MCP_LINE_BYTES: usize = 1_048_576;
const SUPPORTED_PROTOCOL_VERSIONS: [&str; 2] = ["2024-11-05", "2025-03-26"];

/// Configuration for the thin stdio JSON-RPC 2.0 MCP server.
#[derive(Debug, Clone)]
pub struct McpServerConfig {
    pub tenant_id: i64,
    pub default_repo_id: i64,
    pub allow_writes: bool,
    pub allow_retire: bool,
    pub now_ns: Option<i64>,
    pub guarded_supersede: bool,
    /// Forwarded BM25 retriever enablement (parity with `--batch-exec-jsonl` / runtime).
    pub use_bm25: bool,
    /// Forwarded hybrid search RRF weights & lexical-query BM25 gate.
    pub hybrid_search: HybridSearchOptions,
    /// Forwarded source-first function-completeness packing toggle.
    pub source_first_pack: bool,
    /// Optional total `<mem_result>` character budget when `source_first_pack` is `true`.
    pub source_first_budget_chars: Option<usize>,
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            tenant_id: 1,
            default_repo_id: 1,
            allow_writes: false,
            allow_retire: false,
            now_ns: None,
            guarded_supersede: false,
            use_bm25: false,
            hybrid_search: HybridSearchOptions::default(),
            source_first_pack: false,
            source_first_budget_chars: None,
        }
    }
}

/// Live context passed into `serve_mcp_stdio`.
pub struct McpServerContext<'a> {
    pub store: &'a MindfallStore,
    pub embedder: Arc<dyn EmbeddingProvider>,
    pub embed_cache_stats: Option<Arc<dyn Fn() -> EmbedCacheStats + Send + Sync>>,
    pub turn_ledger: Option<Arc<Mutex<TurnLedger>>>,
    pub config: McpServerConfig,
}

struct ScopedReposSnapshot {
    allowed: HashSet<i64>,
    slugs: BTreeMap<String, i64>,
    repos: Vec<crate::store::RepoRecord>,
}

impl McpServerContext<'_> {
    fn current_now_ns(&self) -> i64 {
        self.config.now_ns.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos().min(i64::MAX as u128) as i64)
                .unwrap_or(1_000)
        })
    }

    fn allowed_repos_and_slugs_at(
        &self,
        snapshot: Option<Snapshot>,
    ) -> Result<ScopedReposSnapshot> {
        let mut allowed = HashSet::new();
        allowed.insert(self.config.default_repo_id);
        let mut slugs = BTreeMap::new();
        let repos = self.store.list_repos_at(self.config.tenant_id, snapshot)?;
        for repo in &repos {
            allowed.insert(repo.repo_id);
            slugs.insert(repo.slug.clone(), repo.repo_id);
        }
        Ok(ScopedReposSnapshot {
            allowed,
            slugs,
            repos,
        })
    }

    fn resolve_optional_repo(
        &self,
        raw: Option<&str>,
        allowed: &HashSet<i64>,
        slugs: &BTreeMap<String, i64>,
    ) -> std::result::Result<Option<i64>, String> {
        let Some(r) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(None);
        };
        if let Some(&repo_id) = slugs.get(r) {
            if allowed.contains(&repo_id) {
                return Ok(Some(repo_id));
            }
            return Err(format!(
                "repository '{}' (id={}) is not authorized",
                r, repo_id
            ));
        }
        if let Ok(parsed) = r.parse::<i64>() {
            if allowed.contains(&parsed) {
                return Ok(Some(parsed));
            }
        }
        Err(format!("unknown repository '{r}'"))
    }
}

pub(crate) fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<(Vec<u8>, bool)> {
    let mut buf = Vec::new();
    let mut truncated = false;
    loop {
        let available = reader
            .fill_buf()
            .map_err(|e| MindfallError::Runtime(format!("mcp stdin read error: {e}")))?;
        if available.is_empty() {
            break;
        }
        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let take = nl_pos + 1;
            if buf.len() + take > max_bytes {
                truncated = true;
            } else {
                buf.extend_from_slice(&available[..take]);
            }
            reader.consume(take);
            break;
        }
        let avail_len = available.len();
        if buf.len() + avail_len > max_bytes {
            truncated = true;
        } else {
            buf.extend_from_slice(available);
        }
        reader.consume(avail_len);
    }
    Ok((buf, truncated))
}

pub(crate) fn write_json_line<W: Write>(writer: &mut W, value: &Value) -> Result<()> {
    let encoded = serde_json::to_vec(value)?;
    writer
        .write_all(&encoded)
        .map_err(|e| MindfallError::Runtime(format!("mcp stdout write error: {e}")))?;
    writer
        .write_all(b"\n")
        .map_err(|e| MindfallError::Runtime(format!("mcp stdout write error: {e}")))?;
    writer
        .flush()
        .map_err(|e| MindfallError::Runtime(format!("mcp stdout flush error: {e}")))?;
    Ok(())
}

fn jsonrpc_result(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

pub(crate) fn jsonrpc_error(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into(),
        }
    })
}

fn tool_text_error(msg: impl Into<String>) -> Value {
    let text = msg.into();
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": true
    })
}

fn tools_list_payload() -> Value {
    json!({
        "tools": [
            {
                "name": "mindfall_explore",
                "description": "One-shot codebase exploration returning matched source chunks, callers, callees, shortest call paths, and bounded blast-radius dependents across authorized MongrelDB repos.",
                "inputSchema": {
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": { "type": "string", "description": "Natural-language question or symbol query." },
                        "symbols": { "type": "array", "items": { "type": "string" }, "description": "Optional exact symbol names to boost." },
                        "repo": { "type": "string", "description": "Optional registered repository slug or numeric repo_id." },
                        "prefix": { "type": "string", "description": "Optional symbol_path prefix filter." },
                        "as_of": { "type": "string", "description": "Optional bi-temporal integer nanosecond or ISO-8601 timestamp." },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 20, "default": 5 },
                        "max_depth": { "type": "integer", "minimum": 0, "maximum": 6, "default": 2 },
                        "max_blast_radius": { "type": "integer", "minimum": 0, "maximum": 64, "default": 12 }
                    }
                }
            },
            {
                "name": "mindfall_list_repos",
                "description": "List all registered repositories visible to the current tenant along with active memory counts.",
                "inputSchema": {
                    "type": "object",
                    "properties": {}
                }
            },
            {
                "name": "mindfall_query",
                "description": "Execute a Mindfall hybrid, exact, or bi-temporal as_of memory query returning citation-tagged <mem_result> XML.",
                "inputSchema": {
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": { "type": "string" },
                        "mode": { "type": "string", "enum": ["hybrid", "exact", "as_of"], "default": "hybrid" },
                        "repo": { "type": "string", "description": "Optional registered repository slug or numeric repo_id." },
                        "prefix": { "type": "string" },
                        "as_of": { "type": "string" },
                        "symbols": { "type": "array", "items": { "type": "string" } },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 20, "default": 5 },
                        "graph_expand": { "type": "boolean", "default": true }
                    }
                }
            },
            {
                "name": "mindfall_get",
                "description": "Deterministically load one or more authorized memories by exact numeric ID (or resolve each to its active lineage head) without fuzzy retrieval.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "id": { "type": "integer", "minimum": 1, "description": "Single positive memory ID to load." },
                        "ids": {
                            "type": "array",
                            "items": { "type": "integer", "minimum": 1 },
                            "minItems": 1,
                            "maxItems": 20,
                            "description": "List of 1..=20 positive memory IDs to load."
                        },
                        "mode": { "type": "string", "enum": ["exact", "active_head"], "default": "exact" },
                        "repo": { "type": "string", "description": "Optional registered repository slug or numeric repo_id." },
                        "as_of": { "type": "string", "description": "Optional bi-temporal integer nanosecond or ISO-8601 timestamp (mode='exact' only)." }
                    }
                }
            },
            {
                "name": "mindfall_write",
                "description": "Persist a new durable memory or supersede an existing memory in MongrelDB. Requires starting mindfall_runtime --mcp with --allow-writes.",
                "inputSchema": {
                    "type": "object",
                    "required": ["kind", "symbol", "content"],
                    "properties": {
                        "kind": { "type": "string", "description": "Memory kind (e.g. note, bug, adr, summary, symbol)." },
                        "symbol": { "type": "string", "description": "Symbol or logical path key." },
                        "content": { "type": "string", "description": "Memory body text." },
                        "repo": { "type": "string", "description": "Optional registered repository slug or numeric repo_id." },
                        "supersede_id": { "type": "integer", "description": "Optional existing memory ID to bi-temporally supersede." }
                    }
                }
            }
        ]
    })
}

fn parse_optional_as_of(args: &Value, now_ns: i64) -> std::result::Result<Option<i64>, String> {
    match args.get("as_of") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_i64()
            .map(Some)
            .ok_or_else(|| "as_of numeric value must fit in i64".into()),
        Some(Value::String(s)) if s.trim().is_empty() => Ok(None),
        Some(Value::String(s)) => parse_temporal_expr(s.trim(), now_ns)
            .map(Some)
            .map_err(|e| format!("invalid as_of timestamp '{s}': {e}")),
        Some(_) => Err("as_of must be a string or integer".into()),
    }
}

fn parse_optional_string_arg(
    args: &Value,
    key: &str,
) -> std::result::Result<Option<String>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                Ok(Some(trimmed.to_string()))
            }
        }
        Some(_) => Err(format!("argument '{key}' must be a string")),
    }
}

fn parse_optional_i64_arg(args: &Value, key: &str) -> std::result::Result<Option<i64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_i64()
            .map(Some)
            .ok_or_else(|| format!("argument '{key}' must be an integer fitting in i64")),
        Some(_) => Err(format!("argument '{key}' must be an integer")),
    }
}

fn parse_string_array_strict(args: &Value, key: &str) -> std::result::Result<Vec<String>, String> {
    let Some(val) = args.get(key) else {
        return Ok(Vec::new());
    };
    if val.is_null() {
        return Ok(Vec::new());
    }
    let Some(arr) = val.as_array() else {
        return Err(format!("argument '{key}' must be an array of strings"));
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(s) = item.as_str() else {
            return Err(format!("argument '{key}' entries must all be strings"));
        };
        out.push(s.to_string());
    }
    Ok(out)
}

fn parse_optional_usize_arg(args: &Value, key: &str) -> std::result::Result<Option<usize>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| format!("argument '{key}' must be a non-negative integer")),
    }
}

fn parse_optional_bool_arg(args: &Value, key: &str) -> std::result::Result<Option<bool>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!("argument '{key}' must be a boolean")),
    }
}

fn handle_tool_call(
    ctx: &McpServerContext<'_>,
    name: &str,
    args: &Value,
    turn_ids: &TurnIdAllocator,
) -> Value {
    let now_ns = ctx.current_now_ns();

    match name {
        "mindfall_list_repos" => {
            let turn_snapshot = ctx.store.begin_turn_snapshot();
            let snap = Some(turn_snapshot.snapshot());
            let ScopedReposSnapshot { repos, .. } = match ctx.allowed_repos_and_slugs_at(snap) {
                Ok(v) => v,
                Err(e) => return tool_text_error(format!("list_repos failed: {e}")),
            };
            let counts = ctx
                .store
                .count_active_memories_by_repo(ctx.config.tenant_id, snap)
                .unwrap_or_default();
            let items: Vec<Value> = repos
                .iter()
                .map(|r| {
                    json!({
                        "repo_id": r.repo_id,
                        "slug": r.slug,
                        "display_name": r.display_name,
                        "root_path": r.root_path,
                        "languages": r.languages,
                        "git_commit": r.git_commit,
                        "active_memories": counts.get(&r.repo_id).copied().unwrap_or(0),
                    })
                })
                .collect();
            let mut text = String::new();
            if repos.is_empty() {
                text.push_str("No repositories registered.");
            } else {
                for r in &repos {
                    let active = counts.get(&r.repo_id).copied().unwrap_or(0);
                    text.push_str(&format!(
                        "{} (repo_id={}, active_memories={}, commit={}, langs={})\n",
                        r.slug,
                        r.repo_id,
                        active,
                        if r.git_commit.is_empty() {
                            "-"
                        } else {
                            &r.git_commit
                        },
                        if r.languages.is_empty() {
                            "-".into()
                        } else {
                            r.languages.join(",")
                        }
                    ));
                }
            }
            json!({
                "content": [{ "type": "text", "text": text.trim_end() }],
                "structuredContent": { "repos": items }
            })
        }
        "mindfall_explore" => {
            let Some(query) = args.get("query").and_then(Value::as_str) else {
                return tool_text_error("missing required string argument 'query'");
            };
            let turn_snapshot = ctx.store.begin_turn_snapshot();
            let snap = Some(turn_snapshot.snapshot());
            let ScopedReposSnapshot {
                allowed: allowed_repos,
                slugs: slug_map,
                ..
            } = match ctx.allowed_repos_and_slugs_at(snap) {
                Ok(v) => v,
                Err(e) => return tool_text_error(format!("failed to load repo registry: {e}")),
            };
            let repo_arg = match parse_optional_string_arg(args, "repo") {
                Ok(v) => v,
                Err(msg) => return tool_text_error(msg),
            };
            let repo_id =
                match ctx.resolve_optional_repo(repo_arg.as_deref(), &allowed_repos, &slug_map) {
                    Ok(r) => r,
                    Err(msg) => return tool_text_error(msg),
                };
            let prefix = match parse_optional_string_arg(args, "prefix") {
                Ok(v) => v,
                Err(msg) => return tool_text_error(msg),
            };
            let as_of_ts = match parse_optional_as_of(args, now_ns) {
                Ok(v) => v,
                Err(msg) => return tool_text_error(msg),
            };
            let limit = match parse_optional_usize_arg(args, "limit") {
                Ok(v) => v.unwrap_or(5),
                Err(msg) => return tool_text_error(msg),
            };
            let max_call_depth = match parse_optional_usize_arg(args, "max_depth") {
                Ok(v) => v.unwrap_or(2),
                Err(msg) => return tool_text_error(msg),
            };
            let max_blast_radius = match parse_optional_usize_arg(args, "max_blast_radius") {
                Ok(v) => v.unwrap_or(12),
                Err(msg) => return tool_text_error(msg),
            };
            let symbols = match parse_string_array_strict(args, "symbols") {
                Ok(v) => v,
                Err(msg) => return tool_text_error(msg),
            };
            let req = ExploreRequest {
                query: query.to_string(),
                symbols,
                tenant_id: ctx.config.tenant_id,
                allowed_repos: Some(allowed_repos),
                repo_id,
                prefix,
                as_of_ts,
                now_ns,
                limit,
                max_call_depth,
                max_blast_radius,
                read_snapshot: snap,
                use_bm25: ctx.config.use_bm25,
            };
            match explore_codebase(ctx.store, Some(ctx.embedder.clone()), &req) {
                Ok(bundle) => json!({
                    "content": [{ "type": "text", "text": bundle.to_compact_text() }],
                    "structuredContent": serde_json::to_value(&bundle).unwrap_or(Value::Null),
                }),
                Err(e) => tool_text_error(format!("mindfall_explore failed: {e}")),
            }
        }
        "mindfall_query" => {
            let Some(query) = args.get("query").and_then(Value::as_str) else {
                return tool_text_error("missing required string argument 'query'");
            };
            let mode = match args.get("mode").and_then(Value::as_str).unwrap_or("hybrid") {
                "hybrid" => QueryMode::Hybrid,
                "exact" => QueryMode::Exact,
                "as_of" => QueryMode::AsOf,
                other => {
                    return tool_text_error(format!(
                        "invalid mode '{other}' (expected hybrid, exact, or as_of)"
                    ));
                }
            };
            let turn_snapshot = ctx.store.begin_turn_snapshot();
            let snap = Some(turn_snapshot.snapshot());
            let ScopedReposSnapshot {
                allowed: allowed_repos,
                slugs: slug_map,
                ..
            } = match ctx.allowed_repos_and_slugs_at(snap) {
                Ok(v) => v,
                Err(e) => return tool_text_error(format!("failed to load repo registry: {e}")),
            };
            let repo_arg = match parse_optional_string_arg(args, "repo") {
                Ok(v) => v,
                Err(msg) => return tool_text_error(msg),
            };
            let resolved_repo =
                match ctx.resolve_optional_repo(repo_arg.as_deref(), &allowed_repos, &slug_map) {
                    Ok(r) => r,
                    Err(msg) => return tool_text_error(msg),
                };
            let prefix = match parse_optional_string_arg(args, "prefix") {
                Ok(v) => v,
                Err(msg) => return tool_text_error(msg),
            };
            let as_of = match parse_optional_as_of(args, now_ns) {
                Ok(v) => v,
                Err(msg) => return tool_text_error(msg),
            };
            // Match XML parse_mem_query validation: mode="as_of" requires as_of; other modes reject it (P2-05).
            if mode == QueryMode::AsOf && as_of.is_none() {
                return tool_text_error("mode='as_of' requires an explicit 'as_of' timestamp");
            }
            if mode != QueryMode::AsOf && as_of.is_some() {
                return tool_text_error("'as_of' may only be provided when mode='as_of'");
            }
            let limit = match parse_optional_usize_arg(args, "limit") {
                Ok(v) => v.map(|n| n.clamp(1, 20)),
                Err(msg) => return tool_text_error(msg),
            };
            let graph_expand = match parse_optional_bool_arg(args, "graph_expand") {
                Ok(v) => v.unwrap_or(true),
                Err(msg) => return tool_text_error(msg),
            };
            let pctx = ProtocolContext {
                tenant_id: ctx.config.tenant_id,
                default_repo_id: resolved_repo.unwrap_or(ctx.config.default_repo_id),
                allowed_repos: Some(allowed_repos),
                now_ns,
                repo_map: slug_map,
                expand_graph_neighbors: graph_expand,
                use_bm25: ctx.config.use_bm25,
                hybrid_search: ctx.config.hybrid_search,
                source_first_pack: ctx.config.source_first_pack,
                source_first_budget_chars: ctx.config.source_first_budget_chars,
                touch_stats_on_query: false,
                allow_mutations: false,
                allow_retire: false,
                read_snapshot: snap,
                ..Default::default()
            };
            let symbols = match parse_string_array_strict(args, "symbols") {
                Ok(v) => v,
                Err(msg) => return tool_text_error(msg),
            };
            let op = MemoryControlOp::Query(MemQueryOp {
                mode,
                repo: resolved_repo.map(|id| id.to_string()),
                prefix,
                as_of,
                symbols,
                limit,
                query: query.to_string(),
            });
            let exec = ProtocolExecutor::new(ctx.store, Some(ctx.embedder.clone()), pctx);
            match exec.execute(&op) {
                Ok(outcome) => {
                    let mut resp = json!({
                        "content": [{ "type": "text", "text": outcome.to_xml() }],
                    });
                    if let Some(ref stats_fn) = ctx.embed_cache_stats {
                        resp["_meta"] = json!({
                            "embedding_cache": stats_fn(),
                        });
                    }
                    resp
                }
                Err(e) => tool_text_error(format!("mindfall_query failed: {e}")),
            }
        }
        "mindfall_get" => {
            let has_id = args.get("id").is_some_and(|v| !v.is_null());
            let has_ids = args.get("ids").is_some_and(|v| !v.is_null());
            if has_id && has_ids {
                return tool_text_error("provide either 'id' or 'ids', not both");
            }
            let mut ids: Vec<i64> = Vec::new();
            let mut seen: HashSet<i64> = HashSet::new();
            if has_id {
                match parse_optional_i64_arg(args, "id") {
                    Ok(Some(id)) if id > 0 => {
                        seen.insert(id);
                        ids.push(id);
                    }
                    Ok(Some(id)) => {
                        return tool_text_error(format!("argument 'id' must be > 0 (got {id})"));
                    }
                    Ok(None) => {}
                    Err(msg) => return tool_text_error(msg),
                }
            } else if has_ids {
                let Some(arr) = args.get("ids").and_then(Value::as_array) else {
                    return tool_text_error("argument 'ids' must be an array of positive integers");
                };
                for item in arr {
                    let Some(id) = item.as_i64() else {
                        return tool_text_error(
                            "argument 'ids' must contain only positive integers",
                        );
                    };
                    if id <= 0 {
                        return tool_text_error(format!(
                            "argument 'ids' entries must be > 0 (got {id})"
                        ));
                    }
                    if seen.insert(id) {
                        ids.push(id);
                    }
                }
            }
            if ids.is_empty() {
                return tool_text_error("missing required argument 'id' or non-empty 'ids'");
            }
            if ids.len() > 20 {
                return tool_text_error(format!(
                    "mindfall_get accepts at most 20 unique IDs (got {})",
                    ids.len()
                ));
            }
            let mode = match parse_optional_string_arg(args, "mode") {
                Ok(None) => LoadMode::Exact,
                Ok(Some(s)) => match s.as_str() {
                    "exact" => LoadMode::Exact,
                    "active_head" => LoadMode::ActiveHead,
                    other => {
                        return tool_text_error(format!(
                            "invalid mode '{other}' (expected exact or active_head)"
                        ));
                    }
                },
                Err(msg) => return tool_text_error(msg),
            };
            let turn_snapshot = ctx.store.begin_turn_snapshot();
            let snap = Some(turn_snapshot.snapshot());
            let ScopedReposSnapshot {
                allowed: allowed_repos,
                slugs: slug_map,
                ..
            } = match ctx.allowed_repos_and_slugs_at(snap) {
                Ok(v) => v,
                Err(e) => return tool_text_error(format!("failed to load repo registry: {e}")),
            };
            let repo_arg = match parse_optional_string_arg(args, "repo") {
                Ok(v) => v,
                Err(msg) => return tool_text_error(msg),
            };
            let resolved_repo =
                match ctx.resolve_optional_repo(repo_arg.as_deref(), &allowed_repos, &slug_map) {
                    Ok(r) => r,
                    Err(msg) => return tool_text_error(msg),
                };
            let as_of = match parse_optional_as_of(args, now_ns) {
                Ok(v) => v,
                Err(msg) => return tool_text_error(msg),
            };
            if mode == LoadMode::ActiveHead && as_of.is_some() {
                return tool_text_error("'as_of' cannot be combined with mode='active_head'");
            }
            let pctx = ProtocolContext {
                tenant_id: ctx.config.tenant_id,
                default_repo_id: resolved_repo.unwrap_or(ctx.config.default_repo_id),
                allowed_repos: Some(allowed_repos),
                now_ns,
                repo_map: slug_map,
                touch_stats_on_query: false,
                allow_mutations: false,
                allow_retire: false,
                read_snapshot: snap,
                ..Default::default()
            };
            let op = MemoryControlOp::Load(MemLoadOp {
                ids,
                mode,
                repo: resolved_repo.map(|id| id.to_string()),
                as_of,
            });
            let exec = ProtocolExecutor::new(ctx.store, Some(ctx.embedder.clone()), pctx);
            match exec.execute(&op) {
                Ok(outcome) => {
                    let xml = outcome.to_xml();
                    let structured = match &outcome {
                        ProtocolOutcome::Load {
                            mode,
                            hits,
                            missing_ids,
                        } => {
                            let hit_objs: Vec<Value> = hits
                                .iter()
                                .map(|h| {
                                    json!({
                                        "id": h.id,
                                        "repo_id": h.repo_id,
                                        "state": h.state,
                                        "memory_kind": h.memory_kind,
                                        "symbol_path": h.symbol_path,
                                        "valid_from_ts": h.valid_from_ts,
                                        "valid_to_ts": h.valid_to_ts,
                                        "trust_ring": h.trust_ring.as_str(),
                                        "content": h.content,
                                    })
                                })
                                .collect();
                            json!({
                                "mode": mode.as_str(),
                                "hits": hit_objs,
                                "missing_ids": missing_ids,
                            })
                        }
                        _ => Value::Null,
                    };
                    json!({
                        "content": [{ "type": "text", "text": xml }],
                        "structuredContent": structured,
                    })
                }
                Err(e) => tool_text_error(format!("mindfall_get failed: {e}")),
            }
        }
        "mindfall_write" => {
            if !ctx.config.allow_writes {
                return tool_text_error(
                    "writes are disabled; start mindfall_runtime --mcp with --allow-writes",
                );
            }
            let Some(kind) = args.get("kind").and_then(Value::as_str) else {
                return tool_text_error("missing required string argument 'kind'");
            };
            let Some(symbol) = args.get("symbol").and_then(Value::as_str) else {
                return tool_text_error("missing required string argument 'symbol'");
            };
            let Some(content) = args.get("content").and_then(Value::as_str) else {
                return tool_text_error("missing required string argument 'content'");
            };
            let ScopedReposSnapshot {
                allowed: allowed_repos,
                slugs: slug_map,
                ..
            } = match ctx.allowed_repos_and_slugs_at(None) {
                Ok(v) => v,
                Err(e) => return tool_text_error(format!("failed to load repo registry: {e}")),
            };
            let repo_arg = match parse_optional_string_arg(args, "repo") {
                Ok(v) => v,
                Err(msg) => return tool_text_error(msg),
            };
            let resolved_repo =
                match ctx.resolve_optional_repo(repo_arg.as_deref(), &allowed_repos, &slug_map) {
                    Ok(r) => r,
                    Err(msg) => return tool_text_error(msg),
                };
            let supersede_id = match parse_optional_i64_arg(args, "supersede_id") {
                Ok(v) => v,
                Err(msg) => return tool_text_error(msg),
            };
            let target_repo = resolved_repo.unwrap_or(ctx.config.default_repo_id);
            if let Some(sid) = supersede_id {
                if sid <= 0 {
                    return tool_text_error(format!("supersede_id must be > 0 (got {sid})"));
                }
                match ctx.store.get_memory(sid) {
                    Ok(Some(rec))
                        if rec.tenant_id == ctx.config.tenant_id && rec.repo_id == target_repo => {}
                    Ok(Some(_)) | Ok(None) => {
                        // P1-08: Uniform non-disclosing error avoids leaking foreign tenant/repo ownership.
                        return tool_text_error(format!(
                            "supersede_id {sid} not found or not accessible in target repo"
                        ));
                    }
                    Err(e) => {
                        return tool_text_error(format!("failed to load supersede_id {sid}: {e}"));
                    }
                }
            }
            let scoped_allowed: HashSet<i64> = [target_repo].into_iter().collect();
            let pctx = ProtocolContext {
                tenant_id: ctx.config.tenant_id,
                default_repo_id: target_repo,
                allowed_repos: Some(scoped_allowed),
                now_ns,
                repo_map: slug_map,
                guarded_supersede: ctx.config.guarded_supersede,
                allow_mutations: true,
                allow_retire: ctx.config.allow_retire,
                ..Default::default()
            };
            let turn_id = match turn_ids.next_turn_id("mcp") {
                Ok(id) => id,
                Err(e) => return tool_text_error(format!("failed to allocate turn id: {e}")),
            };
            let op = if let Some(sid) = supersede_id {
                MemoryControlOp::Supersede(MemSupersedeOp {
                    target_id: sid,
                    kind: Some(kind.to_string()),
                    symbol: Some(symbol.to_string()),
                    content: content.to_string(),
                })
            } else {
                MemoryControlOp::Write(MemWriteOp {
                    kind: kind.to_string(),
                    symbol: symbol.to_string(),
                    repo: Some(target_repo.to_string()),
                    lineage: None,
                    content: content.to_string(),
                })
            };
            let exec = ProtocolExecutor::new(ctx.store, Some(ctx.embedder.clone()), pctx)
                .with_turn_ledger(
                    ctx.turn_ledger.clone(),
                    turn_id,
                    Arc::new(AtomicU32::new(0)),
                );
            match exec.execute(&op) {
                Ok(outcome) => json!({
                    "content": [{ "type": "text", "text": outcome.to_xml() }],
                }),
                Err(e) => tool_text_error(format!("mindfall_write failed: {e}")),
            }
        }
        other => tool_text_error(format!("unknown tool '{other}'")),
    }
}

/// Dispatch a single UTF-8 JSON-RPC 2.0 MCP line against `ctx`.
///
/// Returns `None` for empty lines and JSON-RPC notifications (no reply frame).
/// When `tool_gate` is provided, only `tools/call` acquires an inflight permit;
/// `initialize`, `ping`, and `tools/list` execute immediately.
pub fn dispatch_mcp_json_line(
    line: &str,
    ctx: &McpServerContext<'_>,
    turn_ids: &TurnIdAllocator,
    tool_gate: Option<&ConcurrencySemaphore>,
) -> Option<Value> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }

    let req: Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(e) => {
            return Some(jsonrpc_error(
                Value::Null,
                -32700,
                format!("parse error: {e}"),
            ));
        }
    };

    let id_opt = req.get("id").cloned();
    let method = match req.get("method").and_then(Value::as_str) {
        Some(m) => m,
        None => {
            let id = id_opt.unwrap_or(Value::Null);
            return Some(jsonrpc_error(id, -32600, "missing string 'method'"));
        }
    };

    // Notifications have no `id` (or are `notifications/*` with null id) — emit no reply.
    let id = id_opt?;
    if id.is_null() && method.starts_with("notifications/") {
        return None;
    }

    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));
    let response = match method {
        "initialize" => {
            let requested = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or("2024-11-05");
            let negotiated = if SUPPORTED_PROTOCOL_VERSIONS.contains(&requested) {
                requested
            } else {
                "2024-11-05"
            };
            jsonrpc_result(
                id,
                json!({
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "mindfall",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            )
        }
        "ping" => jsonrpc_result(id, json!({})),
        "tools/list" => jsonrpc_result(id, tools_list_payload()),
        "tools/call" => match params.get("name").and_then(Value::as_str) {
            Some(tool_name) => {
                let args = params.get("arguments").unwrap_or(&Value::Null);
                let _permit = match tool_gate {
                    Some(sem) => match sem.acquire() {
                        Ok(p) => Some(p),
                        Err(e) => {
                            return Some(jsonrpc_error(
                                id,
                                -32000,
                                format!("tool concurrency limiter failed: {e}"),
                            ));
                        }
                    },
                    None => None,
                };
                let result = handle_tool_call(ctx, tool_name, args, turn_ids);
                jsonrpc_result(id, result)
            }
            None => jsonrpc_error(id, -32602, "tools/call requires string 'name'"),
        },
        other => jsonrpc_error(id, -32601, format!("method not found: {other}")),
    };
    Some(response)
}

/// Serve Mindfall over newline-delimited JSON-RPC 2.0 MCP on `reader`/`writer`
/// using a shared service-wide [`TurnIdAllocator`] and optional inflight tool gate.
pub fn serve_mcp_stdio_with_turn_ids<R: BufRead, W: Write>(
    mut reader: R,
    mut writer: W,
    ctx: &McpServerContext<'_>,
    turn_ids: &TurnIdAllocator,
    tool_gate: Option<&ConcurrencySemaphore>,
) -> Result<()> {
    loop {
        let (line_bytes, truncated) = read_bounded_line(&mut reader, MAX_MCP_LINE_BYTES)?;
        if line_bytes.is_empty() && !truncated {
            break;
        }
        if truncated {
            write_json_line(
                &mut writer,
                &jsonrpc_error(Value::Null, -32600, "request exceeds 1 MiB line limit"),
            )?;
            continue;
        }
        let Ok(line_str) = std::str::from_utf8(&line_bytes) else {
            write_json_line(
                &mut writer,
                &jsonrpc_error(Value::Null, -32700, "invalid UTF-8 JSON-RPC frame"),
            )?;
            continue;
        };
        if let Some(response) = dispatch_mcp_json_line(line_str, ctx, turn_ids, tool_gate) {
            write_json_line(&mut writer, &response)?;
        }
    }

    Ok(())
}

/// Serve Mindfall over newline-delimited JSON-RPC 2.0 MCP on `reader`/`writer`.
///
/// Writes strictly JSON-RPC frames to `writer` (never banners or logs).
pub fn serve_mcp_stdio<R: BufRead, W: Write>(
    reader: R,
    writer: W,
    ctx: &mut McpServerContext<'_>,
) -> Result<()> {
    let turn_ids = TurnIdAllocator::new();
    serve_mcp_stdio_with_turn_ids(reader, writer, ctx, &turn_ids, None)
}
