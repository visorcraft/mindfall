use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::sync::Arc;

use mongreldb_core::query::VectorMetric;
use mongreldb_core::{EmbeddingProvider, EmbeddingRequest, ExecutionControl, Value};

use crate::error::{MindfallError, Result};
use crate::reranker::{LexicalSymbolReranker, RerankCandidate, Reranker};
use crate::schema::{mem_col, VALID_OPEN_END};
use crate::store::{MemoryInput, MemoryRecord, MindfallSearch, MindfallStore};
use crate::tokenizer::encode_boosted_sparse_terms;

const MAX_QUERY_LIMIT: usize = 50;
const CONTROL_TAG_PREFIXES: [&str; 4] = ["<mem_query", "<mem_write", "<mem_supersede", "<mem_noop"];

/// Query execution mode for `<mem_query mode="...">`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryMode {
    Hybrid,
    Exact,
    AsOf,
}

impl QueryMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Exact => "exact",
            Self::AsOf => "as_of",
        }
    }

    fn parse(raw: &str) -> Result<Self> {
        match raw {
            "hybrid" => Ok(Self::Hybrid),
            "exact" => Ok(Self::Exact),
            "as_of" => Ok(Self::AsOf),
            other => Err(MindfallError::Protocol(format!(
                "invalid mem_query mode '{other}': expected hybrid, exact, or as_of"
            ))),
        }
    }
}

/// Parsed `<mem_query ...>...</mem_query>` operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemQueryOp {
    pub mode: QueryMode,
    pub repo: Option<String>,
    pub as_of: Option<i64>,
    pub prefix: Option<String>,
    pub limit: Option<usize>,
    pub symbols: Vec<String>,
    pub query: String,
}

/// Parsed `<mem_write ...>...</mem_write>` operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemWriteOp {
    pub kind: String,
    pub symbol: String,
    pub repo: Option<String>,
    pub lineage: Option<i64>,
    pub content: String,
}

/// Parsed `<mem_supersede ...>...</mem_supersede>` operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemSupersedeOp {
    pub target_id: i64,
    pub kind: Option<String>,
    pub symbol: Option<String>,
    pub content: String,
}

/// Approach 1 native memory-control operations emitted by the LLM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryControlOp {
    Query(MemQueryOp),
    Write(MemWriteOp),
    Supersede(MemSupersedeOp),
    Noop,
}

/// Byte span and parsed operation extracted from a generation stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanMatch {
    pub start: usize,
    pub end: usize,
    pub op: MemoryControlOp,
}

/// Single retrieved memory hit with deterministic citation metadata.
#[derive(Debug, Clone)]
pub struct CitedHit {
    pub id: i64,
    pub repo_id: i64,
    pub memory_kind: String,
    pub symbol_path: String,
    pub valid_from_ts: i64,
    pub valid_to_ts: i64,
    pub score: f64,
    pub content: String,
}

/// Result of executing a `MemoryControlOp` against `MindfallStore`.
#[derive(Debug, Clone)]
pub enum ProtocolOutcome {
    Query {
        mode: QueryMode,
        hits: Vec<CitedHit>,
    },
    Write {
        id: i64,
        kind: String,
        symbol: String,
        dedup_of: Option<i64>,
        collision_hint: Option<i64>,
    },
    Supersede {
        old_id: i64,
        new_id: i64,
    },
    Noop,
}

impl ProtocolOutcome {
    /// Format a deterministic, citation-tagged `<mem_result>` block suitable
    /// for direct injection into the active LLM KV cache.
    pub fn to_xml(&self) -> String {
        let mut out = String::new();
        match self {
            Self::Query { mode, hits } => {
                let _ = writeln!(
                    out,
                    "<mem_result op=\"query\" mode=\"{}\" count=\"{}\">",
                    mode.as_str(),
                    hits.len()
                );
                for hit in hits {
                    let _ = writeln!(
                        out,
                        "[mem:{} kind=\"{}\" symbol=\"{}\" repo=\"{}\" valid_from=\"{}\" score=\"{:.4}\"]",
                        hit.id,
                        xml_escape_attr(&hit.memory_kind),
                        xml_escape_attr(&hit.symbol_path),
                        hit.repo_id,
                        hit.valid_from_ts,
                        hit.score
                    );
                    let _ = writeln!(out, "{}", hit.content);
                    let _ = writeln!(out, "[/mem:{}]", hit.id);
                }
                out.push_str("</mem_result>");
            }
            Self::Write {
                id,
                kind,
                symbol,
                dedup_of,
                collision_hint,
            } => {
                let status = if dedup_of.is_some() { "dedup" } else { "ok" };
                let _ = write!(
                    out,
                    "<mem_result op=\"write\" status=\"{status}\" id=\"{}\" kind=\"{}\" symbol=\"{}\"",
                    id,
                    xml_escape_attr(kind),
                    xml_escape_attr(symbol)
                );
                if let Some(existing_id) = collision_hint {
                    let _ = write!(
                        out,
                        " collision_hint=\"existing_id={existing_id}; consider <mem_supersede id=&quot;{existing_id}&quot;>\""
                    );
                }
                out.push_str("/>");
            }
            Self::Supersede { old_id, new_id } => {
                let _ = write!(
                    out,
                    "<mem_result op=\"supersede\" status=\"ok\" old_id=\"{old_id}\" new_id=\"{new_id}\"/>"
                );
            }
            Self::Noop => {
                out.push_str("<mem_result op=\"noop\" status=\"ok\"/>");
            }
        }
        out
    }
}

/// Format an execution or parse error as a deterministic `<mem_result>` block.
pub fn format_error_result(code: &str, message: &str) -> String {
    format!(
        "<mem_result op=\"error\" code=\"{}\" message=\"{}\"/>",
        xml_escape_attr(code),
        xml_escape_attr(message)
    )
}

/// Strictly parse a single memory-control span.
pub fn parse_control_span(raw: &str) -> Result<MemoryControlOp> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(MindfallError::Protocol("empty control span".into()));
    }
    if !trimmed.starts_with('<') {
        return Err(MindfallError::Protocol(
            "control span must start with '<'".into(),
        ));
    }

    let tag_end = find_tag_end(trimmed)?;
    let header = &trimmed[1..tag_end];
    let self_closing = header.ends_with('/');
    let header_inner = if self_closing {
        header[..header.len() - 1].trim()
    } else {
        header.trim()
    };

    let (tag_name, attr_str) = split_tag_name(header_inner)?;
    let attrs = parse_attributes(attr_str)?;

    if tag_name == "mem_noop" {
        if !self_closing {
            return Err(MindfallError::Protocol(
                "<mem_noop/> must be self-closing".into(),
            ));
        }
        if tag_end + 1 != trimmed.len() {
            return Err(MindfallError::Protocol(
                "unexpected trailing content after <mem_noop/>".into(),
            ));
        }
        if !attrs.is_empty() {
            return Err(MindfallError::Protocol(
                "<mem_noop/> does not accept attributes".into(),
            ));
        }
        return Ok(MemoryControlOp::Noop);
    }

    if self_closing {
        return Err(MindfallError::Protocol(format!(
            "<{tag_name}> cannot be self-closing"
        )));
    }

    let closing_tag = format!("</{tag_name}>");
    if !trimmed.ends_with(&closing_tag) {
        return Err(MindfallError::Protocol(format!(
            "<{tag_name}> missing closing tag {closing_tag}"
        )));
    }

    let body_start = tag_end + 1;
    let body_end = trimmed.len() - closing_tag.len();
    if body_end < body_start {
        return Err(MindfallError::Protocol(format!(
            "malformed <{tag_name}> span"
        )));
    }
    let body = xml_unescape(trimmed[body_start..body_end].trim())?;

    match tag_name {
        "mem_query" => parse_mem_query(attrs, body),
        "mem_write" => parse_mem_write(attrs, body),
        "mem_supersede" => parse_mem_supersede(attrs, body),
        other => Err(MindfallError::Protocol(format!(
            "unknown control tag <{other}>"
        ))),
    }
}

/// Scan a streaming generation buffer for the earliest complete control span.
///
/// Returns `Ok(None)` if no complete control span is present yet (including
/// when an opening tag has started but its closing tag has not arrived yet).
pub fn extract_next_control_span(stream: &str) -> Result<Option<SpanMatch>> {
    let Some((start, tag_name)) = find_earliest_control_tag(stream) else {
        return Ok(None);
    };
    let tail = &stream[start..];

    if tag_name == "mem_noop" {
        let Some(rel_end) = find_tag_end_opt(tail) else {
            return Ok(None);
        };
        let end = start + rel_end + 1;
        let op = parse_control_span(&stream[start..end])?;
        return Ok(Some(SpanMatch { start, end, op }));
    }

    let closing = format!("</{tag_name}>");
    let Some(rel_close) = tail.find(&closing) else {
        return Ok(None);
    };
    let end = start + rel_close + closing.len();
    let op = parse_control_span(&stream[start..end])?;
    Ok(Some(SpanMatch { start, end, op }))
}

/// Returns `true` if `stream` contains an unclosed control tag or ends with
/// a partial prefix of a control tag opening (e.g. `<mem_q`).
pub fn has_partial_control_tag(stream: &str) -> bool {
    if find_earliest_control_tag(stream).is_some() {
        return true;
    }
    if let Some(lt) = stream.rfind('<') {
        let suffix = &stream[lt..];
        if CONTROL_TAG_PREFIXES
            .iter()
            .any(|prefix| prefix.starts_with(suffix))
        {
            return true;
        }
    }
    false
}

fn find_earliest_control_tag(stream: &str) -> Option<(usize, &'static str)> {
    let tags = [
        ("<mem_query", "mem_query"),
        ("<mem_write", "mem_write"),
        ("<mem_supersede", "mem_supersede"),
        ("<mem_noop", "mem_noop"),
    ];
    let mut best: Option<(usize, &'static str)> = None;
    for (needle, name) in tags {
        let mut search_from = 0;
        while let Some(rel) = stream[search_from..].find(needle) {
            let pos = search_from + rel;
            let after = pos + needle.len();
            let valid_boundary = stream
                .as_bytes()
                .get(after)
                .is_none_or(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b'>' | b'/'));
            if valid_boundary {
                if best.is_none_or(|(bpos, _)| pos < bpos) {
                    best = Some((pos, name));
                }
                break;
            }
            search_from = after;
        }
    }
    best
}

fn parse_mem_query(attrs: BTreeMap<String, String>, body: String) -> Result<MemoryControlOp> {
    if body.is_empty() {
        return Err(MindfallError::Protocol(
            "<mem_query> body must not be empty".into(),
        ));
    }
    let mut mode = QueryMode::Hybrid;
    let mut repo = None;
    let mut as_of = None;
    let mut prefix = None;
    let mut limit = None;
    let mut symbols = Vec::new();

    for (k, v) in attrs {
        match k.as_str() {
            "mode" => mode = QueryMode::parse(&v)?,
            "repo" => {
                if v.is_empty() {
                    return Err(MindfallError::Protocol(
                        "mem_query repo attribute must not be empty".into(),
                    ));
                }
                repo = Some(v);
            }
            "as_of" => {
                let ts = v.parse::<i64>().map_err(|_| {
                    MindfallError::Protocol(format!("invalid as_of timestamp '{v}'"))
                })?;
                as_of = Some(ts);
            }
            "prefix" => {
                if !v.is_empty() {
                    prefix = Some(v);
                }
            }
            "limit" => {
                let n = v
                    .parse::<usize>()
                    .map_err(|_| MindfallError::Protocol(format!("invalid limit '{v}'")))?;
                if n == 0 || n > MAX_QUERY_LIMIT {
                    return Err(MindfallError::Protocol(format!(
                        "limit {n} out of range 1..={MAX_QUERY_LIMIT}"
                    )));
                }
                limit = Some(n);
            }
            "symbols" => {
                let parsed: Vec<String> = v
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if parsed.is_empty() {
                    return Err(MindfallError::Protocol(
                        "mem_query symbols attribute must not be empty".into(),
                    ));
                }
                symbols = parsed;
            }
            other => {
                return Err(MindfallError::Protocol(format!(
                    "unknown attribute '{other}' on <mem_query>"
                )));
            }
        }
    }

    if mode == QueryMode::AsOf && as_of.is_none() {
        return Err(MindfallError::Protocol(
            "<mem_query mode=\"as_of\"> requires an as_of attribute".into(),
        ));
    }

    Ok(MemoryControlOp::Query(MemQueryOp {
        mode,
        repo,
        as_of,
        prefix,
        limit,
        symbols,
        query: body,
    }))
}

fn parse_mem_write(attrs: BTreeMap<String, String>, body: String) -> Result<MemoryControlOp> {
    if body.is_empty() {
        return Err(MindfallError::Protocol(
            "<mem_write> body must not be empty".into(),
        ));
    }
    let mut kind = None;
    let mut symbol = String::new();
    let mut repo = None;
    let mut lineage = None;

    for (k, v) in attrs {
        match k.as_str() {
            "kind" => {
                if v.is_empty()
                    || !v
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                {
                    return Err(MindfallError::Protocol(format!(
                        "invalid mem_write kind '{v}'"
                    )));
                }
                kind = Some(v);
            }
            "symbol" => symbol = v,
            "repo" => {
                if v.is_empty() {
                    return Err(MindfallError::Protocol(
                        "mem_write repo attribute must not be empty".into(),
                    ));
                }
                repo = Some(v);
            }
            "lineage" => {
                let lid = v
                    .parse::<i64>()
                    .map_err(|_| MindfallError::Protocol(format!("invalid lineage '{v}'")))?;
                lineage = Some(lid);
            }
            other => {
                return Err(MindfallError::Protocol(format!(
                    "unknown attribute '{other}' on <mem_write>"
                )));
            }
        }
    }

    let kind = kind
        .ok_or_else(|| MindfallError::Protocol("<mem_write> requires a kind attribute".into()))?;

    Ok(MemoryControlOp::Write(MemWriteOp {
        kind,
        symbol,
        repo,
        lineage,
        content: body,
    }))
}

fn parse_mem_supersede(attrs: BTreeMap<String, String>, body: String) -> Result<MemoryControlOp> {
    if body.is_empty() {
        return Err(MindfallError::Protocol(
            "<mem_supersede> body must not be empty".into(),
        ));
    }
    let mut target_id = None;
    let mut kind = None;
    let mut symbol = None;

    for (k, v) in attrs {
        match k.as_str() {
            "id" => {
                let id = v.parse::<i64>().map_err(|_| {
                    MindfallError::Protocol(format!("invalid mem_supersede id '{v}'"))
                })?;
                target_id = Some(id);
            }
            "kind" => {
                if v.is_empty()
                    || !v
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                {
                    return Err(MindfallError::Protocol(format!(
                        "invalid mem_supersede kind '{v}'"
                    )));
                }
                kind = Some(v);
            }
            "symbol" => symbol = Some(v),
            other => {
                return Err(MindfallError::Protocol(format!(
                    "unknown attribute '{other}' on <mem_supersede>"
                )));
            }
        }
    }

    let target_id = target_id.ok_or_else(|| {
        MindfallError::Protocol("<mem_supersede> requires an id attribute".into())
    })?;

    Ok(MemoryControlOp::Supersede(MemSupersedeOp {
        target_id,
        kind,
        symbol,
        content: body,
    }))
}

fn find_tag_end(s: &str) -> Result<usize> {
    find_tag_end_opt(s)
        .ok_or_else(|| MindfallError::Protocol("unclosed opening tag (missing '>')".into()))
}

fn find_tag_end_opt(s: &str) -> Option<usize> {
    let mut in_quote: Option<u8> = None;
    for (idx, b) in s.bytes().enumerate() {
        match in_quote {
            Some(q) if b == q => in_quote = None,
            Some(_) => {}
            None if b == b'"' || b == b'\'' => in_quote = Some(b),
            None if b == b'>' => return Some(idx),
            None => {}
        }
    }
    None
}

fn split_tag_name(header: &str) -> Result<(&str, &str)> {
    let end = header
        .find(|c: char| c.is_ascii_whitespace())
        .unwrap_or(header.len());
    let name = &header[..end];
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return Err(MindfallError::Protocol(format!(
            "invalid tag name '{name}'"
        )));
    }
    Ok((name, header[end..].trim()))
}

fn parse_attributes(mut input: &str) -> Result<BTreeMap<String, String>> {
    let mut attrs = BTreeMap::new();
    while !input.is_empty() {
        input = input.trim_start();
        if input.is_empty() {
            break;
        }
        let eq = input.find('=').ok_or_else(|| {
            MindfallError::Protocol(format!("malformed attribute near '{input}'"))
        })?;
        let key = input[..eq].trim();
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            return Err(MindfallError::Protocol(format!(
                "invalid attribute name '{key}'"
            )));
        }
        let rest = input[eq + 1..].trim_start();
        let quote = rest.as_bytes().first().copied().ok_or_else(|| {
            MindfallError::Protocol(format!("missing value for attribute '{key}'"))
        })?;
        if quote != b'"' && quote != b'\'' {
            return Err(MindfallError::Protocol(format!(
                "attribute '{key}' value must be quoted"
            )));
        }
        let after_open = &rest[1..];
        let close = after_open.find(quote as char).ok_or_else(|| {
            MindfallError::Protocol(format!("unterminated quoted value for attribute '{key}'"))
        })?;
        let raw_val = &after_open[..close];
        let val = xml_unescape(raw_val)?;
        if attrs.insert(key.to_string(), val).is_some() {
            return Err(MindfallError::Protocol(format!(
                "duplicate attribute '{key}'"
            )));
        }
        input = &after_open[close + 1..];
        if !input.is_empty() && !input.starts_with(char::is_whitespace) {
            return Err(MindfallError::Protocol(format!(
                "expected whitespace after attribute '{key}'"
            )));
        }
    }
    Ok(attrs)
}

fn xml_escape_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\n' => out.push_str("&#10;"),
            '\r' => out.push_str("&#13;"),
            c => out.push(c),
        }
    }
    out
}

fn xml_unescape(s: &str) -> Result<String> {
    if !s.contains('&') {
        return Ok(s.to_string());
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        let semi = after
            .find(';')
            .ok_or_else(|| MindfallError::Protocol("unterminated XML entity reference".into()))?;
        match &after[..semi] {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            "#10" => out.push('\n'),
            "#13" => out.push('\r'),
            other => {
                return Err(MindfallError::Protocol(format!(
                    "unsupported XML entity '&{other};'"
                )));
            }
        }
        rest = &after[semi + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// Execution context binding a `ProtocolExecutor` to a specific tenant,
/// default repository, allowed repository scope, clock timestamp, and repo name resolution table.
#[derive(Debug, Clone)]
pub struct ProtocolContext {
    pub tenant_id: i64,
    pub default_repo_id: i64,
    /// Explicitly authorized repository IDs. When `None`, defaults strictly to
    /// `{default_repo_id}` so omitted or cross-repo requests fail closed.
    pub allowed_repos: Option<HashSet<i64>>,
    pub now_ns: i64,
    pub repo_map: BTreeMap<String, i64>,
    pub default_limit: usize,
    pub candidate_k: usize,
    pub touch_stats_on_query: bool,
    /// When `true`, expand retrieved `#chunkK` hits with adjacent sibling chunks (`#chunkK-1`/`#chunkK+1`).
    pub expand_parent_window: bool,
    /// When `true`, check active memories before inserting `<mem_write>` to deduplicate exact repeats
    /// and attach a `collision_hint` when overwriting an active symbol with different content.
    pub dedup_on_write: bool,
}

impl Default for ProtocolContext {
    fn default() -> Self {
        Self {
            tenant_id: 1,
            default_repo_id: 1,
            allowed_repos: None,
            now_ns: 1_000,
            repo_map: BTreeMap::new(),
            default_limit: 5,
            candidate_k: 64,
            touch_stats_on_query: true,
            expand_parent_window: false,
            dedup_on_write: true,
        }
    }
}

impl ProtocolContext {
    pub fn is_repo_authorized(&self, repo_id: i64) -> bool {
        match &self.allowed_repos {
            Some(set) => set.contains(&repo_id),
            None => repo_id == self.default_repo_id,
        }
    }

    pub fn resolve_repo(&self, raw: Option<&str>) -> Result<Option<i64>> {
        let resolved = match raw {
            None => self.default_repo_id,
            Some(r) => {
                if let Some(&id) = self.repo_map.get(r) {
                    id
                } else {
                    r.parse::<i64>().map_err(|_| {
                        MindfallError::Protocol(format!("unknown repository identifier '{r}'"))
                    })?
                }
            }
        };
        if !self.is_repo_authorized(resolved) {
            return Err(MindfallError::Authorization(format!(
                "repository {resolved} is not authorized in this context"
            )));
        }
        Ok(Some(resolved))
    }
}

/// Direct executor binding Approach 1 memory-control spans to an in-process
/// `MindfallStore` (`mongreldb-core`).
pub struct ProtocolExecutor<'a> {
    store: &'a MindfallStore,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    reranker: Option<Arc<dyn Reranker>>,
    ctx: ProtocolContext,
}

impl<'a> ProtocolExecutor<'a> {
    pub fn new(
        store: &'a MindfallStore,
        embedder: Option<Arc<dyn EmbeddingProvider>>,
        ctx: ProtocolContext,
    ) -> Self {
        Self {
            store,
            embedder,
            reranker: None,
            ctx,
        }
    }

    pub fn with_reranker(mut self, reranker: Option<Arc<dyn Reranker>>) -> Self {
        self.reranker = reranker;
        self
    }

    pub fn context(&self) -> &ProtocolContext {
        &self.ctx
    }

    pub fn context_mut(&mut self) -> &mut ProtocolContext {
        &mut self.ctx
    }

    pub fn execute_span(&self, raw_span: &str) -> Result<ProtocolOutcome> {
        let op = parse_control_span(raw_span)?;
        self.execute(&op)
    }

    pub fn execute(&self, op: &MemoryControlOp) -> Result<ProtocolOutcome> {
        match op {
            MemoryControlOp::Query(q) => self.exec_query(q),
            MemoryControlOp::Write(w) => self.exec_write(w),
            MemoryControlOp::Supersede(s) => self.exec_supersede(s),
            MemoryControlOp::Noop => Ok(ProtocolOutcome::Noop),
        }
    }

    fn embed_text(&self, text: &str) -> Result<Option<Vec<f32>>> {
        let Some(provider) = &self.embedder else {
            return Ok(None);
        };
        let control = ExecutionControl::new(None);
        let resp = provider.embed(EmbeddingRequest {
            texts: &[text],
            control: &control,
            trace_id: "mindfall-protocol",
        })?;
        resp.vectors
            .into_iter()
            .next()
            .ok_or_else(|| MindfallError::Runtime("embedding provider returned 0 vectors".into()))
            .map(Some)
    }

    fn sparse_terms_for(text: &str) -> Vec<(u32, f32)> {
        encode_boosted_sparse_terms(text, 2.5)
    }

    fn exec_query(&self, q: &MemQueryOp) -> Result<ProtocolOutcome> {
        self.execute_query_with_prefetched(q, &[])
    }

    /// Execute `<mem_query>` with optional speculatively prefetched records merged
    /// into the Stage-2 reranking pool (strictly enforcing tenant/repo/bi-temporal eligibility).
    pub fn execute_query_with_prefetched(
        &self,
        q: &MemQueryOp,
        prefetched: &[MemoryRecord],
    ) -> Result<ProtocolOutcome> {
        let repo_id = self.ctx.resolve_repo(q.repo.as_deref())?;
        let limit = q.limit.unwrap_or(self.ctx.default_limit);
        let use_stage2 = self.reranker.is_some() || !q.symbols.is_empty() || !prefetched.is_empty();
        let stage1_limit = if use_stage2 {
            (limit * 6).clamp(20, 40)
        } else {
            limit
        };

        let sparse_text = if q.symbols.is_empty() {
            q.query.clone()
        } else {
            format!("{} {}", q.query, q.symbols.join(" "))
        };
        let sparse_query = Self::sparse_terms_for(&sparse_text);

        let (dense_query, content_contains, as_of_ts, rerank_exact) = match q.mode {
            QueryMode::Hybrid => {
                let dense = self.embed_text(&q.query)?;
                let rerank = dense.is_some();
                (dense, None, None, rerank)
            }
            QueryMode::Exact => (None, Some(q.query.clone()), None, false),
            QueryMode::AsOf => {
                let dense = self.embed_text(&q.query)?;
                let rerank = dense.is_some();
                (dense, None, q.as_of, rerank)
            }
        };

        let search_req = MindfallSearch {
            tenant_id: self.ctx.tenant_id,
            repo_id,
            as_of_ts,
            symbol_prefix: q.prefix.clone(),
            use_fm_for_symbol_prefix: false,
            content_contains,
            dense_query,
            sparse_query: Some(sparse_query),
            minhash_members: None,
            rerank_exact_vector: rerank_exact,
            rerank_metric: VectorMetric::Cosine,
            rerank_weight: 1.0,
            fusion_constant: 60,
            limit: stage1_limit,
            candidate_k: self.ctx.candidate_k.max(stage1_limit),
        };

        let raw_hits = self.store.search(&search_req)?;
        let hit_pairs: Vec<(i64, f64)> = raw_hits
            .iter()
            .filter_map(|h| {
                let id = h.cells.iter().find_map(|(cid, val)| {
                    if *cid == mem_col::ID {
                        match val {
                            Value::Int64(id) => Some(*id),
                            _ => None,
                        }
                    } else {
                        None
                    }
                })?;
                Some((id, h.final_score))
            })
            .collect();

        let ids: Vec<i64> = hit_pairs.iter().map(|(id, _)| *id).collect();
        let records = self.store.get_memories(&ids)?;

        let mut seen_ids: HashSet<i64> = HashSet::new();
        let mut pool: Vec<(MemoryRecord, f64)> = Vec::new();
        for (id, score) in hit_pairs {
            if let Some(rec) = records.get(&id) {
                if seen_ids.insert(id) {
                    pool.push((rec.clone(), score));
                }
            }
        }

        // Merge authorized prefetched candidates (never violating tenant/repo/state/as_of/prefix)
        if !prefetched.is_empty() && q.mode != QueryMode::Exact {
            for rec in prefetched {
                if seen_ids.contains(&rec.id) {
                    continue;
                }
                if rec.tenant_id != self.ctx.tenant_id {
                    continue;
                }
                if let Some(rid) = repo_id {
                    if rec.repo_id != rid {
                        continue;
                    }
                }
                if let Some(ts) = as_of_ts {
                    if rec.valid_from_ts > ts || rec.valid_to_ts < ts {
                        continue;
                    }
                } else if rec.state != "active" {
                    continue;
                }
                if let Some(ref pfx) = q.prefix {
                    if !rec.symbol_path.starts_with(pfx.as_str()) {
                        continue;
                    }
                }
                seen_ids.insert(rec.id);
                pool.push((rec.clone(), 0.0));
            }
        }

        let mut cited: Vec<CitedHit> = if use_stage2 && !pool.is_empty() {
            let candidates: Vec<RerankCandidate> = pool
                .iter()
                .map(|(rec, base)| RerankCandidate {
                    id: rec.id,
                    symbol_path: rec.symbol_path.clone(),
                    content: rec.content.clone(),
                    base_score: *base,
                })
                .collect();
            let fallback_lex = LexicalSymbolReranker::default();
            let reranked_scores = if let Some(ref rr) = self.reranker {
                rr.score(&q.query, &q.symbols, &candidates)?
            } else {
                fallback_lex.score(&q.query, &q.symbols, &candidates)?
            };
            pool.into_iter()
                .zip(reranked_scores)
                .map(|((rec, _), score)| cited_from_record(&rec, score))
                .collect()
        } else {
            pool.into_iter()
                .map(|(rec, score)| cited_from_record(&rec, score))
                .collect()
        };

        // Deterministic ordering: descending score, ascending id; then trim to tight top-`limit`.
        cited.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        cited.truncate(limit);

        if self.ctx.expand_parent_window {
            for hit in &mut cited {
                if let Some(expanded) = self.expand_chunk_window(hit) {
                    hit.content = expanded;
                }
            }
        }

        if self.ctx.touch_stats_on_query {
            for hit in &cited {
                self.store
                    .touch_memory_stats(hit.id, self.ctx.now_ns, None)?;
            }
        }

        Ok(ProtocolOutcome::Query {
            mode: q.mode,
            hits: cited,
        })
    }

    /// Expand a `#chunkK` hit by prepending `#chunk(K-1)` and/or appending `#chunk(K+1)`
    /// from the same tenant/repo/file when available in `MindfallStore`.
    fn expand_chunk_window(&self, hit: &CitedHit) -> Option<String> {
        let (file_prefix, idx_str) = hit.symbol_path.rsplit_once("#chunk")?;
        let chunk_idx: usize = idx_str.parse().ok()?;
        let mut neighbors = Vec::new();
        if chunk_idx > 0 {
            neighbors.push(format!("{file_prefix}#chunk{}", chunk_idx - 1));
        }
        neighbors.push(format!("{file_prefix}#chunk{}", chunk_idx + 1));

        let req = MindfallSearch {
            tenant_id: self.ctx.tenant_id,
            repo_id: Some(hit.repo_id),
            as_of_ts: None,
            symbol_prefix: Some(format!("{file_prefix}#chunk")),
            use_fm_for_symbol_prefix: false,
            content_contains: None,
            dense_query: None,
            sparse_query: Some(Self::sparse_terms_for(file_prefix)),
            minhash_members: None,
            rerank_exact_vector: false,
            rerank_metric: VectorMetric::Cosine,
            rerank_weight: 0.0,
            fusion_constant: 60,
            limit: 16,
            candidate_k: 32,
        };
        let raw = self.store.search(&req).ok()?;
        let ids: Vec<i64> = raw
            .iter()
            .filter_map(|h| {
                h.cells.iter().find_map(|(cid, v)| {
                    if *cid == mem_col::ID {
                        match v {
                            Value::Int64(id) => Some(*id),
                            _ => None,
                        }
                    } else {
                        None
                    }
                })
            })
            .collect();
        let recs = self.store.get_memories(&ids).ok()?;
        let mut prev_body: Option<String> = None;
        let mut next_body: Option<String> = None;
        let prev_sym = chunk_idx
            .checked_sub(1)
            .map(|p| format!("{file_prefix}#chunk{p}"));
        let next_sym = format!("{file_prefix}#chunk{}", chunk_idx + 1);
        for rec in recs.values() {
            if rec.state != "active" {
                continue;
            }
            if prev_sym.as_deref() == Some(rec.symbol_path.as_str()) {
                prev_body = Some(rec.content.clone());
            } else if rec.symbol_path == next_sym {
                next_body = Some(rec.content.clone());
            }
        }
        if prev_body.is_none() && next_body.is_none() {
            return None;
        }
        let mut parts = Vec::new();
        if let Some(p) = prev_body {
            parts.push(p);
        }
        parts.push(hit.content.clone());
        if let Some(n) = next_body {
            parts.push(n);
        }
        Some(parts.join("\n"))
    }

    fn exec_write(&self, w: &MemWriteOp) -> Result<ProtocolOutcome> {
        let repo_id = self
            .ctx
            .resolve_repo(w.repo.as_deref())?
            .unwrap_or(self.ctx.default_repo_id);
        let dense_vec = self.embed_text(&w.content)?;
        let sparse_terms = Self::sparse_terms_for(&format!("{} {}", w.symbol, w.content));

        // Write-time dedup & collision check against active memories in the same tenant/repo
        let mut collision_hint: Option<i64> = None;
        if self.ctx.dedup_on_write {
            let probe = MindfallSearch {
                tenant_id: self.ctx.tenant_id,
                repo_id: Some(repo_id),
                as_of_ts: None,
                symbol_prefix: if w.symbol.is_empty() {
                    None
                } else {
                    Some(w.symbol.clone())
                },
                use_fm_for_symbol_prefix: false,
                content_contains: None,
                dense_query: dense_vec.clone(),
                sparse_query: Some(sparse_terms.clone()),
                minhash_members: None,
                rerank_exact_vector: dense_vec.is_some(),
                rerank_metric: VectorMetric::Cosine,
                rerank_weight: 1.0,
                fusion_constant: 60,
                limit: 3,
                candidate_k: 16,
            };
            if let Ok(hits) = self.store.search(&probe) {
                let ids: Vec<i64> = hits
                    .iter()
                    .filter_map(|h| {
                        h.cells.iter().find_map(|(cid, val)| {
                            if *cid == mem_col::ID {
                                match val {
                                    Value::Int64(id) => Some(*id),
                                    _ => None,
                                }
                            } else {
                                None
                            }
                        })
                    })
                    .collect();
                if let Ok(recs) = self.store.get_memories(&ids) {
                    for id in ids {
                        if let Some(existing) = recs.get(&id) {
                            if existing.state != "active" {
                                continue;
                            }
                            if existing.memory_kind == w.kind
                                && existing.symbol_path == w.symbol
                                && existing.content == w.content
                            {
                                return Ok(ProtocolOutcome::Write {
                                    id: existing.id,
                                    kind: existing.memory_kind.clone(),
                                    symbol: existing.symbol_path.clone(),
                                    dedup_of: Some(existing.id),
                                    collision_hint: None,
                                });
                            }
                            if collision_hint.is_none()
                                && !w.symbol.is_empty()
                                && existing.symbol_path == w.symbol
                                && existing.memory_kind == w.kind
                            {
                                collision_hint = Some(existing.id);
                            }
                        }
                    }
                }
            }
        }

        let id = self.store.next_memory_id();
        let input = MemoryInput {
            id,
            tenant_id: self.ctx.tenant_id,
            repo_id,
            state: "active".into(),
            memory_kind: w.kind.clone(),
            origin_lineage_id: w.lineage.unwrap_or(id),
            symbol_path: w.symbol.clone(),
            content: w.content.clone(),
            dense_vec,
            sparse_terms,
            valid_from_ts: self.ctx.now_ns,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: self.ctx.now_ns,
            superseded_by: None,
        };
        self.store.insert_memory(&input)?;

        Ok(ProtocolOutcome::Write {
            id,
            kind: w.kind.clone(),
            symbol: w.symbol.clone(),
            dedup_of: None,
            collision_hint,
        })
    }

    fn exec_supersede(&self, s: &MemSupersedeOp) -> Result<ProtocolOutcome> {
        let existing = self
            .store
            .get_memory(s.target_id)?
            .ok_or(MindfallError::NotFound(s.target_id))?;

        // Fail closed on cross-tenant or unauthorized-repository supersession.
        if existing.tenant_id != self.ctx.tenant_id {
            return Err(MindfallError::Authorization(format!(
                "tenant {} cannot supersede memory {} owned by tenant {}",
                self.ctx.tenant_id, s.target_id, existing.tenant_id
            )));
        }
        if !self.ctx.is_repo_authorized(existing.repo_id) {
            return Err(MindfallError::Authorization(format!(
                "repository {} is not authorized to supersede memory {}",
                existing.repo_id, s.target_id
            )));
        }

        let new_id = self.store.next_memory_id();
        let kind = s.kind.clone().unwrap_or(existing.memory_kind);
        let symbol = s.symbol.clone().unwrap_or(existing.symbol_path);
        let dense_vec = self.embed_text(&s.content)?;
        let sparse_terms = Self::sparse_terms_for(&format!("{symbol} {}", s.content));

        let replacement = MemoryInput {
            id: new_id,
            tenant_id: existing.tenant_id,
            repo_id: existing.repo_id,
            state: "active".into(),
            memory_kind: kind,
            origin_lineage_id: existing.origin_lineage_id,
            symbol_path: symbol,
            content: s.content.clone(),
            dense_vec,
            sparse_terms,
            valid_from_ts: self.ctx.now_ns,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: self.ctx.now_ns,
            superseded_by: None,
        };
        self.store
            .supersede_memory(s.target_id, &replacement, self.ctx.now_ns)?;

        Ok(ProtocolOutcome::Supersede {
            old_id: s.target_id,
            new_id,
        })
    }
}

fn cited_from_record(rec: &MemoryRecord, score: f64) -> CitedHit {
    CitedHit {
        id: rec.id,
        repo_id: rec.repo_id,
        memory_kind: rec.memory_kind.clone(),
        symbol_path: rec.symbol_path.clone(),
        valid_from_ts: rec.valid_from_ts,
        valid_to_ts: rec.valid_to_ts,
        score,
        content: rec.content.clone(),
    }
}
