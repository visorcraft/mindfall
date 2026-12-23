use mongreldb_core::{Condition, EmbeddingProvider, EmbeddingRequest, ExecutionControl, Query};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{MindfallError, Result};
use crate::schema::{mem_col, MEMORIES_TABLE, VALID_OPEN_END};
use crate::sovereign::redact_secrets;
use crate::store::{MemoryInput, MemoryRecord, MemoryTrustRing, MindfallStore};
use crate::tokenizer::encode_boosted_sparse_terms;

/// Trust tier assigned to persisted tool outputs (P2.13).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolTrustLevel {
    VerifiedLocal,
    SandboxedTool,
    ExternalUntrusted,
}

impl ToolTrustLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::VerifiedLocal => "verified_local",
            Self::SandboxedTool => "sandboxed_tool",
            Self::ExternalUntrusted => "external_untrusted",
        }
    }
}

/// Complete invocation record persisted as temporal tool evidence (P2.13).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolInvocationInput {
    pub tenant_id: i64,
    pub repo_id: i64,
    pub tool_name: String,
    pub args_json: String,
    pub invocation_id: String,
    pub env_summary: String,
    pub exit_code: i32,
    pub source_revision: String,
    pub started_at_ns: i64,
    pub finished_at_ns: i64,
    pub trust_level: ToolTrustLevel,
    pub raw_output: String,
    pub max_indexed_bytes: usize,
    pub chunk_max_bytes: usize,
}

/// Receipt returned after redacting, chunking, and archiving a tool output (P2.13).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolArchiveReceipt {
    pub invocation_id: String,
    pub args_sha256: String,
    pub memory_ids: Vec<i64>,
    pub chunks_stored: usize,
    pub total_bytes: usize,
    pub indexed_bytes: usize,
    pub truncated: bool,
    pub redactions_applied: usize,
    pub exit_code: i32,
}

/// Scoped query match over archived temporal tool outputs (P2.13).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolOutputMatch {
    pub memory_id: i64,
    pub invocation_id: String,
    pub tool_name: String,
    pub source_revision: String,
    pub exit_code: i32,
    pub finished_at_ns: i64,
    pub byte_start: usize,
    pub byte_end: usize,
    pub truncated: bool,
    pub snippet: String,
}

fn sha256_hex(s: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(s.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut idx = max_bytes;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn split_utf8_chunks(s: &str, max_chunk_bytes: usize) -> Vec<(usize, usize, &str)> {
    let cap = max_chunk_bytes.max(16);
    if s.is_empty() {
        return vec![(0, 0, "")];
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < s.len() {
        let mut end = floor_char_boundary(s, (start + cap).min(s.len()));
        if end == start {
            let ch = s[start..].chars().next().unwrap();
            end = start + ch.len_utf8();
        }
        out.push((start, end, &s[start..end]));
        start = end;
    }
    out
}

/// Redact secrets, enforce byte budgets on UTF-8 char boundaries, and persist a
/// tool invocation's output as temporal `memory_kind = "tool_output"` records (P2.13).
pub fn archive_tool_output(
    store: &MindfallStore,
    embedder: &dyn EmbeddingProvider,
    input: &ToolInvocationInput,
) -> Result<ToolArchiveReceipt> {
    if input.tool_name.trim().is_empty() || input.invocation_id.trim().is_empty() {
        return Err(MindfallError::Validation(
            "tool_name and invocation_id must be non-empty".to_string(),
        ));
    }
    let args_sha256 = sha256_hex(&input.args_json);
    let redaction = redact_secrets(&input.raw_output);
    let tool_name_red = redact_secrets(&input.tool_name);
    let inv_id_red = redact_secrets(&input.invocation_id);
    let env_red = redact_secrets(&input.env_summary);
    let rev_red = redact_secrets(&input.source_revision);
    let total_redactions = redaction.redactions_applied
        + tool_name_red.redactions_applied
        + inv_id_red.redactions_applied
        + env_red.redactions_applied
        + rev_red.redactions_applied;
    let total_bytes = redaction.redacted_text.len();
    let limit_bytes = input.max_indexed_bytes.max(1);
    let indexed_end = floor_char_boundary(&redaction.redacted_text, limit_bytes);
    let truncated = indexed_end < total_bytes;
    let indexed_slice = &redaction.redacted_text[..indexed_end];
    let chunks = split_utf8_chunks(indexed_slice, input.chunk_max_bytes);
    let control = ExecutionControl::new(None);
    let mut memory_ids = Vec::with_capacity(chunks.len());

    let mut formatted = Vec::with_capacity(chunks.len());
    for (idx, (b_start, b_end, body)) in chunks.iter().enumerate() {
        let header = format!(
            "tool={} invocation_id={} args_sha256={} exit_code={} source_revision={} finished_at_ns={} env={} trust_level={} truncated={} byte_range={}-{}",
            tool_name_red.redacted_text,
            inv_id_red.redacted_text,
            args_sha256,
            input.exit_code,
            rev_red.redacted_text,
            input.finished_at_ns,
            env_red.redacted_text,
            input.trust_level.as_str(),
            truncated,
            b_start,
            b_end
        );
        let content = format!("{header}\n{body}");
        let sym = format!(
            "tool/{}/{}#chunk{idx}",
            tool_name_red.redacted_text, inv_id_red.redacted_text
        );
        formatted.push((sym, content));
    }

    let text_refs: Vec<&str> = formatted.iter().map(|(_, c)| c.as_str()).collect();
    let vecs = embedder
        .embed(EmbeddingRequest {
            texts: &text_refs,
            control: &control,
            trace_id: "mindfall-tool-archive",
        })?
        .vectors;
    if vecs.len() != formatted.len() {
        return Err(MindfallError::Runtime(format!(
            "embedder returned {} vectors for {} tool output chunks",
            vecs.len(),
            formatted.len()
        )));
    }

    let mut batch = Vec::with_capacity(formatted.len());
    for ((sym, content), vec) in formatted.into_iter().zip(vecs) {
        let id = store.try_next_memory_id()?;
        let rec = MemoryInput {
            id,
            tenant_id: input.tenant_id,
            repo_id: input.repo_id,
            state: "active".to_string(),
            memory_kind: "tool_output".to_string(),
            origin_lineage_id: id,
            symbol_path: sym,
            sparse_terms: encode_boosted_sparse_terms(&content, 2.5),
            content,
            dense_vec: Some(vec),
            valid_from_ts: input.finished_at_ns,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: input.finished_at_ns,
            superseded_by: None,
            trust_ring: MemoryTrustRing::from(input.trust_level),
        };
        memory_ids.push(id);
        batch.push(rec);
    }
    store.insert_memory_batch(&batch)?;

    Ok(ToolArchiveReceipt {
        invocation_id: inv_id_red.redacted_text,
        args_sha256,
        chunks_stored: memory_ids.len(),
        memory_ids,
        total_bytes,
        indexed_bytes: indexed_end,
        truncated,
        redactions_applied: total_redactions,
        exit_code: input.exit_code,
    })
}

fn parse_header_field<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("{key}=");
    for part in header.split_whitespace() {
        if let Some(val) = part.strip_prefix(&needle) {
            return Some(val);
        }
    }
    None
}

fn parse_tool_match(rec: &MemoryRecord) -> Option<ToolOutputMatch> {
    let (header, body) = rec.content.split_once('\n').unwrap_or((&rec.content, ""));
    let tool_name = parse_header_field(header, "tool")?.to_string();
    let invocation_id = parse_header_field(header, "invocation_id")?.to_string();
    let source_revision = parse_header_field(header, "source_revision")?.to_string();
    let exit_code: i32 = parse_header_field(header, "exit_code")?.parse().ok()?;
    let finished_at_ns: i64 = parse_header_field(header, "finished_at_ns")?.parse().ok()?;
    let truncated = parse_header_field(header, "truncated") == Some("true");
    let (byte_start, byte_end) = parse_header_field(header, "byte_range")
        .and_then(|r| r.split_once('-'))
        .and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))
        .unwrap_or((0, body.len()));
    Some(ToolOutputMatch {
        memory_id: rec.id,
        invocation_id,
        tool_name,
        source_revision,
        exit_code,
        finished_at_ns,
        byte_start,
        byte_end,
        truncated,
        snippet: body.to_string(),
    })
}

fn load_tool_output_records(
    store: &MindfallStore,
    tenant_id: i64,
    repo_id: i64,
    tool_name: Option<&str>,
) -> Result<Vec<ToolOutputMatch>> {
    let rows = store.db().query_for_current_principal(
        MEMORIES_TABLE,
        &Query {
            conditions: vec![
                Condition::BitmapEq {
                    column_id: mem_col::TENANT_ID,
                    value: tenant_id.to_be_bytes().to_vec(),
                },
                Condition::BitmapEq {
                    column_id: mem_col::REPO_ID,
                    value: repo_id.to_be_bytes().to_vec(),
                },
                Condition::BitmapEq {
                    column_id: mem_col::STATE,
                    value: b"active".to_vec(),
                },
                Condition::BitmapEq {
                    column_id: mem_col::MEMORY_KIND,
                    value: b"tool_output".to_vec(),
                },
            ],
            limit: None,
            offset: 0,
        },
        None,
    )?;

    let mut out = Vec::new();
    for row in &rows {
        let Some(rec) = MemoryRecord::from_row(row) else {
            continue;
        };
        let Some(m) = parse_tool_match(&rec) else {
            continue;
        };
        if let Some(name) = tool_name {
            if m.tool_name != name {
                continue;
            }
        }
        out.push(m);
    }
    Ok(out)
}

/// Find the most recent successful (`exit_code == 0`) run for `tool_name` in scope (P2.13).
pub fn find_last_successful_tool_run(
    store: &MindfallStore,
    tenant_id: i64,
    repo_id: i64,
    tool_name: &str,
) -> Result<Option<ToolOutputMatch>> {
    let mut matches: Vec<ToolOutputMatch> =
        load_tool_output_records(store, tenant_id, repo_id, Some(tool_name))?
            .into_iter()
            .filter(|m| m.exit_code == 0)
            .collect();
    matches.sort_by(|a, b| {
        b.finished_at_ns
            .cmp(&a.finished_at_ns)
            .then_with(|| a.byte_start.cmp(&b.byte_start))
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });
    Ok(matches.into_iter().next())
}

/// Find the earliest failing (`exit_code != 0`) run for `tool_name` in scope (P2.13).
pub fn find_first_failing_tool_run(
    store: &MindfallStore,
    tenant_id: i64,
    repo_id: i64,
    tool_name: &str,
) -> Result<Option<ToolOutputMatch>> {
    let mut matches: Vec<ToolOutputMatch> =
        load_tool_output_records(store, tenant_id, repo_id, Some(tool_name))?
            .into_iter()
            .filter(|m| m.exit_code != 0)
            .collect();
    matches.sort_by(|a, b| {
        a.finished_at_ns
            .cmp(&b.finished_at_ns)
            .then_with(|| a.byte_start.cmp(&b.byte_start))
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });
    Ok(matches.into_iter().next())
}

/// Search archived tool output chunks for an exact diagnostic substring in scope (P2.13).
pub fn search_tool_diagnostics(
    store: &MindfallStore,
    tenant_id: i64,
    repo_id: i64,
    tool_name: Option<&str>,
    diagnostic_needle: &str,
) -> Result<Vec<ToolOutputMatch>> {
    if diagnostic_needle.is_empty() {
        return Ok(Vec::new());
    }
    let mut matches: Vec<ToolOutputMatch> =
        load_tool_output_records(store, tenant_id, repo_id, tool_name)?
            .into_iter()
            .filter(|m| m.snippet.contains(diagnostic_needle))
            .collect();
    matches.sort_by(|a, b| {
        b.finished_at_ns
            .cmp(&a.finished_at_ns)
            .then_with(|| a.byte_start.cmp(&b.byte_start))
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });
    Ok(matches)
}
