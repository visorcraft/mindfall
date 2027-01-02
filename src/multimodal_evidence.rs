use mongreldb_core::{Condition, EmbeddingProvider, EmbeddingRequest, ExecutionControl, Query};
use serde::{Deserialize, Serialize};

use crate::error::{MindfallError, Result};
use crate::memory_page::sha256_bytes_hex;
use crate::schema::{mem_col, MEMORIES_TABLE, VALID_OPEN_END};
use crate::sovereign::redact_secrets;
use crate::store::{MemoryInput, MemoryRecord, MindfallStore};
use crate::tokenizer::encode_boosted_sparse_terms;

/// Supported multimodal evidence kinds anchored in temporal memory (P6.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MediaModality {
    Image,
    Audio,
    PdfPage,
    ScreenCapture,
}

impl MediaModality {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Audio => "audio",
            Self::PdfPage => "pdf_page",
            Self::ScreenCapture => "screen_capture",
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        match raw {
            "image" => Some(Self::Image),
            "audio" => Some(Self::Audio),
            "pdf_page" => Some(Self::PdfPage),
            "screen_capture" => Some(Self::ScreenCapture),
            _ => None,
        }
    }
}

/// Input payload for archiving multimodal evidence with redacted OCR/transcript (P6.6).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultimodalEvidenceInput {
    pub tenant_id: i64,
    pub repo_id: i64,
    pub modality: MediaModality,
    pub media_ref: String,
    pub media_bytes: Vec<u8>,
    pub transcript_or_ocr: String,
    pub captured_at_ns: i64,
    pub source_revision: String,
}

/// Stored multimodal evidence record with media integrity digest and redacted text (P6.6).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultimodalEvidenceRecord {
    pub memory_id: i64,
    pub modality: MediaModality,
    pub media_ref: String,
    pub media_sha256: String,
    pub media_bytes_len: usize,
    pub captured_at_ns: i64,
    pub redacted_text: String,
    pub redactions_applied: usize,
}

/// Bounds enforced on `query_multimodal_evidence` scans and returned payloads.
/// Bounded `mongreldb-core` DB-side row scan cap.
pub const MAX_MULTIMODAL_SCAN_ROWS: usize = 1_024;
pub const MAX_MULTIMODAL_RESULTS: usize = 256;
pub const MAX_MULTIMODAL_OUTPUT_BYTES: usize = 16 * 1024 * 1024;

/// Redact secrets in OCR/transcript text, hash raw media bytes, and store multimodal
/// evidence as `memory_kind = "multimodal_evidence"` anchored at `captured_at_ns` (P6.6).
pub fn archive_multimodal_evidence(
    store: &MindfallStore,
    embedder: &dyn EmbeddingProvider,
    input: &MultimodalEvidenceInput,
) -> Result<MultimodalEvidenceRecord> {
    if input.tenant_id <= 0 || input.repo_id <= 0 {
        return Err(MindfallError::Validation(format!(
            "invalid scope (tenant_id={}, repo_id={}): both must be > 0",
            input.tenant_id, input.repo_id
        )));
    }
    if input.media_ref.trim().is_empty()
        || input
            .media_ref
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || c == '=')
    {
        return Err(MindfallError::Validation(
            "media_ref must be non-empty and free of whitespace, control chars, or '='".to_string(),
        ));
    }
    if input
        .source_revision
        .chars()
        .any(|c| c.is_whitespace() || c.is_control() || c == '=')
    {
        return Err(MindfallError::Validation(
            "source_revision must be free of whitespace, control chars, or '='".to_string(),
        ));
    }
    // P1-02: Refuse credentials inside metadata fields rather than embedding or persisting them.
    let ref_check = redact_secrets(&input.media_ref);
    if ref_check.redactions_applied > 0 || ref_check.redacted_text != input.media_ref {
        return Err(MindfallError::Validation(
            "media_ref appears to contain a secret or credential (fail closed)".to_string(),
        ));
    }
    let rev_check = redact_secrets(&input.source_revision);
    if rev_check.redactions_applied > 0 || rev_check.redacted_text != input.source_revision {
        return Err(MindfallError::Validation(
            "source_revision appears to contain a secret or credential (fail closed)".to_string(),
        ));
    }
    let media_sha256 = sha256_bytes_hex(&input.media_bytes);
    let redaction = redact_secrets(&input.transcript_or_ocr);
    let modality_str = input.modality.as_str();
    let symbol_path = format!("media/{modality_str}/{}", input.media_ref);

    // Check for any existing active multimodal_evidence record with the same
    // (tenant_id, repo_id, modality, media_ref). Replacing or updating an image
    // supersedes the prior active memory_id atomically and records a kv_invalidation_outbox
    // receipt so any MHSP v3 page bound to the prior revision deterministically misses.
    let existing_rows = store.db().query_for_current_principal(
        MEMORIES_TABLE,
        &Query {
            conditions: vec![
                Condition::BitmapEq {
                    column_id: mem_col::TENANT_ID,
                    value: input.tenant_id.to_be_bytes().to_vec(),
                },
                Condition::BitmapEq {
                    column_id: mem_col::REPO_ID,
                    value: input.repo_id.to_be_bytes().to_vec(),
                },
                Condition::BitmapEq {
                    column_id: mem_col::MEMORY_KIND,
                    value: b"multimodal_evidence".to_vec(),
                },
                Condition::BitmapEq {
                    column_id: mem_col::STATE,
                    value: b"active".to_vec(),
                },
                Condition::FmContains {
                    column_id: mem_col::SYMBOL_PATH,
                    pattern: symbol_path.as_bytes().to_vec(),
                },
            ],
            limit: Some(MAX_MULTIMODAL_SCAN_ROWS),
            offset: 0,
        },
        None,
    )?;
    let mut prior_active: Vec<MemoryRecord> = existing_rows
        .iter()
        .filter_map(MemoryRecord::from_row)
        .filter(|r| r.symbol_path == symbol_path)
        .collect();
    prior_active.sort_by(|a, b| {
        b.valid_from_ts
            .cmp(&a.valid_from_ts)
            .then_with(|| b.id.cmp(&a.id))
    });

    let effective_captured_at_ns = match prior_active.first() {
        Some(prev) => {
            let min_next_ts = prev.valid_from_ts.checked_add(1).ok_or_else(|| {
                MindfallError::Validation(format!(
                    "timestamp overflow superseding multimodal evidence memory {}",
                    prev.id
                ))
            })?;
            input.captured_at_ns.max(min_next_ts)
        }
        None => input.captured_at_ns,
    };

    let header = format!(
        "modality={modality_str} media_ref={} media_sha256={media_sha256} media_bytes={} captured_at_ns={} source_revision={} redactions={}",
        input.media_ref,
        input.media_bytes.len(),
        effective_captured_at_ns,
        input.source_revision,
        redaction.redactions_applied
    );
    let content = format!("{header}\n{}", redaction.redacted_text);
    let control = ExecutionControl::new(None);
    let vec = embedder
        .embed(EmbeddingRequest {
            texts: &[content.as_str()],
            control: &control,
            trace_id: "mindfall-multimodal-archive",
        })?
        .vectors
        .into_iter()
        .next();
    let id = store.try_next_memory_id()?;
    let origin_lineage_id = prior_active
        .first()
        .map(|prev| prev.origin_lineage_id)
        .unwrap_or(id);
    let rec = MemoryInput {
        id,
        tenant_id: input.tenant_id,
        repo_id: input.repo_id,
        state: "active".to_string(),
        memory_kind: "multimodal_evidence".to_string(),
        origin_lineage_id,
        symbol_path,
        sparse_terms: encode_boosted_sparse_terms(&content, 2.5),
        content,
        dense_vec: vec,
        valid_from_ts: effective_captured_at_ns,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: effective_captured_at_ns,
        superseded_by: None,
        trust_ring: Default::default(),
    };
    if let Some(prev) = prior_active.first() {
        store.supersede_memory(prev.id, &rec, effective_captured_at_ns)?;
        for dup in prior_active.iter().skip(1) {
            store.retire_memory(dup.id, effective_captured_at_ns)?;
        }
    } else {
        store.insert_memory(&rec)?;
    }

    Ok(MultimodalEvidenceRecord {
        memory_id: id,
        modality: input.modality,
        media_ref: input.media_ref.clone(),
        media_sha256,
        media_bytes_len: input.media_bytes.len(),
        captured_at_ns: effective_captured_at_ns,
        redacted_text: redaction.redacted_text,
        redactions_applied: redaction.redactions_applied,
    })
}

fn parse_header_val<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    let prefix = format!("{key}=");
    header
        .split_whitespace()
        .find_map(|tok| tok.strip_prefix(&prefix))
}

/// Parse a stored `multimodal_evidence` [`MemoryRecord`] into its structured metadata and
/// redacted OCR/caption body. Returns `None` for non-multimodal or malformed records.
pub fn parse_multimodal_evidence_record(rec: &MemoryRecord) -> Option<MultimodalEvidenceRecord> {
    if rec.memory_kind != "multimodal_evidence" {
        return None;
    }
    let (header, body) = rec.content.split_once('\n').unwrap_or((&rec.content, ""));
    let modality = MediaModality::parse(parse_header_val(header, "modality")?)?;
    let media_ref = parse_header_val(header, "media_ref")?.to_string();
    let media_sha256 = parse_header_val(header, "media_sha256")?.to_string();
    let media_bytes_len: usize = parse_header_val(header, "media_bytes")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let captured_at_ns: i64 = parse_header_val(header, "captured_at_ns")
        .and_then(|s| s.parse().ok())
        .unwrap_or(rec.valid_from_ts);
    let redactions_applied: usize = parse_header_val(header, "redactions")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    Some(MultimodalEvidenceRecord {
        memory_id: rec.id,
        modality,
        media_ref,
        media_sha256,
        media_bytes_len,
        captured_at_ns,
        redacted_text: body.to_string(),
        redactions_applied,
    })
}

/// Query scoped multimodal evidence optionally filtered by `modality` and `as_of_ts` (P6.6).
pub fn query_multimodal_evidence(
    store: &MindfallStore,
    tenant_id: i64,
    repo_id: i64,
    modality: Option<MediaModality>,
    as_of_ts: Option<i64>,
) -> Result<Vec<MultimodalEvidenceRecord>> {
    query_multimodal_evidence_filtered(store, tenant_id, repo_id, modality, as_of_ts, None)
}

/// Query scoped multimodal evidence applying `text_query` BEFORE the `256`-result ceiling
/// and strictly enforcing `MAX_MULTIMODAL_OUTPUT_BYTES` across all items including item #0.
pub fn query_multimodal_evidence_filtered(
    store: &MindfallStore,
    tenant_id: i64,
    repo_id: i64,
    modality: Option<MediaModality>,
    as_of_ts: Option<i64>,
    text_query: Option<&str>,
) -> Result<Vec<MultimodalEvidenceRecord>> {
    if tenant_id <= 0 || repo_id <= 0 {
        return Err(MindfallError::Validation(format!(
            "invalid scope (tenant_id={tenant_id}, repo_id={repo_id}): both must be > 0"
        )));
    }
    let q_lower = text_query
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase());
    let mut conditions = vec![
        Condition::BitmapEq {
            column_id: mem_col::TENANT_ID,
            value: tenant_id.to_be_bytes().to_vec(),
        },
        Condition::BitmapEq {
            column_id: mem_col::REPO_ID,
            value: repo_id.to_be_bytes().to_vec(),
        },
        Condition::BitmapEq {
            column_id: mem_col::MEMORY_KIND,
            value: b"multimodal_evidence".to_vec(),
        },
    ];
    if let Some(ts) = as_of_ts {
        // P2-01: Historical as_of queries must see records that were active at `ts`
        // even if subsequently retired.
        conditions.push(Condition::Range {
            column_id: mem_col::VALID_FROM_TS,
            lo: i64::MIN,
            hi: ts,
        });
        conditions.push(Condition::Range {
            column_id: mem_col::VALID_TO_TS,
            lo: ts,
            hi: i64::MAX,
        });
    } else {
        conditions.push(Condition::BitmapEq {
            column_id: mem_col::STATE,
            value: b"active".to_vec(),
        });
    }
    let rows = store.db().query_for_current_principal(
        MEMORIES_TABLE,
        &Query {
            conditions,
            limit: Some(MAX_MULTIMODAL_SCAN_ROWS),
            offset: 0,
        },
        None,
    )?;

    struct BorrowedCandidate<'a> {
        memory_id: i64,
        modality: MediaModality,
        media_ref: &'a str,
        media_sha256: &'a str,
        media_bytes_len: usize,
        captured_at_ns: i64,
        body: &'a str,
        redactions_applied: usize,
        rec_bytes: usize,
    }

    let records: Vec<MemoryRecord> = rows.iter().filter_map(MemoryRecord::from_row).collect();
    let mut candidates: Vec<BorrowedCandidate<'_>> = Vec::new();
    for rec in &records {
        let (header, body) = rec.content.split_once('\n').unwrap_or((&rec.content, ""));
        let Some(mod_str) = parse_header_val(header, "modality") else {
            continue;
        };
        let Some(m) = MediaModality::parse(mod_str) else {
            continue;
        };
        if let Some(req_m) = modality {
            if m != req_m {
                continue;
            }
        }
        let Some(media_ref) = parse_header_val(header, "media_ref") else {
            continue;
        };
        let Some(media_sha256) = parse_header_val(header, "media_sha256") else {
            continue;
        };
        let rec_bytes = media_ref
            .len()
            .saturating_add(media_sha256.len())
            .saturating_add(body.len());
        if rec_bytes > MAX_MULTIMODAL_OUTPUT_BYTES {
            continue;
        }
        let media_bytes_len: usize = parse_header_val(header, "media_bytes")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let captured_at_ns: i64 = parse_header_val(header, "captured_at_ns")
            .and_then(|s| s.parse().ok())
            .unwrap_or(rec.valid_from_ts);
        let redactions_applied: usize = parse_header_val(header, "redactions")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        if let Some(ref q) = q_lower {
            if !media_ref.to_ascii_lowercase().contains(q) && !body.to_ascii_lowercase().contains(q)
            {
                continue;
            }
        }
        candidates.push(BorrowedCandidate {
            memory_id: rec.id,
            modality: m,
            media_ref,
            media_sha256,
            media_bytes_len,
            captured_at_ns,
            body,
            redactions_applied,
            rec_bytes,
        });
    }
    candidates.sort_by(|a, b| {
        b.captured_at_ns
            .cmp(&a.captured_at_ns)
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });
    // P2-02: Enforce deterministic result-count and strict output-byte ceiling (incl. item #0),
    // allocating owned Strings only for winning rows.
    let mut bounded = Vec::with_capacity(candidates.len().min(MAX_MULTIMODAL_RESULTS));
    let mut total_bytes = 0usize;
    for c in candidates {
        if bounded.len() >= MAX_MULTIMODAL_RESULTS {
            break;
        }
        if total_bytes.saturating_add(c.rec_bytes) > MAX_MULTIMODAL_OUTPUT_BYTES {
            continue;
        }
        total_bytes = total_bytes.saturating_add(c.rec_bytes);
        bounded.push(MultimodalEvidenceRecord {
            memory_id: c.memory_id,
            modality: c.modality,
            media_ref: c.media_ref.to_string(),
            media_sha256: c.media_sha256.to_string(),
            media_bytes_len: c.media_bytes_len,
            captured_at_ns: c.captured_at_ns,
            redacted_text: c.body.to_string(),
            redactions_applied: c.redactions_applied,
        });
    }
    Ok(bounded)
}
