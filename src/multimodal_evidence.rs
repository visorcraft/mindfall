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

/// Redact secrets in OCR/transcript text, hash raw media bytes, and store multimodal
/// evidence as `memory_kind = "multimodal_evidence"` anchored at `captured_at_ns` (P6.6).
pub fn archive_multimodal_evidence(
    store: &MindfallStore,
    embedder: &dyn EmbeddingProvider,
    input: &MultimodalEvidenceInput,
) -> Result<MultimodalEvidenceRecord> {
    if input.media_ref.trim().is_empty() {
        return Err(MindfallError::Validation(
            "media_ref must be non-empty".to_string(),
        ));
    }
    let media_sha256 = sha256_bytes_hex(&input.media_bytes);
    let redaction = redact_secrets(&input.transcript_or_ocr);
    let modality_str = input.modality.as_str();
    let header = format!(
        "modality={modality_str} media_ref={} media_sha256={media_sha256} media_bytes={} captured_at_ns={} source_revision={} redactions={}",
        input.media_ref,
        input.media_bytes.len(),
        input.captured_at_ns,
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
    let rec = MemoryInput {
        id,
        tenant_id: input.tenant_id,
        repo_id: input.repo_id,
        state: "active".to_string(),
        memory_kind: "multimodal_evidence".to_string(),
        origin_lineage_id: id,
        symbol_path: format!("media/{modality_str}/{}", input.media_ref),
        sparse_terms: encode_boosted_sparse_terms(&content, 2.5),
        content,
        dense_vec: vec,
        valid_from_ts: input.captured_at_ns,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: input.captured_at_ns,
        superseded_by: None,
    };
    store.insert_memory(&rec)?;

    Ok(MultimodalEvidenceRecord {
        memory_id: id,
        modality: input.modality,
        media_ref: input.media_ref.clone(),
        media_sha256,
        media_bytes_len: input.media_bytes.len(),
        captured_at_ns: input.captured_at_ns,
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

/// Query scoped multimodal evidence optionally filtered by `modality` and `as_of_ts` (P6.6).
pub fn query_multimodal_evidence(
    store: &MindfallStore,
    tenant_id: i64,
    repo_id: i64,
    modality: Option<MediaModality>,
    as_of_ts: Option<i64>,
) -> Result<Vec<MultimodalEvidenceRecord>> {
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
            column_id: mem_col::STATE,
            value: b"active".to_vec(),
        },
        Condition::BitmapEq {
            column_id: mem_col::MEMORY_KIND,
            value: b"multimodal_evidence".to_vec(),
        },
    ];
    if let Some(ts) = as_of_ts {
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
    }
    let rows = store.db().query_for_current_principal(
        MEMORIES_TABLE,
        &Query {
            conditions,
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
        let media_bytes_len: usize = parse_header_val(header, "media_bytes")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let captured_at_ns: i64 = parse_header_val(header, "captured_at_ns")
            .and_then(|s| s.parse().ok())
            .unwrap_or(rec.valid_from_ts);
        let redactions_applied: usize = parse_header_val(header, "redactions")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        out.push(MultimodalEvidenceRecord {
            memory_id: rec.id,
            modality: m,
            media_ref: media_ref.to_string(),
            media_sha256: media_sha256.to_string(),
            media_bytes_len,
            captured_at_ns,
            redacted_text: body.to_string(),
            redactions_applied,
        });
    }
    out.sort_by(|a, b| {
        b.captured_at_ns
            .cmp(&a.captured_at_ns)
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });
    Ok(out)
}
