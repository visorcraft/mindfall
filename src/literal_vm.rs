use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{MindfallError, Result};

/// Structured literal category extracted deterministically on write (P5.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LiteralSlotKind {
    Port,
    Version,
    Path,
    Url,
    IsoDate,
    EnvVar,
    HexHash,
    NumericUnit,
}

/// Exact byte-anchored literal extracted from source text (P5.6).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractedLiteral {
    pub kind: LiteralSlotKind,
    pub text: String,
    pub byte_range: (usize, usize),
}

fn is_url_token(tok: &str) -> bool {
    (tok.starts_with("http://") || tok.starts_with("https://")) && tok.len() >= 10
}

fn is_iso_date(tok: &str) -> bool {
    let b = tok.as_bytes();
    b.len() == 10
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[4] == b'-'
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[7] == b'-'
        && b[8..10].iter().all(u8::is_ascii_digit)
}

fn is_semver(tok: &str) -> bool {
    let s = tok.strip_prefix('v').unwrap_or(tok);
    let parts: Vec<&str> = s.split('.').collect();
    parts.len() == 3
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
}

fn is_hex_hash(tok: &str) -> bool {
    tok.len() >= 7
        && tok.len() <= 64
        && tok.bytes().all(|b| b.is_ascii_hexdigit())
        && tok.bytes().any(|b| b.is_ascii_digit())
        && tok.bytes().any(|b| b.is_ascii_alphabetic())
}

fn is_env_var(tok: &str) -> bool {
    tok.len() >= 4
        && tok.contains('_')
        && tok
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        && tok.as_bytes()[0].is_ascii_uppercase()
}

fn is_numeric_unit(tok: &str) -> bool {
    let split = tok
        .bytes()
        .position(|b| !(b.is_ascii_digit() || b == b'.'))
        .unwrap_or(tok.len());
    if split == 0 || split == tok.len() {
        return false;
    }
    let num = &tok[..split];
    let unit = &tok[split..];
    num.bytes().any(|b| b.is_ascii_digit())
        && matches!(
            unit,
            "ms" | "s" | "us" | "ns" | "B" | "KB" | "MB" | "GB" | "KiB" | "MiB" | "GiB" | "TiB"
        )
}

fn is_file_path(tok: &str) -> bool {
    tok.len() >= 4
        && tok.contains('/')
        && tok.contains('.')
        && !tok.starts_with("http://")
        && !tok.starts_with("https://")
}

/// Deterministic, linear-time write-side literal extractor capturing URLs, semver
/// versions, ISO dates, file paths, ports, env vars, hex hashes, and numeric+unit
/// values with exact byte coordinates (`&content[s..e] == text`) (P5.6).
pub fn extract_write_side_literals(content: &str) -> Vec<ExtractedLiteral> {
    let mut out = Vec::new();
    let bytes = content.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && !matches!(
                bytes[i],
                b',' | b';' | b'(' | b')' | b'[' | b']' | b'{' | b'}' | b'"' | b'\''
            )
        {
            i += 1;
        }
        let mut s = start;
        let mut e = i;
        while e > s && matches!(bytes[e - 1], b'.' | b'?' | b'!' | b':') {
            e -= 1;
        }
        if e <= s {
            if i == start {
                i += 1;
            }
            continue;
        }
        let raw_tok = &content[s..e];

        // Check `port=NNNN` or `host:NNNN` forms.
        if let Some(eq_idx) = raw_tok.find('=') {
            let key = &raw_tok[..eq_idx];
            let val = &raw_tok[eq_idx + 1..];
            if key.to_ascii_lowercase().contains("port")
                && !val.is_empty()
                && val.len() <= 5
                && val.bytes().all(|b| b.is_ascii_digit())
            {
                let vs = s + eq_idx + 1;
                out.push(ExtractedLiteral {
                    kind: LiteralSlotKind::Port,
                    text: val.to_string(),
                    byte_range: (vs, e),
                });
                continue;
            }
            if !val.is_empty() {
                s += eq_idx + 1;
            }
        }
        let tok = &content[s..e];
        let kind = if is_url_token(tok) {
            Some(LiteralSlotKind::Url)
        } else if is_iso_date(tok) {
            Some(LiteralSlotKind::IsoDate)
        } else if is_semver(tok) {
            Some(LiteralSlotKind::Version)
        } else if is_file_path(tok) {
            Some(LiteralSlotKind::Path)
        } else if is_numeric_unit(tok) {
            Some(LiteralSlotKind::NumericUnit)
        } else if is_env_var(tok) {
            Some(LiteralSlotKind::EnvVar)
        } else if is_hex_hash(tok) {
            Some(LiteralSlotKind::HexHash)
        } else if let Some(colon) = tok.rfind(':') {
            let tail = &tok[colon + 1..];
            if !tail.is_empty() && tail.len() <= 5 && tail.bytes().all(|b| b.is_ascii_digit()) {
                out.push(ExtractedLiteral {
                    kind: LiteralSlotKind::Port,
                    text: tail.to_string(),
                    byte_range: (s + colon + 1, e),
                });
                None
            } else {
                None
            }
        } else {
            None
        };

        if let Some(k) = kind {
            out.push(ExtractedLiteral {
                kind: k,
                text: tok.to_string(),
                byte_range: (s, e),
            });
        }
    }
    out
}

/// Authorized source record available to the literal VM (P5.6).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthorizedLiteralSource {
    pub memory_id: i64,
    pub revision_ts: i64,
    pub tenant_id: i64,
    pub repo_id: i64,
    pub content: String,
    pub content_sha256: String,
}

/// Instruction executed by the exact-copy literal virtual machine (P5.6).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LiteralVmOp {
    CopySpan {
        memory_id: i64,
        byte_start: usize,
        byte_end: usize,
        expected_sha256: String,
    },
    Abstain {
        reason: String,
    },
}

/// Result produced by the literal virtual machine (P5.6).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiteralVmOutput {
    pub text: Option<String>,
    pub source_memory_id: Option<i64>,
    pub revision_ts: Option<i64>,
    pub abstained: bool,
}

fn sha256_hex(s: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(s.as_bytes());
    let mut out = String::with_capacity(64);
    for b in hasher.finalize() {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Execute a literal VM instruction with strict tenant/repo authorization,
/// SHA-256 content verification, and UTF-8 char-boundary checks (P5.6).
pub fn execute_literal_vm(
    op: &LiteralVmOp,
    authorized_sources: &[AuthorizedLiteralSource],
    req_tenant: i64,
    req_repo: i64,
) -> Result<LiteralVmOutput> {
    match op {
        LiteralVmOp::Abstain { .. } => Ok(LiteralVmOutput {
            text: None,
            source_memory_id: None,
            revision_ts: None,
            abstained: true,
        }),
        LiteralVmOp::CopySpan {
            memory_id,
            byte_start,
            byte_end,
            expected_sha256,
        } => {
            let src = authorized_sources
                .iter()
                .find(|s| s.memory_id == *memory_id)
                .ok_or_else(|| {
                    MindfallError::Authorization(format!(
                        "literal VM memory_id={memory_id} not in authorized set"
                    ))
                })?;
            if src.tenant_id != req_tenant || src.repo_id != req_repo {
                return Err(MindfallError::Authorization(format!(
                    "literal VM cross-scope access denied for memory_id={memory_id}"
                )));
            }
            let actual_sha = sha256_hex(&src.content);
            if actual_sha != src.content_sha256 || actual_sha != *expected_sha256 {
                return Err(MindfallError::Validation(format!(
                    "literal VM SHA-256 integrity mismatch for memory_id={memory_id}"
                )));
            }
            if *byte_start >= *byte_end
                || *byte_end > src.content.len()
                || !src.content.is_char_boundary(*byte_start)
                || !src.content.is_char_boundary(*byte_end)
            {
                return Err(MindfallError::Validation(format!(
                    "literal VM invalid UTF-8 byte range ({byte_start}, {byte_end}) for len {}",
                    src.content.len()
                )));
            }
            Ok(LiteralVmOutput {
                text: Some(src.content[*byte_start..*byte_end].to_string()),
                source_memory_id: Some(src.memory_id),
                revision_ts: Some(src.revision_ts),
                abstained: false,
            })
        }
    }
}
