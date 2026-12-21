use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Durable change-consumer watermark relative to database retention floor (P2.12).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChangeConsumerWatermark {
    pub consumer_id: String,
    pub last_applied_epoch: u64,
    pub retention_floor_epoch: u64,
}

/// Recovery decision for a CDC consumer attempting to catch up to `current_epoch` (P2.12).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CdcCatchupDecision {
    ApplyIncremental { from_epoch: u64, to_epoch: u64 },
    RebuildFromSnapshot { snapshot_epoch: u64, reason: String },
}

/// Decide whether a change consumer can catch up incrementally or must rebuild
/// from an authorized consistent snapshot after falling behind retention (P2.12).
pub fn evaluate_cdc_catchup(
    wm: &ChangeConsumerWatermark,
    current_epoch: u64,
) -> CdcCatchupDecision {
    if wm.last_applied_epoch < wm.retention_floor_epoch {
        return CdcCatchupDecision::RebuildFromSnapshot {
            snapshot_epoch: current_epoch,
            reason: format!(
                "consumer '{}' watermark {} fell behind retention floor {}",
                wm.consumer_id, wm.last_applied_epoch, wm.retention_floor_epoch
            ),
        };
    }
    if wm.last_applied_epoch > current_epoch {
        return CdcCatchupDecision::RebuildFromSnapshot {
            snapshot_epoch: current_epoch,
            reason: format!(
                "consumer '{}' watermark {} exceeds current epoch {} (possible rollback/restore)",
                wm.consumer_id, wm.last_applied_epoch, current_epoch
            ),
        };
    }
    CdcCatchupDecision::ApplyIncremental {
        from_epoch: wm.last_applied_epoch.saturating_add(1),
        to_epoch: current_epoch,
    }
}

/// Single offline mutation journal record produced by an independent writer (P2.12).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OfflineJournalEntry {
    pub writer_id: String,
    pub op_seq: u64,
    pub symbol_path: String,
    pub base_revision_ts: i64,
    pub new_content: String,
    pub ts_ns: i64,
}

/// Explicit conflict surfaced when offline journals diverge on the same `symbol_path` (P2.12).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconcileConflict {
    pub symbol_path: String,
    pub left_writer: String,
    pub right_writer: String,
    pub reason: String,
}

/// Result of reconciling two offline journals without silent overwrites (P2.12).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconcileReport {
    pub applied: Vec<OfflineJournalEntry>,
    pub conflicts: Vec<ReconcileConflict>,
}

/// Reconcile two offline mutation journals: identical edits converge cleanly,
/// non-overlapping edits both apply, and divergent concurrent edits on the same
/// `symbol_path` emit explicit conflicts instead of silently overwriting (P2.12).
pub fn reconcile_offline_journals(
    left: &[OfflineJournalEntry],
    right: &[OfflineJournalEntry],
) -> ReconcileReport {
    let mut left_latest: BTreeMap<&str, &OfflineJournalEntry> = BTreeMap::new();
    for entry in left {
        match left_latest.get(entry.symbol_path.as_str()) {
            Some(prev) if (prev.ts_ns, prev.op_seq) >= (entry.ts_ns, entry.op_seq) => {}
            _ => {
                left_latest.insert(entry.symbol_path.as_str(), entry);
            }
        }
    }

    let mut right_latest: BTreeMap<&str, &OfflineJournalEntry> = BTreeMap::new();
    for entry in right {
        match right_latest.get(entry.symbol_path.as_str()) {
            Some(prev) if (prev.ts_ns, prev.op_seq) >= (entry.ts_ns, entry.op_seq) => {}
            _ => {
                right_latest.insert(entry.symbol_path.as_str(), entry);
            }
        }
    }

    let mut all_syms: Vec<&str> = left_latest
        .keys()
        .chain(right_latest.keys())
        .copied()
        .collect();
    all_syms.sort_unstable();
    all_syms.dedup();

    let mut applied = Vec::new();
    let mut conflicts = Vec::new();
    for sym in all_syms {
        match (left_latest.get(sym), right_latest.get(sym)) {
            (Some(l), None) => applied.push((*l).clone()),
            (None, Some(r)) => applied.push((*r).clone()),
            (Some(l), Some(r)) => {
                if l.new_content == r.new_content {
                    let chosen = if (l.ts_ns, l.op_seq) <= (r.ts_ns, r.op_seq) {
                        *l
                    } else {
                        *r
                    };
                    applied.push(chosen.clone());
                } else {
                    conflicts.push(ReconcileConflict {
                        symbol_path: sym.to_string(),
                        left_writer: l.writer_id.clone(),
                        right_writer: r.writer_id.clone(),
                        reason: format!(
                            "divergent offline edits on '{}' (left_base={}, right_base={})",
                            sym, l.base_revision_ts, r.base_revision_ts
                        ),
                    });
                }
            }
            (None, None) => {}
        }
    }

    ReconcileReport { applied, conflicts }
}

/// Commit metadata used to map timestamps to Git revisions with auditable ambiguity (P2.12).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitCommitRecord {
    pub commit_hash: String,
    pub commit_ts_ns: i64,
    pub branch: String,
}

/// Outcome of mapping a target timestamp onto a Git history slice (P2.12).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GitTimeResolution {
    Exact(GitCommitRecord),
    Ambiguous(Vec<GitCommitRecord>),
    NotFound,
}

/// Select the latest commit at or before `target_ts_ns`, returning `Ambiguous`
/// when multiple distinct commits tie on that exact latest timestamp (P2.12).
pub fn resolve_git_timestamp(commits: &[GitCommitRecord], target_ts_ns: i64) -> GitTimeResolution {
    let mut best_ts: Option<i64> = None;
    let mut ties: Vec<GitCommitRecord> = Vec::new();
    for c in commits {
        if c.commit_ts_ns > target_ts_ns {
            continue;
        }
        match best_ts {
            None => {
                best_ts = Some(c.commit_ts_ns);
                ties.clear();
                ties.push(c.clone());
            }
            Some(ts) if c.commit_ts_ns > ts => {
                best_ts = Some(c.commit_ts_ns);
                ties.clear();
                ties.push(c.clone());
            }
            Some(ts) if c.commit_ts_ns == ts => {
                if !ties.iter().any(|t| t.commit_hash == c.commit_hash) {
                    ties.push(c.clone());
                }
            }
            Some(_) => {}
        }
    }
    match ties.len() {
        0 => GitTimeResolution::NotFound,
        1 => GitTimeResolution::Exact(ties.remove(0)),
        _ => {
            ties.sort_by(|a, b| a.commit_hash.cmp(&b.commit_hash));
            GitTimeResolution::Ambiguous(ties)
        }
    }
}

/// Result of deterministic secret redaction before durable indexing (P2.12/P2.13).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactionReport {
    pub redacted_text: String,
    pub redactions_applied: usize,
    pub categories: Vec<String>,
}

fn push_category(cats: &mut Vec<String>, cat: &str) {
    if !cats.iter().any(|c| c == cat) {
        cats.push(cat.to_string());
    }
}

fn is_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'+' | b'/')
}

fn is_secret_prefix_token(tok: &str) -> Option<&'static str> {
    if tok.len() >= 12 && tok.starts_with("sk-") {
        return Some("api_key");
    }
    if tok.len() >= 12 && tok.starts_with("ghp_") {
        return Some("github_token");
    }
    if tok.len() >= 20
        && tok.starts_with("AKIA")
        && tok.as_bytes()[4..20]
            .iter()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
    {
        return Some("aws_access_key");
    }
    if tok.len() >= 12
        && (tok.starts_with("xoxb-")
            || tok.starts_with("xoxa-")
            || tok.starts_with("xoxp-")
            || tok.starts_with("xoxr-")
            || tok.starts_with("xoxs-"))
    {
        return Some("slack_token");
    }
    None
}

fn redact_kv_assignments(line: &str, count: &mut usize, cats: &mut Vec<String>) -> String {
    const KEYS: &[(&str, &str)] = &[
        ("password", "password"),
        ("passwd", "password"),
        ("api_key", "api_key"),
        ("apikey", "api_key"),
        ("secret", "secret"),
        ("token", "token"),
    ];
    let lower = line.to_ascii_lowercase();
    let bytes = line.as_bytes();
    let lower_bytes = lower.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;

    while i < bytes.len() {
        let mut matched_kv = None;
        let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if prev_ok {
            for &(key, cat) in KEYS {
                if lower_bytes[i..].starts_with(key.as_bytes()) {
                    let after_key = i + key.len();
                    if after_key < bytes.len()
                        && (bytes[after_key] == b'=' || bytes[after_key] == b':')
                    {
                        matched_kv = Some((key.len(), bytes[after_key], cat));
                        break;
                    }
                }
            }
        }
        if let Some((key_len, sep, cat)) = matched_kv {
            let val_start_raw = i + key_len + 1;
            out.push_str(&line[i..val_start_raw]);
            let mut j = val_start_raw;
            while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                out.push(bytes[j] as char);
                j += 1;
            }
            if j < bytes.len() {
                let quote = if bytes[j] == b'"' || bytes[j] == b'\'' {
                    Some(bytes[j])
                } else {
                    None
                };
                let (val_end, closing_quote) = if let Some(q) = quote {
                    let mut k = j + 1;
                    while k < bytes.len() && bytes[k] != q {
                        k += 1;
                    }
                    (k, k < bytes.len())
                } else {
                    let mut k = j;
                    while k < bytes.len()
                        && !bytes[k].is_ascii_whitespace()
                        && !matches!(bytes[k], b',' | b';' | b')' | b']' | b'}')
                    {
                        k += 1;
                    }
                    (k, false)
                };
                let inner_start = if quote.is_some() { j + 1 } else { j };
                let inner = &line[inner_start..val_end];
                if !inner.is_empty() && !inner.starts_with("[REDACTED:") {
                    if let Some(q) = quote {
                        out.push(q as char);
                    }
                    out.push_str(&format!("[REDACTED:{cat}]"));
                    if closing_quote {
                        out.push(quote.unwrap() as char);
                    }
                    *count += 1;
                    push_category(cats, cat);
                    i = if closing_quote { val_end + 1 } else { val_end };
                    let _ = sep;
                    continue;
                }
            }
            i = j;
            continue;
        }
        let ch = line[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_bearer_and_tokens(line: &str, count: &mut usize, cats: &mut Vec<String>) -> String {
    let bytes = line.as_bytes();
    let lower = line.to_ascii_lowercase();
    let lower_bytes = lower.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;

    while i < bytes.len() {
        let prev_ok = i == 0 || !is_token_char(bytes[i - 1]);
        if prev_ok && lower_bytes[i..].starts_with(b"bearer ") {
            let tok_start = i + 7;
            let mut tok_end = tok_start;
            while tok_end < bytes.len() && is_token_char(bytes[tok_end]) {
                tok_end += 1;
            }
            let tok = &line[tok_start..tok_end];
            if !tok.is_empty() && !tok.starts_with("[REDACTED:") {
                out.push_str(&line[i..tok_start]);
                out.push_str("[REDACTED:bearer_token]");
                *count += 1;
                push_category(cats, "bearer_token");
                i = tok_end;
                continue;
            }
        }
        if prev_ok {
            let mut tok_end = i;
            while tok_end < bytes.len() && is_token_char(bytes[tok_end]) {
                tok_end += 1;
            }
            if tok_end > i {
                let tok = &line[i..tok_end];
                if let Some(cat) = is_secret_prefix_token(tok) {
                    out.push_str(&format!("[REDACTED:{cat}]"));
                    *count += 1;
                    push_category(cats, cat);
                    i = tok_end;
                    continue;
                }
            }
        }
        let ch = line[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Deterministic, linear-time, ReDoS-free secret redactor (P2.12/P2.13).
///
/// Redacts PEM private key blocks, `Bearer <token>`, `sk-`/`ghp_`/`AKIA`/`xox*-`
/// credentials, and `password=`/`api_key=`/`token=`/`secret=` assignments.
pub fn redact_secrets(input: &str) -> RedactionReport {
    let mut redactions_applied = 0usize;
    let mut categories = Vec::new();
    let mut out_lines: Vec<String> = Vec::new();
    let mut in_pem = false;

    for raw_line in input.split('\n') {
        let trimmed = raw_line.trim();
        if in_pem {
            if trimmed.starts_with("-----END ") && trimmed.ends_with("PRIVATE KEY-----") {
                in_pem = false;
            }
            continue;
        }
        if trimmed.starts_with("-----BEGIN ") && trimmed.ends_with("PRIVATE KEY-----") {
            in_pem = true;
            redactions_applied += 1;
            push_category(&mut categories, "private_key");
            out_lines.push("[REDACTED:private_key]".to_string());
            continue;
        }
        let step1 = redact_bearer_and_tokens(raw_line, &mut redactions_applied, &mut categories);
        let step2 = redact_kv_assignments(&step1, &mut redactions_applied, &mut categories);
        out_lines.push(step2);
    }

    RedactionReport {
        redacted_text: out_lines.join("\n"),
        redactions_applied,
        categories,
    }
}
