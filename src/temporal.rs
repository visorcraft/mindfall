use std::collections::{BTreeMap, BTreeSet, HashSet};

use mongreldb_core::query::{Condition, Query};
use mongreldb_core::Snapshot;
use serde::{Deserialize, Serialize};

use crate::error::{MindfallError, Result};
use crate::schema::{mem_col, MEMORIES_TABLE};
use crate::store::{MemoryRecord, MindfallStore};

const NS_PER_SEC: i64 = 1_000_000_000;
const NS_PER_MIN: i64 = 60 * NS_PER_SEC;
const NS_PER_HOUR: i64 = 3600 * NS_PER_SEC;
const NS_PER_DAY: i64 = 24 * NS_PER_HOUR;

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_in_month(year: i64, month: u32) -> Option<u32> {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => Some(31),
        4 | 6 | 9 | 11 => Some(30),
        2 => Some(if is_leap_year(year) { 29 } else { 28 }),
        _ => None,
    }
}

/// Howard Hinnant's exact civil-date-to-days-since-Unix-epoch conversion (1970-01-01 = 0).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64; // [0, 399]
    let m = month as u64;
    let d = day as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + (doe as i64) - 719_468
}

fn parse_u32_fixed(s: &str, expected_len: usize, label: &str) -> Result<u32> {
    if s.len() != expected_len || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(MindfallError::Protocol(format!(
            "invalid {label} '{s}': expected {expected_len} digits"
        )));
    }
    s.parse::<u32>()
        .map_err(|_| MindfallError::Protocol(format!("invalid {label} '{s}'")))
}

fn parse_iso_timestamp_ns(s: &str) -> Result<i64> {
    // Supports:
    //   YYYY-MM-DD
    //   YYYY-MM-DDTHH:MM:SSZ
    //   YYYY-MM-DDTHH:MM:SS±HH:MM
    //   (also space separator instead of 'T', and optional fractional seconds up to 9 digits)
    if s.len() < 10 {
        return Err(MindfallError::Protocol(format!(
            "invalid ISO timestamp '{s}'"
        )));
    }
    let bytes = s.as_bytes();
    if bytes[4] != b'-' || bytes[7] != b'-' {
        return Err(MindfallError::Protocol(format!(
            "invalid ISO date '{s}': expected YYYY-MM-DD"
        )));
    }
    let year: i64 = s[0..4]
        .parse::<i64>()
        .map_err(|_| MindfallError::Protocol(format!("invalid year in '{s}'")))?;
    if !s[0..4].bytes().all(|b| b.is_ascii_digit()) {
        return Err(MindfallError::Protocol(format!("invalid year in '{s}'")));
    }
    let month = parse_u32_fixed(&s[5..7], 2, "month")?;
    let day = parse_u32_fixed(&s[8..10], 2, "day")?;
    let max_day = days_in_month(year, month)
        .ok_or_else(|| MindfallError::Protocol(format!("invalid month {month} in '{s}'")))?;
    if day == 0 || day > max_day {
        return Err(MindfallError::Protocol(format!(
            "invalid calendar date {year:04}-{month:02}-{day:02} in '{s}'"
        )));
    }

    let mut hour = 0u32;
    let mut min = 0u32;
    let mut sec = 0u32;
    let mut frac_ns = 0i64;
    let mut offset_secs = 0i64;

    if s.len() > 10 {
        let sep = bytes[10];
        if sep != b'T' && sep != b't' && sep != b' ' {
            return Err(MindfallError::Protocol(format!(
                "invalid date-time separator in '{s}'"
            )));
        }
        if s.len() < 19 || bytes[13] != b':' || bytes[16] != b':' {
            return Err(MindfallError::Protocol(format!(
                "invalid time component in '{s}': expected HH:MM:SS"
            )));
        }
        hour = parse_u32_fixed(&s[11..13], 2, "hour")?;
        min = parse_u32_fixed(&s[14..16], 2, "minute")?;
        sec = parse_u32_fixed(&s[17..19], 2, "second")?;
        if hour > 23 || min > 59 || sec > 59 {
            return Err(MindfallError::Protocol(format!(
                "out-of-range time {hour:02}:{min:02}:{sec:02} in '{s}'"
            )));
        }
        let mut tail = &s[19..];
        if let Some(after_dot) = tail.strip_prefix('.') {
            let digits_end = after_dot
                .bytes()
                .position(|b| !b.is_ascii_digit())
                .unwrap_or(after_dot.len());
            if digits_end == 0 || digits_end > 9 {
                return Err(MindfallError::Protocol(format!(
                    "invalid fractional seconds in '{s}'"
                )));
            }
            let frac_str = &after_dot[..digits_end];
            let mut val: i64 = frac_str.parse().map_err(|_| {
                MindfallError::Protocol(format!("invalid fractional seconds in '{s}'"))
            })?;
            for _ in digits_end..9 {
                val *= 10;
            }
            frac_ns = val;
            tail = &after_dot[digits_end..];
        }
        if tail == "Z" || tail == "z" || tail.is_empty() {
            offset_secs = 0;
        } else if tail.len() == 6 && (tail.starts_with('+') || tail.starts_with('-')) {
            let sign = if tail.starts_with('+') { 1i64 } else { -1i64 };
            if tail.as_bytes()[3] != b':' {
                return Err(MindfallError::Protocol(format!(
                    "invalid timezone offset '{tail}' in '{s}'"
                )));
            }
            let oh = parse_u32_fixed(&tail[1..3], 2, "offset hour")?;
            let om = parse_u32_fixed(&tail[4..6], 2, "offset minute")?;
            if oh > 23 || om > 59 {
                return Err(MindfallError::Protocol(format!(
                    "out-of-range timezone offset '{tail}' in '{s}'"
                )));
            }
            offset_secs = sign * ((oh as i64) * 3600 + (om as i64) * 60);
        } else {
            return Err(MindfallError::Protocol(format!(
                "invalid timezone suffix '{tail}' in '{s}'"
            )));
        }
    }

    let days = days_from_civil(year, month, day);
    let total_secs = days
        .checked_mul(86_400)
        .and_then(|v| v.checked_add((hour as i64) * 3600 + (min as i64) * 60 + (sec as i64)))
        .and_then(|v| v.checked_sub(offset_secs))
        .ok_or_else(|| MindfallError::Protocol(format!("timestamp overflow for '{s}'")))?;
    total_secs
        .checked_mul(NS_PER_SEC)
        .and_then(|v| v.checked_add(frac_ns))
        .ok_or_else(|| MindfallError::Protocol(format!("nanosecond overflow for '{s}'")))
}

/// Parse a typed temporal expression into canonical `i64` nanoseconds (P1.7).
///
/// Accepts raw `i64` nanoseconds, `"now"`, relative offsets (`-30s`, `-15m`,
/// `-24h`, `-7d`, `+1h`), and ISO-8601 / RFC-3339 timestamps. Fails closed on
/// invalid dates, unknown units, or checked arithmetic overflow.
pub fn parse_temporal_expr(raw: &str, now_ns: i64) -> Result<i64> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(MindfallError::Protocol(
            "empty temporal expression".to_string(),
        ));
    }
    if s.eq_ignore_ascii_case("now") {
        return Ok(now_ns);
    }
    // Raw integer nanoseconds
    let is_int = s
        .strip_prefix('-')
        .unwrap_or(s)
        .bytes()
        .all(|b| b.is_ascii_digit());
    if is_int {
        return s.parse::<i64>().map_err(|_| {
            MindfallError::Protocol(format!("invalid or overflowing i64 timestamp '{s}'"))
        });
    }
    // Relative offset: [+-]<digits>(ns|s|m|h|d)
    if (s.starts_with('+') || s.starts_with('-')) && s.len() >= 3 {
        let sign: i64 = if s.starts_with('-') { -1 } else { 1 };
        let body = &s[1..];
        let (num_str, mult) = if let Some(n) = body.strip_suffix("ns") {
            (n, 1i64)
        } else if let Some(n) = body.strip_suffix('s') {
            (n, NS_PER_SEC)
        } else if let Some(n) = body.strip_suffix('m') {
            (n, NS_PER_MIN)
        } else if let Some(n) = body.strip_suffix('h') {
            (n, NS_PER_HOUR)
        } else if let Some(n) = body.strip_suffix('d') {
            (n, NS_PER_DAY)
        } else {
            return Err(MindfallError::Protocol(format!(
                "invalid relative temporal unit in '{s}' (expected ns, s, m, h, or d)"
            )));
        };
        if num_str.is_empty() || !num_str.bytes().all(|b| b.is_ascii_digit()) {
            return Err(MindfallError::Protocol(format!(
                "invalid relative temporal offset '{s}'"
            )));
        }
        let mag = num_str.parse::<i64>().map_err(|_| {
            MindfallError::Protocol(format!("relative temporal offset overflow in '{s}'"))
        })?;
        let delta = mag
            .checked_mul(mult)
            .and_then(|v| v.checked_mul(sign))
            .ok_or_else(|| {
                MindfallError::Protocol(format!("relative temporal offset overflow in '{s}'"))
            })?;
        return now_ns.checked_add(delta).ok_or_else(|| {
            MindfallError::Protocol(format!("temporal arithmetic overflow applying '{s}'"))
        });
    }
    // ISO-8601 / RFC-3339
    parse_iso_timestamp_ns(s)
}

/// Compact authorized memory inventory summarizing scope, kinds, and time bounds (P1.7).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthorizedInventory {
    pub repos: Vec<i64>,
    pub memory_kinds: BTreeMap<String, usize>,
    pub active_count: usize,
    pub min_valid_from_ts: Option<i64>,
    pub max_valid_from_ts: Option<i64>,
    pub clock_now_ns: i64,
    pub supported_ops: Vec<String>,
}

/// Build an authorized memory inventory strictly scoped to `(tenant_id, allowed_repos)`.
pub fn build_authorized_inventory(
    store: &MindfallStore,
    tenant_id: i64,
    allowed_repos: &HashSet<i64>,
    now_ns: i64,
    snapshot: Option<Snapshot>,
) -> Result<AuthorizedInventory> {
    let mut repos_seen: BTreeSet<i64> = BTreeSet::new();
    let mut memory_kinds: BTreeMap<String, usize> = BTreeMap::new();
    let mut active_count = 0usize;
    let mut min_vf: Option<i64> = None;
    let mut max_vf: Option<i64> = None;

    let query = Query {
        conditions: vec![
            Condition::BitmapEq {
                column_id: mem_col::TENANT_ID,
                value: tenant_id.to_be_bytes().to_vec(),
            },
            Condition::BitmapEq {
                column_id: mem_col::STATE,
                value: b"active".to_vec(),
            },
        ],
        limit: None,
        offset: 0,
    };
    let rows = store.query_for_current_principal_at(MEMORIES_TABLE, &query, None, snapshot)?;
    for row in &rows {
        let Some(rec) = MemoryRecord::from_row(row) else {
            continue;
        };
        if rec.tenant_id != tenant_id || !allowed_repos.contains(&rec.repo_id) {
            continue;
        }
        repos_seen.insert(rec.repo_id);
        *memory_kinds.entry(rec.memory_kind).or_insert(0) += 1;
        active_count += 1;
        min_vf = Some(min_vf.map_or(rec.valid_from_ts, |m| m.min(rec.valid_from_ts)));
        max_vf = Some(max_vf.map_or(rec.valid_from_ts, |m| m.max(rec.valid_from_ts)));
    }

    Ok(AuthorizedInventory {
        repos: repos_seen.into_iter().collect(),
        memory_kinds,
        active_count,
        min_valid_from_ts: min_vf,
        max_valid_from_ts: max_vf,
        clock_now_ns: now_ns,
        supported_ops: vec![
            "mem_query".to_string(),
            "mem_count".to_string(),
            "mem_write".to_string(),
            "mem_supersede".to_string(),
            "mem_retire".to_string(),
            "mem_noop".to_string(),
        ],
    })
}

const STOPWORDS: &[&str] = &[
    "the", "and", "for", "that", "this", "with", "from", "what", "when", "where", "which", "how",
    "why", "does", "did", "are", "was", "were", "has", "have", "had", "into", "about", "find",
    "show", "get", "in", "on", "of", "to", "is", "it", "be", "by", "as", "at", "an", "a", "or",
];

/// Split camelCase / PascalCase / snake_case / `::` / `/` identifiers into query expansion terms,
/// preserving original symbols and removing common English stopwords (P1.7).
pub fn expand_code_query_terms(query: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut push = |tok: String| {
        let low = tok.to_ascii_lowercase();
        if low.is_empty() || STOPWORDS.contains(&low.as_str()) {
            return;
        }
        if seen.insert(low.clone()) {
            out.push(low);
        }
    };

    for raw in
        query.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | ':' | '/' | '.')))
    {
        let trimmed = raw.trim_matches([':', '/', '.', '_']);
        if trimmed.is_empty() {
            continue;
        }
        push(trimmed.to_string());
        for seg in trimmed.split(['_', ':', '/', '.']) {
            if seg.is_empty() {
                continue;
            }
            push(seg.to_string());
            // Split camelCase / PascalCase boundaries.
            let mut cur = String::new();
            let chars: Vec<char> = seg.chars().collect();
            for (idx, &ch) in chars.iter().enumerate() {
                let split_here = idx > 0
                    && ch.is_ascii_uppercase()
                    && (chars[idx - 1].is_ascii_lowercase()
                        || (idx + 1 < chars.len() && chars[idx + 1].is_ascii_lowercase()));
                if split_here && !cur.is_empty() {
                    push(std::mem::take(&mut cur));
                }
                cur.push(ch);
            }
            if !cur.is_empty() {
                push(cur);
            }
        }
    }
    out
}

/// Non-exact symbol suggestion emitted after a failed exact lookup (P1.7).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolSuggestion {
    pub symbol_path: String,
    pub memory_id: i64,
    pub edit_distance: usize,
    /// Always `false`: suggestions must remain distinguishable from exact matches.
    pub is_exact: bool,
}

fn edit_distance(a: &str, b: &str) -> usize {
    let ab: Vec<char> = a.chars().collect();
    let bb: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut curr = vec![0usize; bb.len() + 1];
    for (i, &ac) in ab.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in bb.iter().enumerate() {
            let cost = if ac == bc { 0 } else { 1 };
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bb.len()]
}

/// Suggest near-prefix or bounded-edit-distance symbols strictly inside authorized
/// `(tenant_id, allowed_repos)` active scope. Every suggestion sets `is_exact = false`.
pub fn suggest_symbols_after_miss(
    store: &MindfallStore,
    tenant_id: i64,
    allowed_repos: &HashSet<i64>,
    missed_symbol: &str,
    max_distance: usize,
    max_suggestions: usize,
    snapshot: Option<Snapshot>,
) -> Result<Vec<SymbolSuggestion>> {
    let needle = missed_symbol.trim();
    if needle.is_empty() || max_suggestions == 0 {
        return Ok(Vec::new());
    }
    let needle_low = needle.to_ascii_lowercase();
    let query = Query {
        conditions: vec![
            Condition::BitmapEq {
                column_id: mem_col::TENANT_ID,
                value: tenant_id.to_be_bytes().to_vec(),
            },
            Condition::BitmapEq {
                column_id: mem_col::STATE,
                value: b"active".to_vec(),
            },
        ],
        limit: None,
        offset: 0,
    };
    let rows = store.query_for_current_principal_at(MEMORIES_TABLE, &query, None, snapshot)?;
    let mut seen_sym: HashSet<String> = HashSet::new();
    let mut candidates: Vec<SymbolSuggestion> = Vec::new();
    for row in &rows {
        let Some(rec) = MemoryRecord::from_row(row) else {
            continue;
        };
        if rec.tenant_id != tenant_id || !allowed_repos.contains(&rec.repo_id) {
            continue;
        }
        if rec.symbol_path.is_empty() || !seen_sym.insert(rec.symbol_path.clone()) {
            continue;
        }
        let sym_low = rec.symbol_path.to_ascii_lowercase();
        let tail_low = sym_low.rsplit("::").next().unwrap_or(&sym_low);
        let prefix_match = sym_low.starts_with(&needle_low) || tail_low.starts_with(&needle_low);
        let dist = edit_distance(&needle_low, tail_low).min(edit_distance(&needle_low, &sym_low));
        if prefix_match || dist <= max_distance {
            candidates.push(SymbolSuggestion {
                symbol_path: rec.symbol_path,
                memory_id: rec.id,
                edit_distance: dist,
                is_exact: false,
            });
        }
    }
    candidates.sort_by(|a, b| {
        a.edit_distance
            .cmp(&b.edit_distance)
            .then_with(|| a.symbol_path.cmp(&b.symbol_path))
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });
    candidates.truncate(max_suggestions);
    Ok(candidates)
}
