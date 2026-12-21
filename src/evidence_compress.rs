use serde::{Deserialize, Serialize};

use crate::tokenizer::extract_exact_symbols;

/// Stage-3 extractive evidence compression strategy (P3.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompressionStrategy {
    Full,
    CompactFixedWindow { max_chars: usize },
    QueryLexicalWindow { max_chars: usize },
    DeclarationParentWindow { max_chars: usize },
}

impl CompressionStrategy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::CompactFixedWindow { .. } => "compact_fixed_window",
            Self::QueryLexicalWindow { .. } => "query_lexical_window",
            Self::DeclarationParentWindow { .. } => "declaration_parent_window",
        }
    }
}

/// Source evidence record supplied to Stage-3 compression (P3.5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceSourceHit {
    pub memory_id: i64,
    pub alias: usize,
    pub revision_ts: i64,
    pub symbol_path: String,
    pub content: String,
}

/// Compressed evidence slice retaining exact byte coordinates in the original hit (P3.5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompressedEvidenceItem {
    pub memory_id: i64,
    pub alias: usize,
    pub revision_ts: i64,
    pub symbol_path: String,
    pub byte_range: (usize, usize),
    pub text: String,
    pub truncated: bool,
}

/// Aggregate compression metrics including literal survival rate (P3.5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompressionReport {
    pub strategy: String,
    pub items: Vec<CompressedEvidenceItem>,
    pub original_chars: usize,
    pub compressed_chars: usize,
    pub reduction_ratio: f64,
    pub preserved_literals: usize,
    pub total_required_literals: usize,
}

fn floor_char_boundary(s: &str, idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    let mut i = idx;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn ceil_char_boundary(s: &str, idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    let mut i = idx;
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

fn slice_query_lexical(
    content: &str,
    needles: &[String],
    max_chars: usize,
) -> ((usize, usize), String, bool) {
    let cap = max_chars.max(16);
    if content.len() <= cap {
        return ((0, content.len()), content.to_string(), false);
    }

    let lower = content.to_ascii_lowercase();
    let mut best_pos: Option<usize> = None;
    for needle in needles {
        let nl = needle.to_ascii_lowercase();
        if nl.len() < 2 {
            continue;
        }
        if let Some(pos) = lower.find(&nl) {
            best_pos = Some(pos);
            break;
        }
    }

    let Some(anchor) = best_pos else {
        let end = floor_char_boundary(content, cap);
        return ((0, end), content[..end].to_string(), end < content.len());
    };

    let half = cap / 2;
    let raw_start = anchor.saturating_sub(half);
    let raw_end = (raw_start + cap).min(content.len());
    let mut start = ceil_char_boundary(content, raw_start);
    let mut end = floor_char_boundary(content, raw_end);

    // Snap backward to line start if nearby so negations/qualifiers on the same line stay intact.
    if let Some(prev_nl) = content[..start].rfind('\n') {
        let line_start = prev_nl + 1;
        if start.saturating_sub(line_start) <= 48 && (end.saturating_sub(line_start)) <= cap + 48 {
            start = line_start;
        }
    }
    if let Some(next_nl) = content[end..].find('\n') {
        if next_nl <= 32 {
            end = (end + next_nl).min(content.len());
        }
    }
    if start > end {
        start = floor_char_boundary(content, end);
    }
    let truncated = start > 0 || end < content.len();
    ((start, end), content[start..end].to_string(), truncated)
}

fn slice_declaration_parent(
    content: &str,
    needles: &[String],
    max_chars: usize,
) -> ((usize, usize), String, bool) {
    let cap = max_chars.max(24);
    if content.len() <= cap {
        return ((0, content.len()), content.to_string(), false);
    }
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return ((0, 0), String::new(), false);
    }

    let header = lines[0];
    let lower_needles: Vec<String> = needles
        .iter()
        .filter(|n| n.len() >= 2)
        .map(|n| n.to_ascii_lowercase())
        .collect();

    let mut best_idx = 0usize;
    let mut best_hits = 0usize;
    for (idx, line) in lines.iter().enumerate().skip(1) {
        let ll = line.to_ascii_lowercase();
        let hits = lower_needles
            .iter()
            .filter(|n| ll.contains(n.as_str()))
            .count();
        if hits > best_hits {
            best_hits = hits;
            best_idx = idx;
        }
    }

    if best_idx == 0 {
        let end = floor_char_boundary(content, cap);
        return ((0, end), content[..end].to_string(), end < content.len());
    }

    let mut out = header.to_string();
    let start_line = best_idx.saturating_sub(1).max(1);
    let mut end_byte = content.len();
    let mut start_byte = 0usize;
    let mut offset = 0usize;
    for (idx, line) in lines.iter().enumerate() {
        let line_end = (offset + line.len()).min(content.len());
        if idx == start_line {
            start_byte = offset;
        }
        if idx >= start_line && out.len() + 1 + line.len() <= cap {
            out.push('\n');
            out.push_str(line);
            end_byte = line_end;
        } else if idx > start_line && out.len() + 1 + line.len() > cap {
            break;
        }
        offset = (line_end + 1).min(content.len());
    }
    let truncated = out.len() < content.len();
    ((start_byte, end_byte), out, truncated)
}

/// Apply Stage-3 extractive evidence compression across retrieved hits while tracking
/// original byte coordinates, reduction ratio, and exact-literal survival (P3.5).
pub fn compress_evidence_hits(
    query: &str,
    required_literals: &[String],
    hits: &[EvidenceSourceHit],
    strategy: CompressionStrategy,
) -> CompressionReport {
    let mut needles: Vec<String> = required_literals.to_vec();
    for sym in extract_exact_symbols(query) {
        if !needles.contains(&sym) {
            needles.push(sym);
        }
    }
    for tok in query.split_whitespace() {
        let cleaned = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
        if cleaned.len() >= 4 && !needles.iter().any(|n| n.eq_ignore_ascii_case(cleaned)) {
            needles.push(cleaned.to_string());
        }
    }

    let mut items = Vec::with_capacity(hits.len());
    let mut original_chars = 0usize;
    let mut compressed_chars = 0usize;

    for hit in hits {
        original_chars += hit.content.len();
        let (byte_range, text, truncated) = match strategy {
            CompressionStrategy::Full => ((0, hit.content.len()), hit.content.clone(), false),
            CompressionStrategy::CompactFixedWindow { max_chars } => {
                let end = floor_char_boundary(&hit.content, max_chars.max(16));
                (
                    (0, end),
                    hit.content[..end].to_string(),
                    end < hit.content.len(),
                )
            }
            CompressionStrategy::QueryLexicalWindow { max_chars } => {
                slice_query_lexical(&hit.content, &needles, max_chars)
            }
            CompressionStrategy::DeclarationParentWindow { max_chars } => {
                slice_declaration_parent(&hit.content, &needles, max_chars)
            }
        };
        compressed_chars += text.len();
        items.push(CompressedEvidenceItem {
            memory_id: hit.memory_id,
            alias: hit.alias,
            revision_ts: hit.revision_ts,
            symbol_path: hit.symbol_path.clone(),
            byte_range,
            text,
            truncated,
        });
    }

    let reduction_ratio = if original_chars == 0 {
        0.0
    } else {
        1.0 - (compressed_chars as f64 / original_chars as f64)
    };

    let preserved_literals = required_literals
        .iter()
        .filter(|lit| !lit.is_empty() && items.iter().any(|it| it.text.contains(lit.as_str())))
        .count();

    CompressionReport {
        strategy: strategy.as_str().to_string(),
        items,
        original_chars,
        compressed_chars,
        reduction_ratio,
        preserved_literals,
        total_required_literals: required_literals.len(),
    }
}
