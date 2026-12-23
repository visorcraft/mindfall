use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::OnceLock;
use xxhash_rust::xxh3::xxh3_64;

/// Code-aware tokenizer that preserves both full qualified symbols
/// (e.g. `Database::apply_staged_txn_writes`, `foo.bar_baz`) and split
/// snake_case / camelCase / path sub-tokens.
pub fn tokenize_code(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '"' | '\'' | '<' | '>'
            )
    }) {
        let trimmed = raw.trim_matches(|c: char| {
            !c.is_alphanumeric() && c != '_' && c != ':' && c != '.' && c != '/' && c != '-'
        });
        if trimmed.is_empty() {
            continue;
        }
        // Preserve full qualified symbol token (lowercased for case-insensitive recall,
        // plus exact-case if mixed/qualified).
        if trimmed.contains("::")
            || trimmed.contains('.')
            || trimmed.contains('/')
            || trimmed.contains('_')
        {
            out.push(trimmed.to_ascii_lowercase());
        }
        // Split on separators and camelCase boundaries.
        for seg in trimmed.split(|c: char| !c.is_alphanumeric()) {
            if seg.is_empty() {
                continue;
            }
            let lower = seg.to_ascii_lowercase();
            out.push(lower);
            for sub in split_camel(seg) {
                if sub.len() >= 2 {
                    let sub_lower = sub.to_ascii_lowercase();
                    if sub_lower != seg.to_ascii_lowercase() {
                        out.push(sub_lower);
                    }
                }
            }
        }
    }
    out
}

fn split_camel(s: &str) -> Vec<&str> {
    let bytes = s.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    for i in 1..bytes.len() {
        let prev = bytes[i - 1] as char;
        let curr = bytes[i] as char;
        if (prev.is_ascii_lowercase() && curr.is_ascii_uppercase())
            || (prev.is_ascii_alphabetic() && curr.is_ascii_digit())
            || (prev.is_ascii_digit() && curr.is_ascii_alphabetic())
        {
            parts.push(&s[start..i]);
            start = i;
        }
    }
    if start < bytes.len() {
        parts.push(&s[start..]);
    }
    parts
}

/// Deterministic 32-bit term ID for MongrelDB's `Sparse` index.
pub fn term_id(token: &str) -> u32 {
    (xxh3_64(token.as_bytes()) as u32).max(1)
}

/// Extract exact high-signal code symbols, scoped paths, CLI flags, error codes,
/// hex hashes, and non-trivial numeric/version literals for exact-symbol sidecar
/// boosting and Stage-2 reranking.
pub fn extract_exact_symbols(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for raw in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '"' | '\'' | '<' | '>' | '`' | '='
            )
    }) {
        let mut tok = raw.trim_matches(|c: char| {
            !c.is_alphanumeric() && c != '_' && c != ':' && c != '.' && c != '/' && c != '-'
        });
        // Strip terminal sentence punctuation and standalone trailing colons while
        // preserving internal dots (e.g. `foo.bar`) and Rust `::` paths.
        loop {
            let trimmed = if tok.ends_with('.') || tok.ends_with('?') || tok.ends_with('!') {
                tok.trim_end_matches(['.', '?', '!'])
            } else if tok.ends_with(':') && !tok.ends_with("::") {
                tok.trim_end_matches(':')
            } else {
                tok
            };
            if trimmed.len() == tok.len() {
                break;
            }
            tok = trimmed;
        }
        if tok.len() < 2 {
            continue;
        }
        let is_cli_flag = tok.starts_with("--") && tok.len() >= 4;
        let is_scoped = tok.contains("::") || tok.contains('/') || tok.contains('_');
        let is_dotted_code = tok.contains('.')
            && tok.len() >= 4
            && !tok.starts_with('.')
            && !tok.ends_with('.')
            && tok.chars().any(|c| c.is_alphanumeric());
        let is_camel = tok.len() >= 4
            && tok.chars().any(|c| c.is_ascii_lowercase())
            && tok.chars().any(|c| c.is_ascii_uppercase())
            && tok.chars().all(|c| c.is_alphanumeric());
        let is_err_or_const = tok.len() >= 3
            && tok
                .chars()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
            && tok.chars().any(|c| c.is_ascii_uppercase())
            && (tok.contains('_') || tok.chars().any(|c| c.is_ascii_digit()));
        let is_hex_hash = tok.len() >= 7
            && tok.len() <= 64
            && tok.chars().all(|c| c.is_ascii_hexdigit())
            && tok.chars().any(|c| c.is_ascii_digit())
            && tok.chars().any(|c| c.is_ascii_alphabetic());
        let is_num_literal = tok.len() >= 2
            && tok.chars().all(|c| c.is_ascii_digit() || c == '.')
            && tok.chars().any(|c| c.is_ascii_digit());

        if is_cli_flag
            || is_scoped
            || is_dotted_code
            || is_camel
            || is_err_or_const
            || is_hex_hash
            || is_num_literal
        {
            let norm = tok.to_string();
            if seen.insert(norm.clone()) {
                out.push(norm);
            }
        }
    }
    out
}

/// High-frequency English conversational stopwords filtered from **query-side**
/// sparse BM25 vectors when at least one non-stopword token remains. Exact code
/// symbols from `extract_exact_symbols` (e.g. `is_some`, `for_each`, paths, flags)
/// are never dropped.
pub fn is_english_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "a" | "an"
            | "the"
            | "and"
            | "or"
            | "but"
            | "of"
            | "in"
            | "on"
            | "to"
            | "for"
            | "with"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "by"
            | "at"
            | "from"
            | "as"
            | "that"
            | "this"
            | "these"
            | "those"
            | "it"
            | "its"
            | "i"
            | "my"
            | "me"
            | "you"
            | "your"
            | "we"
            | "our"
            | "they"
            | "their"
            | "what"
            | "when"
            | "where"
            | "who"
            | "why"
            | "how"
            | "do"
            | "does"
            | "did"
            | "can"
            | "could"
            | "would"
            | "should"
            | "have"
            | "has"
            | "had"
            | "not"
            | "no"
            | "if"
            | "then"
            | "else"
            | "about"
            | "into"
            | "over"
            | "after"
            | "before"
            | "between"
            | "during"
            | "there"
            | "here"
            | "just"
            | "also"
            | "very"
            | "some"
            | "any"
            | "more"
            | "most"
            | "much"
            | "many"
            | "all"
            | "both"
            | "each"
            | "than"
            | "such"
            | "only"
            | "same"
            | "so"
            | "too"
            | "up"
            | "down"
            | "out"
            | "off"
    )
}

/// Encode query text into canonical `term_id`-keyed sparse terms with stopword
/// suppression (only when at least one non-stopword token remains) and exact-symbol
/// boosting. Document indexing continues using `encode_boosted_sparse_terms` so
/// existing MongrelDB stores stay 100% compatible without re-indexing.
pub fn encode_query_sparse_terms(text: &str, symbol_boost: f32) -> Vec<(u32, f32)> {
    let raw_tokens = tokenize_code(text);
    let symbols = extract_exact_symbols(text);
    let filtered: Vec<String> = raw_tokens
        .iter()
        .filter(|t| !is_english_stopword(t.as_str()))
        .cloned()
        .collect();
    let has_content_tokens = !filtered.is_empty();
    let tokens = if filtered.is_empty() && symbols.is_empty() {
        raw_tokens
    } else {
        filtered
    };
    if tokens.is_empty() && symbols.is_empty() {
        return vec![(1, 1.0)];
    }
    let mut tf: BTreeMap<u32, f32> = BTreeMap::new();
    let mut raw_counts: BTreeMap<u32, u32> = BTreeMap::new();
    for tok in tokens {
        *raw_counts.entry(term_id(&tok)).or_insert(0) += 1;
    }
    for (tid, cnt) in &raw_counts {
        tf.insert(*tid, 1.0 + (*cnt as f32).ln());
    }
    let boost = symbol_boost.max(1.0);
    let mut exact_sym_counts: BTreeMap<String, u32> = BTreeMap::new();
    for raw in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '"' | '\'' | '<' | '>' | '`' | '='
            )
    }) {
        for sym in extract_exact_symbols(raw) {
            *exact_sym_counts.entry(sym).or_insert(0) += 1;
        }
    }
    let mut boosted_lower_tids: HashSet<u32> = HashSet::new();
    for sym in symbols {
        let sym_lower = sym.to_ascii_lowercase();
        let is_plain_titlecase_stopword = has_content_tokens
            && is_english_stopword(&sym_lower)
            && sym.bytes().all(|b| b.is_ascii_alphabetic())
            && !sym.bytes().skip(1).any(|b| b.is_ascii_uppercase());
        if is_plain_titlecase_stopword {
            continue;
        }
        let sym_cnt = exact_sym_counts.get(&sym).copied().unwrap_or(1).max(1);
        let sym_tf = 1.0 + (sym_cnt as f32).ln();
        let exact_tid = term_id(&format!("sym:{sym}"));
        tf.entry(exact_tid)
            .and_modify(|w| *w = w.max(sym_tf * boost))
            .or_insert(sym_tf * boost);
        let lower_tid = term_id(&sym_lower);
        if boosted_lower_tids.insert(lower_tid) {
            let base_w = tf.get(&lower_tid).copied().unwrap_or(sym_tf);
            tf.insert(lower_tid, base_w * boost);
        }
    }
    tf.into_iter().collect()
}

/// Encode text into canonical `term_id`-keyed sparse terms with an explicit
/// boost weight on extracted exact symbols, paths, flags, and constants.
pub fn encode_boosted_sparse_terms(text: &str, symbol_boost: f32) -> Vec<(u32, f32)> {
    let tokens = tokenize_code(text);
    let symbols = extract_exact_symbols(text);
    if tokens.is_empty() && symbols.is_empty() {
        return vec![(1, 1.0)];
    }
    let mut tf: BTreeMap<u32, f32> = BTreeMap::new();
    let mut raw_counts: BTreeMap<u32, u32> = BTreeMap::new();
    for tok in tokens {
        *raw_counts.entry(term_id(&tok)).or_insert(0) += 1;
    }
    for (tid, cnt) in &raw_counts {
        tf.insert(*tid, 1.0 + (*cnt as f32).ln());
    }
    let boost = symbol_boost.max(1.0);
    // Count exact-case occurrences of each extracted symbol in raw text
    let mut exact_sym_counts: BTreeMap<String, u32> = BTreeMap::new();
    for raw in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '"' | '\'' | '<' | '>' | '`' | '='
            )
    }) {
        for sym in extract_exact_symbols(raw) {
            *exact_sym_counts.entry(sym).or_insert(0) += 1;
        }
    }
    let mut boosted_lower_tids: HashSet<u32> = HashSet::new();
    for sym in symbols {
        let sym_cnt = exact_sym_counts.get(&sym).copied().unwrap_or(1).max(1);
        let sym_tf = 1.0 + (sym_cnt as f32).ln();
        // Exact-case sidecar weight derived from its frequency * symbol_boost
        let exact_tid = term_id(&format!("sym:{sym}"));
        tf.entry(exact_tid)
            .and_modify(|w| *w = w.max(sym_tf * boost))
            .or_insert(sym_tf * boost);
        // Multiply canonical lowercased term's log-TF weight by symbol_boost once per distinct ID
        let lower_tid = term_id(&sym.to_ascii_lowercase());
        if boosted_lower_tids.insert(lower_tid) {
            let base_w = tf.get(&lower_tid).copied().unwrap_or(sym_tf);
            tf.insert(lower_tid, base_w * boost);
        }
    }
    tf.into_iter().collect()
}

/// Build deduplicated 3-token shingles for MongrelDB's `MinHash` index.
pub fn shingle_members(text: &str) -> Vec<String> {
    let tokens = tokenize_code(text);
    if tokens.is_empty() {
        return vec!["__empty__".into()];
    }
    let mut set = HashSet::new();
    let mut out = Vec::new();
    if tokens.len() < 3 {
        let joined = tokens.join(" ");
        out.push(joined);
        return out;
    }
    for win in tokens.windows(3) {
        let shingle = format!("{} {} {}", win[0], win[1], win[2]);
        if set.insert(shingle.clone()) {
            out.push(shingle);
        }
    }
    out
}

/// Compiled sorted prefix-sum & per-term timestamp index for O(log N)
/// chronological cutoff queries.
#[derive(Debug, Clone)]
struct CompiledCutoffStats {
    sorted_ts: Vec<i64>,
    prefix_len: Vec<usize>,
    sorted_term_ts: HashMap<u32, Vec<i64>>,
}

/// Cutoff-aware BM25 statistics tracker for chronological replay.
///
/// Tracks `(timestamp_ns, doc_len)` and per-term sorted timestamps so both
/// `(n_docs, avg_dl)` and per-term `df` at any `as_of_ts` run in `O(log N)`
/// while strictly excluding all documents with `timestamp_ns > as_of_ts`.
#[derive(Debug, Default, Clone)]
pub struct CutoffBm25Index {
    docs: Vec<(i64, usize)>,
    term_docs: HashMap<u32, Vec<i64>>,
    compiled: OnceLock<CompiledCutoffStats>,
}

impl CutoffBm25Index {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_document(&mut self, ts_ns: i64, text: &str) {
        let tokens = tokenize_code(text);
        let len = tokens.len();
        let mut uniq: Vec<u32> = tokens.iter().map(|t| term_id(t)).collect();
        uniq.sort_unstable();
        uniq.dedup();
        self.docs.push((ts_ns, len));
        for tid in uniq {
            self.term_docs.entry(tid).or_default().push(ts_ns);
        }
        // Invalidate compiled cache on mutation.
        self.compiled = OnceLock::new();
    }

    /// Add a document while also tracking exact `sym:{symbol}` terms from
    /// `extract_exact_symbols` so rare identifiers receive true cutoff-safe IDF.
    pub fn add_document_boosted(&mut self, ts_ns: i64, text: &str) {
        let tokens = tokenize_code(text);
        let len = tokens.len();
        let mut uniq: Vec<u32> = tokens.iter().map(|t| term_id(t)).collect();
        for sym in extract_exact_symbols(text) {
            uniq.push(term_id(&format!("sym:{sym}")));
        }
        uniq.sort_unstable();
        uniq.dedup();
        self.docs.push((ts_ns, len));
        for tid in uniq {
            self.term_docs.entry(tid).or_default().push(ts_ns);
        }
        self.compiled = OnceLock::new();
    }

    fn compiled(&self) -> &CompiledCutoffStats {
        self.compiled.get_or_init(|| {
            let mut sorted_docs = self.docs.clone();
            sorted_docs.sort_unstable_by_key(|&(ts, _)| ts);

            let mut sorted_ts = Vec::with_capacity(sorted_docs.len());
            let mut prefix_len = Vec::with_capacity(sorted_docs.len());
            let mut running = 0usize;
            for (ts, len) in sorted_docs {
                running += len;
                sorted_ts.push(ts);
                prefix_len.push(running);
            }

            let mut sorted_term_ts = HashMap::with_capacity(self.term_docs.len());
            for (&tid, ts_list) in &self.term_docs {
                let mut sorted = ts_list.clone();
                sorted.sort_unstable();
                sorted_term_ts.insert(tid, sorted);
            }

            CompiledCutoffStats {
                sorted_ts,
                prefix_len,
                sorted_term_ts,
            }
        })
    }

    fn doc_stats_at(&self, cutoff_ts_ns: i64) -> (usize, f32) {
        let c = self.compiled();
        let n_docs = c.sorted_ts.partition_point(|&t| t <= cutoff_ts_ns);
        let avg_dl = if n_docs > 0 {
            c.prefix_len[n_docs - 1] as f32 / n_docs as f32
        } else {
            0.0
        };
        (n_docs, avg_dl)
    }

    /// Encode a document's BM25 term-frequency vector using strictly documents
    /// with `ts_ns <= cutoff_ts_ns` in `O(log N + |tokens|)`.
    pub fn encode_doc_at(&self, text: &str, cutoff_ts_ns: i64) -> Vec<(u32, f32)> {
        let (n_docs, avg_dl) = self.doc_stats_at(cutoff_ts_ns);
        let tokens = tokenize_code(text);
        if tokens.is_empty() {
            return vec![(1, 1.0)];
        }
        let dl = tokens.len() as f32;
        let avg_dl = if n_docs > 0 && avg_dl > 0.0 {
            avg_dl
        } else {
            dl.max(1.0)
        };
        let mut tf: BTreeMap<u32, u32> = BTreeMap::new();
        for tok in &tokens {
            *tf.entry(term_id(tok)).or_insert(0) += 1;
        }
        let k1 = 1.5_f32;
        let b = 0.75_f32;
        tf.into_iter()
            .map(|(tid, count)| {
                let f = count as f32;
                let w = (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * (dl / avg_dl)));
                (tid, w)
            })
            .collect()
    }

    /// Encode a query's IDF-weighted sparse vector using strictly documents
    /// with `ts_ns <= cutoff_ts_ns` in `O(|query_terms| * log N)`. Terms unseen
    /// at or before `cutoff_ts_ns` receive zero IDF contribution from future documents.
    pub fn encode_query_at(&self, query: &str, cutoff_ts_ns: i64) -> Vec<(u32, f32)> {
        let c = self.compiled();
        let n_docs = c.sorted_ts.partition_point(|&t| t <= cutoff_ts_ns);
        let tokens = tokenize_code(query);
        let mut qtf: BTreeMap<u32, u32> = BTreeMap::new();
        for tok in &tokens {
            *qtf.entry(term_id(tok)).or_insert(0) += 1;
        }
        let n = (n_docs.max(1)) as f32;
        let mut out = Vec::with_capacity(qtf.len());
        for (tid, count) in qtf {
            let df = c
                .sorted_term_ts
                .get(&tid)
                .map_or(0, |ts| ts.partition_point(|&t| t <= cutoff_ts_ns))
                as f32;
            if n_docs > 0 && df == 0.0 {
                // Strictly unseen at cutoff: do not fabricate future IDF.
                continue;
            }
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.01);
            out.push((tid, idf * (count as f32)));
        }
        out
    }

    /// Encode a document's BM25 length-normalized TF vector (`k1=1.5, b=0.75`)
    /// with exact-symbol boosting on `sym:{sym}` and lowercased symbol tokens.
    pub fn encode_doc_boosted_at(
        &self,
        text: &str,
        cutoff_ts_ns: i64,
        symbol_boost: f32,
    ) -> Vec<(u32, f32)> {
        let (n_docs, avg_dl) = self.doc_stats_at(cutoff_ts_ns);
        let tokens = tokenize_code(text);
        let symbols = extract_exact_symbols(text);
        if tokens.is_empty() && symbols.is_empty() {
            return vec![(1, 1.0)];
        }
        let dl = tokens.len() as f32;
        let avg_dl = if n_docs > 0 && avg_dl > 0.0 {
            avg_dl
        } else {
            dl.max(1.0)
        };
        let k1 = 1.5_f32;
        let b = 0.75_f32;
        let mut raw_counts: BTreeMap<u32, u32> = BTreeMap::new();
        for tok in &tokens {
            *raw_counts.entry(term_id(tok)).or_insert(0) += 1;
        }
        let mut out: BTreeMap<u32, f32> = BTreeMap::new();
        for (tid, count) in raw_counts {
            let f = count as f32;
            let w = (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * (dl / avg_dl)));
            out.insert(tid, w);
        }
        let boost = symbol_boost.max(1.0);
        for sym in symbols {
            let exact_tid = term_id(&format!("sym:{sym}"));
            out.entry(exact_tid)
                .and_modify(|w| *w = w.max(boost))
                .or_insert(boost);
            let lower_tid = term_id(&sym.to_ascii_lowercase());
            let base = out.get(&lower_tid).copied().unwrap_or(1.0);
            out.insert(lower_tid, base.max(boost));
        }
        out.into_iter().collect()
    }

    /// Encode a query's stopword-filtered, cutoff-safe BM25-IDF sparse vector
    /// with exact-symbol boosting (`sym:{sym}` weighted by `symbol_boost * idf`).
    /// Plain TitleCase English stopwords are excluded from `sym:` boosting.
    pub fn encode_query_boosted_at(
        &self,
        query: &str,
        cutoff_ts_ns: i64,
        symbol_boost: f32,
    ) -> Vec<(u32, f32)> {
        let c = self.compiled();
        let n_docs = c.sorted_ts.partition_point(|&t| t <= cutoff_ts_ns);
        let raw_tokens = tokenize_code(query);
        let symbols = extract_exact_symbols(query);
        let filtered: Vec<String> = raw_tokens
            .iter()
            .filter(|t| !is_english_stopword(t.as_str()))
            .cloned()
            .collect();
        let has_content_tokens = !filtered.is_empty();
        let tokens = if filtered.is_empty() && symbols.is_empty() {
            raw_tokens
        } else {
            filtered
        };
        if tokens.is_empty() && symbols.is_empty() {
            return vec![(1, 1.0)];
        }
        let mut qtf: BTreeMap<u32, u32> = BTreeMap::new();
        for tok in &tokens {
            *qtf.entry(term_id(tok)).or_insert(0) += 1;
        }
        let n = (n_docs.max(1)) as f32;
        let mut out: BTreeMap<u32, f32> = BTreeMap::new();
        for (tid, count) in qtf {
            let df = c
                .sorted_term_ts
                .get(&tid)
                .map_or(0, |ts| ts.partition_point(|&t| t <= cutoff_ts_ns))
                as f32;
            if n_docs > 0 && df == 0.0 {
                continue;
            }
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.01);
            out.insert(tid, idf * (count as f32));
        }
        let boost = symbol_boost.max(1.0);
        for sym in symbols {
            let sym_lower = sym.to_ascii_lowercase();
            let is_plain_titlecase_stopword = has_content_tokens
                && is_english_stopword(&sym_lower)
                && sym.bytes().all(|b| b.is_ascii_alphabetic())
                && !sym.bytes().skip(1).any(|b| b.is_ascii_uppercase());
            if is_plain_titlecase_stopword {
                continue;
            }
            let exact_tid = term_id(&format!("sym:{sym}"));
            let df_exact = c
                .sorted_term_ts
                .get(&exact_tid)
                .map_or(0, |ts| ts.partition_point(|&t| t <= cutoff_ts_ns))
                as f32;
            if !(n_docs > 0 && df_exact == 0.0) {
                let idf_exact = ((n - df_exact + 0.5) / (df_exact + 0.5) + 1.0)
                    .ln()
                    .max(0.01);
                out.entry(exact_tid)
                    .and_modify(|w| *w = w.max(boost * idf_exact))
                    .or_insert(boost * idf_exact);
            }
            let lower_tid = term_id(&sym_lower);
            let df_lower = c
                .sorted_term_ts
                .get(&lower_tid)
                .map_or(0, |ts| ts.partition_point(|&t| t <= cutoff_ts_ns))
                as f32;
            if !(n_docs > 0 && df_lower == 0.0) {
                let idf_lower = ((n - df_lower + 0.5) / (df_lower + 0.5) + 1.0)
                    .ln()
                    .max(0.01);
                out.entry(lower_tid)
                    .and_modify(|w| *w = w.max(boost * idf_lower))
                    .or_insert(boost * idf_lower);
            }
        }
        out.into_iter().collect()
    }

    pub fn doc_freq_at(&self, token: &str, cutoff_ts_ns: i64) -> usize {
        let tid = term_id(token);
        let c = self.compiled();
        c.sorted_term_ts
            .get(&tid)
            .map_or(0, |ts| ts.partition_point(|&t| t <= cutoff_ts_ns))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cutoff_bm25_out_of_order_insertions_and_fast_prefix_lookups() {
        let mut idx = CutoffBm25Index::new();
        // Insert out-of-order timestamps.
        idx.add_document(3_000, "gamma_unique shared_tok");
        idx.add_document(1_000, "alpha_unique shared_tok");
        idx.add_document(2_000, "beta_unique shared_tok extra_word");

        assert_eq!(idx.doc_freq_at("alpha_unique", 1_000), 1);
        assert_eq!(idx.doc_freq_at("beta_unique", 1_000), 0);
        assert_eq!(idx.doc_freq_at("gamma_unique", 2_000), 0);
        assert_eq!(idx.doc_freq_at("shared_tok", 2_000), 2);
        assert_eq!(idx.doc_freq_at("shared_tok", 3_000), 3);

        // Unseen future term produces empty query vector at cutoff 1_500.
        assert!(idx.encode_query_at("gamma_flux", 1_500).is_empty());
        assert!(!idx.encode_query_at("alpha_unique", 1_500).is_empty());

        // Document encoding at cutoff 1_000 succeeds without building full df map.
        let doc_vec = idx.encode_doc_at("alpha_unique shared_tok", 1_000);
        assert!(!doc_vec.is_empty());

        // Mutating after read invalidates compiled cache cleanly.
        idx.add_document(1_500, "late_arrival_tok");
        assert_eq!(idx.doc_freq_at("late_arrival_tok", 1_500), 1);
        assert_eq!(idx.doc_freq_at("late_arrival_tok", 1_499), 0);
    }

    #[test]
    fn query_sparse_filters_stopwords_preserves_symbols_and_falls_back() {
        let nl = "What is the best way to configure retrieval timeout for the server";
        let q_vec = encode_query_sparse_terms(nl, 2.5);
        let q_map: HashMap<u32, f32> = q_vec.into_iter().collect();
        for sw in ["what", "is", "the", "to", "for"] {
            assert!(
                !q_map.contains_key(&term_id(sw)),
                "stopword '{sw}' should be filtered from NL query"
            );
        }
        for keep in ["best", "way", "configure", "retrieval", "timeout", "server"] {
            assert!(
                q_map.contains_key(&term_id(keep)),
                "content token '{keep}' should remain in query"
            );
        }

        // Exact code symbols containing stopword segments must stay boosted.
        let code_q = "How does Database::apply_staged_txn_writes handle is_some?";
        let c_map: HashMap<u32, f32> = encode_query_sparse_terms(code_q, 2.5).into_iter().collect();
        assert!(!c_map.contains_key(&term_id("how")));
        assert!(!c_map.contains_key(&term_id("does")));
        assert!(c_map.contains_key(&term_id("sym:Database::apply_staged_txn_writes")));
        assert!(c_map.contains_key(&term_id("sym:is_some")));
        assert!(c_map[&term_id("is_some")] >= 2.5);

        // Pure-stopword query never collapses to empty.
        let all_sw = encode_query_sparse_terms("what is the", 2.5);
        assert!(!all_sw.is_empty());
        assert!(all_sw.iter().any(|(tid, _)| *tid == term_id("what")));
    }

    #[test]
    fn cutoff_bm25_boosted_idf_elevates_rare_symbols_over_boilerplate() {
        let mut idx = CutoffBm25Index::new();
        for i in 0..20 {
            idx.add_document_boosted(
                100 + i,
                "module arxiv paper formalization theorem proof boilerplate",
            );
        }
        idx.add_document_boosted(
            200,
            "module arxiv paper formalization theorem takeOnlineSample proof",
        );
        let q: HashMap<u32, f32> = idx
            .encode_query_boosted_at("What theorem takeOnlineSample in paper", 300, 2.5)
            .into_iter()
            .collect();
        let sym_w = q[&term_id("sym:takeOnlineSample")];
        let common_w = q[&term_id("theorem")];
        assert!(
            sym_w > common_w * 5.0,
            "rare boosted symbol ({sym_w}) must dominate common boilerplate ({common_w})"
        );
        assert!(!q.contains_key(&term_id("sym:What")));
        assert!(!q.contains_key(&term_id("in")));

        let doc: HashMap<u32, f32> = idx
            .encode_doc_boosted_at("theorem takeOnlineSample proof", 300, 2.5)
            .into_iter()
            .collect();
        assert!(doc[&term_id("sym:takeOnlineSample")] >= 2.5);

        // Future unseen symbol gets zero weight before its timestamp.
        let q_early: HashMap<u32, f32> = idx
            .encode_query_boosted_at("theorem takeOnlineSample", 150, 2.5)
            .into_iter()
            .collect();
        assert!(!q_early.contains_key(&term_id("sym:takeOnlineSample")));
    }
}
