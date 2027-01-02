use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use mongreldb_core::query::VectorMetric;
use mongreldb_core::{EmbeddingProvider, EmbeddingRequest, ExecutionControl, RowId};

use crate::error::{MindfallError, Result};
use crate::ledger::TurnLedger;
use crate::reranker::{LexicalSymbolReranker, RerankCandidate, Reranker};
use crate::schema::VALID_OPEN_END;
use crate::store::{MemoryInput, MemoryRecord, MindfallSearch, MindfallStore, RetrieverWeights};
use crate::tokenizer::encode_query_sparse_terms;

pub const MAX_QUERY_LIMIT: usize = 50;
const MAX_COUNT_GROUPS: usize = 64;
const MAX_LOAD_IDS: usize = 20;
const CONTROL_TAG_PREFIXES: [&str; 8] = [
    "<mem_result",
    "<mem_query",
    "<mem_load",
    "<mem_count",
    "<mem_write",
    "<mem_supersede",
    "<mem_retire",
    "<mem_noop",
];

/// Kind of strict exact-match atom extracted from a `mode="exact"` query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExactQueryKind {
    QuotedLiteral,
    QualifiedIdent,
    Path,
    Identifier,
    HexHash,
    RawPhrase,
}

/// Extracted case-sensitive exact-match atom used by both Rust runtime and Python evaluator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactAtom {
    pub kind: ExactQueryKind,
    pub text: String,
}

fn is_ascii_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_quote_left_boundary(bytes: &[u8], idx: usize) -> bool {
    if idx == 0 {
        return true;
    }
    let b = bytes[idx - 1];
    b.is_ascii_whitespace() || matches!(b, b'(' | b'[' | b':' | b',' | b'=')
}

fn is_quote_right_boundary(bytes: &[u8], idx: usize) -> bool {
    if idx >= bytes.len() {
        return true;
    }
    let b = bytes[idx];
    b.is_ascii_whitespace() || matches!(b, b')' | b']' | b',' | b';' | b'.' | b':' | b'!' | b'?')
}

fn is_camel_or_pascal_ident(tok: &str) -> bool {
    if tok.len() < 2 {
        return false;
    }
    let bytes = tok.as_bytes();
    if !bytes[0].is_ascii_alphabetic() || !bytes.iter().all(|b| b.is_ascii_alphanumeric()) {
        return false;
    }
    let has_lower_to_upper = bytes
        .windows(2)
        .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase());
    let has_upper_run_to_lower = bytes.windows(3).any(|w| {
        w[0].is_ascii_uppercase() && w[1].is_ascii_uppercase() && w[2].is_ascii_lowercase()
    });
    has_lower_to_upper || has_upper_run_to_lower
}

fn is_hex_hash_token(tok: &str) -> bool {
    let n = tok.len();
    if !(7..=40).contains(&n) {
        return false;
    }
    if !tok.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    n >= 16 || tok.bytes().any(|b| b.is_ascii_digit())
}

fn is_snake_or_underscore_ident(tok: &str) -> bool {
    if !tok.contains('_') {
        return false;
    }
    let parts: Vec<&str> = tok.split('_').collect();
    parts.iter().filter(|p| !p.is_empty()).count() >= 2 && tok.bytes().all(is_ascii_word_byte)
}

fn is_dotted_ident_or_file(tok: &str) -> bool {
    if !tok.contains('.') {
        return false;
    }
    let parts: Vec<&str> = tok.split('.').collect();
    if parts.len() < 2 {
        return false;
    }
    if !parts
        .iter()
        .all(|p| !p.is_empty() && p.bytes().all(is_ascii_word_byte))
    {
        return false;
    }
    parts.len() >= 3 || parts.last().map(|p| p.len()).unwrap_or(0) >= 2
}

fn classify_unquoted_token(raw: &str) -> Option<ExactQueryKind> {
    if raw.is_empty() {
        return None;
    }
    if raw.contains("::") {
        let parts: Vec<&str> = raw.split("::").collect();
        if parts.len() >= 2 && parts.iter().all(|p| !p.is_empty()) {
            return Some(ExactQueryKind::QualifiedIdent);
        }
    }
    if raw.contains('/') && !raw.contains("://") {
        let trimmed = raw.trim_start_matches("./");
        let path_shape = trimmed.contains('/')
            || (raw.starts_with("./") && !trimmed.is_empty())
            || (raw.starts_with('/') && !trimmed.is_empty() && raw.len() >= 2);
        if path_shape
            && (raw.split('/').filter(|p| !p.is_empty()).count() >= 2 || raw.starts_with("./"))
        {
            return Some(ExactQueryKind::Path);
        }
    }
    if is_snake_or_underscore_ident(raw) {
        return Some(ExactQueryKind::Identifier);
    }
    if is_dotted_ident_or_file(raw) {
        return Some(ExactQueryKind::Path);
    }
    if is_hex_hash_token(raw) {
        return Some(ExactQueryKind::HexHash);
    }
    if is_camel_or_pascal_ident(raw) {
        return Some(ExactQueryKind::Identifier);
    }
    None
}

/// Extract deterministic, case-sensitive exact-match atoms from `query` and explicit `symbols`.
///
/// Mirrors `extract_exact_atoms` in `train/eval_approach1.py` 1:1.
pub fn extract_exact_atoms(query: &str, symbols: &[String]) -> Vec<ExactAtom> {
    let mut atoms: Vec<ExactAtom> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut push_atom = |kind: ExactQueryKind, text: String| {
        if !text.is_empty() && seen.insert(text.clone()) {
            atoms.push(ExactAtom { kind, text });
        }
    };

    let bytes = query.as_bytes();
    let mut masked = query.as_bytes().to_vec();
    let mut i = 0;
    while i < bytes.len() {
        let qch = bytes[i];
        let is_delim =
            qch == b'"' || qch == b'`' || (qch == b'\'' && is_quote_left_boundary(bytes, i));
        if is_delim {
            let mut j = i + 1;
            let mut found_end = None;
            while j < bytes.len() {
                if bytes[j] == b'\n' && qch == b'\'' {
                    break;
                }
                if bytes[j] == qch && (qch != b'\'' || is_quote_right_boundary(bytes, j + 1)) {
                    found_end = Some(j);
                    break;
                }
                j += 1;
            }
            if let Some(end) = found_end {
                if end > i + 1 {
                    let inner = &query[i + 1..end];
                    push_atom(ExactQueryKind::QuotedLiteral, inner.to_string());
                    for slot in &mut masked[i..=end] {
                        *slot = b' ';
                    }
                    i = end + 1;
                    continue;
                }
            }
        }
        i += 1;
    }

    let unquoted = String::from_utf8_lossy(&masked);
    for ws_tok in unquoted.split_whitespace() {
        let trimmed = ws_tok
            .trim_start_matches(['(', '[', '{', '<'])
            .trim_end_matches(['.', ',', ';', ':', '!', '?', ')', ']', '}', '>']);
        if let Some(kind) = classify_unquoted_token(trimmed) {
            push_atom(kind, trimmed.to_string());
        }
    }

    for sym in symbols {
        let s = sym.trim();
        if s.is_empty() {
            continue;
        }
        let kind = classify_unquoted_token(s).unwrap_or(ExactQueryKind::Identifier);
        push_atom(kind, s.to_string());
    }

    if atoms.is_empty() {
        let raw = query.trim();
        if !raw.is_empty() {
            atoms.push(ExactAtom {
                kind: ExactQueryKind::RawPhrase,
                text: raw.to_string(),
            });
        }
    }

    atoms
}

/// Count exact, case-sensitive occurrences of `atom` in `haystack`.
///
/// Identifiers, qualified identifiers, paths, and hex hashes require ASCII word boundaries
/// (`[A-Za-z0-9_]`) around the match. Quoted literals and raw phrases match exact bytes.
pub fn count_exact_atom_matches(atom: &ExactAtom, haystack: &str) -> usize {
    if atom.text.is_empty() {
        return 0;
    }
    let needle = atom.text.as_bytes();
    let hay = haystack.as_bytes();
    if needle.len() > hay.len() {
        return 0;
    }
    let check_boundary = !matches!(
        atom.kind,
        ExactQueryKind::QuotedLiteral | ExactQueryKind::RawPhrase
    );
    let mut count = 0usize;
    let mut pos = 0usize;
    while pos + needle.len() <= hay.len() {
        if &hay[pos..pos + needle.len()] == needle {
            let left_ok = !check_boundary || pos == 0 || !is_ascii_word_byte(hay[pos - 1]);
            let right_idx = pos + needle.len();
            let right_ok =
                !check_boundary || right_idx == hay.len() || !is_ascii_word_byte(hay[right_idx]);
            if left_ok && right_ok {
                count += 1;
                pos += needle.len();
                continue;
            }
        }
        pos += 1;
    }
    count
}

/// Returns `true` iff `atom` matches `haystack` at least once under strict exact semantics.
pub fn exact_atom_matches_bytes(atom: &ExactAtom, haystack: &str) -> bool {
    count_exact_atom_matches(atom, haystack) > 0
}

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

/// Parsed `<mem_retire id="..." reason="..."/>` or paired `<mem_retire id="...">reason</mem_retire>` operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemRetireOp {
    pub target_id: i64,
    pub reason: String,
}

/// Aggregation unit for `<mem_count unit="...">` (P1.9).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CountUnit {
    Memories,
    Revisions,
    Chunks,
    Files,
    Entities,
}

impl CountUnit {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Memories => "memories",
            Self::Revisions => "revisions",
            Self::Chunks => "chunks",
            Self::Files => "files",
            Self::Entities => "entities",
        }
    }

    fn parse(raw: &str) -> Result<Self> {
        match raw {
            "memories" => Ok(Self::Memories),
            "revisions" => Ok(Self::Revisions),
            "chunks" => Ok(Self::Chunks),
            "files" => Ok(Self::Files),
            "entities" => Ok(Self::Entities),
            other => Err(MindfallError::Protocol(format!(
                "invalid mem_count unit '{other}': expected memories, revisions, chunks, files, or entities"
            ))),
        }
    }
}

/// Optional grouping axis for `<mem_count group_by="...">` (P1.9).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CountGroupBy {
    Repo,
    Kind,
    File,
}

impl CountGroupBy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Repo => "repo",
            Self::Kind => "kind",
            Self::File => "file",
        }
    }

    fn parse(raw: &str) -> Result<Self> {
        match raw {
            "repo" => Ok(Self::Repo),
            "kind" => Ok(Self::Kind),
            "file" => Ok(Self::File),
            other => Err(MindfallError::Protocol(format!(
                "invalid mem_count group_by '{other}': expected repo, kind, or file"
            ))),
        }
    }
}

/// Parsed `<mem_count .../>` typed aggregation operation (P1.9).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemCountOp {
    pub unit: CountUnit,
    pub repo: Option<String>,
    pub kind: Option<String>,
    pub prefix: Option<String>,
    pub as_of: Option<i64>,
    pub group_by: Option<CountGroupBy>,
}

/// Resolution mode for deterministic exact-load `<mem_load .../>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoadMode {
    /// Load the exact requested memory revision ID(s) (subject to tenant/repo/temporal checks).
    #[default]
    Exact,
    /// Resolve each authorized requested memory ID to the current active revision head of its lineage.
    ActiveHead,
}

impl LoadMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::ActiveHead => "active_head",
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw {
            "exact" => Ok(Self::Exact),
            "active_head" => Ok(Self::ActiveHead),
            other => Err(MindfallError::Protocol(format!(
                "invalid mem_load mode '{other}': expected exact or active_head"
            ))),
        }
    }
}

/// Parsed `<mem_load id="..." | ids="..." [mode="exact|active_head"] [repo="..."] [as_of="..."]/>` operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemLoadOp {
    pub ids: Vec<i64>,
    pub mode: LoadMode,
    pub repo: Option<String>,
    pub as_of: Option<i64>,
}

/// Approach 1 native memory-control operations emitted by the LLM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryControlOp {
    Query(MemQueryOp),
    Load(MemLoadOp),
    Count(MemCountOp),
    Write(MemWriteOp),
    Supersede(MemSupersedeOp),
    Retire(MemRetireOp),
    Noop,
}

/// Byte span and parsed operation extracted from a generation stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanMatch {
    pub start: usize,
    pub end: usize,
    pub op: MemoryControlOp,
}

/// Deterministic ordering applied to budget-retained `<mem_result>` hits for presentation.
/// Always applied *after* token-budget fitting and alias/literal-hint registration so rank-1
/// is never truncated and top-1 literal extraction stays rank-ordered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HitPackOrder {
    /// Original retrieval rank order `[0, 1, 2, ...]`.
    #[default]
    Forward,
    /// Interleaved U-shape `[1, 3, 5, ..., 6, 4, 2, 0]`, placing rank 0 at the tail near the query.
    UShape,
    /// Frozen deterministic query-syntax router: theorem/paper -> `UShape`,
    /// code/diff/traceback/symbol syntax -> `Forward`, default -> `UShape`.
    AutoSyntax,
}

impl HitPackOrder {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Forward => "forward",
            Self::UShape => "u_shape",
            Self::AutoSyntax => "auto_syntax",
        }
    }

    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim() {
            "forward" => Ok(Self::Forward),
            "u_shape" => Ok(Self::UShape),
            "auto_syntax" => Ok(Self::AutoSyntax),
            other => Err(MindfallError::Validation(format!(
                "invalid pack_order '{other}' (expected forward|u_shape|auto_syntax)"
            ))),
        }
    }
}

/// Frozen deterministic query-syntax router matching Python
/// `approach2_p57_dual_channel.resolve_effective_pack_order` across all regex branches.
/// Never inspects suite/domain IDs, gold answers, or corpus metadata.
pub fn classify_pack_order_from_query(query: &str) -> HitPackOrder {
    let bytes = query.as_bytes();
    let len = bytes.len();
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let is_path = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-');
    let left_wb = |s: usize| s == 0 || !is_word(bytes[s - 1]);
    let right_wb = |e: usize| e == len || !is_word(bytes[e]);
    let lower: Vec<u8> = bytes.iter().map(|b| b.to_ascii_lowercase()).collect();

    const THEOREM_WORDS: &[&[u8]] = &[
        b"theorem",
        b"lemma",
        b"proof",
        b"proposition",
        b"corollary",
        b"conjecture",
        b"definition",
        b"equation",
        b"axiom",
        b"arxiv",
        b"paper",
        b"section",
        b"appendix",
    ];
    const CODE_WORDS: &[&[u8]] = &[
        b"traceback",
        b"exception",
        b"segfault",
        b"panic",
        b"commit",
        b"diff",
        b"patch",
        b"issue",
        b"bug",
        b"regression",
        b"refactor",
        b"compile",
        b"compiler",
        b"linker",
        b"pytest",
        b"cargo",
        b"rustc",
        b"git",
    ];

    // Scan maximal ASCII word runs once for theorem words and single-word code keywords.
    let mut i = 0usize;
    let mut code_word_hit = false;
    while i < len {
        if is_word(bytes[i]) {
            let s = i;
            while i < len && is_word(bytes[i]) {
                i += 1;
            }
            let w_low = &lower[s..i];
            if THEOREM_WORDS.contains(&w_low) {
                return HitPackOrder::UShape;
            }
            if CODE_WORDS.contains(&w_low) {
                code_word_hit = true;
            }
        } else {
            i += 1;
        }
    }
    if code_word_hit {
        return HitPackOrder::Forward;
    }

    // Code Branch 1 multi-token patterns (case-insensitive, word-bounded).
    let skip_ws = |mut p: usize| -> usize {
        while p < len && bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        p
    };
    let mut p = 0usize;
    while p < len {
        if left_wb(p) {
            if lower[p..].starts_with(b"stack") {
                let q = skip_ws(p + 5);
                let e = q + 5;
                if e <= len && lower[q..].starts_with(b"trace") && right_wb(e) {
                    return HitPackOrder::Forward;
                }
            }
            if lower[p..].starts_with(b"pull") {
                let q = skip_ws(p + 4);
                let e = q + 7;
                if e <= len && lower[q..].starts_with(b"request") && right_wb(e) {
                    return HitPackOrder::Forward;
                }
            }
            if lower[p..].starts_with(b"error") {
                let after = p + 5;
                let q = skip_ws(after);
                if q > after {
                    let e = q + 4;
                    if e <= len && lower[q..].starts_with(b"code") && right_wb(e) {
                        return HitPackOrder::Forward;
                    }
                }
            }
            if lower[p..].starts_with(b"line") {
                let after = p + 4;
                let q = skip_ws(after);
                if q > after {
                    let mut e = q;
                    while e < len && bytes[e].is_ascii_digit() {
                        e += 1;
                    }
                    if e > q && right_wb(e) {
                        return HitPackOrder::Forward;
                    }
                }
            }
            if lower[p..].starts_with(b"pr") {
                let mut q = skip_ws(p + 2);
                if q < len && bytes[q] == b'#' {
                    q += 1;
                }
                let mut e = q;
                while e < len && bytes[e].is_ascii_digit() {
                    e += 1;
                }
                if e > q && right_wb(e) {
                    return HitPackOrder::Forward;
                }
            }
        }
        p += 1;
    }

    // Code Branch 2: (?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+
    for idx in 1..len.saturating_sub(1) {
        if bytes[idx] == b'/' && is_path(bytes[idx - 1]) && is_path(bytes[idx + 1]) {
            return HitPackOrder::Forward;
        }
    }

    // Code Branch 3: \b[A-Za-z0-9_.-]+\.(?:ext)\b (case-sensitive, matching Python).
    const CODE_EXTS: &[&[u8]] = &[
        b"py", b"rs", b"ts", b"tsx", b"js", b"jsx", b"go", b"c", b"cc", b"cpp", b"h", b"hpp",
        b"java", b"kt", b"toml", b"json", b"yaml", b"yml", b"md", b"sh", b"sql",
    ];
    for dot in 0..len {
        if bytes[dot] != b'.' {
            continue;
        }
        let rest = &bytes[dot + 1..];
        let ext_ok = CODE_EXTS
            .iter()
            .any(|ext| rest.starts_with(ext) && right_wb(dot + 1 + ext.len()));
        if !ext_ok {
            continue;
        }
        let mut left = dot;
        while left > 0 && is_path(bytes[left - 1]) {
            left -= 1;
        }
        let has_leading_wb = (left..dot).any(|k| {
            if k == 0 {
                is_word(bytes[0])
            } else {
                is_word(bytes[k]) != is_word(bytes[k - 1])
            }
        });
        if has_leading_wb {
            return HitPackOrder::Forward;
        }
    }

    // Code Branch 4: `[^`]+` (non-empty backtick span; empty `` does not match).
    let mut bq = 0usize;
    while bq < len {
        if bytes[bq] == b'`' {
            if let Some(rel) = bytes[bq + 1..].iter().position(|&b| b == b'`') {
                let close = bq + 1 + rel;
                if close > bq + 1 {
                    return HitPackOrder::Forward;
                }
                bq = close;
                continue;
            }
            break;
        }
        bq += 1;
    }

    // Code Branch 5: :: or ->
    if query.contains("::") || query.contains("->") {
        return HitPackOrder::Forward;
    }

    // Code Branch 6: \b[A-Za-z_][A-Za-z0-9_]*\(\)
    for idx in 0..len.saturating_sub(1) {
        if bytes[idx] == b'(' && bytes[idx + 1] == b')' {
            let mut start = idx;
            while start > 0 && is_word(bytes[start - 1]) {
                start -= 1;
            }
            if start < idx && (bytes[start].is_ascii_alphabetic() || bytes[start] == b'_') {
                return HitPackOrder::Forward;
            }
        }
    }

    // Code Branches 7, 8, 9 over maximal ASCII word runs.
    let mut wi = 0usize;
    while wi < len {
        if is_word(bytes[wi]) {
            let s = wi;
            while wi < len && is_word(bytes[wi]) {
                wi += 1;
            }
            let w = &bytes[s..wi];
            // Branch 7: \b[a-z0-9]+_[a-z0-9_]+\b
            if w.iter()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_')
            {
                if let Some(u) = w.iter().position(|&b| b == b'_') {
                    if u > 0 && u + 1 < w.len() {
                        return HitPackOrder::Forward;
                    }
                }
            }
            if w.iter().all(|b| b.is_ascii_alphanumeric()) {
                // Branch 8: \b[a-z]+[A-Z][A-Za-z0-9]*\b
                if w[0].is_ascii_lowercase() {
                    let mut k = 0usize;
                    while k < w.len() && w[k].is_ascii_lowercase() {
                        k += 1;
                    }
                    if k < w.len() && w[k].is_ascii_uppercase() {
                        return HitPackOrder::Forward;
                    }
                }
                // Branch 9: \b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b
                if w.len() >= 3 && w[0].is_ascii_uppercase() && w[1].is_ascii_lowercase() {
                    let mut k = 1usize;
                    while k < w.len() && w[k].is_ascii_lowercase() {
                        k += 1;
                    }
                    if k < w.len() && w[k].is_ascii_uppercase() {
                        return HitPackOrder::Forward;
                    }
                }
            }
        } else {
            wi += 1;
        }
    }

    HitPackOrder::UShape
}

/// Resolve `HitPackOrder::AutoSyntax` for a given query; leaves other orders unchanged.
pub fn resolve_effective_pack_order(order: HitPackOrder, query: &str) -> HitPackOrder {
    match order {
        HitPackOrder::AutoSyntax => classify_pack_order_from_query(query),
        other => other,
    }
}

/// Compute the permutation of `0..n` matching Python `approach2_p57_dual_channel._reorder_packed_hits`.
pub fn pack_order_indices(n: usize, order: HitPackOrder) -> Vec<usize> {
    if order == HitPackOrder::Forward || order == HitPackOrder::AutoSyntax || n <= 1 {
        return (0..n).collect();
    }
    let mut out = Vec::with_capacity(n);
    match order {
        HitPackOrder::Forward | HitPackOrder::AutoSyntax => unreachable!(),
        HitPackOrder::UShape => {
            let mut idx = 1usize;
            while idx < n {
                out.push(idx);
                idx += 2;
            }
            let mut rev = if n.is_multiple_of(2) {
                n as isize - 2
            } else {
                n as isize - 1
            };
            while rev >= 0 {
                out.push(rev as usize);
                rev -= 2;
            }
        }
    }
    out
}

/// Return a reordered clone of `hits` according to `order`.
pub fn reorder_hits<T: Clone>(hits: &[T], order: HitPackOrder) -> Vec<T> {
    if order == HitPackOrder::Forward || order == HitPackOrder::AutoSyntax || hits.len() <= 1 {
        return hits.to_vec();
    }
    pack_order_indices(hits.len(), order)
        .into_iter()
        .map(|i| hits[i].clone())
        .collect()
}

/// Reorder budget-retained `CitedHit`s strictly for serialized `<mem_result>` presentation.
/// Resolves `AutoSyntax` from `query`.
pub fn reorder_cited_hits_for_presentation(
    hits: &[CitedHit],
    order: HitPackOrder,
    query: &str,
) -> Vec<CitedHit> {
    let eff = resolve_effective_pack_order(order, query);
    if eff == HitPackOrder::Forward || hits.len() <= 1 {
        return hits.to_vec();
    }
    reorder_hits(hits, eff)
}

/// Default BM25 weight applied by `--bm25-lexical-gate` when the query contains
/// explicit code identifiers or literals and no explicit `bm25_weight` override is set.
pub const DEFAULT_LEXICAL_GATE_BM25_WEIGHT: f32 = 0.30;

/// Reduced BM25 weight applied by `--bm25-lexical-gate` for purely behavioral
/// natural-language queries without explicit code identifiers or literals.
pub const DEFAULT_LEXICAL_GATE_NL_BM25_WEIGHT: f32 = 0.10;

/// Default total `<mem_result>` Unicode character budget when `--source-first-pack` is enabled
/// without an explicit `--source-first-budget` override.
pub const DEFAULT_SOURCE_FIRST_BUDGET_CHARS: usize = 9_000;

/// Minimum valid `--source-first-budget` in Unicode characters.
/// Must be large enough to hold the worst-case empty `<mem_result>` wrapper (121 chars).
pub const MIN_SOURCE_FIRST_BUDGET_CHARS: usize = 128;

/// Maximum valid `--source-first-budget` in Unicode characters (4 MiB chars),
/// preventing arithmetic overflow and pathological memory reservation.
pub const MAX_SOURCE_FIRST_BUDGET_CHARS: usize = 4 * 1024 * 1024;

/// Maximum sibling `#partN` / `#chunkN` chunks grouped into a single source-first symbol group.
const MAX_REASSEMBLED_SYMBOL_PARTS: usize = 8;

/// Validate a configured `--source-first-budget` fail-closed against empty-wrapper and upper bounds.
pub fn validate_source_first_budget(budget_chars: usize) -> Result<usize> {
    if budget_chars < MIN_SOURCE_FIRST_BUDGET_CHARS {
        return Err(MindfallError::Validation(format!(
            "source_first_budget_chars must be >= {MIN_SOURCE_FIRST_BUDGET_CHARS} to fit an empty <mem_result> wrapper, got {budget_chars}"
        )));
    }
    if budget_chars > MAX_SOURCE_FIRST_BUDGET_CHARS {
        return Err(MindfallError::Validation(format!(
            "source_first_budget_chars must be <= {MAX_SOURCE_FIRST_BUDGET_CHARS}, got {budget_chars}"
        )));
    }
    Ok(budget_chars)
}

/// Configurable per-retriever RRF weights and opt-in lexical-query BM25 gate (Sprint 1C).
///
/// All fields default to `None` / `false`, preserving legacy symmetric `(1.0, 1.0, 1.0)`
/// weights identically unless explicitly configured.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HybridSearchOptions {
    /// Optional dense retriever RRF weight override (`None` => `1.0`).
    pub dense_weight: Option<f32>,
    /// Optional sparse retriever RRF weight override (`None` => `1.0`).
    pub sparse_weight: Option<f32>,
    /// Optional BM25 retriever RRF weight override (`None` => `1.0` when `use_bm25` is true).
    pub bm25_weight: Option<f32>,
    /// Opt-in lexical-query gate: uses configured `bm25_weight` (default `0.30`) for queries
    /// with explicit code identifiers/literals, and reduces BM25 weight to at most `0.10`
    /// for purely behavioral natural-language descriptions without code literals.
    pub bm25_lexical_gate: bool,
}

impl HybridSearchOptions {
    /// Validate that all configured weights are finite and `>= 0.0`.
    pub fn validate(self) -> Result<Self> {
        for (name, opt) in [
            ("dense", self.dense_weight),
            ("sparse", self.sparse_weight),
            ("bm25", self.bm25_weight),
        ] {
            if let Some(w) = opt {
                if !w.is_finite() || w < 0.0 {
                    return Err(MindfallError::Validation(format!(
                        "{name} retriever weight must be finite and >= 0.0, got {w}"
                    )));
                }
            }
        }
        Ok(self)
    }

    /// Resolve concrete `RetrieverWeights` for a query, validating fail-closed.
    pub fn resolve_weights(
        self,
        use_bm25: bool,
        query: &str,
        symbols: &[String],
    ) -> Result<RetrieverWeights> {
        self.validate()?;
        let dense = self.dense_weight.map(f64::from).unwrap_or(1.0);
        let sparse = self.sparse_weight.map(f64::from).unwrap_or(1.0);
        let bm25 = if !use_bm25 {
            0.0
        } else if self.bm25_lexical_gate {
            let high = f64::from(self.bm25_weight.unwrap_or(DEFAULT_LEXICAL_GATE_BM25_WEIGHT));
            if query_has_lexical_code_signals(query, symbols) {
                high
            } else {
                high.min(f64::from(DEFAULT_LEXICAL_GATE_NL_BM25_WEIGHT))
            }
        } else {
            self.bm25_weight.map(f64::from).unwrap_or(1.0)
        };
        RetrieverWeights {
            dense,
            sparse,
            bm25,
            minhash: 1.0,
        }
        .validate()
    }
}

/// Returns `true` when `query` or `symbols` contains explicit lexical code signals:
/// `camelCase`, `PascalCase`, `snake_case`, leading-underscore identifiers, `::`, `->`, `=>`,
/// backticked spans, explicit file paths/extensions, exception/error class names,
/// dotted code attributes (`a.b`), or direct call syntax (`foo(`).
///
/// Returns `false` for purely behavioral natural-language descriptions without code literals.
pub fn query_has_lexical_code_signals(query: &str, symbols: &[String]) -> bool {
    if symbols.iter().any(|s| !s.trim().is_empty()) {
        return true;
    }
    if query.contains("::") || query.contains("->") || query.contains("=>") {
        return true;
    }

    let bytes = query.as_bytes();
    let len = bytes.len();
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let is_path = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-');
    let right_wb = |e: usize| e == len || !is_word(bytes[e]);

    // 1. Non-empty backticked code span: `...`
    let mut bq = 0usize;
    while bq < len {
        if bytes[bq] == b'`' {
            if let Some(rel) = bytes[bq + 1..].iter().position(|&b| b == b'`') {
                let close = bq + 1 + rel;
                if bytes[bq + 1..close]
                    .iter()
                    .any(|b| !b.is_ascii_whitespace())
                {
                    return true;
                }
                bq = close + 1;
                continue;
            }
            break;
        }
        bq += 1;
    }

    // 2. Direct function call syntax with no intervening space: `ident(`
    for idx in 1..len {
        if bytes[idx] == b'(' && is_word(bytes[idx - 1]) {
            let mut start = idx;
            while start > 0 && is_word(bytes[start - 1]) {
                start -= 1;
            }
            let ident_len = idx - start;
            let starts_ident = bytes[start].is_ascii_alphabetic() || bytes[start] == b'_';
            if starts_ident
                && (ident_len >= 2 || (ident_len == 1 && idx + 1 < len && bytes[idx + 1] == b')'))
            {
                return true;
            }
        }
    }

    // 3. Explicit code/config file extension: `foo.rs`, `trans.py`, `Cargo.toml`, etc.
    const CODE_EXTS: &[&[u8]] = &[
        b"py", b"rs", b"ts", b"tsx", b"js", b"jsx", b"go", b"c", b"cc", b"cpp", b"h", b"hpp",
        b"java", b"kt", b"toml", b"json", b"yaml", b"yml", b"md", b"sh", b"sql", b"proto", b"rb",
        b"php", b"cs", b"swift", b"scala", b"xml", b"html", b"css", b"cfg", b"ini",
    ];
    for dot in 1..len {
        if bytes[dot] != b'.' || !is_path(bytes[dot - 1]) {
            continue;
        }
        let rest = &bytes[dot + 1..];
        let ext_ok = CODE_EXTS
            .iter()
            .any(|ext| rest.starts_with(ext) && right_wb(dot + 1 + ext.len()));
        if ext_ok {
            let mut left = dot;
            while left > 0 && is_path(bytes[left - 1]) {
                left -= 1;
            }
            if bytes[left..dot].iter().any(|b| b.is_ascii_alphanumeric()) {
                return true;
            }
        }
    }

    // 4. Slash-separated file paths (multi-slash `a/b/c` or single-slash with path marker/prefix;
    //    avoids natural-language pairs like `input/output` or `and/or`).
    const PATH_PREFIXES: &[&str] = &[
        "src",
        "lib",
        "pkg",
        "cmd",
        "internal",
        "test",
        "tests",
        "include",
        "crates",
        "app",
        "apps",
        "core",
        "util",
        "utils",
        "bin",
        "docs",
        "scripts",
        "config",
        "vendor",
        "modules",
        "packages",
        "components",
        "services",
        "handlers",
        "models",
        "views",
        "controllers",
    ];
    for tok in query.split_whitespace() {
        let trimmed = tok.trim_matches(|c: char| !is_path(c as u8) && c != '/');
        let slash_count = trimmed.bytes().filter(|&b| b == b'/').count();
        if slash_count >= 2 {
            let segs: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
            if segs.len() >= 3 && segs.iter().all(|s| s.bytes().all(is_path)) {
                return true;
            }
        } else if slash_count == 1 {
            if let Some((lhs, rhs)) = trimmed.split_once('/') {
                if !lhs.is_empty()
                    && !rhs.is_empty()
                    && lhs.bytes().all(is_path)
                    && rhs.bytes().all(is_path)
                    && (lhs.contains('_')
                        || lhs.contains('.')
                        || rhs.contains('_')
                        || rhs.contains('.')
                        || PATH_PREFIXES.contains(&lhs.to_ascii_lowercase().as_str()))
                {
                    return true;
                }
            }
        }
    }

    // 5. Dotted qualified code identifier: `self.store`, `os.path`, `GsonBuilder.setDateFormat`
    for dot in 1..len.saturating_sub(1) {
        if bytes[dot] == b'.' && is_word(bytes[dot - 1]) && is_word(bytes[dot + 1]) {
            let mut l = dot;
            while l > 0 && is_word(bytes[l - 1]) {
                l -= 1;
            }
            let mut r = dot + 1;
            while r < len && is_word(bytes[r]) {
                r += 1;
            }
            let lhs = &bytes[l..dot];
            let rhs = &bytes[dot + 1..r];
            let lhs_ident = !lhs.is_empty() && (lhs[0].is_ascii_alphabetic() || lhs[0] == b'_');
            let rhs_ident = !rhs.is_empty() && (rhs[0].is_ascii_alphabetic() || rhs[0] == b'_');
            if lhs_ident && rhs_ident && !(lhs.len() == 1 && rhs.len() == 1) {
                return true;
            }
        }
    }

    // 6. Identifier & exception class checks over maximal ASCII word runs.
    const EXCEPTION_SUFFIXES: &[&[u8]] = &[b"Error", b"Exception", b"Fault", b"Panic"];
    let mut wi = 0usize;
    while wi < len {
        if is_word(bytes[wi]) {
            let s = wi;
            while wi < len && is_word(bytes[wi]) {
                wi += 1;
            }
            let w = &bytes[s..wi];

            // 6a. snake_case / SCREAMING_SNAKE_CASE / leading-underscore identifier
            if let Some(u) = w.iter().position(|&b| b == b'_') {
                if u > 0 && u + 1 < w.len() && w.iter().any(|b| b.is_ascii_alphabetic()) {
                    return true;
                }
                if u == 0 && w.len() >= 3 && w[1].is_ascii_alphabetic() {
                    return true;
                }
            }

            // 6b. Case-sensitive exception / error class name (`ValueError`, `IOException`, etc.)
            for suffix in EXCEPTION_SUFFIXES {
                if w.len() > suffix.len() && w.ends_with(suffix) {
                    return true;
                }
            }

            // 6c. camelCase (`setDateFormat`) or multi-hump PascalCase (`HashMap`, `IOError`, `JSONParser`)
            if w.iter().all(|b| b.is_ascii_alphanumeric()) {
                if w[0].is_ascii_lowercase() && w.iter().any(|b| b.is_ascii_uppercase()) {
                    return true;
                }
                if w.len() >= 3 && w[0].is_ascii_uppercase() && w[1].is_ascii_lowercase() {
                    let mut k = 1usize;
                    while k < w.len() && w[k].is_ascii_lowercase() {
                        k += 1;
                    }
                    if k < w.len() && w[k].is_ascii_uppercase() {
                        return true;
                    }
                }
                // Acronym-prefixed PascalCase (`HTTPResponse`, `JSONParser`, `SQLiteConnection`)
                if w.len() >= 4 && w[0].is_ascii_uppercase() && w[1].is_ascii_uppercase() {
                    let mut k = 0usize;
                    while k < w.len() && w[k].is_ascii_uppercase() {
                        k += 1;
                    }
                    if k >= 2
                        && k + 1 < w.len()
                        && w[k].is_ascii_lowercase()
                        && w[k + 1].is_ascii_lowercase()
                    {
                        return true;
                    }
                }
            }
        } else {
            wi += 1;
        }
    }

    false
}

/// Evidence formatting mode for `<mem_result>` hit bodies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EvidenceFormat {
    /// Inject complete hit bodies (default control).
    #[default]
    Full,
    /// Inject a deterministic match-centered excerpt bounded to `max_tokens` tokens,
    /// preserving complete UTF-8 boundaries, identifiers, and leading `file:` headers.
    MatchCentered { max_tokens: usize },
}

/// Adjacent `#chunk(K-1)` / `#chunk(K+1)` neighbor span retaining its own true source ID
/// so citations never attribute neighbor content to the center hit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NeighborSpan {
    pub id: i64,
    pub symbol_path: String,
    pub content: String,
    pub valid_from_ts: i64,
}

/// Per-stage wall-clock timing and decision telemetry for `<mem_query>` execution.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct QueryTraceMetrics {
    pub embed_ms: f64,
    pub search_ms: f64,
    pub row_fetch_ms: f64,
    pub rerank_ms: f64,
    pub parent_window_ms: f64,
    pub graph_load_ms: f64,
    pub graph_traverse_ms: f64,
    pub graph_attach_ms: f64,
    pub graph_summary_ms: f64,
    pub stats_ms: f64,
    pub format_ms: f64,
    pub stage1_candidates: usize,
    pub prefetch_merged: usize,
    pub stage2_used: bool,
    #[serde(default)]
    pub hot_lookup_hit: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hot_fallback_reason: Option<String>,
    #[serde(default)]
    pub rls_cache_hit: bool,
    #[serde(default)]
    pub rls_rows_evaluated: usize,
    #[serde(default)]
    pub authorization_ms: f64,
}

/// Single retrieved memory hit with deterministic citation metadata.
#[derive(Debug, Clone)]
pub struct CitedHit {
    pub id: i64,
    pub repo_id: i64,
    pub state: String,
    pub memory_kind: String,
    pub symbol_path: String,
    pub valid_from_ts: i64,
    pub valid_to_ts: i64,
    pub trust_ring: crate::store::MemoryTrustRing,
    pub score: f64,
    pub content: String,
    /// Optional adjacent chunk context spans, each carrying its own true memory ID.
    pub neighbors: Vec<NeighborSpan>,
    /// Optional compact typed graph summary (`callers=... | callees=... | blast_radius=...`).
    pub graph_summary: Option<String>,
}

/// Apply CMI trust-ring dominance stably across retrieved hits: whenever a non-empty
/// `symbol_path` has at least one hit with a higher trust ring than `ExternalUntrusted`,
/// demote `ExternalUntrusted` hits sharing that `symbol_path` behind all non-dominated hits
/// while preserving score order within each tier.
pub fn apply_cmi_trust_ring_dominance(hits: &mut [CitedHit]) {
    if hits.len() <= 1 {
        return;
    }
    let untrusted_rank = crate::store::MemoryTrustRing::ExternalUntrusted.rank();
    let mut max_rank_by_symbol: HashMap<String, i64> = HashMap::new();
    for h in hits.iter() {
        let sym = h.symbol_path.trim().to_ascii_lowercase();
        if sym.is_empty() {
            continue;
        }
        let r = h.trust_ring.rank();
        max_rank_by_symbol
            .entry(sym)
            .and_modify(|cur| *cur = (*cur).max(r))
            .or_insert(r);
    }
    let has_dominated = hits.iter().any(|h| {
        let sym = h.symbol_path.trim().to_ascii_lowercase();
        !sym.is_empty()
            && h.trust_ring.rank() <= untrusted_rank
            && max_rank_by_symbol
                .get(&sym)
                .is_some_and(|&mr| mr > untrusted_rank)
    });
    if !has_dominated {
        return;
    }
    let mut primary = Vec::with_capacity(hits.len());
    let mut demoted = Vec::new();
    for h in hits.iter() {
        let sym = h.symbol_path.trim().to_ascii_lowercase();
        let is_dominated = !sym.is_empty()
            && h.trust_ring.rank() <= untrusted_rank
            && max_rank_by_symbol
                .get(&sym)
                .is_some_and(|&mr| mr > untrusted_rank);
        if is_dominated {
            demoted.push(h.clone());
        } else {
            primary.push(h.clone());
        }
    }
    primary.extend(demoted);
    hits.clone_from_slice(&primary);
}

/// Result of executing a `MemoryControlOp` against `MindfallStore`.
#[derive(Debug, Clone)]
pub enum ProtocolOutcome {
    Query {
        mode: QueryMode,
        hits: Vec<CitedHit>,
        low_confidence: bool,
    },
    Load {
        mode: LoadMode,
        hits: Vec<CitedHit>,
        missing_ids: Vec<i64>,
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
    Retire {
        retired_id: i64,
        reason: String,
    },
    Count {
        unit: CountUnit,
        total: usize,
        groups: BTreeMap<String, usize>,
        groups_truncated: bool,
        exact: bool,
        as_of_ts: Option<i64>,
    },
    Noop,
}

impl ProtocolOutcome {
    /// Format a deterministic, citation-tagged `<mem_result>` block suitable
    /// for direct injection into the active LLM KV cache.
    pub fn to_xml(&self) -> String {
        self.to_xml_with_aliases(&HashMap::new())
    }

    /// Format a deterministic `<mem_result>` block optionally prefixing hits
    /// with monotonic turn-local ordinal aliases `[N]` (P1.6).
    pub fn to_xml_with_aliases(&self, id_to_alias: &HashMap<i64, u32>) -> String {
        let mut out = String::new();
        match self {
            Self::Query {
                mode,
                hits,
                low_confidence,
            } => {
                if *low_confidence {
                    let _ = writeln!(
                        out,
                        "<mem_result op=\"query\" mode=\"{}\" count=\"{}\" low_confidence=\"true\" hint=\"refine query with exact symbols\">",
                        mode.as_str(),
                        hits.len()
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "<mem_result op=\"query\" mode=\"{}\" count=\"{}\">",
                        mode.as_str(),
                        hits.len()
                    );
                }
                let write_neighbor = |out: &mut String, hit: &CitedHit, nb: &NeighborSpan| {
                    if let Some(&alias) = id_to_alias.get(&nb.id) {
                        let _ = write!(out, "[{alias}] ");
                    }
                    let _ = writeln!(
                        out,
                        "[mem:{} kind=\"context\" symbol=\"{}\" repo=\"{}\" parent_of=\"{}\"]",
                        nb.id,
                        xml_escape_attr(&nb.symbol_path),
                        hit.repo_id,
                        hit.id
                    );
                    let _ = writeln!(out, "{}", sanitize_evidence_body(&nb.content));
                    let _ = writeln!(out, "[/mem:{}]", nb.id);
                };
                for hit in hits {
                    let (before_parts, after_parts, other_neighbors) =
                        partition_hit_neighbors_for_source_order(hit);
                    for nb in before_parts {
                        write_neighbor(&mut out, hit, nb);
                    }
                    if let Some(&alias) = id_to_alias.get(&hit.id) {
                        let _ = write!(out, "[{alias}] ");
                    }
                    let _ = writeln!(
                        out,
                        "[mem:{} kind=\"{}\" symbol=\"{}\" repo=\"{}\" valid_from=\"{}\" state=\"{}\" trust_ring=\"{}\" score=\"{:.4}\"]",
                        hit.id,
                        xml_escape_attr(&hit.memory_kind),
                        xml_escape_attr(&hit.symbol_path),
                        hit.repo_id,
                        hit.valid_from_ts,
                        xml_escape_attr(&hit.state),
                        hit.trust_ring.as_str(),
                        hit.score
                    );
                    if let Some(ref gs) = hit.graph_summary {
                        let _ = writeln!(out, "graph: {}", sanitize_evidence_body(gs));
                    }
                    let _ = writeln!(out, "{}", sanitize_evidence_body(&hit.content));
                    let _ = writeln!(out, "[/mem:{}]", hit.id);
                    for nb in after_parts {
                        write_neighbor(&mut out, hit, nb);
                    }
                    for nb in other_neighbors {
                        write_neighbor(&mut out, hit, nb);
                    }
                }
                out.push_str("</mem_result>");
            }
            Self::Load {
                mode,
                hits,
                missing_ids,
            } => {
                let _ = write!(
                    out,
                    "<mem_result op=\"load\" mode=\"{}\" count=\"{}\"",
                    mode.as_str(),
                    hits.len()
                );
                if !missing_ids.is_empty() {
                    let missing_csv: Vec<String> =
                        missing_ids.iter().map(ToString::to_string).collect();
                    let _ = write!(out, " missing=\"{}\"", missing_csv.join(","));
                }
                out.push_str(">\n");
                for hit in hits {
                    if let Some(&alias) = id_to_alias.get(&hit.id) {
                        let _ = write!(out, "[{alias}] ");
                    }
                    let _ = writeln!(
                        out,
                        "[mem:{} kind=\"{}\" symbol=\"{}\" repo=\"{}\" valid_from=\"{}\" state=\"{}\" trust_ring=\"{}\" score=\"{:.4}\"]",
                        hit.id,
                        xml_escape_attr(&hit.memory_kind),
                        xml_escape_attr(&hit.symbol_path),
                        hit.repo_id,
                        hit.valid_from_ts,
                        xml_escape_attr(&hit.state),
                        hit.trust_ring.as_str(),
                        hit.score
                    );
                    let _ = writeln!(out, "{}", sanitize_evidence_body(&hit.content));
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
                    let hint = format!(
                        "existing_id={existing_id}; consider <mem_supersede id=\"{existing_id}\">"
                    );
                    let _ = write!(out, " collision_hint=\"{}\"", xml_escape_attr(&hint));
                }
                out.push_str("/>");
            }
            Self::Supersede { old_id, new_id } => {
                let _ = write!(
                    out,
                    "<mem_result op=\"supersede\" status=\"ok\" old_id=\"{old_id}\" new_id=\"{new_id}\"/>"
                );
            }
            Self::Retire { retired_id, reason } => {
                let _ = write!(
                    out,
                    "<mem_result op=\"retire\" status=\"retired\" id=\"{retired_id}\" reason=\"{}\"/>",
                    xml_escape_attr(reason)
                );
            }
            Self::Count {
                unit,
                total,
                groups,
                groups_truncated,
                exact,
                as_of_ts,
            } => {
                let _ = write!(
                    out,
                    "<mem_result op=\"count\" unit=\"{}\" total=\"{total}\" exact=\"{exact}\"",
                    unit.as_str()
                );
                if let Some(ts) = as_of_ts {
                    let _ = write!(out, " as_of=\"{ts}\"");
                }
                if *groups_truncated {
                    out.push_str(" groups_truncated=\"true\"");
                }
                if groups.is_empty() {
                    out.push_str("/>");
                } else {
                    out.push_str(">\n");
                    for (k, v) in groups {
                        let _ = writeln!(out, "{}={v}", xml_escape_attr(k));
                    }
                    out.push_str("</mem_result>");
                }
            }
            Self::Noop => {
                out.push_str("<mem_result op=\"noop\" status=\"ok\"/>");
            }
        }
        out
    }
}

/// Neutralize reserved Mindfall protocol tags and `[mem:` / `[/mem:` headers
/// inside untrusted retrieved memory bodies while leaving ordinary syntax
/// (`Vec<T>`, `a < b`, `arr[0]`, UTF-8) untouched.
pub fn sanitize_evidence_body(text: &str) -> String {
    const RESERVED_TAGS: [&str; 8] = [
        "mem_query",
        "mem_load",
        "mem_count",
        "mem_write",
        "mem_supersede",
        "mem_retire",
        "mem_result",
        "mem_noop",
    ];
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut last = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'<' => {
                let mut rest = &bytes[i + 1..];
                if rest.starts_with(b"/") {
                    rest = &rest[1..];
                }
                let is_reserved = RESERVED_TAGS.iter().any(|tag| {
                    rest.len() >= tag.len()
                        && rest[..tag.len()].eq_ignore_ascii_case(tag.as_bytes())
                });
                if is_reserved {
                    out.push_str(&text[last..i]);
                    out.push_str("&lt;");
                    i += 1;
                    last = i;
                    continue;
                }
            }
            b'[' => {
                let rest = &bytes[i + 1..];
                let is_header = (rest.len() >= 4 && rest[..4].eq_ignore_ascii_case(b"mem:"))
                    || (rest.len() >= 5 && rest[..5].eq_ignore_ascii_case(b"/mem:"))
                    || (rest.len() >= 15 && rest[..15].eq_ignore_ascii_case(b"turn_provenance"));
                if is_header {
                    out.push_str(&text[last..i]);
                    out.push_str("&#91;");
                    i += 1;
                    last = i;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }
    if last == 0 {
        return text.to_string();
    }
    out.push_str(&text[last..]);
    out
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

    if tag_name == "mem_load" {
        if self_closing {
            if tag_end + 1 != trimmed.len() {
                return Err(MindfallError::Protocol(
                    "unexpected trailing content after <mem_load/>".into(),
                ));
            }
            return parse_mem_load(attrs, String::new());
        }
        let closing_tag = "</mem_load>";
        if !trimmed.ends_with(closing_tag) {
            return Err(MindfallError::Protocol(
                "<mem_load> missing closing tag </mem_load>".into(),
            ));
        }
        let body_start = tag_end + 1;
        let body_end = trimmed.len() - closing_tag.len();
        if body_end < body_start {
            return Err(MindfallError::Protocol("malformed <mem_load> span".into()));
        }
        let body = xml_unescape(trimmed[body_start..body_end].trim())?;
        return parse_mem_load(attrs, body);
    }

    if tag_name == "mem_count" {
        if self_closing {
            if tag_end + 1 != trimmed.len() {
                return Err(MindfallError::Protocol(
                    "unexpected trailing content after <mem_count/>".into(),
                ));
            }
            return parse_mem_count(attrs, String::new());
        }
        let closing_tag = "</mem_count>";
        if !trimmed.ends_with(closing_tag) {
            return Err(MindfallError::Protocol(
                "<mem_count> missing closing tag </mem_count>".into(),
            ));
        }
        let body_start = tag_end + 1;
        let body_end = trimmed.len() - closing_tag.len();
        if body_end < body_start {
            return Err(MindfallError::Protocol("malformed <mem_count> span".into()));
        }
        let body = xml_unescape(trimmed[body_start..body_end].trim())?;
        return parse_mem_count(attrs, body);
    }

    if tag_name == "mem_retire" {
        if self_closing {
            if tag_end + 1 != trimmed.len() {
                return Err(MindfallError::Protocol(
                    "unexpected trailing content after <mem_retire/>".into(),
                ));
            }
            return parse_mem_retire(attrs, String::new());
        }
        let closing_tag = "</mem_retire>";
        if !trimmed.ends_with(closing_tag) {
            return Err(MindfallError::Protocol(
                "<mem_retire> missing closing tag </mem_retire>".into(),
            ));
        }
        let body_start = tag_end + 1;
        let body_end = trimmed.len() - closing_tag.len();
        if body_end < body_start {
            return Err(MindfallError::Protocol(
                "malformed <mem_retire> span".into(),
            ));
        }
        let body = xml_unescape(trimmed[body_start..body_end].trim())?;
        return parse_mem_retire(attrs, body);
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
    let (start, tag_name) = match scan_next_control_tag(stream) {
        ControlScan::Control(s, n) => (s, n),
        ControlScan::UnclosedResult | ControlScan::None => return Ok(None),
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

    if tag_name == "mem_load" {
        let Some(rel_end) = find_tag_end_opt(tail) else {
            return Ok(None);
        };
        if tail[..rel_end].ends_with('/') {
            let end = start + rel_end + 1;
            let op = parse_control_span(&stream[start..end])?;
            return Ok(Some(SpanMatch { start, end, op }));
        }
    }

    if tag_name == "mem_count" {
        let Some(rel_end) = find_tag_end_opt(tail) else {
            return Ok(None);
        };
        if tail[..rel_end].ends_with('/') {
            let end = start + rel_end + 1;
            let op = parse_control_span(&stream[start..end])?;
            return Ok(Some(SpanMatch { start, end, op }));
        }
    }

    if tag_name == "mem_retire" {
        let Some(rel_end) = find_tag_end_opt(tail) else {
            return Ok(None);
        };
        if tail[..rel_end].ends_with('/') {
            let end = start + rel_end + 1;
            let op = parse_control_span(&stream[start..end])?;
            return Ok(Some(SpanMatch { start, end, op }));
        }
    }

    let closing = format!("</{tag_name}>");
    let Some(rel_close) = tail.find(&closing) else {
        return Ok(None);
    };
    let end = start + rel_close + closing.len();
    let op = parse_control_span(&stream[start..end])?;
    Ok(Some(SpanMatch { start, end, op }))
}

/// Returns `true` if `stream` contains an unclosed control tag, an unclosed
/// `<mem_result>` block, or ends with a partial prefix of a control tag opening
/// (e.g. `<mem_q`).
pub fn has_partial_control_tag(stream: &str) -> bool {
    if matches!(
        scan_next_control_tag(stream),
        ControlScan::Control(..) | ControlScan::UnclosedResult
    ) {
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

enum ControlScan {
    Control(usize, &'static str),
    UnclosedResult,
    None,
}

fn scan_next_control_tag(stream: &str) -> ControlScan {
    let tags = [
        ("<mem_result", "mem_result"),
        ("<mem_query", "mem_query"),
        ("<mem_load", "mem_load"),
        ("<mem_count", "mem_count"),
        ("<mem_write", "mem_write"),
        ("<mem_supersede", "mem_supersede"),
        ("<mem_retire", "mem_retire"),
        ("<mem_noop", "mem_noop"),
    ];
    let mut cursor = 0usize;
    while cursor < stream.len() {
        let mut best: Option<(usize, &'static str)> = None;
        for (needle, name) in tags {
            let mut search_from = cursor;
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
        let Some((start, name)) = best else {
            return ControlScan::None;
        };
        if name == "mem_result" {
            let tail = &stream[start..];
            let Some(rel_end) = find_tag_end_opt(tail) else {
                return ControlScan::UnclosedResult;
            };
            if tail[..rel_end].trim_end().ends_with('/') {
                cursor = start + rel_end + 1;
                continue;
            }
            let after_open = &tail[rel_end + 1..];
            let Some(rel_close) = after_open.find("</mem_result>") else {
                return ControlScan::UnclosedResult;
            };
            cursor = start + rel_end + 1 + rel_close + "</mem_result>".len();
            continue;
        }
        return ControlScan::Control(start, name);
    }
    ControlScan::None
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

fn parse_mem_retire(attrs: BTreeMap<String, String>, body: String) -> Result<MemoryControlOp> {
    let mut target_id = None;
    let mut attr_reason: Option<String> = None;

    for (k, v) in attrs {
        match k.as_str() {
            "id" => {
                let id = v
                    .parse::<i64>()
                    .map_err(|_| MindfallError::Protocol(format!("invalid mem_retire id '{v}'")))?;
                if id <= 0 {
                    return Err(MindfallError::Protocol(format!(
                        "mem_retire id must be positive, got {id}"
                    )));
                }
                target_id = Some(id);
            }
            "reason" => {
                let r = v.trim().to_string();
                if r.is_empty() {
                    return Err(MindfallError::Protocol(
                        "mem_retire reason attribute must not be empty".into(),
                    ));
                }
                attr_reason = Some(r);
            }
            other => {
                return Err(MindfallError::Protocol(format!(
                    "unknown attribute '{other}' on <mem_retire>"
                )));
            }
        }
    }

    let target_id = target_id
        .ok_or_else(|| MindfallError::Protocol("<mem_retire> requires an id attribute".into()))?;
    let reason = attr_reason
        .or_else(|| {
            let b = body.trim();
            if b.is_empty() {
                None
            } else {
                Some(b.to_string())
            }
        })
        .ok_or_else(|| {
            MindfallError::Protocol(
                "<mem_retire> requires a non-empty reason attribute or body".into(),
            )
        })?;

    Ok(MemoryControlOp::Retire(MemRetireOp { target_id, reason }))
}

fn parse_mem_load(attrs: BTreeMap<String, String>, body: String) -> Result<MemoryControlOp> {
    if !body.trim().is_empty() {
        return Err(MindfallError::Protocol(
            "<mem_load> does not accept body text; pass id=\"...\" or ids=\"...\"".into(),
        ));
    }
    let mut ids: Vec<i64> = Vec::new();
    let mut seen_ids: HashSet<i64> = HashSet::new();
    let mut saw_id_attr = false;
    let mut saw_ids_attr = false;
    let mut mode = LoadMode::Exact;
    let mut repo = None;
    let mut as_of = None;

    for (k, v) in attrs {
        match k.as_str() {
            "id" => {
                if saw_ids_attr {
                    return Err(MindfallError::Protocol(
                        "<mem_load> accepts either id or ids, not both".into(),
                    ));
                }
                saw_id_attr = true;
                let parsed = v
                    .trim()
                    .parse::<i64>()
                    .map_err(|_| MindfallError::Protocol(format!("invalid mem_load id '{v}'")))?;
                if parsed <= 0 {
                    return Err(MindfallError::Protocol(format!(
                        "mem_load id must be > 0 (got {parsed})"
                    )));
                }
                if seen_ids.insert(parsed) {
                    ids.push(parsed);
                }
            }
            "ids" => {
                if saw_id_attr {
                    return Err(MindfallError::Protocol(
                        "<mem_load> accepts either id or ids, not both".into(),
                    ));
                }
                saw_ids_attr = true;
                for part in v.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
                    let trimmed = part.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let parsed = trimmed.parse::<i64>().map_err(|_| {
                        MindfallError::Protocol(format!("invalid mem_load ids entry '{trimmed}'"))
                    })?;
                    if parsed <= 0 {
                        return Err(MindfallError::Protocol(format!(
                            "mem_load ids entry must be > 0 (got {parsed})"
                        )));
                    }
                    if seen_ids.insert(parsed) {
                        ids.push(parsed);
                    }
                }
            }
            "mode" => mode = LoadMode::parse(v.trim())?,
            "repo" => repo = Some(v),
            "as_of" => {
                let raw = v.trim();
                let is_int = raw
                    .strip_prefix('-')
                    .unwrap_or(raw)
                    .bytes()
                    .all(|b| b.is_ascii_digit());
                if !is_int
                    && (raw.eq_ignore_ascii_case("now")
                        || raw.starts_with('+')
                        || raw.starts_with('-'))
                {
                    return Err(MindfallError::Protocol(format!(
                        "mem_load as_of requires explicit integer or ISO timestamp, got '{v}'"
                    )));
                }
                let ts = crate::temporal::parse_temporal_expr(&v, 0).map_err(|_| {
                    MindfallError::Protocol(format!("invalid mem_load as_of timestamp '{v}'"))
                })?;
                as_of = Some(ts);
            }
            other => {
                return Err(MindfallError::Protocol(format!(
                    "unknown attribute '{other}' on <mem_load>"
                )));
            }
        }
    }

    if ids.is_empty() {
        return Err(MindfallError::Protocol(
            "<mem_load> requires at least one positive memory id via id=\"...\" or ids=\"...\""
                .into(),
        ));
    }
    if ids.len() > MAX_LOAD_IDS {
        return Err(MindfallError::Protocol(format!(
            "<mem_load> supports at most {MAX_LOAD_IDS} unique IDs per op (got {})",
            ids.len()
        )));
    }
    if mode == LoadMode::ActiveHead && as_of.is_some() {
        return Err(MindfallError::Protocol(
            "<mem_load mode=\"active_head\"> cannot be combined with as_of".into(),
        ));
    }

    Ok(MemoryControlOp::Load(MemLoadOp {
        ids,
        mode,
        repo,
        as_of,
    }))
}

fn parse_mem_count(attrs: BTreeMap<String, String>, _body: String) -> Result<MemoryControlOp> {
    let mut unit = CountUnit::Memories;
    let mut repo = None;
    let mut kind = None;
    let mut prefix = None;
    let mut as_of = None;
    let mut group_by = None;

    for (k, v) in attrs {
        match k.as_str() {
            "unit" => unit = CountUnit::parse(&v)?,
            "repo" => repo = Some(v),
            "kind" => {
                if v.is_empty()
                    || !v
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                {
                    return Err(MindfallError::Protocol(format!(
                        "invalid mem_count kind '{v}'"
                    )));
                }
                kind = Some(v);
            }
            "prefix" => prefix = Some(v),
            "as_of" => {
                let raw = v.trim();
                let is_int = raw
                    .strip_prefix('-')
                    .unwrap_or(raw)
                    .bytes()
                    .all(|b| b.is_ascii_digit());
                if !is_int
                    && (raw.eq_ignore_ascii_case("now")
                        || raw.starts_with('+')
                        || raw.starts_with('-'))
                {
                    return Err(MindfallError::Protocol(format!(
                        "mem_count as_of requires explicit integer or ISO timestamp, got '{v}'"
                    )));
                }
                let ts = crate::temporal::parse_temporal_expr(&v, 0).map_err(|_| {
                    MindfallError::Protocol(format!("invalid mem_count as_of timestamp '{v}'"))
                })?;
                as_of = Some(ts);
            }
            "group_by" => group_by = Some(CountGroupBy::parse(&v)?),
            other => {
                return Err(MindfallError::Protocol(format!(
                    "unknown attribute '{other}' on <mem_count>"
                )));
            }
        }
    }

    Ok(MemoryControlOp::Count(MemCountOp {
        unit,
        repo,
        kind,
        prefix,
        as_of,
        group_by,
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
    /// When `true`, expand retrieved `#chunkK` hits with adjacent sibling chunks (`#chunkK-1`/`#chunkK+1`)
    /// as separate source-attributed neighbor spans.
    pub expand_parent_window: bool,
    /// When `true`, expand non-exact queries with up to 4 authorized 1-hop `memory_edges`
    /// neighbor spans attached to the top primary hit (P2.2).
    pub expand_graph_neighbors: bool,
    /// Opt-in flag to fuse MongrelDB 0.71.0's in-engine BM25 retriever (`memories.bm25_text`)
    /// into non-exact hybrid/`as_of` queries alongside dense + sparse. Defaults to `false`
    /// until calibrated/benchmarked on `mindfall_bench_retrieval` / `p1_ladder`.
    pub use_bm25: bool,
    /// Optional per-retriever RRF weights and lexical-query BM25 gate (Sprint 1C).
    /// Defaults to symmetric `(1.0, 1.0, 1.0)` with gating disabled.
    pub hybrid_search: HybridSearchOptions,
    /// Opt-in source-first function-completeness packing (Sprint 1C): expands Stage 1 pool,
    /// reassembles sibling `#partN` chunks into complete deduplicated symbol bodies, and packs
    /// source-first under `source_first_budget_chars` before attaching graph neighbors/summaries.
    pub source_first_pack: bool,
    /// Optional total `<mem_result>` character budget used when `source_first_pack` is `true`
    /// (defaults to `DEFAULT_SOURCE_FIRST_BUDGET_CHARS = 9_000`).
    pub source_first_budget_chars: Option<usize>,
    /// When `true`, execute `<mem_supersede>` via conflict-checked `commit_guarded_supersede`
    /// instead of unconditional `supersede_memory` (P2.8).
    pub guarded_supersede: bool,
    /// Evidence body formatting mode (`Full` by default; `MatchCentered` for compact-evidence experiments).
    pub evidence_format: EvidenceFormat,
    /// When `true`, check active memories before inserting `<mem_write>` to deduplicate exact repeats
    /// and attach a `collision_hint` when overwriting an active symbol with different content.
    pub dedup_on_write: bool,
    /// Number of remaining memory ops allowed in the current turn after this op.
    /// Used to decide whether to emit a 2-hop `low_confidence="true"` refinement hint.
    pub remaining_memory_ops: usize,
    /// When `false`, `<mem_write>`, `<mem_supersede>`, and `<mem_retire>` fail closed with `Authorization`.
    pub allow_mutations: bool,
    /// When `false` (default), `<mem_retire>` fails closed with `Authorization` even if `allow_mutations` is `true`.
    pub allow_retire: bool,
    /// Trust ring of the caller executing protocol mutations (defaults to `AssistantDerived`).
    pub caller_trust_ring: crate::store::MemoryTrustRing,
    /// Optional MVCC snapshot pinning all reads within a turn to one consistent view (P1.2).
    pub read_snapshot: Option<mongreldb_core::Snapshot>,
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
            expand_graph_neighbors: false,
            use_bm25: false,
            hybrid_search: HybridSearchOptions::default(),
            source_first_pack: false,
            source_first_budget_chars: None,
            guarded_supersede: false,
            evidence_format: EvidenceFormat::Full,
            dedup_on_write: true,
            remaining_memory_ops: 0,
            allow_mutations: true,
            allow_retire: false,
            caller_trust_ring: crate::store::MemoryTrustRing::AssistantDerived,
            read_snapshot: None,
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
    turn_ledger: Option<Arc<Mutex<TurnLedger>>>,
    turn_id: String,
    op_ordinal: Arc<AtomicU32>,
    committed_mutations: Arc<AtomicU32>,
    committed_retires: Arc<AtomicU32>,
    committed_invalidated_ids: Arc<Mutex<Vec<i64>>>,
}

impl<'a> ProtocolExecutor<'a> {
    pub fn new(
        store: &'a MindfallStore,
        embedder: Option<Arc<dyn EmbeddingProvider>>,
        ctx: ProtocolContext,
    ) -> Self {
        let turn_id = format!("exec-{}", ctx.now_ns);
        Self {
            store,
            embedder,
            reranker: None,
            ctx,
            turn_ledger: None,
            turn_id,
            op_ordinal: Arc::new(AtomicU32::new(0)),
            committed_mutations: Arc::new(AtomicU32::new(0)),
            committed_retires: Arc::new(AtomicU32::new(0)),
            committed_invalidated_ids: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn with_reranker(mut self, reranker: Option<Arc<dyn Reranker>>) -> Self {
        self.reranker = reranker;
        self
    }

    /// Attach atomic counters incremented immediately after a DB mutation/retire
    /// commits — before optional ledger persistence — so callers enforce retire caps
    /// and refresh snapshots even if ledger recording subsequently fails (Codex R7 P1-01).
    pub fn with_commit_counters(
        mut self,
        committed_mutations: Arc<AtomicU32>,
        committed_retires: Arc<AtomicU32>,
    ) -> Self {
        self.committed_mutations = committed_mutations;
        self.committed_retires = committed_retires;
        self
    }

    /// Attach a shared sink capturing every DB-committed superseded/retired memory ID
    /// immediately on commit — before optional ledger flushing — so the runtime can
    /// invalidate live KV caches and same-turn evidence maps cleanly.
    pub fn with_invalidated_memory_ids(mut self, ids: Arc<Mutex<Vec<i64>>>) -> Self {
        self.committed_invalidated_ids = ids;
        self
    }

    /// Attach an optional hash-chained `TurnLedger` to record every succeeded,
    /// authorized mutation (`Write`, `Supersede`, `Retire`) atomically (P1.3).
    pub fn with_turn_ledger(
        mut self,
        ledger: Option<Arc<Mutex<TurnLedger>>>,
        turn_id: impl Into<String>,
        op_ordinal: Arc<AtomicU32>,
    ) -> Self {
        self.turn_ledger = ledger;
        self.turn_id = turn_id.into();
        self.op_ordinal = op_ordinal;
        self
    }

    fn build_outbox_receipt(
        &self,
        op_kind: &str,
        canonical_payload: serde_json::Value,
        evidence_revisions: Vec<(i64, i64)>,
        outcome: &ProtocolOutcome,
    ) -> Result<Option<crate::store::OutboxReceipt>> {
        if self.turn_ledger.is_none() {
            return Ok(None);
        }
        use sha2::{Digest, Sha256};
        let payload_bytes = serde_json::to_vec(&canonical_payload)?;
        let digest = Sha256::digest(&payload_bytes);
        let mut payload_sha256 = String::with_capacity(64);
        for b in digest {
            payload_sha256.push_str(&format!("{b:02x}"));
        }
        let outcome_json = serde_json::to_string(&serde_json::json!({
            "xml": outcome.to_xml(),
        }))?;
        // Defer monotonic outbox_id allocation until MindfallStore holds mutation_lock (Codex R8 P2-01).
        let outbox_id = 0;
        let op_ordinal = self.op_ordinal.fetch_add(1, Ordering::Relaxed) + 1;
        Ok(Some(crate::store::OutboxReceipt {
            outbox_id,
            principal: format!("tenant:{}", self.ctx.tenant_id),
            turn_id: self.turn_id.clone(),
            op_ordinal,
            op_kind: op_kind.to_string(),
            payload_sha256,
            canonical_payload: payload_bytes,
            model_version: "runtime".to_string(),
            policy_generation: 1,
            evidence_revisions,
            outcome_json,
            recorded_at_ns: self.ctx.now_ns,
        }))
    }

    fn flush_outbox_if_enabled(&self) -> Result<()> {
        let Some(ref ledger_arc) = self.turn_ledger else {
            return Ok(());
        };
        let mut ledger = ledger_arc
            .lock()
            .map_err(|_| MindfallError::Runtime("turn ledger mutex poisoned".into()))?;
        self.store.reconcile_turn_ledger_outbox(&mut ledger)?;
        Ok(())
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
            MemoryControlOp::Load(l) => self.exec_load(l),
            MemoryControlOp::Count(c) => self.exec_count(c),
            MemoryControlOp::Write(_) | MemoryControlOp::Supersede(_)
                if !self.ctx.allow_mutations =>
            {
                Err(MindfallError::Authorization(
                    "memory mutations are disabled in this context".into(),
                ))
            }
            MemoryControlOp::Retire(_) if !self.ctx.allow_mutations || !self.ctx.allow_retire => {
                Err(MindfallError::Authorization(
                    "memory retirement is disabled in this context".into(),
                ))
            }
            MemoryControlOp::Write(w) => self.exec_write(w),
            MemoryControlOp::Supersede(s) => self.exec_supersede(s),
            MemoryControlOp::Retire(r) => self.exec_retire(r),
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
        encode_query_sparse_terms(text, 2.5)
    }

    fn exec_query(&self, q: &MemQueryOp) -> Result<ProtocolOutcome> {
        self.execute_query_with_prefetched_row_ids(q, &[])
    }

    fn base_file_path(symbol_path: &str) -> &str {
        let without_chunk = symbol_path
            .rsplit_once("#chunk")
            .map(|(p, _)| p)
            .unwrap_or(symbol_path);
        without_chunk
            .split_once("::")
            .map(|(p, _)| p)
            .unwrap_or(without_chunk)
    }

    /// Execute typed `<mem_count>` strictly enforcing tenant, repo, valid-time,
    /// kind, and prefix filters BEFORE accumulation (P1.9).
    fn exec_count(&self, c: &MemCountOp) -> Result<ProtocolOutcome> {
        use mongreldb_core::query::{Condition, Query};
        let repo_id = if c.repo.is_none()
            && c.group_by == Some(CountGroupBy::Repo)
            && self.ctx.allowed_repos.is_some()
        {
            None
        } else {
            self.ctx.resolve_repo(c.repo.as_deref())?
        };
        let mut conditions = vec![Condition::BitmapEq {
            column_id: crate::schema::mem_col::TENANT_ID,
            value: self.ctx.tenant_id.to_be_bytes().to_vec(),
        }];
        if let Some(rid) = repo_id {
            conditions.push(Condition::BitmapEq {
                column_id: crate::schema::mem_col::REPO_ID,
                value: rid.to_be_bytes().to_vec(),
            });
        }
        match c.as_of {
            Some(ts) => {
                conditions.push(Condition::Range {
                    column_id: crate::schema::mem_col::VALID_FROM_TS,
                    lo: i64::MIN,
                    hi: ts,
                });
                conditions.push(Condition::Range {
                    column_id: crate::schema::mem_col::VALID_TO_TS,
                    lo: ts,
                    hi: i64::MAX,
                });
            }
            None if c.unit != CountUnit::Revisions => {
                conditions.push(Condition::BitmapEq {
                    column_id: crate::schema::mem_col::STATE,
                    value: b"active".to_vec(),
                });
            }
            None => {}
        }
        if let Some(ref k) = c.kind {
            conditions.push(Condition::BitmapEq {
                column_id: crate::schema::mem_col::MEMORY_KIND,
                value: k.as_bytes().to_vec(),
            });
        }
        if let Some(ref pfx) = c.prefix {
            conditions.push(Condition::BytesPrefix {
                column_id: crate::schema::mem_col::SYMBOL_PATH,
                prefix: pfx.as_bytes().to_vec(),
            });
        }

        let rows = self.store.query_for_current_principal_at(
            crate::schema::MEMORIES_TABLE,
            &Query {
                conditions,
                limit: None,
                offset: 0,
            },
            None,
            self.ctx.read_snapshot,
        )?;

        let mut eligible: Vec<MemoryRecord> = Vec::new();
        for row in &rows {
            let Some(rec) = MemoryRecord::from_row(row) else {
                continue;
            };
            if rec.tenant_id != self.ctx.tenant_id {
                continue;
            }
            if !self.ctx.is_repo_authorized(rec.repo_id) {
                continue;
            }
            if let Some(rid) = repo_id {
                if rec.repo_id != rid {
                    continue;
                }
            }
            if let Some(ts) = c.as_of {
                if rec.valid_from_ts > ts || rec.valid_to_ts < ts {
                    continue;
                }
            } else if c.unit != CountUnit::Revisions && rec.state != "active" {
                continue;
            }
            if let Some(ref k) = c.kind {
                if rec.memory_kind != *k {
                    continue;
                }
            }
            if let Some(ref pfx) = c.prefix {
                if !rec.symbol_path.starts_with(pfx.as_str()) {
                    continue;
                }
            }
            eligible.push(rec);
        }

        let count_slice = |recs: &[&MemoryRecord]| -> usize {
            match c.unit {
                CountUnit::Memories => recs
                    .iter()
                    .map(|r| r.origin_lineage_id)
                    .collect::<HashSet<_>>()
                    .len(),
                CountUnit::Revisions | CountUnit::Chunks => recs.len(),
                CountUnit::Files => recs
                    .iter()
                    .map(|r| Self::base_file_path(&r.symbol_path))
                    .filter(|p| !p.is_empty())
                    .collect::<HashSet<_>>()
                    .len(),
                CountUnit::Entities => recs
                    .iter()
                    .map(|r| r.symbol_path.as_str())
                    .filter(|s| !s.is_empty())
                    .collect::<HashSet<_>>()
                    .len(),
            }
        };

        let all_refs: Vec<&MemoryRecord> = eligible.iter().collect();
        let total = count_slice(&all_refs);
        let mut groups = BTreeMap::new();
        let mut groups_truncated = false;
        if let Some(gb) = c.group_by {
            let mut buckets: BTreeMap<String, Vec<&MemoryRecord>> = BTreeMap::new();
            for rec in &eligible {
                let key = match gb {
                    CountGroupBy::Repo => rec.repo_id.to_string(),
                    CountGroupBy::Kind => rec.memory_kind.clone(),
                    CountGroupBy::File => Self::base_file_path(&rec.symbol_path).to_string(),
                };
                buckets.entry(key).or_default().push(rec);
            }
            if buckets.len() > MAX_COUNT_GROUPS {
                groups_truncated = true;
            }
            for (k, v) in buckets.into_iter().take(MAX_COUNT_GROUPS) {
                groups.insert(k, count_slice(&v));
            }
        }

        Ok(ProtocolOutcome::Count {
            unit: c.unit,
            total,
            groups,
            groups_truncated,
            exact: true,
            as_of_ts: c.as_of,
        })
    }

    fn exec_load(&self, op: &MemLoadOp) -> Result<ProtocolOutcome> {
        if op.ids.is_empty() || op.ids.len() > MAX_LOAD_IDS {
            return Err(MindfallError::Protocol(format!(
                "mem_load expects 1..={MAX_LOAD_IDS} unique positive IDs (got {})",
                op.ids.len()
            )));
        }
        if op.ids.iter().any(|&id| id <= 0) {
            return Err(MindfallError::Protocol(
                "mem_load requires strictly positive memory IDs".into(),
            ));
        }
        if op.mode == LoadMode::ActiveHead && op.as_of.is_some() {
            return Err(MindfallError::Protocol(
                "mem_load mode='active_head' cannot be combined with as_of".into(),
            ));
        }
        let explicit_repo = match op.repo.as_deref() {
            Some(r) => self.ctx.resolve_repo(Some(r))?,
            None => None,
        };

        // Deduplicate requested IDs preserving caller order.
        let mut req_ids = Vec::with_capacity(op.ids.len());
        let mut seen_req = HashSet::with_capacity(op.ids.len());
        for &id in &op.ids {
            if seen_req.insert(id) {
                req_ids.push(id);
            }
        }

        // Resolve semantic memory IDs via the in-memory `id_to_rowid` cache into
        // `get_memories_by_row_ids_at` (verifying `rec.id == expected_id`), falling back
        // to `get_memories_at` for any uncached or mismatched IDs. Never cast semantic IDs
        // to storage `RowId`s.
        let (cached_pairs, mut fallback_ids) = self.store.lookup_cached_row_ids(&req_ids);
        let mut fetched: HashMap<i64, MemoryRecord> = HashMap::with_capacity(req_ids.len());
        if !cached_pairs.is_empty() {
            let rids: Vec<RowId> = cached_pairs.iter().map(|&(_, rid)| rid).collect();
            let by_rid = self
                .store
                .get_memories_by_row_ids_at(&rids, self.ctx.read_snapshot)?;
            for (expected_id, _rid) in cached_pairs {
                if let Some(rec) = by_rid.get(&expected_id) {
                    if rec.id == expected_id {
                        fetched.insert(expected_id, rec.clone());
                        continue;
                    }
                }
                fallback_ids.push(expected_id);
            }
        }
        if !fallback_ids.is_empty() {
            let by_id = self
                .store
                .get_memories_at(&fallback_ids, self.ctx.read_snapshot)?;
            for (id, rec) in by_id {
                fetched.insert(id, rec);
            }
        }

        let mut hits: Vec<CitedHit> = Vec::new();
        let mut emitted_hit_ids: HashSet<i64> = HashSet::new();
        let mut missing_ids: Vec<i64> = Vec::new();

        for id in req_ids {
            let Some(rec) = fetched.get(&id) else {
                missing_ids.push(id);
                continue;
            };
            // Non-disclosing tenant + repo authorization check.
            if rec.tenant_id != self.ctx.tenant_id || !self.ctx.is_repo_authorized(rec.repo_id) {
                missing_ids.push(id);
                continue;
            }
            if let Some(rid) = explicit_repo {
                if rec.repo_id != rid {
                    missing_ids.push(id);
                    continue;
                }
            }

            let resolved = match op.mode {
                LoadMode::Exact => {
                    if let Some(ts) = op.as_of {
                        if rec.valid_from_ts > ts || rec.valid_to_ts < ts {
                            missing_ids.push(id);
                            continue;
                        }
                    } else if rec.state == "active" {
                        if rec.valid_from_ts > self.ctx.now_ns || rec.valid_to_ts < self.ctx.now_ns
                        {
                            missing_ids.push(id);
                            continue;
                        }
                    } else if rec.state == "retired" || rec.superseded_by.is_none() {
                        missing_ids.push(id);
                        continue;
                    } else {
                        // Superseded revision without `as_of`: require the lineage to still have
                        // a currently-valid authorized active head (fail closed if lineage retired).
                        let has_live_head = matches!(
                            self.store.get_active_head_for_lineage_at(
                                self.ctx.tenant_id,
                                rec.origin_lineage_id,
                                self.ctx.now_ns,
                                self.ctx.read_snapshot,
                            )?,
                            Some(ref head)
                                if head.tenant_id == self.ctx.tenant_id
                                    && self.ctx.is_repo_authorized(head.repo_id)
                                    && explicit_repo.is_none_or(|rid| head.repo_id == rid)
                                    && head.state == "active"
                                    && head.valid_from_ts <= self.ctx.now_ns
                                    && self.ctx.now_ns <= head.valid_to_ts
                        );
                        if !has_live_head {
                            missing_ids.push(id);
                            continue;
                        }
                    }
                    rec.clone()
                }
                LoadMode::ActiveHead => {
                    if rec.state == "active"
                        && rec.valid_from_ts <= self.ctx.now_ns
                        && self.ctx.now_ns <= rec.valid_to_ts
                    {
                        rec.clone()
                    } else {
                        match self.store.get_active_head_for_lineage_at(
                            self.ctx.tenant_id,
                            rec.origin_lineage_id,
                            self.ctx.now_ns,
                            self.ctx.read_snapshot,
                        )? {
                            Some(head)
                                if head.tenant_id == self.ctx.tenant_id
                                    && self.ctx.is_repo_authorized(head.repo_id)
                                    && explicit_repo.is_none_or(|rid| head.repo_id == rid)
                                    && head.state == "active"
                                    && head.valid_from_ts <= self.ctx.now_ns
                                    && self.ctx.now_ns <= head.valid_to_ts =>
                            {
                                head
                            }
                            _ => {
                                missing_ids.push(id);
                                continue;
                            }
                        }
                    }
                }
            };

            if emitted_hit_ids.insert(resolved.id) {
                hits.push(cited_from_record(&resolved, 1.0));
            }
        }

        if self.ctx.touch_stats_on_query && !hits.is_empty() {
            let hit_ids: Vec<i64> = hits.iter().map(|h| h.id).collect();
            let _ = self
                .store
                .touch_memory_stats_batch(&hit_ids, self.ctx.now_ns);
        }

        Ok(ProtocolOutcome::Load {
            mode: op.mode,
            hits,
            missing_ids,
        })
    }

    /// Execute `<mem_query>` with optional speculatively prefetched logical memory IDs.
    ///
    /// Stage 2 is strictly opt-in (`self.reranker.is_some() || !q.symbols.is_empty()`).
    /// Ordinary queries ignore `prefetched_ids` so results are invariant to prefetch timing,
    /// and `QueryMode::Exact` never merges prefetched candidates.
    pub fn execute_query_with_prefetched_ids(
        &self,
        q: &MemQueryOp,
        prefetched_ids: &[i64],
    ) -> Result<ProtocolOutcome> {
        let (outcome, _) = self.execute_query_traced_body(q, prefetched_ids, &[])?;
        Ok(outcome)
    }

    /// Execute `<mem_query>` with optional speculatively prefetched storage `RowId`s
    /// reloaded freshly via `get_memories_by_row_ids` when Stage 2 is active.
    pub fn execute_query_with_prefetched_row_ids(
        &self,
        q: &MemQueryOp,
        prefetched_row_ids: &[RowId],
    ) -> Result<ProtocolOutcome> {
        let (outcome, _) = self.execute_query_traced_body(q, &[], prefetched_row_ids)?;
        Ok(outcome)
    }

    /// Execute `<mem_query>` and return both the `ProtocolOutcome` and per-stage wall-clock
    /// timing/decision metrics (`QueryTraceMetrics`).
    pub fn execute_query_with_prefetched_row_ids_traced(
        &self,
        q: &MemQueryOp,
        prefetched_row_ids: &[RowId],
    ) -> Result<(ProtocolOutcome, QueryTraceMetrics)> {
        self.execute_query_traced_inner(q, &[], prefetched_row_ids)
    }

    fn execute_query_traced_inner(
        &self,
        q: &MemQueryOp,
        prefetched_ids: &[i64],
        prefetched_row_ids: &[RowId],
    ) -> Result<(ProtocolOutcome, QueryTraceMetrics)> {
        let (result, db_trace) = mongreldb_core::trace::QueryTrace::capture(|| {
            self.execute_query_traced_body(q, prefetched_ids, prefetched_row_ids)
        });
        let (outcome, mut trace) = result?;
        trace.hot_lookup_hit = db_trace.hot_lookup_hit;
        trace.hot_fallback_reason = db_trace.hot_fallback_reason.map(str::to_string);
        trace.rls_cache_hit = db_trace.rls_cache_hit;
        trace.rls_rows_evaluated = db_trace.rls_rows_evaluated;
        trace.authorization_ms = db_trace.authorization_nanos as f64 / 1_000_000.0;
        Ok((outcome, trace))
    }

    fn execute_query_traced_body(
        &self,
        q: &MemQueryOp,
        prefetched_ids: &[i64],
        prefetched_row_ids: &[RowId],
    ) -> Result<(ProtocolOutcome, QueryTraceMetrics)> {
        let mut trace = QueryTraceMetrics::default();
        let repo_id = self.ctx.resolve_repo(q.repo.as_deref())?;
        let limit = q.limit.unwrap_or(self.ctx.default_limit);
        let use_stage2 = self.reranker.is_some() || !q.symbols.is_empty();
        trace.stage2_used = use_stage2;
        let mut stage1_limit = if use_stage2 {
            limit.saturating_mul(6).clamp(20, 40).max(limit)
        } else {
            limit
        };
        if self.ctx.source_first_pack {
            stage1_limit = stage1_limit.max(limit.saturating_mul(3).max(24));
        }

        let sparse_text = if q.symbols.is_empty() {
            q.query.clone()
        } else {
            format!("{} {}", q.query, q.symbols.join(" "))
        };
        let sparse_query = Self::sparse_terms_for(&sparse_text);

        let sf_budget = if self.ctx.source_first_pack {
            validate_source_first_budget(
                self.ctx
                    .source_first_budget_chars
                    .unwrap_or(DEFAULT_SOURCE_FIRST_BUDGET_CHARS),
            )?
        } else {
            DEFAULT_SOURCE_FIRST_BUDGET_CHARS
        };

        let as_of_ts = if q.mode == QueryMode::AsOf {
            q.as_of
        } else {
            None
        };

        let skip_file_stubs = self.ctx.source_first_pack && q.mode != QueryMode::Exact;
        let is_eligible = |rec: &MemoryRecord| -> bool {
            if rec.tenant_id != self.ctx.tenant_id {
                return false;
            }
            if let Some(rid) = repo_id {
                if rec.repo_id != rid {
                    return false;
                }
            }
            if let Some(ts) = as_of_ts {
                if rec.valid_from_ts > ts || rec.valid_to_ts < ts {
                    return false;
                }
            } else if rec.state != "active" {
                return false;
            }
            if let Some(ref pfx) = q.prefix {
                if !rec.symbol_path.starts_with(pfx.as_str()) {
                    return false;
                }
            }
            !(skip_file_stubs && is_file_placeholder_stub(&rec.memory_kind, &rec.content))
        };

        // Strict `mode="exact"` path (P0.4): bypass dense/sparse fusion, Stage 2 reranking,
        // and speculative prefetches; discover via FmContains on the longest exact atom,
        // verify ALL extracted atoms strictly against original bytes with word boundaries,
        // and rank deterministically by `(symbol_atom_hits, total_exact_occurrences, asc id)`.
        if q.mode == QueryMode::Exact {
            let atoms = extract_exact_atoms(&q.query, &q.symbols);
            let mut cited: Vec<CitedHit> = Vec::new();
            if !atoms.is_empty() {
                let primary = atoms
                    .iter()
                    .max_by_key(|a| a.text.len())
                    .map(|a| a.text.as_str())
                    .unwrap_or("");
                let t_search = Instant::now();
                let candidates = self.store.find_exact_fm_candidates_at(
                    self.ctx.tenant_id,
                    repo_id,
                    None,
                    q.prefix.as_deref(),
                    primary,
                    self.ctx.read_snapshot,
                )?;
                trace.search_ms = t_search.elapsed().as_secs_f64() * 1000.0;
                trace.stage1_candidates = candidates.len();
                let mut ranked: Vec<(usize, usize, i64, MemoryRecord)> = Vec::new();
                for rec in candidates {
                    if !is_eligible(&rec) {
                        continue;
                    }
                    let hay = format!("{}\n{}", rec.symbol_path, rec.content);
                    if !atoms.iter().all(|a| exact_atom_matches_bytes(a, &hay)) {
                        continue;
                    }
                    let sym_hits = atoms
                        .iter()
                        .filter(|a| exact_atom_matches_bytes(a, &rec.symbol_path))
                        .count();
                    let total_occ: usize = atoms
                        .iter()
                        .map(|a| count_exact_atom_matches(a, &hay))
                        .sum();
                    ranked.push((sym_hits, total_occ, rec.id, rec));
                }
                ranked.sort_by(|a, b| {
                    b.0.cmp(&a.0)
                        .then_with(|| b.1.cmp(&a.1))
                        .then_with(|| a.2.cmp(&b.2))
                });
                cited = ranked
                    .into_iter()
                    .map(|(sym_hits, total_occ, _, rec)| {
                        let score = (sym_hits as f64) * 10.0 + (total_occ as f64);
                        cited_from_record(&rec, score)
                    })
                    .collect();
                apply_cmi_trust_ring_dominance(&mut cited);
                cited.truncate(limit);
            }
            trace.stage2_used = false;
            trace.prefetch_merged = 0;

            let low_confidence = self.ctx.remaining_memory_ops >= 1 && cited.is_empty();
            if self.ctx.expand_parent_window {
                let t_pw = Instant::now();
                let mut emitted_ids: HashSet<i64> = cited.iter().map(|h| h.id).collect();
                for hit in &mut cited {
                    let neighbors =
                        self.expand_chunk_window(hit, None, q.prefix.as_deref(), &mut emitted_ids);
                    hit.neighbors = neighbors;
                }
                trace.parent_window_ms = t_pw.elapsed().as_secs_f64() * 1000.0;
            }
            if let EvidenceFormat::MatchCentered { max_tokens } = self.ctx.evidence_format {
                let t_fmt = Instant::now();
                for hit in &mut cited {
                    hit.content = format_match_centered_excerpt(
                        &hit.content,
                        &q.query,
                        &q.symbols,
                        max_tokens,
                    );
                    for nb in &mut hit.neighbors {
                        nb.content = format_match_centered_excerpt(
                            &nb.content,
                            &q.query,
                            &q.symbols,
                            (max_tokens / 2).max(32),
                        );
                    }
                }
                trace.format_ms = t_fmt.elapsed().as_secs_f64() * 1000.0;
            }
            if self.ctx.source_first_pack {
                pack_hits_source_first(&mut cited, q.mode, low_confidence, sf_budget, limit);
            }
            if self.ctx.touch_stats_on_query {
                let t_stats = Instant::now();
                for hit in &cited {
                    self.store
                        .touch_memory_stats(hit.id, self.ctx.now_ns, None)?;
                }
                trace.stats_ms = t_stats.elapsed().as_secs_f64() * 1000.0;
            }
            return Ok((
                ProtocolOutcome::Query {
                    mode: q.mode,
                    hits: cited,
                    low_confidence,
                },
                trace,
            ));
        }

        let t_embed = Instant::now();
        let (dense_query, content_contains, rerank_exact) = match q.mode {
            QueryMode::Hybrid => {
                let dense = self.embed_text(&q.query)?;
                let rerank = dense.is_some();
                (dense, None, rerank)
            }
            QueryMode::Exact => unreachable!("handled above"),
            QueryMode::AsOf => {
                let dense = self.embed_text(&q.query)?;
                let rerank = dense.is_some();
                (dense, None, rerank)
            }
        };
        trace.embed_ms = t_embed.elapsed().as_secs_f64() * 1000.0;

        let weights =
            self.ctx
                .hybrid_search
                .resolve_weights(self.ctx.use_bm25, &q.query, &q.symbols)?;
        let bm25_query = (self.ctx.use_bm25 && weights.bm25 > 0.0 && !q.query.trim().is_empty())
            .then(|| q.query.clone());

        let mut search_req = MindfallSearch {
            tenant_id: self.ctx.tenant_id,
            repo_id,
            as_of_ts,
            symbol_prefix: q.prefix.clone(),
            use_fm_for_symbol_prefix: false,
            content_contains,
            dense_query,
            sparse_query: Some(sparse_query),
            bm25_query,
            minhash_members: None,
            rerank_exact_vector: rerank_exact,
            rerank_metric: VectorMetric::Cosine,
            rerank_weight: 1.0,
            fusion_constant: 60,
            limit: stage1_limit,
            candidate_k: self.ctx.candidate_k.max(stage1_limit),
        };

        let t_search = Instant::now();
        let mut primary_hits = self.store.search_with_records_weighted_at(
            &search_req,
            weights,
            self.ctx.read_snapshot,
        )?;
        // Adaptive CMI trust-ring flood guard (P1-2): when Stage 2 is off and any top-`limit`
        // candidate is `ExternalUntrusted`, expand Stage 1 on the same snapshot so repeated P3
        // untrusted copies cannot crowd out higher-trust evidence before dominance runs.
        if !use_stage2
            && primary_hits.iter().any(|(rec, _, _)| {
                rec.trust_ring == crate::store::MemoryTrustRing::ExternalUntrusted
            })
        {
            let expanded_limit = limit.saturating_mul(4).clamp(20, 40).max(limit);
            if expanded_limit > search_req.limit {
                search_req.limit = expanded_limit;
                search_req.candidate_k = self.ctx.candidate_k.max(expanded_limit);
                primary_hits = self.store.search_with_records_weighted_at(
                    &search_req,
                    weights,
                    self.ctx.read_snapshot,
                )?;
            }
        }
        trace.search_ms = t_search.elapsed().as_secs_f64() * 1000.0;
        trace.stage1_candidates = primary_hits.len();

        let mut seen_ids: HashSet<i64> = HashSet::with_capacity(primary_hits.len());
        let mut primary_rids: Vec<(RowId, f64)> = Vec::with_capacity(primary_hits.len());
        let mut seen_row_ids: HashSet<RowId> = HashSet::with_capacity(primary_hits.len());
        let mut pool: Vec<(MemoryRecord, f64)> = Vec::with_capacity(primary_hits.len());
        for (rec, row_id, score) in primary_hits {
            seen_row_ids.insert(row_id);
            if is_eligible(&rec) && seen_ids.insert(rec.id) {
                primary_rids.push((row_id, score));
                pool.push((rec, score));
            }
        }

        // Only merge speculatively prefetched candidates when Stage 2 is explicitly active
        // and the query is not `mode="exact"`. When extra prefetched candidates are merged,
        // revalidate the combined pool from fresh store state so concurrent supersessions
        // cannot produce mixed-snapshot duplicates or stale rows.
        let has_extra_prefetch = use_stage2
            && q.mode != QueryMode::Exact
            && (prefetched_row_ids
                .iter()
                .any(|rid| !seen_row_ids.contains(rid))
                || prefetched_ids.iter().any(|id| !seen_ids.contains(id)));
        if has_extra_prefetch {
            let t_fetch = Instant::now();
            let mut combined_rids: Vec<RowId> = primary_rids.iter().map(|(r, _)| *r).collect();
            for &rid in prefetched_row_ids {
                if !seen_row_ids.contains(&rid) {
                    combined_rids.push(rid);
                }
            }
            let fresh_by_rid = self
                .store
                .get_memories_by_row_ids_at(&combined_rids, self.ctx.read_snapshot)?;
            let extra_ids: Vec<i64> = prefetched_ids
                .iter()
                .copied()
                .filter(|id| !fresh_by_rid.contains_key(id))
                .collect();
            let fresh_by_id = if !extra_ids.is_empty() {
                self.store
                    .get_memories_at(&extra_ids, self.ctx.read_snapshot)?
            } else {
                std::collections::HashMap::new()
            };

            let mut primary_scores: std::collections::HashMap<i64, f64> =
                std::collections::HashMap::with_capacity(pool.len());
            for (rec, score) in &pool {
                primary_scores.insert(rec.id, *score);
            }
            let prev_primary_ids: HashSet<i64> = primary_scores.keys().copied().collect();

            pool.clear();
            seen_ids.clear();
            for (_, rec) in fresh_by_rid {
                if is_eligible(&rec) && seen_ids.insert(rec.id) {
                    let score = primary_scores.get(&rec.id).copied().unwrap_or(0.0);
                    if !prev_primary_ids.contains(&rec.id) {
                        trace.prefetch_merged += 1;
                    }
                    pool.push((rec, score));
                }
            }
            for pid in extra_ids {
                if let Some(rec) = fresh_by_id.get(&pid) {
                    if is_eligible(rec) && seen_ids.insert(rec.id) {
                        trace.prefetch_merged += 1;
                        pool.push((rec.clone(), 0.0));
                    }
                }
            }
            trace.row_fetch_ms = t_fetch.elapsed().as_secs_f64() * 1000.0;
        }

        let t_rerank = Instant::now();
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
        if use_stage2 {
            trace.rerank_ms = t_rerank.elapsed().as_secs_f64() * 1000.0;
        }

        // Deterministic ordering: descending score, ascending id; apply CMI trust-ring
        // dominance so ExternalUntrusted conflicts never crowd out higher-trust evidence.
        cited.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        apply_cmi_trust_ring_dominance(&mut cited);

        let sf_pool_cap = limit.saturating_mul(2).max(16);
        if self.ctx.source_first_pack {
            // Sprint 1C (hardened P0-01/P0-02/P1-01/P1-02/P1-05): group contiguous
            // same-trust-ring `#partN` / in-pool `#chunkN` code chunks as a selection &
            // budgeting unit. The winning chunk stays the primary `CitedHit` and sibling
            // constituent chunks attach as source-attributed `NeighborSpan`s preserving
            // every constituent's TRUE `id`, `symbol_path`, `valid_from_ts`, and verbatim body.
            let mut groups = self.reassemble_source_first_groups(
                cited,
                as_of_ts,
                q.prefix.as_deref(),
                sf_pool_cap,
                sf_budget,
            )?;
            groups.sort_by(|a, b| {
                b.best_score
                    .total_cmp(&a.best_score)
                    .then_with(|| a.primary_id.cmp(&b.primary_id))
            });
            apply_cmi_trust_ring_dominance_to_groups(&mut groups);
            groups.truncate(sf_pool_cap);
            cited = groups
                .into_iter()
                .map(SourceFirstGroup::into_primary_hit)
                .collect();
        } else {
            cited.truncate(limit);
        }

        // Compute 2-hop refinement signal when remaining_memory_ops >= 1 and either
        // no hits were returned, top-1 score is very low, or requested exact symbols are absent.
        let low_confidence = if self.ctx.remaining_memory_ops >= 1 {
            if cited.is_empty() {
                true
            } else {
                let top_score = cited
                    .iter()
                    .map(|h| h.score)
                    .fold(f64::NEG_INFINITY, f64::max);
                let missing_explicit_symbols = !q.symbols.is_empty()
                    && !q.symbols.iter().any(|sym| {
                        let sym_l = sym.to_ascii_lowercase();
                        cited.iter().any(|h| {
                            let (_, lower_toks) = crate::reranker::extract_boundary_tokens(
                                &format!("{} {}", h.symbol_path, h.content),
                            );
                            lower_toks.contains(&sym_l)
                                || h.neighbors.iter().any(|nb| {
                                    let (_, nb_toks) = crate::reranker::extract_boundary_tokens(
                                        &format!("{} {}", nb.symbol_path, nb.content),
                                    );
                                    nb_toks.contains(&sym_l)
                                })
                        })
                    });
                let low_stage2_score = use_stage2 && top_score <= 0.25 + 1e-9;
                missing_explicit_symbols || low_stage2_score
            }
        } else {
            false
        };

        let mut emitted_ids: HashSet<i64> = HashSet::with_capacity(cited.len() * 2);
        for h in &cited {
            emitted_ids.insert(h.id);
            for nb in &h.neighbors {
                emitted_ids.insert(nb.id);
            }
        }
        let enrich_count = cited.len().min(limit);
        if self.ctx.expand_parent_window {
            let t_pw = Instant::now();
            for hit in cited.iter_mut().take(enrich_count) {
                let neighbors =
                    self.expand_chunk_window(hit, as_of_ts, q.prefix.as_deref(), &mut emitted_ids);
                for nb in &neighbors {
                    emitted_ids.insert(nb.id);
                }
                hit.neighbors.extend(neighbors);
            }
            trace.parent_window_ms = t_pw.elapsed().as_secs_f64() * 1000.0;
        }

        if self.ctx.expand_graph_neighbors
            && q.mode != QueryMode::Exact
            && self.store.has_edges_table()
            && !cited.is_empty()
        {
            // Include both primary hits AND constituent sibling parts as graph seeds so edges
            // attached to `#part0` remain reachable when `#part1` wins retrieval (P0-02).
            let t_graph_prep = Instant::now();
            let mut seeds: Vec<(i64, f64)> = Vec::new();
            let mut expand_seed_ids: Vec<i64> = Vec::new();
            let mut summary_seed_ids: Vec<i64> = Vec::with_capacity(enrich_count);
            for h in cited.iter().take(enrich_count) {
                summary_seed_ids.push(h.id);
                let w = if h.score.is_finite() {
                    h.score.max(1e-6)
                } else {
                    1e-6
                };
                seeds.push((h.id, w));
                expand_seed_ids.push(h.id);
                for nb in &h.neighbors {
                    if is_same_symbol_constituent_neighbor(h, nb) {
                        seeds.push((nb.id, w));
                        expand_seed_ids.push(nb.id);
                    }
                }
            }
            let prep_ms = t_graph_prep.elapsed().as_secs_f64() * 1000.0;

            let t_graph_load = Instant::now();
            let (typed_graph, authorized_nodes, expand_outgoing) =
                crate::explore::AuthorizedTypedGraph::load_for_protocol_neighborhood(
                    self.store,
                    self.ctx.tenant_id,
                    repo_id,
                    self.ctx.allowed_repos.as_ref(),
                    self.ctx.now_ns,
                    as_of_ts,
                    self.ctx.read_snapshot,
                    &expand_seed_ids,
                    &summary_seed_ids,
                    2,
                )?;
            trace.graph_load_ms = t_graph_load.elapsed().as_secs_f64() * 1000.0;

            let t_graph_trav = Instant::now();
            let graph_hits = crate::retrieval::score_one_hop_from_edges(
                &seeds,
                &authorized_nodes,
                &expand_outgoing,
                16,
            );
            trace.graph_traverse_ms = prep_ms + t_graph_trav.elapsed().as_secs_f64() * 1000.0;

            let t_graph_attach = Instant::now();
            let mut attached = 0usize;
            for gh in graph_hits {
                if attached >= 4 {
                    break;
                }
                if emitted_ids.contains(&gh.memory_id) {
                    continue;
                }
                // Pre-filter using already-loaded authorized graph node metadata so
                // structural `file` stubs, unauthorized repos, and prefix mismatches
                // never incur wasted `get_memory_at` point lookups.
                if let Some((node_repo_id, node_symbol_path, node_kind)) =
                    typed_graph.node_meta(gh.memory_id)
                {
                    if node_kind == "file" || !self.ctx.is_repo_authorized(node_repo_id) {
                        continue;
                    }
                    if let Some(ref pfx) = q.prefix {
                        if !node_symbol_path.starts_with(pfx.as_str()) {
                            continue;
                        }
                    }
                }
                let Some(rec) = self
                    .store
                    .get_memory_at(gh.memory_id, self.ctx.read_snapshot)?
                else {
                    continue;
                };
                if !is_eligible(&rec) || !self.ctx.is_repo_authorized(rec.repo_id) {
                    continue;
                }
                // Skip structural 1-line `file:` placeholder stubs so the 4 graph-neighbor
                // slots attach substantive code callers/callees/siblings instead of bare paths.
                if is_file_placeholder_stub(&rec.memory_kind, &rec.content) {
                    continue;
                }
                if !emitted_ids.insert(rec.id) {
                    continue;
                }
                cited[0].neighbors.push(NeighborSpan {
                    id: rec.id,
                    symbol_path: rec.symbol_path,
                    content: rec.content,
                    valid_from_ts: rec.valid_from_ts,
                });
                attached += 1;
            }
            trace.graph_attach_ms = t_graph_attach.elapsed().as_secs_f64() * 1000.0;

            let t_graph_summary = Instant::now();
            for hit in cited.iter_mut().take(enrich_count) {
                hit.graph_summary =
                    crate::explore::summarize_hit_graph_compact_line(&typed_graph, hit.id, 2, 12);
            }
            trace.graph_summary_ms = t_graph_summary.elapsed().as_secs_f64() * 1000.0;
        }

        if let EvidenceFormat::MatchCentered { max_tokens } = self.ctx.evidence_format {
            let t_fmt = Instant::now();
            for hit in &mut cited {
                hit.content =
                    format_match_centered_excerpt(&hit.content, &q.query, &q.symbols, max_tokens);
                for nb in &mut hit.neighbors {
                    nb.content = format_match_centered_excerpt(
                        &nb.content,
                        &q.query,
                        &q.symbols,
                        (max_tokens / 2).max(32),
                    );
                }
            }
            trace.format_ms = t_fmt.elapsed().as_secs_f64() * 1000.0;
        }

        if self.ctx.source_first_pack {
            pack_hits_source_first(&mut cited, q.mode, low_confidence, sf_budget, limit);
        }

        if self.ctx.touch_stats_on_query {
            let t_stats = Instant::now();
            let mut touched: HashSet<i64> = HashSet::new();
            for hit in &cited {
                if touched.insert(hit.id) {
                    self.store
                        .touch_memory_stats(hit.id, self.ctx.now_ns, None)?;
                }
                for nb in &hit.neighbors {
                    if is_same_symbol_constituent_neighbor(hit, nb) && touched.insert(nb.id) {
                        self.store
                            .touch_memory_stats(nb.id, self.ctx.now_ns, None)?;
                    }
                }
            }
            trace.stats_ms = t_stats.elapsed().as_secs_f64() * 1000.0;
        }

        Ok((
            ProtocolOutcome::Query {
                mode: q.mode,
                hits: cited,
                low_confidence,
            },
            trace,
        ))
    }

    /// Expand a `#chunkK` or `#partK` hit by locating its `(K-1)` and `(K+1)` sibling chunks
    /// via exact scoped symbol lookup respecting `(tenant_id, repo_id, as_of_ts, prefix)`,
    /// deduplicating only actual overlapping boundary lines, and returning each neighbor with
    /// its own true source ID.
    fn expand_chunk_window(
        &self,
        hit: &CitedHit,
        as_of_ts: Option<i64>,
        prefix: Option<&str>,
        emitted_ids: &mut HashSet<i64>,
    ) -> Vec<NeighborSpan> {
        let Some((file_prefix, marker, idx_str)) = hit
            .symbol_path
            .rsplit_once("#chunk")
            .map(|(p, i)| (p, "#chunk", i))
            .or_else(|| {
                hit.symbol_path
                    .rsplit_once("#part")
                    .map(|(p, i)| (p, "#part", i))
            })
        else {
            return Vec::new();
        };
        let Ok(chunk_idx) = idx_str.parse::<usize>() else {
            return Vec::new();
        };
        let center_body: Vec<&str> = hit
            .content
            .lines()
            .skip_while(|l| l.starts_with("file:"))
            .collect();

        let mut neighbors = Vec::new();
        let mut candidates: Vec<(usize, bool)> = Vec::new();
        if let Some(prev_idx) = chunk_idx.checked_sub(1) {
            candidates.push((prev_idx, true));
        }
        if let Some(next_idx) = chunk_idx.checked_add(1) {
            candidates.push((next_idx, false));
        }

        for (nb_idx, is_prev) in candidates {
            let nb_sym = format!("{file_prefix}{marker}{nb_idx}");
            if let Some(pfx) = prefix {
                if !nb_sym.starts_with(pfx) {
                    continue;
                }
            }
            // P1-05: bounded exact-path lookup prevents prefix fanout & unbounded reads.
            let Ok(recs) = self.store.find_by_symbol_path_bounded_at(
                self.ctx.tenant_id,
                hit.repo_id,
                &nb_sym,
                as_of_ts,
                self.ctx.read_snapshot,
                16,
            ) else {
                continue;
            };
            let hit_span = parse_file_line_header(&hit.content);
            let compatible_recs: Vec<MemoryRecord> = recs
                .into_iter()
                .filter(|rec| {
                    if emitted_ids.contains(&rec.id) {
                        return false;
                    }
                    // P0-01: never mix non-code kinds, different memory kinds, or trust rings
                    // during parent-window expansion (both ordinary and source-first modes).
                    if !parts_reassembly_compatible(
                        &hit.memory_kind,
                        hit.trust_ring,
                        &rec.memory_kind,
                        rec.trust_ring,
                    ) {
                        return false;
                    }
                    if is_file_placeholder_stub(&rec.memory_kind, &rec.content) {
                        return false;
                    }
                    // P1-01/P1-02: enforce strict path match, zero-gap range continuity,
                    // and verbatim overlap content unconditionally for parent-window expansion.
                    let nb_span = parse_file_line_header(&rec.content);
                    if is_prev {
                        pieces_strictly_contiguous_ref(
                            Some(nb_idx),
                            nb_span.as_ref(),
                            &rec.content,
                            Some(chunk_idx),
                            hit_span.as_ref(),
                            &hit.content,
                        )
                    } else {
                        pieces_strictly_contiguous_ref(
                            Some(chunk_idx),
                            hit_span.as_ref(),
                            &hit.content,
                            Some(nb_idx),
                            nb_span.as_ref(),
                            &rec.content,
                        )
                    }
                })
                .collect();
            // Fail closed on ambiguous duplicate active records matching the neighbor symbol.
            if compatible_recs.len() != 1 {
                continue;
            }
            let rec = compatible_recs.into_iter().next().unwrap();
            if !emitted_ids.insert(rec.id) {
                continue;
            }
            let nb_lines: Vec<&str> = rec.content.lines().collect();
            let trimmed_lines: &[&str] = if is_prev {
                // Trim matching trailing boundary overlap against leading center lines verbatim
                // (preserving exact indentation — Codex P1-02).
                let max_ov = nb_lines.len().min(center_body.len());
                let mut overlap = 0usize;
                for k in (1..=max_ov).rev() {
                    if nb_lines[nb_lines.len() - k..]
                        .iter()
                        .zip(&center_body[..k])
                        .all(|(a, b)| a == b)
                    {
                        overlap = k;
                        break;
                    }
                }
                &nb_lines[..nb_lines.len() - overlap]
            } else {
                // Trim matching leading boundary overlap (after optional `file:` header) against
                // trailing center lines verbatim (preserving exact indentation — Codex P1-02).
                let body_start =
                    usize::from(nb_lines.first().is_some_and(|l| l.starts_with("file:")));
                let nb_body = &nb_lines[body_start..];
                let max_ov = nb_body.len().min(center_body.len());
                let mut overlap = 0usize;
                for k in (1..=max_ov).rev() {
                    if nb_body[..k]
                        .iter()
                        .zip(&center_body[center_body.len() - k..])
                        .all(|(a, b)| a == b)
                    {
                        overlap = k;
                        break;
                    }
                }
                &nb_lines[body_start + overlap..]
            };
            let body = trimmed_lines.join("\n");
            if !body.trim().is_empty() {
                neighbors.push(NeighborSpan {
                    id: rec.id,
                    symbol_path: rec.symbol_path,
                    content: body,
                    valid_from_ts: rec.valid_from_ts,
                });
            }
        }
        neighbors
    }

    /// Group contiguous sibling `#partN` chunks (via bounded seed-centered exact
    /// `find_by_symbol_path_at` probes on the same snapshot) and adjacent in-pool `#chunkN`
    /// chunks sharing `(repo_id, memory_kind == "code", identical trust_ring, base_symbol)`
    /// into source-ordered selection & budgeting groups.
    ///
    /// Preserves every constituent chunk's TRUE `id`, `symbol_path`, `valid_from_ts`,
    /// `valid_to_ts`, `trust_ring`, and original verbatim stored body (P0-01, P0-02, P1-01,
    /// P1-02, P1-05).
    fn reassemble_source_first_groups(
        &self,
        candidates: Vec<CitedHit>,
        as_of_ts: Option<i64>,
        prefix: Option<&str>,
        max_groups: usize,
        budget_chars: usize,
    ) -> Result<Vec<SourceFirstGroup>> {
        if candidates.is_empty() || max_groups == 0 {
            return Ok(Vec::new());
        }

        // Bounded collection limits in both Unicode characters and raw UTF-8 heap bytes (P1-04/P1-05).
        let max_group_chars = budget_chars.clamp(4_096, MAX_SOURCE_FIRST_BUDGET_CHARS);
        let max_group_bytes = max_group_chars.saturating_mul(4).min(1024 * 1024);

        // Cache exact `find_by_symbol_path_at` lookups keyed by `(repo_id, exact_symbol_path)`.
        let mut exact_path_cache: HashMap<(i64, String), Vec<MemoryRecord>> = HashMap::new();
        let mut consumed_ids: HashSet<i64> = HashSet::new();
        let mut out: Vec<SourceFirstGroup> = Vec::with_capacity(candidates.len().min(max_groups));

        for (idx, seed) in candidates.iter().enumerate() {
            if out.len() >= max_groups {
                break;
            }
            if !consumed_ids.insert(seed.id) {
                continue;
            }

            // P0-01: restrict automatic source reassembly strictly to `code` records.
            if seed.memory_kind != "code" {
                out.push(SourceFirstGroup::single(seed.clone()));
                continue;
            }

            let (base_sym, split_opt) = parse_symbol_part(&seed.symbol_path);
            let Some((marker, seed_part_idx)) = split_opt else {
                out.push(SourceFirstGroup::single(seed.clone()));
                continue;
            };
            let fetch_missing_from_store = marker == "#part";

            // Lightweight index of in-pool candidate positions by part index (zero content cloning).
            let mut in_pool_by_part: HashMap<usize, Vec<usize>> = HashMap::new();
            for (rel_j, other) in candidates[idx + 1..].iter().enumerate() {
                if other.repo_id != seed.repo_id || consumed_ids.contains(&other.id) {
                    continue;
                }
                if !parts_reassembly_compatible(
                    &seed.memory_kind,
                    seed.trust_ring,
                    &other.memory_kind,
                    other.trust_ring,
                ) {
                    continue;
                }
                let (ob, o_split) = parse_symbol_part(&other.symbol_path);
                if ob == base_sym {
                    if let Some((om, op_idx)) = o_split {
                        if om == marker {
                            in_pool_by_part
                                .entry(op_idx)
                                .or_default()
                                .push(idx + 1 + rel_j);
                        }
                    }
                }
            }

            // Grow symmetrically outward around `seed_part_idx` (`+1, -1, +2, -2, ...`) using
            // strictly consecutive part indices and bounded exact-path probes (P1-01, P1-05).
            let mut left_parts: Vec<CitedHit> = Vec::new();
            let mut right_parts: Vec<CitedHit> = Vec::new();
            let mut seen_group_ids: HashSet<i64> = HashSet::new();
            seen_group_ids.insert(seed.id);

            let mut left_part_idx = seed_part_idx;
            let mut right_part_idx = seed_part_idx;
            let mut left_span = parse_file_line_header(&seed.content);
            let mut right_span = left_span.clone();
            let mut can_go_left = seed_part_idx > 0;
            let mut can_go_right = true;
            let mut step_right = true;

            let mut count = 1usize;
            let mut total_chars = seed.content.chars().count();
            let mut total_bytes = seed.content.len();
            let mut best_score = seed.score;
            let mut primary_id = seed.id;

            while count < MAX_REASSEMBLED_SYMBOL_PARTS && (can_go_left || can_go_right) {
                let dir_right = (step_right && can_go_right) || !can_go_left;
                step_right = !step_right;

                let target_idx = if dir_right {
                    match right_part_idx.checked_add(1) {
                        Some(v) => v,
                        None => {
                            can_go_right = false;
                            continue;
                        }
                    }
                } else {
                    match left_part_idx.checked_sub(1) {
                        Some(v) => v,
                        None => {
                            can_go_left = false;
                            continue;
                        }
                    }
                };

                let target_sym = format!("{base_sym}{marker}{target_idx}");
                if let Some(pfx) = prefix {
                    if !target_sym.starts_with(pfx) {
                        if dir_right {
                            can_go_right = false;
                        } else {
                            can_go_left = false;
                        }
                        continue;
                    }
                }

                let (anchor_part_idx, anchor_span, anchor_content) = if dir_right {
                    let a = right_parts.last().unwrap_or(seed);
                    (right_part_idx, &right_span, a.content.as_str())
                } else {
                    let a = left_parts.last().unwrap_or(seed);
                    (left_part_idx, &left_span, a.content.as_str())
                };

                let is_contiguous_with_anchor =
                    |cand_span: &Option<(String, usize, usize)>, cand_content: &str| -> bool {
                        if dir_right {
                            pieces_strictly_contiguous_ref(
                                Some(anchor_part_idx),
                                anchor_span.as_ref(),
                                anchor_content,
                                Some(target_idx),
                                cand_span.as_ref(),
                                cand_content,
                            )
                        } else {
                            pieces_strictly_contiguous_ref(
                                Some(target_idx),
                                cand_span.as_ref(),
                                cand_content,
                                Some(anchor_part_idx),
                                anchor_span.as_ref(),
                                anchor_content,
                            )
                        }
                    };

                // 1. Check in-pool candidates at `target_idx` first (zero DB query if unambiguous match).
                type FileLineSpan = (String, usize, usize);
                let mut pool_matches: Vec<(usize, Option<FileLineSpan>)> = Vec::new();
                if let Some(pool_idxs) = in_pool_by_part.get(&target_idx) {
                    for &cand_idx in pool_idxs {
                        let cand = &candidates[cand_idx];
                        if seen_group_ids.contains(&cand.id) || consumed_ids.contains(&cand.id) {
                            continue;
                        }
                        let c_span = parse_file_line_header(&cand.content);
                        if is_contiguous_with_anchor(&c_span, &cand.content) {
                            pool_matches.push((cand_idx, c_span));
                        }
                    }
                }

                let mut chosen: Option<(CitedHit, Option<FileLineSpan>, bool)> = None;
                if pool_matches.len() == 1 {
                    let (cand_idx, c_span) = pool_matches.remove(0);
                    chosen = Some((candidates[cand_idx].clone(), c_span, true));
                } else if pool_matches.is_empty() && fetch_missing_from_store {
                    // 2. Bounded exact-path probe centered on `seed_part_idx` (Codex P1-05):
                    // uses exact BitmapEq + DB-side row cap (16) so `foo#part1` never scans
                    // `foo#part10`/`foo#part100` or unbounded duplicate rows.
                    const MAX_EXACT_SYMBOL_PROBE_ROWS: usize = 16;
                    let cache_key = (seed.repo_id, target_sym.clone());
                    if !exact_path_cache.contains_key(&cache_key) {
                        let fetched = self.store.find_by_symbol_path_bounded_at(
                            self.ctx.tenant_id,
                            seed.repo_id,
                            &target_sym,
                            as_of_ts,
                            self.ctx.read_snapshot,
                            MAX_EXACT_SYMBOL_PROBE_ROWS,
                        )?;
                        exact_path_cache.insert(cache_key.clone(), fetched);
                    }
                    if let Some(fetched) = exact_path_cache.get(&cache_key) {
                        // Scan borrowed records without cloning non-matching bodies.
                        let mut store_matches: Vec<(&MemoryRecord, Option<FileLineSpan>)> =
                            Vec::new();
                        for rec in fetched {
                            if seen_group_ids.contains(&rec.id) || consumed_ids.contains(&rec.id) {
                                continue;
                            }
                            if !parts_reassembly_compatible(
                                &seed.memory_kind,
                                seed.trust_ring,
                                &rec.memory_kind,
                                rec.trust_ring,
                            ) {
                                continue;
                            }
                            if is_file_placeholder_stub(&rec.memory_kind, &rec.content) {
                                continue;
                            }
                            let c_span = parse_file_line_header(&rec.content);
                            if is_contiguous_with_anchor(&c_span, &rec.content) {
                                store_matches.push((rec, c_span));
                            }
                        }
                        if store_matches.len() == 1 {
                            let (rec, c_span) = store_matches.remove(0);
                            // Preserve exact stored identity, revision, trust ring, and verbatim body;
                            // inherit group seed score so graph seed weighting stays balanced.
                            chosen = Some((cited_from_record(rec, seed.score), c_span, false));
                        }
                    }
                }

                let Some((cand_hit, cand_span, from_pool)) = chosen else {
                    if dir_right {
                        can_go_right = false;
                    } else {
                        can_go_left = false;
                    }
                    continue;
                };

                let cand_chars = cand_hit.content.chars().count();
                let cand_bytes = cand_hit.content.len();
                if total_chars.saturating_add(cand_chars) > max_group_chars
                    || total_bytes.saturating_add(cand_bytes) > max_group_bytes
                {
                    if dir_right {
                        can_go_right = false;
                    } else {
                        can_go_left = false;
                    }
                    continue;
                }

                seen_group_ids.insert(cand_hit.id);
                consumed_ids.insert(cand_hit.id);
                if from_pool
                    && (cand_hit.score.total_cmp(&best_score).is_gt()
                        || (cand_hit.score.total_cmp(&best_score).is_eq()
                            && cand_hit.id < primary_id))
                {
                    best_score = cand_hit.score;
                    primary_id = cand_hit.id;
                }
                total_chars += cand_chars;
                total_bytes += cand_bytes;
                count += 1;

                if dir_right {
                    right_part_idx = target_idx;
                    right_span = cand_span;
                    right_parts.push(cand_hit);
                } else {
                    left_part_idx = target_idx;
                    left_span = cand_span;
                    left_parts.push(cand_hit);
                    if left_part_idx == 0 {
                        // Part index 0 is always a declaration start boundary (P1-01).
                        can_go_left = false;
                    }
                }
            }

            left_parts.reverse();
            let mut ordered_parts = Vec::with_capacity(count);
            ordered_parts.extend(left_parts);
            ordered_parts.push(seed.clone());
            ordered_parts.extend(right_parts);

            out.push(SourceFirstGroup {
                base_symbol: base_sym.to_string(),
                trust_ring: seed.trust_ring,
                best_score,
                primary_id,
                parts: ordered_parts,
            });
        }

        Ok(out)
    }

    fn exec_write(&self, w: &MemWriteOp) -> Result<ProtocolOutcome> {
        let repo_id = self
            .ctx
            .resolve_repo(w.repo.as_deref())?
            .unwrap_or(self.ctx.default_repo_id);
        let dense_vec = self.embed_text(&w.content)?;
        let sparse_terms = Self::sparse_terms_for(&format!("{} {}", w.symbol, w.content));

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
            trust_ring: self.ctx.caller_trust_ring,
        };
        if self.ctx.dedup_on_write {
            match self
                .store
                .insert_memory_dedup_with_outbox(&input, |collision_id| {
                    let inserted_outcome = ProtocolOutcome::Write {
                        id,
                        kind: w.kind.clone(),
                        symbol: w.symbol.clone(),
                        dedup_of: None,
                        collision_hint: collision_id,
                    };
                    self.build_outbox_receipt(
                        "write",
                        serde_json::json!({
                            "id": id,
                            "repo_id": repo_id,
                            "kind": w.kind,
                            "symbol": w.symbol,
                            "content": w.content,
                        }),
                        Vec::new(),
                        &inserted_outcome,
                    )
                })? {
                crate::store::DedupWriteOutcome::Duplicate(existing) => {
                    return Ok(ProtocolOutcome::Write {
                        id: existing.id,
                        kind: existing.memory_kind,
                        symbol: existing.symbol_path,
                        dedup_of: Some(existing.id),
                        collision_hint: None,
                    });
                }
                crate::store::DedupWriteOutcome::Inserted { id, collision_id } => {
                    self.committed_mutations.fetch_add(1, Ordering::Relaxed);
                    self.flush_outbox_if_enabled()?;
                    return Ok(ProtocolOutcome::Write {
                        id,
                        kind: w.kind.clone(),
                        symbol: w.symbol.clone(),
                        dedup_of: None,
                        collision_hint: collision_id,
                    });
                }
            }
        }
        let outcome = ProtocolOutcome::Write {
            id,
            kind: w.kind.clone(),
            symbol: w.symbol.clone(),
            dedup_of: None,
            collision_hint: None,
        };
        let receipt = self.build_outbox_receipt(
            "write",
            serde_json::json!({
                "id": id,
                "repo_id": repo_id,
                "kind": w.kind,
                "symbol": w.symbol,
                "content": w.content,
            }),
            Vec::new(),
            &outcome,
        )?;
        self.store
            .insert_memory_with_outbox(&input, receipt.as_ref())?;
        self.committed_mutations.fetch_add(1, Ordering::Relaxed);
        self.flush_outbox_if_enabled()?;
        Ok(outcome)
    }

    fn resolve_authorized_active_head(&self, existing: &MemoryRecord) -> Result<Option<i64>> {
        let mut visited = HashSet::new();
        visited.insert(existing.id);
        let mut next_opt = existing.superseded_by;
        for _ in 0..64 {
            let Some(next_id) = next_opt else {
                break;
            };
            if !visited.insert(next_id) {
                break;
            }
            let Some(rec) = self.store.get_memory(next_id)? else {
                break;
            };
            // Fail closed: never leak successor IDs across tenants, unauthorized repos,
            // or even another authorized repo crossing the original record's lineage.
            if rec.tenant_id != self.ctx.tenant_id
                || rec.repo_id != existing.repo_id
                || !self.ctx.is_repo_authorized(rec.repo_id)
            {
                break;
            }
            if rec.state == "active" {
                return Ok(Some(rec.id));
            }
            if rec.state != "superseded" {
                break;
            }
            next_opt = rec.superseded_by;
        }
        Ok(None)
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

        if existing.state != "active" {
            if let Some(head_id) = self.resolve_authorized_active_head(&existing)? {
                return Err(MindfallError::Validation(format!(
                    "cannot supersede non-active memory {} (state='{}'); active head is id={head_id}; verify with <mem_query> before <mem_supersede id=\"{head_id}\">",
                    s.target_id, existing.state
                )));
            }
            return Err(MindfallError::Validation(format!(
                "cannot supersede non-active memory {} (state='{}')",
                s.target_id, existing.state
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
            trust_ring: self.ctx.caller_trust_ring,
        };
        let outcome = ProtocolOutcome::Supersede {
            old_id: s.target_id,
            new_id,
        };
        let receipt = self.build_outbox_receipt(
            "supersede",
            serde_json::json!({
                "old_id": s.target_id,
                "new_id": new_id,
                "repo_id": existing.repo_id,
                "content": s.content,
            }),
            vec![(s.target_id, existing.valid_from_ts)],
            &outcome,
        )?;
        if self.ctx.guarded_supersede {
            self.store.commit_guarded_supersede_with_outbox(
                s.target_id,
                &replacement,
                self.ctx.now_ns,
                receipt.as_ref(),
            )?;
        } else {
            self.store.supersede_memory_with_outbox(
                s.target_id,
                &replacement,
                self.ctx.now_ns,
                receipt.as_ref(),
            )?;
        }
        self.committed_mutations.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut ids) = self.committed_invalidated_ids.lock() {
            ids.push(s.target_id);
        }
        self.flush_outbox_if_enabled()?;
        Ok(outcome)
    }

    fn exec_retire(&self, r: &MemRetireOp) -> Result<ProtocolOutcome> {
        let existing = self
            .store
            .get_memory(r.target_id)?
            .ok_or(MindfallError::NotFound(r.target_id))?;

        // Fail closed on cross-tenant or unauthorized-repository retirement.
        if existing.tenant_id != self.ctx.tenant_id {
            return Err(MindfallError::Authorization(format!(
                "tenant {} cannot retire memory {} owned by tenant {}",
                self.ctx.tenant_id, r.target_id, existing.tenant_id
            )));
        }
        if !self.ctx.is_repo_authorized(existing.repo_id) {
            return Err(MindfallError::Authorization(format!(
                "repository {} is not authorized to retire memory {}",
                existing.repo_id, r.target_id
            )));
        }

        let outcome = ProtocolOutcome::Retire {
            retired_id: r.target_id,
            reason: r.reason.clone(),
        };
        let receipt = self.build_outbox_receipt(
            "retire",
            serde_json::json!({
                "retired_id": r.target_id,
                "repo_id": existing.repo_id,
                "reason": r.reason,
            }),
            vec![(r.target_id, existing.valid_from_ts)],
            &outcome,
        )?;
        self.store.retire_memory_with_trust_and_outbox(
            r.target_id,
            self.ctx.caller_trust_ring,
            self.ctx.now_ns,
            receipt.as_ref(),
        )?;
        self.committed_mutations.fetch_add(1, Ordering::Relaxed);
        self.committed_retires.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut ids) = self.committed_invalidated_ids.lock() {
            ids.push(r.target_id);
        }
        self.flush_outbox_if_enabled()?;
        Ok(outcome)
    }
}

fn cited_from_record(rec: &MemoryRecord, score: f64) -> CitedHit {
    CitedHit {
        id: rec.id,
        repo_id: rec.repo_id,
        state: rec.state.clone(),
        memory_kind: rec.memory_kind.clone(),
        symbol_path: rec.symbol_path.clone(),
        valid_from_ts: rec.valid_from_ts,
        valid_to_ts: rec.valid_to_ts,
        trust_ring: rec.trust_ring,
        score,
        content: rec.content.clone(),
        neighbors: Vec::new(),
        graph_summary: None,
    }
}

/// Extract a deterministic match-centered excerpt bounded to `max_tokens` whitespace tokens,
/// preserving complete UTF-8 boundaries, complete identifiers, and any leading `file:` header.
/// Falls back to a deterministic leading excerpt when no query/symbol term matches.
/// Conservative, code-aware model-token estimator approximating SentencePiece/BPE
/// token counts (Gemma-4 / Nemotron / Qwen). Unlike `split_whitespace().count()`,
/// this accounts for punctuation, operators, path separators, underscores, camelCase
/// boundaries, numeric literals, and newlines so Rust/JSON/hex chunks never
/// silently under-report context usage.
pub fn estimate_model_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let bytes = text.as_bytes();
    let mut tokens = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            tokens += 1;
            i += 1;
        } else if b.is_ascii_whitespace() {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if b.is_ascii_alphabetic() {
            let start = i;
            let mut prev_lower = b.is_ascii_lowercase();
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                let cur_upper = bytes[i].is_ascii_uppercase();
                if prev_lower && cur_upper {
                    break;
                }
                prev_lower = !cur_upper;
                i += 1;
            }
            let run_len = i - start;
            tokens += run_len.div_ceil(8);
        } else if b.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let run_len = i - start;
            tokens += run_len.div_ceil(3);
        } else if b < 0x80 {
            // Group short repeated punctuation (e.g. `::`, `==`, `//`, `...`) into one token.
            let ch = b;
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i] == ch && (i - start) < 4 {
                i += 1;
            }
            tokens += 1;
        } else {
            // Advance one UTF-8 scalar and count conservatively.
            let ch_len = if b & 0b1110_0000 == 0b1100_0000 {
                2
            } else if b & 0b1111_0000 == 0b1110_0000 {
                3
            } else {
                4
            };
            i = (i + ch_len).min(bytes.len());
            tokens += ch_len.div_ceil(2);
        }
    }
    tokens.max(text.len().div_ceil(4)).max(1)
}

fn estimate_hit_xml_tokens(hit: &CitedHit) -> usize {
    const HIT_ATTR_OVERHEAD: usize = 24;
    const NEIGHBOR_ATTR_OVERHEAD: usize = 16;
    const GRAPH_LINE_OVERHEAD: usize = 8;
    let mut total = HIT_ATTR_OVERHEAD + estimate_model_tokens(&hit.content);
    if let Some(ref gs) = hit.graph_summary {
        total += GRAPH_LINE_OVERHEAD + estimate_model_tokens(gs);
    }
    for nb in &hit.neighbors {
        total += NEIGHBOR_ATTR_OVERHEAD + estimate_model_tokens(&nb.content);
    }
    total
}

fn estimate_hits_xml_tokens(hits: &[CitedHit]) -> usize {
    const WRAPPER_OVERHEAD: usize = 16;
    if hits.is_empty() {
        return WRAPPER_OVERHEAD;
    }
    WRAPPER_OVERHEAD + hits.iter().map(estimate_hit_xml_tokens).sum::<usize>()
}

/// Enforce an aggregate model-token budget over retrieved `<mem_result>` hits before
/// they are registered in `EvidenceMap` and injected into the backend KV cache.
///
/// Order of shedding (deterministic, always preserves hit `#0` and valid XML):
/// 1. Drop `neighbors` from lowest-ranked hits upward (dropping hit `#0`'s neighbors last).
/// 2. Compact hit bodies via `format_match_centered_excerpt` (giving hit `#0` priority).
/// 3. Drop lowest-ranked hits from the tail down to `hits.len() == 1`.
/// 4. If hit `#0` alone still exceeds `max_evidence_tokens`, compact it tightly so XML stays valid.
pub fn budget_query_hits(
    hits: &mut Vec<CitedHit>,
    query: &str,
    symbols: &[String],
    max_evidence_tokens: usize,
) {
    if hits.is_empty() || estimate_hits_xml_tokens(hits) <= max_evidence_tokens {
        return;
    }

    // Stage 1: Shed neighbor spans from lowest-ranked hit upward.
    for idx in (0..hits.len()).rev() {
        if hits[idx].neighbors.is_empty() {
            continue;
        }
        hits[idx].neighbors.clear();
        if estimate_hits_xml_tokens(hits) <= max_evidence_tokens {
            return;
        }
    }

    // Stage 1b: Shed compact graph_summary lines from lowest-ranked hit upward before compacting bodies (P2-07).
    for idx in (0..hits.len()).rev() {
        if hits[idx].graph_summary.is_none() {
            continue;
        }
        hits[idx].graph_summary = None;
        if estimate_hits_xml_tokens(hits) <= max_evidence_tokens {
            return;
        }
    }

    const WRAPPER_OVERHEAD: usize = 16;
    const HIT_ATTR_OVERHEAD: usize = 24;
    const MIN_HIT_CONTENT_TOKENS: usize = 64;

    // Stage 2: Compact bodies proportionally within remaining budget (min 64 tokens per hit).
    let overhead = WRAPPER_OVERHEAD + hits.len() * HIT_ATTR_OVERHEAD;
    if max_evidence_tokens > overhead {
        let usable = max_evidence_tokens - overhead;
        if usable >= hits.len() * MIN_HIT_CONTENT_TOKENS {
            let base_share = usable / hits.len();
            let hit0_bonus = usable - base_share * hits.len();
            for (idx, hit) in hits.iter_mut().enumerate() {
                let target = if idx == 0 {
                    base_share + hit0_bonus
                } else {
                    base_share
                };
                if estimate_model_tokens(&hit.content) > target {
                    hit.content =
                        format_match_centered_excerpt(&hit.content, query, symbols, target);
                }
            }
            if estimate_hits_xml_tokens(hits) <= max_evidence_tokens {
                return;
            }
        }
    }

    // Stage 3: Drop lowest-ranked hits from tail while preserving hit #0.
    while hits.len() > 1 && estimate_hits_xml_tokens(hits) > max_evidence_tokens {
        hits.pop();
        let overhead = WRAPPER_OVERHEAD + hits.len() * HIT_ATTR_OVERHEAD;
        if max_evidence_tokens > overhead {
            let usable = max_evidence_tokens - overhead;
            if usable >= hits.len() * MIN_HIT_CONTENT_TOKENS {
                let base_share = usable / hits.len();
                let hit0_bonus = usable - base_share * hits.len();
                for (idx, hit) in hits.iter_mut().enumerate() {
                    let target = if idx == 0 {
                        base_share + hit0_bonus
                    } else {
                        base_share
                    };
                    if estimate_model_tokens(&hit.content) > target {
                        hit.content =
                            format_match_centered_excerpt(&hit.content, query, symbols, target);
                    }
                }
            }
        }
    }

    // Stage 4: Final tight compaction for hit #0 alone.
    if estimate_hits_xml_tokens(hits) > max_evidence_tokens {
        let hit0_budget = max_evidence_tokens
            .saturating_sub(WRAPPER_OVERHEAD + HIT_ATTR_OVERHEAD)
            .max(MIN_HIT_CONTENT_TOKENS);
        hits[0].content =
            format_match_centered_excerpt(&hits[0].content, query, symbols, hit0_budget);
    }
}

/// Returns `true` for 1-line structural `file:` placeholder stubs carrying no code body.
fn is_file_placeholder_stub(memory_kind: &str, content: &str) -> bool {
    memory_kind == "file" || (content.starts_with("file: ") && !content.contains('\n'))
}

/// Parse a `#part<N>` or `#chunk<N>` suffix from `symbol_path`, returning `(base_symbol, Some((marker, N)))`.
pub fn parse_symbol_part(symbol_path: &str) -> (&str, Option<(&str, usize)>) {
    if let Some((base, idx_str)) = symbol_path.rsplit_once("#part") {
        if !base.is_empty() && !idx_str.is_empty() && idx_str.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(idx) = idx_str.parse::<usize>() {
                return (base, Some(("#part", idx)));
            }
        }
    }
    if let Some((base, idx_str)) = symbol_path.rsplit_once("#chunk") {
        if !base.is_empty() && !idx_str.is_empty() && idx_str.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(idx) = idx_str.parse::<usize>() {
                return (base, Some(("#chunk", idx)));
            }
        }
    }
    (symbol_path, None)
}

/// Parse leading `file: <path> (lines <start>-<end>)` header from chunk content.
pub fn parse_file_line_header(content: &str) -> Option<(String, usize, usize)> {
    let first = content.lines().next()?.trim();
    let rest = first.strip_prefix("file: ")?;
    let (path, tail) = rest.rsplit_once(" (lines ")?;
    let range_str = tail.strip_suffix(')')?;
    let (s_str, e_str) = range_str.split_once('-')?;
    let start: usize = s_str.trim().parse().ok()?;
    let end: usize = e_str.trim().parse().ok()?;
    if path.trim().is_empty() || start == 0 || end < start {
        return None;
    }
    Some((path.trim().to_string(), start, end))
}

/// Selection & budgeting group for source-first retrieval packing (P0-02).
/// Retains every constituent `CitedHit` with its true `id`, `symbol_path`,
/// `valid_from_ts`, `trust_ring`, and original stored body in ascending source order.
#[derive(Debug, Clone)]
struct SourceFirstGroup {
    base_symbol: String,
    trust_ring: crate::store::MemoryTrustRing,
    best_score: f64,
    primary_id: i64,
    parts: Vec<CitedHit>,
}

impl SourceFirstGroup {
    fn single(hit: CitedHit) -> Self {
        let base_symbol = parse_symbol_part(&hit.symbol_path).0.to_string();
        Self {
            base_symbol,
            trust_ring: hit.trust_ring,
            best_score: hit.score,
            primary_id: hit.id,
            parts: vec![hit],
        }
    }

    /// Convert this group into its winning primary `CitedHit` with all other constituent
    /// parts attached as source-attributed `NeighborSpan`s preserving each constituent's
    /// TRUE `id`, `symbol_path`, `valid_from_ts`, and verbatim stored body (P0-02).
    fn into_primary_hit(self) -> CitedHit {
        let primary_pos = self
            .parts
            .iter()
            .position(|p| p.id == self.primary_id)
            .unwrap_or(0);
        let mut primary = self.parts[primary_pos].clone();
        primary.score = self.best_score;
        for (idx, part) in self.parts.into_iter().enumerate() {
            if idx == primary_pos {
                continue;
            }
            primary.neighbors.push(NeighborSpan {
                id: part.id,
                symbol_path: part.symbol_path,
                content: part.content,
                valid_from_ts: part.valid_from_ts,
            });
        }
        primary
    }
}

fn apply_cmi_trust_ring_dominance_to_groups(groups: &mut Vec<SourceFirstGroup>) {
    if groups.len() <= 1 {
        return;
    }
    let untrusted_rank = crate::store::MemoryTrustRing::ExternalUntrusted.rank();
    let mut max_rank_by_symbol: HashMap<String, i64> = HashMap::new();
    for g in groups.iter() {
        let r = g.trust_ring.rank();
        let base = g.base_symbol.trim().to_ascii_lowercase();
        if !base.is_empty() {
            max_rank_by_symbol
                .entry(base)
                .and_modify(|cur| *cur = (*cur).max(r))
                .or_insert(r);
        }
        for part in &g.parts {
            let sym = part.symbol_path.trim().to_ascii_lowercase();
            if !sym.is_empty() {
                max_rank_by_symbol
                    .entry(sym)
                    .and_modify(|cur| *cur = (*cur).max(r))
                    .or_insert(r);
            }
        }
    }
    let is_dominated = |g: &SourceFirstGroup| -> bool {
        if g.trust_ring.rank() > untrusted_rank {
            return false;
        }
        let base = g.base_symbol.trim().to_ascii_lowercase();
        if !base.is_empty()
            && max_rank_by_symbol
                .get(&base)
                .is_some_and(|&mr| mr > untrusted_rank)
        {
            return true;
        }
        g.parts.iter().any(|p| {
            let sym = p.symbol_path.trim().to_ascii_lowercase();
            !sym.is_empty()
                && max_rank_by_symbol
                    .get(&sym)
                    .is_some_and(|&mr| mr > untrusted_rank)
        })
    };
    if !groups.iter().any(is_dominated) {
        return;
    }
    let mut primary = Vec::with_capacity(groups.len());
    let mut demoted = Vec::new();
    for g in groups.drain(..) {
        if is_dominated(&g) {
            demoted.push(g);
        } else {
            primary.push(g);
        }
    }
    primary.extend(demoted);
    *groups = primary;
}

/// P0-01: automatic source reassembly is restricted strictly to `code` records with
/// identical trust rings and memory kinds.
fn parts_reassembly_compatible(
    seed_kind: &str,
    seed_ring: crate::store::MemoryTrustRing,
    other_kind: &str,
    other_ring: crate::store::MemoryTrustRing,
) -> bool {
    seed_kind == "code" && other_kind == seed_kind && other_ring == seed_ring
}

/// One constituent chunk part participating in symbol-level reassembly.
#[derive(Debug, Clone)]
pub struct SymbolPartPiece {
    pub id: i64,
    pub part_idx: Option<usize>,
    pub line_span: Option<(String, usize, usize)>,
    pub content: String,
}

fn body_lines_without_file_header(content: &str) -> Vec<&str> {
    let mut lines: Vec<&str> = content.lines().collect();
    if lines.first().is_some_and(|l| l.starts_with("file: ")) {
        lines.remove(0);
    }
    lines
}

/// Strictly verify whether `next` is the immediate valid continuation of `prev`
/// within a single declaration/chunk sequence (P1-01 & P1-02):
/// - Strictly consecutive part indices (`next_part == prev_part + 1`; a reset to 0 is a boundary).
/// - When parsed `file: <path> (lines s-e)` headers are present, both pieces must carry headers
///   with identical file paths (no fallback to numeric adjacency), zero-gap forward continuity
///   (`sb <= ea + 1`, `sb >= sa`, `eb >= ea`, advancing span), and exact verbatim line match
///   (including indentation) for any metadata-claimed overlap (`sb <= ea`).
/// - When neither piece carries a parsed line-span header, allow strictly consecutive part indices.
fn pieces_strictly_contiguous_ref(
    prev_part_idx: Option<usize>,
    prev_span: Option<&(String, usize, usize)>,
    prev_content: &str,
    next_part_idx: Option<usize>,
    next_span: Option<&(String, usize, usize)>,
    next_content: &str,
) -> bool {
    let (Some(pa), Some(pb)) = (prev_part_idx, next_part_idx) else {
        return false;
    };
    if pa.checked_add(1) != Some(pb) {
        return false;
    }
    match (prev_span, next_span) {
        (Some((path_a, sa, ea)), Some((path_b, sb, eb))) => {
            if path_a != path_b {
                return false;
            }
            if *sb > ea.saturating_add(1) || *sb < *sa || *eb < *ea {
                return false;
            }
            if *sb == *sa && *eb == *ea {
                return false;
            }
            if *sb <= *ea {
                let overlap = ea - sb + 1;
                let prev_body = body_lines_without_file_header(prev_content);
                let next_body = body_lines_without_file_header(next_content);
                if overlap > prev_body.len()
                    || overlap > next_body.len()
                    || prev_body[prev_body.len() - overlap..] != next_body[..overlap]
                {
                    return false;
                }
            }
            true
        }
        (None, None) => true,
        _ => false,
    }
}

/// Returns `true` when `nb` is a same-symbol constituent `#partN` / `#chunkN` span of `hit`
/// (matching base symbol, suffix marker, and file path when parsed headers exist).
pub fn is_same_symbol_constituent_neighbor(hit: &CitedHit, nb: &NeighborSpan) -> bool {
    let (hit_base, hit_part) = parse_symbol_part(&hit.symbol_path);
    let (nb_base, nb_part) = parse_symbol_part(&nb.symbol_path);
    let (Some((hm, hi)), Some((nm, ni))) = (hit_part, nb_part) else {
        return false;
    };
    if hit_base != nb_base || hm != nm || hi == ni {
        return false;
    }
    match (
        parse_file_line_header(&hit.content),
        parse_file_line_header(&nb.content),
    ) {
        (Some((hp, _, _)), Some((np, _, _))) => hp == np,
        _ => true,
    }
}

/// Partition `hit.neighbors` into:
/// - `before_parts`: same-symbol preceding `#partN`/`#chunkN` spans (sorted ascending by part idx)
/// - `after_parts`: same-symbol following `#partN`/`#chunkN` spans (sorted ascending by part idx)
/// - `other_neighbors`: graph neighbors & cross-symbol context spans (in existing order)
fn partition_hit_neighbors_for_source_order(
    hit: &CitedHit,
) -> (Vec<&NeighborSpan>, Vec<&NeighborSpan>, Vec<&NeighborSpan>) {
    let mut before: Vec<(usize, &NeighborSpan)> = Vec::new();
    let mut after: Vec<(usize, &NeighborSpan)> = Vec::new();
    let mut other: Vec<&NeighborSpan> = Vec::new();

    let (hit_base, hit_part) = parse_symbol_part(&hit.symbol_path);
    for nb in &hit.neighbors {
        if let (Some((hm, hi)), (nb_base, Some((nm, ni)))) =
            (hit_part, parse_symbol_part(&nb.symbol_path))
        {
            if hit_base == nb_base && hm == nm && hi != ni {
                let path_ok = match (
                    parse_file_line_header(&hit.content),
                    parse_file_line_header(&nb.content),
                ) {
                    (Some((hp, _, _)), Some((np, _, _))) => hp == np,
                    _ => true,
                };
                if path_ok {
                    if ni < hi {
                        before.push((ni, nb));
                    } else {
                        after.push((ni, nb));
                    }
                    continue;
                }
            }
        }
        other.push(nb);
    }

    before.sort_by_key(|(idx, nb)| (*idx, nb.id));
    after.sort_by_key(|(idx, nb)| (*idx, nb.id));
    (
        before.into_iter().map(|(_, nb)| nb).collect(),
        after.into_iter().map(|(_, nb)| nb).collect(),
        other,
    )
}

/// Merge an arbitrary set of constituent `#partN` / `#chunkN` pieces in line-range / part
/// order, deduplicating ONLY verified exact overlapping lines (preserving indentation) and
/// preserving all pieces verbatim whenever metadata and content disagree (P1-02).
pub fn merge_ordered_symbol_parts(pieces: &[SymbolPartPiece]) -> String {
    if pieces.is_empty() {
        return String::new();
    }
    // Lightweight index sorting (P1-05): avoid cloning all pieces before ordering.
    let mut order: Vec<usize> = (0..pieces.len()).collect();
    order.sort_by_key(|&i| {
        let p = &pieces[i];
        (
            p.line_span
                .as_ref()
                .map(|(_, s, _)| *s)
                .unwrap_or(usize::MAX),
            p.part_idx.unwrap_or(usize::MAX),
            p.id,
        )
    });
    if order.len() == 1 {
        return pieces[order[0]].content.clone();
    }

    let mut can_unify_header = pieces[order[0]].line_span.is_some();
    let mut header_path: Option<String> = None;
    let mut raw_first_file_hdr: Option<String> = None;
    let mut min_start: Option<usize> = None;
    let mut max_end: Option<usize> = None;
    let mut merged_lines: Vec<&str> = Vec::new();
    let mut had_disagreement = false;

    for (pos, &piece_idx) in order.iter().enumerate() {
        let piece = &pieces[piece_idx];
        let mut lines: Vec<&str> = piece.content.lines().collect();
        let file_hdr = if lines.first().is_some_and(|l| l.starts_with("file: ")) {
            Some(lines.remove(0))
        } else {
            None
        };
        if pos == 0 {
            if let Some(h) = file_hdr {
                raw_first_file_hdr = Some(h.to_string());
            }
            if let Some((ref path, s, e)) = piece.line_span {
                header_path = Some(path.clone());
                min_start = Some(s);
                max_end = Some(e);
            }
            merged_lines.extend(lines);
            continue;
        }

        match (header_path.as_deref(), max_end, &piece.line_span) {
            (Some(cur_path), Some(cur_end), Some((next_path, s, e))) => {
                if cur_path != next_path || *s > cur_end.saturating_add(1) {
                    // Path mismatch or line gap: preserve both pieces separately without loss.
                    had_disagreement = true;
                    can_unify_header = false;
                    break;
                }
                let skip = if *s <= cur_end {
                    let claimed = cur_end - *s + 1;
                    // P1-02: verify alleged overlap matches preceding lines EXACTLY (including indentation).
                    if claimed <= merged_lines.len()
                        && claimed <= lines.len()
                        && merged_lines[merged_lines.len() - claimed..] == lines[..claimed]
                    {
                        claimed
                    } else {
                        // Metadata and content disagree: NEVER drop non-matching lines;
                        // preserve every piece separately!
                        had_disagreement = true;
                        can_unify_header = false;
                        break;
                    }
                } else {
                    0
                };
                max_end = Some(cur_end.max(*e));
                if skip < lines.len() {
                    merged_lines.extend(&lines[skip..]);
                }
            }
            (None, None, None) => {
                // Headerless pieces: deduplicate maximal exact (NOT trimmed!) suffix-prefix line overlap.
                let max_ov = merged_lines.len().min(lines.len());
                let mut overlap = 0usize;
                for k in (1..=max_ov).rev() {
                    if merged_lines[merged_lines.len() - k..] == lines[..k] {
                        overlap = k;
                        break;
                    }
                }
                if overlap < lines.len() {
                    merged_lines.extend(&lines[overlap..]);
                }
            }
            _ => {
                had_disagreement = true;
                can_unify_header = false;
                break;
            }
        }
    }

    if had_disagreement {
        return order
            .iter()
            .map(|&i| pieces[i].content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
    }

    let body = merged_lines.join("\n");
    if can_unify_header {
        if let (Some(path), Some(s), Some(e)) = (header_path, min_start, max_end) {
            return format!("file: {path} (lines {s}-{e})\n{body}");
        }
    }
    if let Some(hdr) = raw_first_file_hdr {
        format!("{hdr}\n{body}")
    } else {
        body
    }
}

fn hit_primary_xml_overhead_chars(hit: &CitedHit, alias: Option<u32>) -> usize {
    let alias_prefix_chars = alias
        .map(|a| format!("[{a}] ").chars().count())
        .unwrap_or(0);
    let hdr = format!(
        "[mem:{} kind=\"{}\" symbol=\"{}\" repo=\"{}\" valid_from=\"{}\" state=\"{}\" trust_ring=\"{}\" score=\"{:.4}\"]\n",
        hit.id,
        xml_escape_attr(&hit.memory_kind),
        xml_escape_attr(&hit.symbol_path),
        hit.repo_id,
        hit.valid_from_ts,
        xml_escape_attr(&hit.state),
        hit.trust_ring.as_str(),
        hit.score
    );
    let ftr = format!("\n[/mem:{}]\n", hit.id);
    alias_prefix_chars + hdr.chars().count() + ftr.chars().count()
}

fn neighbor_xml_overhead_chars(
    nb: &NeighborSpan,
    parent_id: i64,
    repo_id: i64,
    alias: Option<u32>,
) -> usize {
    let alias_prefix_chars = alias
        .map(|a| format!("[{a}] ").chars().count())
        .unwrap_or(0);
    let hdr = format!(
        "[mem:{} kind=\"context\" symbol=\"{}\" repo=\"{}\" parent_of=\"{}\"]\n",
        nb.id,
        xml_escape_attr(&nb.symbol_path),
        repo_id,
        parent_id
    );
    let ftr = format!("\n[/mem:{}]\n", nb.id);
    alias_prefix_chars + hdr.chars().count() + ftr.chars().count()
}

fn query_outer_wrapper_chars(mode: QueryMode, low_confidence: bool, count: usize) -> usize {
    let open = if low_confidence {
        format!(
            "<mem_result op=\"query\" mode=\"{}\" count=\"{}\" low_confidence=\"true\" hint=\"refine query with exact symbols\">\n",
            mode.as_str(),
            count
        )
    } else {
        format!(
            "<mem_result op=\"query\" mode=\"{}\" count=\"{}\">\n",
            mode.as_str(),
            count
        )
    };
    open.chars().count() + "</mem_result>".chars().count()
}

/// Exact per-character output width produced by `sanitize_evidence_body` at UTF-8 byte index `i`.
/// Single-pass O(1) lookahead matching `sanitize_evidence_body` identically (P1-04 & P2-03).
fn sanitized_char_cost_at(bytes: &[u8], i: usize) -> usize {
    const RESERVED_TAGS: [&str; 8] = [
        "mem_query",
        "mem_load",
        "mem_count",
        "mem_write",
        "mem_supersede",
        "mem_retire",
        "mem_result",
        "mem_noop",
    ];
    match bytes[i] {
        b'<' => {
            let mut rest = &bytes[i + 1..];
            if rest.starts_with(b"/") {
                rest = &rest[1..];
            }
            if RESERVED_TAGS.iter().any(|tag| {
                rest.len() >= tag.len() && rest[..tag.len()].eq_ignore_ascii_case(tag.as_bytes())
            }) {
                return 4; // "&lt;"
            }
        }
        b'[' => {
            let rest = &bytes[i + 1..];
            if (rest.len() >= 4 && rest[..4].eq_ignore_ascii_case(b"mem:"))
                || (rest.len() >= 5 && rest[..5].eq_ignore_ascii_case(b"/mem:"))
                || (rest.len() >= 15 && rest[..15].eq_ignore_ascii_case(b"turn_provenance"))
            {
                return 5; // "&#91;"
            }
        }
        _ => {}
    }
    1
}

/// Compute `sanitize_evidence_body(text).chars().count()` in a single O(N) zero-allocation pass.
fn sanitized_char_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut total = 0usize;
    for (i, _) in text.char_indices() {
        total += sanitized_char_cost_at(bytes, i);
    }
    total
}

/// Checked percentage calculation avoiding multiplication overflow for large budgets (P2-03).
fn checked_budget_pct(avail: usize, pct: usize) -> usize {
    avail
        .checked_mul(pct)
        .map(|v| v / 100)
        .unwrap_or_else(|| (avail / 100).saturating_mul(pct))
}

/// Truncate `body` cleanly on a UTF-8 boundary in a single O(N) pass (preferring a newline
/// boundary within the final quarter of the retained prefix) so
/// `sanitize_evidence_body(&out).chars().count() <= max_chars` (P1-04 & P2-03).
fn truncate_body_to_max_sanitized_chars(body: &str, max_chars: usize) -> String {
    if max_chars == 0 || body.is_empty() {
        return String::new();
    }
    let bytes = body.as_bytes();
    let mut used = 0usize;
    let mut end = body.len();
    let mut exceeded = false;
    for (i, _) in body.char_indices() {
        let cost = sanitized_char_cost_at(bytes, i);
        if used.saturating_add(cost) > max_chars {
            end = i;
            exceeded = true;
            break;
        }
        used += cost;
    }
    if !exceeded {
        return body.to_string();
    }
    // Prefer a clean line boundary within the last 25% of the slice to avoid mid-identifier cuts.
    let min_nl_pos = (end / 4).saturating_mul(3);
    if let Some(nl) = body[..end].rfind('\n') {
        if nl >= min_nl_pos && nl > 0 {
            end = nl;
        }
    }
    let out = body[..end].trim_end();
    debug_assert!(sanitized_char_len(out) <= max_chars);
    out.to_string()
}

/// Source-first function-completeness packer (Sprint 1C, hardened for P0-02/P1-03/P1-04/P2-03).
///
/// Allocates `budget_chars` (Unicode scalar values, matching Python `len(str)`) in descending
/// symbol-group rank order prioritizing complete primary source bodies over truncated stubs
/// and graph noise:
/// 1. Treats contiguous multi-part `#partN` / `#chunkN` hits as a single selection & budgeting
///    symbol group while preserving every constituent's own `CitedHit` identity, revision
///    timestamp, trust ring, and verbatim stored body.
/// 2. Holds `graph_summary` and `neighbors` aside during primary source allocation so they
///    never displace primary source characters.
/// 3. Skips any candidate whose wrapper alone exceeds remaining budget (never overflowing).
/// 4. Admits whole symbol groups intact first, tops up capped primary groups, fills meaningful
///    residual space (`>= 256` chars), and attaches `graph_summary` / `neighbors` ONLY with
///    spare budget remaining.
///
/// Strictly guarantees `ProtocolOutcome::Query { mode, hits, low_confidence }.to_xml().chars().count() <= budget_chars`
/// whenever `budget_chars` fits the empty `<mem_result>` wrapper.
pub fn pack_hits_source_first(
    hits: &mut Vec<CitedHit>,
    mode: QueryMode,
    low_confidence: bool,
    budget_chars: usize,
    max_hits: usize,
) {
    pack_hits_source_first_with_aliases(hits, mode, low_confidence, budget_chars, max_hits, None);
}

/// Alias-aware variant of `pack_hits_source_first` accounting for `[N] ` ordinal alias prefixes
/// when `--ordinal-aliases` is enabled in `MindfallRuntime` (P1-03).
pub fn pack_hits_source_first_with_aliases(
    hits: &mut Vec<CitedHit>,
    mode: QueryMode,
    low_confidence: bool,
    budget_chars: usize,
    max_hits: usize,
    id_to_alias: Option<&HashMap<i64, u32>>,
) {
    if hits.is_empty() || max_hits == 0 {
        hits.clear();
        return;
    }

    let empty_outer = query_outer_wrapper_chars(mode, low_confidence, 0);
    if budget_chars < empty_outer {
        hits.clear();
        return;
    }
    let single_outer = query_outer_wrapper_chars(mode, low_confidence, 1);
    if budget_chars <= single_outer {
        hits.clear();
        return;
    }

    let n = hits.len();
    let max_count = n.min(max_hits);
    let reserve_outer = query_outer_wrapper_chars(mode, low_confidence, max_count);
    let outer = if reserve_outer < budget_chars {
        reserve_outer
    } else {
        single_outer
    };
    let avail = budget_chars.saturating_sub(outer);

    // Separate primary source constituent `#partN`/`#chunkN` spans (budgeted TOGETHER with
    // the primary hit in Passes 1-3) from graph summaries and graph/context neighbors (held
    // aside for Pass 4 so graph noise never displaces primary source code).
    let saved_graphs: Vec<Option<String>> =
        hits.iter_mut().map(|h| h.graph_summary.take()).collect();
    let mut constituent_parts: Vec<Vec<NeighborSpan>> = Vec::with_capacity(n);
    let mut saved_context_neighbors: Vec<Vec<NeighborSpan>> = Vec::with_capacity(n);
    for hit in hits.iter_mut() {
        let all_nbs = std::mem::take(&mut hit.neighbors);
        let mut parts = Vec::new();
        let mut ctx_nbs = Vec::new();
        for nb in all_nbs {
            if is_same_symbol_constituent_neighbor(hit, &nb) {
                parts.push(nb);
            } else {
                ctx_nbs.push(nb);
            }
        }
        constituent_parts.push(parts);
        saved_context_neighbors.push(ctx_nbs);
    }

    let overheads: Vec<usize> = hits
        .iter()
        .map(|h| hit_primary_xml_overhead_chars(h, id_to_alias.and_then(|m| m.get(&h.id).copied())))
        .collect();
    let full_lens: Vec<usize> = hits
        .iter()
        .map(|h| sanitized_char_len(&h.content))
        .collect();
    let part_costs: Vec<Vec<(usize, usize)>> = hits
        .iter()
        .enumerate()
        .map(|(i, h)| {
            constituent_parts[i]
                .iter()
                .map(|nb| {
                    let w = neighbor_xml_overhead_chars(
                        nb,
                        h.id,
                        h.repo_id,
                        id_to_alias.and_then(|m| m.get(&nb.id).copied()),
                    );
                    let l = sanitized_char_len(&nb.content);
                    (w, l)
                })
                .collect()
        })
        .collect();

    // Order constituent parts outward from the primary hit's part index so partial admission
    // under tight budgets always retains immediate neighbors around the winning part first.
    let outward_part_order = |i: usize| -> Vec<usize> {
        let hit_idx = parse_symbol_part(&hits[i].symbol_path)
            .1
            .map(|(_, k)| k)
            .unwrap_or(0);
        let mut idxs: Vec<(usize, usize, usize)> = constituent_parts[i]
            .iter()
            .enumerate()
            .map(|(p_pos, nb)| {
                let nb_idx = parse_symbol_part(&nb.symbol_path)
                    .1
                    .map(|(_, k)| k)
                    .unwrap_or(usize::MAX);
                (nb_idx.abs_diff(hit_idx), nb_idx, p_pos)
            })
            .collect();
        idxs.sort_by_key(|&(dist, nb_idx, p_pos)| (dist, nb_idx, p_pos));
        idxs.into_iter().map(|(_, _, p_pos)| p_pos).collect()
    };

    const MIN_PARTIAL_BODY_CHARS: usize = 256;
    let mut rem = avail;
    // `(orig_hit_idx, primary_body_alloc, Vec<(part_pos, part_body_alloc)>)`
    type SelectedSourceEntry = (usize, usize, Vec<(usize, usize)>);
    let mut selected: Vec<SelectedSourceEntry> = Vec::with_capacity(max_count);
    let mut deferred: Vec<usize> = Vec::new();

    // Pass 1: Whole-function (primary + all constituent parts) source-first admission in rank order.
    for i in 0..n {
        if selected.len() >= max_count {
            break;
        }
        let wrap = overheads[i];
        // P1-03: skip candidates whose primary wrapper alone exceeds remaining budget.
        if wrap > rem {
            continue;
        }
        let cap = if n == 1 {
            avail
        } else if i == 0 {
            avail.min(2_400.max(checked_budget_pct(avail, 60)))
        } else if i == 1 {
            avail.min(2_000.max(checked_budget_pct(avail, 45)))
        } else {
            avail.min(1_800.max(checked_budget_pct(avail, 35)))
        };

        let parts_wrap: usize = part_costs[i]
            .iter()
            .map(|(w, _)| *w)
            .fold(0usize, usize::saturating_add);
        let parts_body: usize = part_costs[i]
            .iter()
            .map(|(_, l)| *l)
            .fold(0usize, usize::saturating_add);
        let unit_body = full_lens[i].saturating_add(parts_body);
        let unit_total = wrap.saturating_add(parts_wrap).saturating_add(unit_body);

        if unit_body <= cap && unit_total <= rem {
            let admitted_parts: Vec<(usize, usize)> = part_costs[i]
                .iter()
                .enumerate()
                .map(|(p_pos, (_, l))| (p_pos, *l))
                .collect();
            selected.push((i, full_lens[i], admitted_parts));
            rem -= unit_total;
            continue;
        }

        if constituent_parts[i].is_empty() {
            let target = full_lens[i].min(cap);
            if wrap.saturating_add(target) <= rem {
                selected.push((i, target, Vec::new()));
                rem -= wrap + target;
            } else if selected.is_empty() {
                let take = rem - wrap;
                if take > 0 || full_lens[i] == 0 {
                    selected.push((i, take, Vec::new()));
                    rem = 0;
                    break;
                }
            } else {
                deferred.push(i);
            }
            continue;
        }

        // Multi-part symbol larger than `(cap, rem)`:
        if selected.is_empty() {
            // Admit primary hit (within cap/rem) plus immediate constituent parts outward.
            let prim_usable = (rem - wrap).min(cap);
            let prim_take = full_lens[i].min(prim_usable);
            if prim_take > 0 || full_lens[i] == 0 {
                rem -= wrap + prim_take;
                let mut body_rem = cap.saturating_sub(prim_take);
                let mut admitted_parts = Vec::new();
                for p_pos in outward_part_order(i) {
                    let (pw, pl) = part_costs[i][p_pos];
                    if pw > rem || body_rem == 0 {
                        continue;
                    }
                    let usable = (rem - pw).min(body_rem);
                    if usable >= pl {
                        admitted_parts.push((p_pos, pl));
                        rem -= pw + pl;
                        body_rem = body_rem.saturating_sub(pl);
                    } else if usable >= MIN_PARTIAL_BODY_CHARS {
                        admitted_parts.push((p_pos, usable));
                        rem -= pw + usable;
                        break;
                    }
                }
                admitted_parts.sort_by_key(|(p_pos, _)| *p_pos);
                selected.push((i, prim_take, admitted_parts));
            }
        } else {
            deferred.push(i);
        }
    }

    // Pass 2: Top up any capped primary hit and admit omitted constituent sibling parts if spare budget exists.
    if rem > 0 {
        for (orig_i, prim_alloc, admitted_parts) in &mut selected {
            let need = full_lens[*orig_i].saturating_sub(*prim_alloc);
            if need > 0 && rem > 0 {
                let give = need.min(rem);
                *prim_alloc += give;
                rem -= give;
            }
            for (p_pos, p_alloc) in admitted_parts.iter_mut() {
                let p_need = part_costs[*orig_i][*p_pos].1.saturating_sub(*p_alloc);
                if p_need > 0 && rem > 0 {
                    let give = p_need.min(rem);
                    *p_alloc += give;
                    rem -= give;
                }
            }
            if admitted_parts.len() < constituent_parts[*orig_i].len() && rem > 0 {
                let seen_p: HashSet<usize> = admitted_parts.iter().map(|(p, _)| *p).collect();
                let mut added = false;
                for p_pos in outward_part_order(*orig_i) {
                    if seen_p.contains(&p_pos) {
                        continue;
                    }
                    let (pw, pl) = part_costs[*orig_i][p_pos];
                    if pw > rem {
                        continue;
                    }
                    let usable = rem - pw;
                    if usable >= pl {
                        admitted_parts.push((p_pos, pl));
                        rem -= pw + pl;
                        added = true;
                    } else if usable >= MIN_PARTIAL_BODY_CHARS {
                        admitted_parts.push((p_pos, usable));
                        rem -= pw + usable;
                        added = true;
                        break;
                    }
                }
                if added {
                    admitted_parts.sort_by_key(|(p_pos, _)| *p_pos);
                }
            }
        }
    }

    // Pass 3: Use meaningful residual budget (>= 256 chars body) for highest-ranked deferred hits.
    if rem > 0 && selected.len() < max_count {
        for orig_i in deferred {
            if selected.len() >= max_count {
                break;
            }
            let wrap = overheads[orig_i];
            if wrap > rem {
                continue;
            }
            let usable = rem - wrap;
            let full = full_lens[orig_i];
            if usable >= full || usable >= MIN_PARTIAL_BODY_CHARS {
                let take = full.min(usable);
                rem -= wrap + take;
                let mut admitted_parts = Vec::new();
                for p_pos in outward_part_order(orig_i) {
                    let (pw, pl) = part_costs[orig_i][p_pos];
                    if pw <= rem && rem - pw >= pl {
                        admitted_parts.push((p_pos, pl));
                        rem -= pw + pl;
                    }
                }
                admitted_parts.sort_by_key(|(p_pos, _)| *p_pos);
                selected.push((orig_i, take, admitted_parts));
            }
        }
    }

    // Restore original rank order (descending score) before applying truncations and `--pack-order`.
    selected.sort_by_key(|(orig_i, _, _)| *orig_i);

    let mut final_hits: Vec<CitedHit> = Vec::with_capacity(selected.len());
    let mut final_orig_indices: Vec<usize> = Vec::with_capacity(selected.len());
    for (orig_i, prim_alloc, admitted_parts) in selected {
        let mut hit = hits[orig_i].clone();
        if prim_alloc < full_lens[orig_i] {
            hit.content = truncate_body_to_max_sanitized_chars(&hit.content, prim_alloc);
        }
        for (p_pos, p_alloc) in admitted_parts {
            let mut nb = constituent_parts[orig_i][p_pos].clone();
            if p_alloc < part_costs[orig_i][p_pos].1 {
                nb.content = truncate_body_to_max_sanitized_chars(&nb.content, p_alloc);
            }
            hit.neighbors.push(nb);
        }
        final_hits.push(hit);
        final_orig_indices.push(orig_i);
    }

    let measure_xml_chars = |cur_hits: &[CitedHit]| -> usize {
        let out = ProtocolOutcome::Query {
            mode,
            hits: cur_hits.to_vec(),
            low_confidence,
        };
        match id_to_alias {
            Some(map) => out.to_xml_with_aliases(map).chars().count(),
            None => out.to_xml().chars().count(),
        }
    };

    // Pass 4: Attach graph summaries and graph/context neighbors ONLY if exact spare Unicode chars remain.
    let current_chars = measure_xml_chars(&final_hits);
    let mut exact_rem = budget_chars.saturating_sub(current_chars);

    if exact_rem > 0 {
        for (pos, &orig_i) in final_orig_indices.iter().enumerate() {
            if let Some(ref gs) = saved_graphs[orig_i] {
                let gs_cost = "graph: ".len() + sanitized_char_len(gs) + 1;
                if gs_cost <= exact_rem {
                    final_hits[pos].graph_summary = Some(gs.clone());
                    exact_rem -= gs_cost;
                }
            }
        }
    }

    const MIN_NEIGHBOR_BODY_CHARS: usize = 160;
    if exact_rem > 0 {
        for (pos, &orig_i) in final_orig_indices.iter().enumerate() {
            let parent_id = final_hits[pos].id;
            let repo_id = final_hits[pos].repo_id;
            for nb in &saved_context_neighbors[orig_i] {
                let nb_wrap = neighbor_xml_overhead_chars(
                    nb,
                    parent_id,
                    repo_id,
                    id_to_alias.and_then(|m| m.get(&nb.id).copied()),
                );
                if exact_rem <= nb_wrap {
                    continue;
                }
                let nb_full = sanitized_char_len(&nb.content);
                if nb_wrap + nb_full <= exact_rem {
                    final_hits[pos].neighbors.push(nb.clone());
                    exact_rem -= nb_wrap + nb_full;
                } else if exact_rem - nb_wrap >= MIN_NEIGHBOR_BODY_CHARS {
                    let mut trimmed = nb.clone();
                    trimmed.content =
                        truncate_body_to_max_sanitized_chars(&nb.content, exact_rem - nb_wrap);
                    let actual = sanitized_char_len(&trimmed.content);
                    if actual >= MIN_NEIGHBOR_BODY_CHARS && nb_wrap + actual <= exact_rem {
                        final_hits[pos].neighbors.push(trimmed);
                        exact_rem -= nb_wrap + actual;
                    }
                }
            }
        }
    }

    // Final hard safety invariant (P1-03 & P1-04): ensure serialized XML never exceeds
    // `budget_chars` Unicode characters, dropping any hit whose wrapper alone overflows.
    while !final_hits.is_empty() {
        let xml_chars = measure_xml_chars(&final_hits);
        if xml_chars <= budget_chars {
            break;
        }
        let overflow = xml_chars - budget_chars;
        let hit_count = final_hits.len();
        let mut pop_last = false;
        if let Some(last) = final_hits.last_mut() {
            // Shed non-constituent context/graph neighbors first before touching primary source.
            if let Some(ctx_pos) = last
                .neighbors
                .iter()
                .rposition(|nb| !is_same_symbol_constituent_neighbor(last, nb))
            {
                last.neighbors.remove(ctx_pos);
                continue;
            }
            if last.graph_summary.is_some() {
                last.graph_summary = None;
                continue;
            }
            if !last.neighbors.is_empty() {
                last.neighbors.pop();
                continue;
            }
            let cur_body = sanitized_char_len(&last.content);
            if hit_count > 1 && cur_body <= overflow.saturating_add(64) {
                pop_last = true;
            } else if cur_body < overflow {
                // Even emptying the body cannot fit this hit's wrapper -> pop it cleanly.
                pop_last = true;
            } else {
                let target = cur_body - overflow;
                let truncated = truncate_body_to_max_sanitized_chars(&last.content, target);
                if truncated == last.content {
                    pop_last = true;
                } else {
                    last.content = truncated;
                }
            }
        }
        if pop_last {
            final_hits.pop();
        }
    }

    *hits = final_hits;
}

fn is_excerpt_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "the"
            | "and"
            | "for"
            | "with"
            | "from"
            | "that"
            | "this"
            | "what"
            | "does"
            | "into"
            | "have"
            | "been"
            | "were"
            | "when"
            | "your"
            | "are"
            | "not"
            | "but"
            | "can"
            | "use"
            | "how"
            | "was"
            | "has"
            | "had"
            | "its"
            | "our"
            | "out"
            | "per"
            | "may"
            | "you"
            | "who"
            | "why"
            | "which"
            | "where"
            | "about"
            | "doesnt"
            | "using"
    )
}

fn excerpt_needle_weight(needle: &str) -> usize {
    if is_excerpt_stopword(needle) {
        return 0;
    }
    if needle.contains('_')
        || needle.contains("::")
        || needle.contains('/')
        || needle.contains('.')
        || needle.bytes().any(|b| b.is_ascii_digit())
    {
        return 4;
    }
    if needle.len() >= 8 {
        return 3;
    }
    if needle.len() >= 5 {
        return 2;
    }
    1
}

fn trim_str_to_model_tokens(text: &str, max_tokens: usize, focus_needles: &[String]) -> String {
    if max_tokens == 0 || text.is_empty() {
        return String::new();
    }
    if estimate_model_tokens(text) <= max_tokens {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return String::new();
    }
    let center_char = focus_needles.iter().find_map(|n| {
        let lower = text.to_ascii_lowercase();
        lower
            .find(n)
            .map(|pos| text[..pos].chars().count() + n.len() / 2)
    });
    let mut cap = chars.len().min(max_tokens.saturating_mul(4).max(1));
    while cap > 0 {
        let (start_c, end_c) = if let Some(center) = center_char {
            let start = center
                .saturating_sub(cap / 2)
                .min(chars.len().saturating_sub(cap));
            (start, (start + cap).min(chars.len()))
        } else {
            (0, cap.min(chars.len()))
        };
        let cand: String = chars[start_c..end_c].iter().collect();
        if estimate_model_tokens(&cand) <= max_tokens {
            return cand;
        }
        let next_cap = if cap > 16 { cap * 3 / 4 } else { cap - 1 };
        cap = next_cap.min(cap - 1);
    }
    String::new()
}

pub fn format_match_centered_excerpt(
    content: &str,
    query: &str,
    symbols: &[String],
    max_tokens: usize,
) -> String {
    if max_tokens == 0 || content.is_empty() {
        return String::new();
    }

    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return String::new();
    }

    let mut header_line: Option<&str> = None;
    let body_start_idx = if lines[0].starts_with("file:") {
        header_line = Some(lines[0]);
        1
    } else {
        0
    };

    let body_lines = &lines[body_start_idx..];
    let header_tokens = header_line.map(estimate_model_tokens).unwrap_or(0);
    if header_tokens >= max_tokens {
        return match header_line {
            Some(h) => trim_str_to_model_tokens(h, max_tokens, &[]),
            None => String::new(),
        };
    }
    let body_budget = max_tokens - header_tokens;

    // Conservative model-token counts per body line.
    let line_tok_counts: Vec<usize> = body_lines
        .iter()
        .map(|l| estimate_model_tokens(l).max(1))
        .collect();
    let total_body_toks: usize = line_tok_counts.iter().sum();
    if total_body_toks <= body_budget && estimate_model_tokens(content) <= max_tokens {
        return content.to_string();
    }

    // Collect lowercase query + explicit symbol terms for specificity-weighted line scoring.
    let (_, mut needles) = crate::reranker::extract_boundary_tokens(query);
    for s in symbols {
        needles.insert(s.to_ascii_lowercase());
    }
    needles.retain(|t| t.len() >= 2);
    let mut weighted_needles: Vec<(String, usize)> = needles
        .iter()
        .map(|n| {
            let mut w = excerpt_needle_weight(n);
            if symbols.iter().any(|s| s.eq_ignore_ascii_case(n)) {
                w = w.max(4);
            }
            (n.clone(), w)
        })
        .collect();
    weighted_needles.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let focus_needles: Vec<String> = weighted_needles
        .iter()
        .filter(|(_, w)| *w > 0)
        .map(|(n, _)| n.clone())
        .collect();

    // Find best matching line by rarity-weighted score (tie-break: unique hits, then earliest line).
    let mut best_line_idx: Option<usize> = None;
    let mut best_score = 0usize;
    let mut best_hits = 0usize;
    for (idx, line) in body_lines.iter().enumerate() {
        let (_, line_toks) = crate::reranker::extract_boundary_tokens(line);
        let mut score = 0usize;
        let mut hits = 0usize;
        for (n, w) in &weighted_needles {
            if line_toks.contains(n) {
                hits += 1;
                score += *w;
            }
        }
        if score > best_score || (score == best_score && score == 0 && hits > best_hits) {
            best_score = score;
            best_hits = hits;
            best_line_idx = Some(idx);
        }
    }

    let mut out_lines: Vec<String> = Vec::new();
    if let Some(h) = header_line {
        out_lines.push(h.to_string());
    }

    let (start_line, end_line) = if let Some(center) = best_line_idx {
        let mut lo = center;
        let mut hi = center;
        let mut used = line_tok_counts[center];
        while used < body_budget {
            let can_left = lo > 0 && used + line_tok_counts[lo - 1] <= body_budget;
            let can_right =
                hi + 1 < body_lines.len() && used + line_tok_counts[hi + 1] <= body_budget;
            if !can_left && !can_right {
                break;
            }
            if can_left {
                lo -= 1;
                used += line_tok_counts[lo];
            }
            if can_right && used + line_tok_counts[hi + 1] <= body_budget {
                hi += 1;
                used += line_tok_counts[hi];
            }
        }
        (lo, hi)
    } else {
        // Deterministic leading excerpt fallback when no term matches.
        let mut hi = 0usize;
        let mut used = 0usize;
        for (idx, &cnt) in line_tok_counts.iter().enumerate() {
            if idx > 0 && used + cnt > body_budget {
                break;
            }
            used += cnt;
            hi = idx;
        }
        (0, hi)
    };

    let ellipsis_toks = estimate_model_tokens("...");
    let reserve_lead = if start_line > 0 { ellipsis_toks } else { 0 };
    let reserve_trail = if end_line + 1 < body_lines.len() {
        ellipsis_toks
    } else {
        0
    };
    let mut remaining = body_budget.saturating_sub(reserve_lead + reserve_trail);
    if start_line > 0 && remaining > 0 {
        out_lines.push("...".to_string());
    }
    for line in &body_lines[start_line..=end_line] {
        let line_toks = estimate_model_tokens(line).max(1);
        if line_toks <= remaining {
            out_lines.push((*line).to_string());
            remaining = remaining.saturating_sub(line_toks);
        } else {
            // Center oversized line around the highest-specificity matched needle,
            // then strictly enforce `estimate_model_tokens(snippet) <= remaining`.
            let words: Vec<&str> = line.split_whitespace().collect();
            if words.is_empty() || remaining == 0 {
                break;
            }
            let take = remaining.max(1).min(words.len());
            let match_idx = focus_needles
                .iter()
                .find_map(|n| {
                    words.iter().position(|w| {
                        let (_, toks) = crate::reranker::extract_boundary_tokens(w);
                        toks.contains(n)
                    })
                })
                .or_else(|| {
                    words.iter().position(|w| {
                        let (_, toks) = crate::reranker::extract_boundary_tokens(w);
                        needles.iter().any(|n| toks.contains(n))
                    })
                });
            let start_w = match match_idx {
                Some(idx) => idx
                    .saturating_sub(take / 2)
                    .min(words.len().saturating_sub(take)),
                None => 0,
            };
            let end_w = (start_w + take).min(words.len());
            let prefix = if start_w > 0 { "... " } else { "" };
            let suffix = if end_w < words.len() { " ..." } else { "" };
            let mut snippet = format!("{prefix}{}{suffix}", words[start_w..end_w].join(" "));
            if estimate_model_tokens(&snippet) > remaining {
                snippet = trim_str_to_model_tokens(line, remaining, &focus_needles);
            }
            if !snippet.is_empty() {
                out_lines.push(snippet);
            }
            break;
        }
    }
    if end_line + 1 < body_lines.len() && reserve_trail > 0 && remaining > 0 {
        out_lines.push("...".to_string());
    }

    let mut out = out_lines.join("\n");
    // Hard invariant: never exceed `max_tokens` even with dense code/LaTeX or newline tokens.
    if estimate_model_tokens(&out) > max_tokens {
        out = trim_str_to_model_tokens(&out, max_tokens, &focus_needles);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use tempfile::tempdir;

    #[test]
    fn resolve_authorized_active_head_refuses_cross_repo_link_even_if_both_repos_authorized() {
        let dir = tempdir().unwrap();
        let store = MindfallStore::create(dir.path(), 8).unwrap();
        let id_repo1 = store.next_memory_id();
        let id_repo2 = store.next_memory_id();
        store
            .insert_memory(&MemoryInput {
                id: id_repo2,
                tenant_id: 1,
                repo_id: 2,
                state: "active".into(),
                memory_kind: "note".into(),
                origin_lineage_id: 2,
                symbol_path: "other".into(),
                content: "repo2 head".into(),
                dense_vec: None,
                sparse_terms: vec![(1, 1.0)],
                valid_from_ts: 20,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 20,
                superseded_by: None,
                trust_ring: Default::default(),
            })
            .unwrap();
        let mut ctx = ProtocolContext {
            tenant_id: 1,
            default_repo_id: 1,
            allowed_repos: Some(HashSet::from([1, 2])),
            now_ns: 30,
            ..ProtocolContext::default()
        };
        ctx.allowed_repos = Some(HashSet::from([1, 2]));
        let exec = ProtocolExecutor::new(&store, None, ctx);
        let stale_repo1 = MemoryRecord {
            id: id_repo1,
            tenant_id: 1,
            repo_id: 1,
            state: "superseded".into(),
            memory_kind: "note".into(),
            origin_lineage_id: 1,
            symbol_path: "p".into(),
            content: "old".into(),
            valid_from_ts: 10,
            valid_to_ts: 19,
            ingested_at: 10,
            superseded_by: Some(id_repo2),
            trust_ring: Default::default(),
        };
        assert_eq!(
            exec.resolve_authorized_active_head(&stale_repo1).unwrap(),
            None,
            "cross-repo successor must NOT be hinted even when both repos are authorized"
        );
    }

    #[test]
    fn match_centered_excerpt_enforces_hard_token_cap_on_dense_code_and_prefers_rare_symbol() {
        // Dense LaTeX / Rust line (< 4 bytes/token) must never exceed max_tokens.
        let dense_latex = "x_{i,j}::f<T>(a[k],b[m])+".repeat(40);
        let excerpt = format_match_centered_excerpt(&dense_latex, "f", &[], 32);
        let est = estimate_model_tokens(&excerpt);
        assert!(est <= 32, "expected <= 32 tokens for dense line, got {est}");
        assert!(!excerpt.is_empty());

        // Single line containing rare identifier beats earlier line matching 3 common stopwords.
        let pad = "filler padding line with extra text here\n".repeat(12);
        let doc = format!(
            "file: src/train.rs\nthe and for with from that\n{pad}pub const symbol_loss_weight: f32 = 2.5;\n{pad}"
        );
        let focused =
            format_match_centered_excerpt(&doc, "what is the symbol_loss_weight for that", &[], 48);
        assert!(
            focused.contains("symbol_loss_weight"),
            "expected rare symbol line to win, got: {focused}"
        );
        assert!(
            estimate_model_tokens(&focused) <= 48,
            "expected <= 48 tokens, got {}",
            estimate_model_tokens(&focused)
        );
    }

    #[test]
    fn hit_pack_order_matches_python_p57_exact_permutations() {
        assert_eq!(
            pack_order_indices(0, HitPackOrder::UShape),
            Vec::<usize>::new()
        );
        assert_eq!(pack_order_indices(1, HitPackOrder::UShape), vec![0]);
        assert_eq!(pack_order_indices(2, HitPackOrder::UShape), vec![1, 0]);
        assert_eq!(pack_order_indices(3, HitPackOrder::UShape), vec![1, 2, 0]);
        assert_eq!(
            pack_order_indices(5, HitPackOrder::UShape),
            vec![1, 3, 4, 2, 0]
        );
        assert_eq!(
            pack_order_indices(8, HitPackOrder::UShape),
            vec![1, 3, 5, 7, 6, 4, 2, 0]
        );

        assert_eq!(
            pack_order_indices(4, HitPackOrder::Forward),
            vec![0, 1, 2, 3]
        );
        assert_eq!(HitPackOrder::UShape.as_str(), "u_shape");
        assert_eq!(
            HitPackOrder::parse_str("auto_syntax").unwrap(),
            HitPackOrder::AutoSyntax
        );
        assert!(HitPackOrder::parse_str("boundary_last").is_err());
        assert!(HitPackOrder::parse_str("u_shape_r0_first").is_err());
        assert!(HitPackOrder::parse_str("u_shape_sandwich").is_err());

        let items = vec!["r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"];
        assert_eq!(
            reorder_hits(&items, HitPackOrder::UShape),
            vec!["r1", "r3", "r5", "r7", "r6", "r4", "r2", "r0"]
        );

        let sample_hits: Vec<CitedHit> = (0..4)
            .map(|i| CitedHit {
                id: 10 + i,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "note".into(),
                symbol_path: format!("s{i}"),
                valid_from_ts: i,
                valid_to_ts: 0,
                trust_ring: crate::store::MemoryTrustRing::AssistantDerived,
                score: 1.0 - (i as f64) * 0.1,
                content: format!("hit {i}"),
                neighbors: vec![],
                graph_summary: None,
            })
            .collect();
        let routed_prose = reorder_cited_hits_for_presentation(
            &sample_hits,
            HitPackOrder::AutoSyntax,
            "plain query",
        );
        assert_eq!(
            routed_prose.iter().map(|h| h.id).collect::<Vec<_>>(),
            vec![11, 13, 12, 10]
        );
        let routed_code = reorder_cited_hits_for_presentation(
            &sample_hits,
            HitPackOrder::AutoSyntax,
            "Why does parse_args panic in src/lib.rs?",
        );
        assert_eq!(
            routed_code.iter().map(|h| h.id).collect::<Vec<_>>(),
            vec![10, 11, 12, 13]
        );
    }

    #[test]
    fn auto_syntax_matches_shared_python_rust_parity_fixture() {
        #[derive(serde::Deserialize)]
        struct Case {
            query: String,
            expected: String,
        }
        let raw = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/auto_syntax_parity.json"
        ));
        let cases: Vec<Case> = serde_json::from_str(raw).expect("valid parity JSON");
        assert!(cases.len() >= 40, "expected >= 40 parity cases");
        for c in cases {
            let got = classify_pack_order_from_query(&c.query).as_str();
            assert_eq!(got, c.expected, "query={:?}", c.query);
        }
    }
}
