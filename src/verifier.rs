use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::protocol::CitedHit;

/// Presented evidence record stored in a turn-local evidence map (P1.5/P1.6).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceEntry {
    pub alias: u32,
    pub memory_id: i64,
    pub revision_ts: i64,
    pub repo_id: i64,
    pub symbol_path: String,
    pub content: String,
}

/// Monotonic 1-based ordinal alias allocator and bidirectional evidence map (P1.6).
/// Never recycles aliases during a turn.
#[derive(Debug, Clone, Default)]
pub struct TurnEvidenceMap {
    next_alias: u32,
    entries_by_alias: BTreeMap<u32, EvidenceEntry>,
    id_to_alias: HashMap<i64, u32>,
}

impl TurnEvidenceMap {
    pub fn new() -> Self {
        Self {
            next_alias: 1,
            entries_by_alias: BTreeMap::new(),
            id_to_alias: HashMap::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.entries_by_alias.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries_by_alias.len()
    }

    pub fn id_to_alias(&self) -> &HashMap<i64, u32> {
        &self.id_to_alias
    }

    pub fn alias_to_id_map(&self) -> BTreeMap<u32, i64> {
        self.entries_by_alias
            .iter()
            .map(|(&a, e)| (a, e.memory_id))
            .collect()
    }

    pub fn register_hits(&mut self, hits: &[CitedHit]) {
        for hit in hits {
            if self.id_to_alias.contains_key(&hit.id) {
                continue;
            }
            let alias = self.next_alias;
            self.next_alias = self.next_alias.saturating_add(1);
            self.id_to_alias.insert(hit.id, alias);
            self.entries_by_alias.insert(
                alias,
                EvidenceEntry {
                    alias,
                    memory_id: hit.id,
                    revision_ts: hit.valid_from_ts,
                    repo_id: hit.repo_id,
                    symbol_path: hit.symbol_path.clone(),
                    content: hit.content.clone(),
                },
            );
        }
        // Register presented neighbor spans after all primary hits so primary
        // ordinal alias ordering (1..=N) stays stable.
        for hit in hits {
            for nb in &hit.neighbors {
                if self.id_to_alias.contains_key(&nb.id) {
                    continue;
                }
                let alias = self.next_alias;
                self.next_alias = self.next_alias.saturating_add(1);
                self.id_to_alias.insert(nb.id, alias);
                self.entries_by_alias.insert(
                    alias,
                    EvidenceEntry {
                        alias,
                        memory_id: nb.id,
                        revision_ts: nb.valid_from_ts,
                        repo_id: hit.repo_id,
                        symbol_path: nb.symbol_path.clone(),
                        content: nb.content.clone(),
                    },
                );
            }
        }
    }

    pub fn lookup_alias(&self, alias: u32) -> Option<&EvidenceEntry> {
        self.entries_by_alias.get(&alias)
    }

    pub fn lookup_memory_id(&self, memory_id: i64) -> Option<&EvidenceEntry> {
        let alias = self.id_to_alias.get(&memory_id)?;
        self.entries_by_alias.get(alias)
    }

    /// Revoke a superseded or retired memory from this turn's evidence map without
    /// recycling previously allocated ordinal aliases. Returns `true` if removed.
    pub fn revoke_memory(&mut self, memory_id: i64) -> bool {
        if let Some(alias) = self.id_to_alias.remove(&memory_id) {
            self.entries_by_alias.remove(&alias);
            true
        } else {
            false
        }
    }

    pub fn entries(&self) -> impl Iterator<Item = &EvidenceEntry> {
        self.entries_by_alias.values()
    }

    /// Resolve ordinal aliases `[N]` matching registered aliases into canonical `[mem:ID]`.
    pub fn resolve_aliases_in_text(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'[' {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j > i + 1 && j < bytes.len() && bytes[j] == b']' {
                    if let Ok(alias) = text[i + 1..j].parse::<u32>() {
                        if let Some(entry) = self.entries_by_alias.get(&alias) {
                            out.push_str(&format!("[mem:{}]", entry.memory_id));
                            i = j + 1;
                            continue;
                        }
                    }
                }
            }
            let ch = text[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
        out
    }
}

/// Configuration policy for deterministic post-generation verification (P1.5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifierPolicy {
    pub allow_auto_repair: bool,
    pub max_edit_distance: usize,
    pub require_citation_when_grounded: bool,
}

impl Default for VerifierPolicy {
    fn default() -> Self {
        Self {
            allow_auto_repair: true,
            max_edit_distance: 2,
            require_citation_when_grounded: true,
        }
    }
}

/// Audit record for an unambiguous, policy-allowed typographical repair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanRepair {
    pub original: String,
    pub replacement: String,
    pub memory_id: i64,
    pub edit_distance: usize,
}

/// Structured issue emitted when verification fails closed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationIssue {
    pub kind: String,
    pub detail: String,
}

/// Tri-state result of deterministic post-generation evidence verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerificationOutcome {
    Verified,
    Repairable {
        repairs: Vec<SpanRepair>,
        repaired_text: String,
    },
    Unsupported {
        issues: Vec<VerificationIssue>,
    },
}

/// Complete verification report with resolved logical IDs and CPU latency.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationReport {
    pub outcome: VerificationOutcome,
    pub resolved_citations: Vec<i64>,
    pub elapsed_us: u64,
}

fn is_abstention_text(answer: &str) -> bool {
    let low = answer.to_ascii_lowercase();
    answer.contains("[mem:none]")
        || low.contains("cannot determine")
        || low.contains("not found in memory")
        || low.contains("insufficient evidence")
        || low.contains("no relevant memory")
        || low.contains("unable to confirm")
}

fn contains_with_boundary(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    if nb.len() > hb.len() {
        return false;
    }
    let check_left = nb[0].is_ascii_alphanumeric() || nb[0] == b'_';
    let check_right = nb[nb.len() - 1].is_ascii_alphanumeric() || nb[nb.len() - 1] == b'_';
    let mut pos = 0usize;
    while pos + nb.len() <= hb.len() {
        if &hb[pos..pos + nb.len()] == nb {
            let left_ok = !check_left
                || pos == 0
                || !(hb[pos - 1].is_ascii_alphanumeric() || hb[pos - 1] == b'_');
            let end = pos + nb.len();
            let right_ok = !check_right
                || end == hb.len()
                || !(hb[end].is_ascii_alphanumeric() || hb[end] == b'_');
            if left_ok && right_ok {
                return true;
            }
        }
        pos += 1;
    }
    false
}

fn is_repairable_identifier(tok: &str) -> bool {
    if tok.len() < 6 {
        return false;
    }
    // Reject pure numeric values, ports, versions, and hex hashes.
    if tok
        .bytes()
        .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'-' | b':'))
    {
        return false;
    }
    if tok.len() >= 7 && tok.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    // Reject tokens looking like secret/key assignments or containing digits only mixed with hex.
    let low = tok.to_ascii_lowercase();
    if low.starts_with("sk-")
        || low.starts_with("pk_")
        || low.contains("secret")
        || low.contains("token=")
    {
        return false;
    }
    let has_alpha = tok.bytes().any(|b| b.is_ascii_alphabetic());
    let has_struct = tok.contains('_')
        || tok.bytes().any(|b| b.is_ascii_uppercase())
        || tok.bytes().all(|b| b.is_ascii_alphabetic());
    has_alpha && has_struct && tok.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn levenshtein(a: &str, b: &str) -> usize {
    let ab: Vec<char> = a.chars().collect();
    let bb: Vec<char> = b.chars().collect();
    if ab.is_empty() {
        return bb.len();
    }
    if bb.is_empty() {
        return ab.len();
    }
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

fn extract_backticked_claims(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find('`') {
        let after = &rest[start + 1..];
        let Some(end) = after.find('`') else {
            break;
        };
        let claim = after[..end].trim();
        if !claim.is_empty() {
            out.push(claim.to_string());
        }
        rest = &after[end + 1..];
    }
    out
}

fn collect_evidence_identifiers(evidence: &TurnEvidenceMap) -> Vec<(String, i64)> {
    let mut seen: BTreeSet<(String, i64)> = BTreeSet::new();
    for entry in evidence.entries() {
        let hay = format!("{} {}", entry.symbol_path, entry.content);
        let mut cur = String::new();
        for ch in hay.chars() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                cur.push(ch);
            } else {
                if cur.len() >= 6 && cur.bytes().any(|b| b.is_ascii_alphabetic()) {
                    seen.insert((cur.clone(), entry.memory_id));
                }
                cur.clear();
            }
        }
        if cur.len() >= 6 && cur.bytes().any(|b| b.is_ascii_alphabetic()) {
            seen.insert((cur, entry.memory_id));
        }
    }
    seen.into_iter().collect()
}

fn extract_citations(text: &str) -> (Vec<i64>, Vec<u32>) {
    let mut mem_ids = Vec::new();
    let mut aliases = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            if text[i..].starts_with("[mem:") {
                let start = i + 5;
                let mut j = start;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j > start && j < bytes.len() && bytes[j] == b']' {
                    if let Ok(id) = text[start..j].parse::<i64>() {
                        mem_ids.push(id);
                    }
                    i = j + 1;
                    continue;
                }
            } else {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j > i + 1 && j < bytes.len() && bytes[j] == b']' {
                    if let Ok(alias) = text[i + 1..j].parse::<u32>() {
                        aliases.push(alias);
                    }
                    i = j + 1;
                    continue;
                }
            }
        }
        let ch = text[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }
    (mem_ids, aliases)
}

/// Deterministically verify citations, citation-or-abstain discipline, and exact
/// backticked claims against the turn's presented evidence (P1.5/P1.6).
pub fn verify_answer(
    answer: &str,
    evidence: &TurnEvidenceMap,
    policy: &VerifierPolicy,
) -> VerificationReport {
    let t0 = Instant::now();
    let mut issues: Vec<VerificationIssue> = Vec::new();
    let mut repairs: Vec<SpanRepair> = Vec::new();
    let mut resolved_set: BTreeSet<i64> = BTreeSet::new();
    let mut repaired_text = answer.to_string();

    let (mem_ids, aliases) = extract_citations(answer);
    let mut reported_unauthorized_ids: BTreeSet<i64> = BTreeSet::new();
    for id in mem_ids {
        if evidence.lookup_memory_id(id).is_some() {
            resolved_set.insert(id);
        } else {
            reported_unauthorized_ids.insert(id);
            issues.push(VerificationIssue {
                kind: "hallucinated_citation".to_string(),
                detail: format!("[mem:{id}] was not presented in this turn"),
            });
        }
    }
    let retained_ids: Vec<i64> = evidence.entries().map(|e| e.memory_id).collect();
    let citation_trie = CitationAllowlistTrie::from_retained_ids(&retained_ids);
    let (_, trie_audit) = citation_trie.audit_and_repair_citations(answer);
    for id in &trie_audit.unauthorized_citations {
        if reported_unauthorized_ids.insert(*id) {
            issues.push(VerificationIssue {
                kind: "hallucinated_citation".to_string(),
                detail: format!("[mem:{id}] was not presented in this turn"),
            });
        }
    }
    for group in &trie_audit.rejected_groups {
        issues.push(VerificationIssue {
            kind: "malformed_citation".to_string(),
            detail: format!("citation group {group} rejected (unauthorized or invalid ID)"),
        });
    }
    if trie_audit.malformed_count > trie_audit.rejected_groups.len() {
        let extra = trie_audit.malformed_count - trie_audit.rejected_groups.len();
        issues.push(VerificationIssue {
            kind: "malformed_citation".to_string(),
            detail: format!("{extra} malformed [mem:...] citation span(s) detected"),
        });
    }
    for repaired in &trie_audit.repaired_groups {
        issues.push(VerificationIssue {
            kind: "malformed_citation".to_string(),
            detail: format!(
                "comma-grouped citation {} must be expanded to {}",
                repaired.original, repaired.replacement
            ),
        });
    }
    for alias in aliases {
        if let Some(entry) = evidence.lookup_alias(alias) {
            resolved_set.insert(entry.memory_id);
        } else {
            issues.push(VerificationIssue {
                kind: "invalid_alias".to_string(),
                detail: format!("[{alias}] does not map to any presented evidence"),
            });
        }
    }

    let abstained = is_abstention_text(answer);
    if policy.require_citation_when_grounded
        && !evidence.is_empty()
        && resolved_set.is_empty()
        && !abstained
    {
        issues.push(VerificationIssue {
            kind: "missing_citation".to_string(),
            detail: "evidence was presented but answer has neither a valid citation nor [mem:none]"
                .to_string(),
        });
    }

    let combined_hay: String = evidence
        .entries()
        .map(|e| format!("{}\n{}", e.symbol_path, e.content))
        .collect::<Vec<_>>()
        .join("\n");
    let evidence_idents = collect_evidence_identifiers(evidence);

    for claim in extract_backticked_claims(answer) {
        if contains_with_boundary(&combined_hay, &claim) {
            continue;
        }
        if policy.allow_auto_repair && is_repairable_identifier(&claim) {
            let mut best_dist = usize::MAX;
            let mut matches: Vec<(&str, i64)> = Vec::new();
            let mut seen_toks: BTreeSet<&str> = BTreeSet::new();
            for (cand, mid) in &evidence_idents {
                let d = levenshtein(&claim, cand);
                if d == 0 || d > policy.max_edit_distance {
                    continue;
                }
                if d < best_dist {
                    best_dist = d;
                    matches.clear();
                    seen_toks.clear();
                    seen_toks.insert(cand.as_str());
                    matches.push((cand.as_str(), *mid));
                } else if d == best_dist && seen_toks.insert(cand.as_str()) {
                    matches.push((cand.as_str(), *mid));
                }
            }
            if matches.len() == 1 {
                let (replacement, memory_id) = matches[0];
                repaired_text = repaired_text.replace(&claim, replacement);
                repairs.push(SpanRepair {
                    original: claim,
                    replacement: replacement.to_string(),
                    memory_id,
                    edit_distance: best_dist,
                });
                continue;
            }
        }
        issues.push(VerificationIssue {
            kind: "unsupported_claim".to_string(),
            detail: format!("exact claim `{claim}` not found in presented evidence"),
        });
    }

    let outcome = if !issues.is_empty() {
        VerificationOutcome::Unsupported { issues }
    } else if !repairs.is_empty() {
        VerificationOutcome::Repairable {
            repairs,
            repaired_text,
        }
    } else {
        VerificationOutcome::Verified
    };

    VerificationReport {
        outcome,
        resolved_citations: resolved_set.into_iter().collect(),
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

/// Audit record for an allowlist-verified comma-grouped citation repair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CitationGroupRepair {
    pub original: String,
    pub replacement: String,
    pub authorized_ids: Vec<i64>,
}

/// Summary produced by `CitationAllowlistTrie::audit_answer_citations` and
/// `CitationAllowlistTrie::audit_and_repair_citations`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CitationTrieAudit {
    pub valid_citations: Vec<i64>,
    pub unauthorized_citations: Vec<i64>,
    pub malformed_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub repaired_groups: Vec<CitationGroupRepair>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rejected_groups: Vec<String>,
}

/// Byte-level prefix trie constraining generated `[mem:<ID>]` citations strictly to
/// retained authorized memory IDs (Codex R11 Idea #2).
#[derive(Debug, Clone, Default)]
pub struct CitationAllowlistTrie {
    allowed_spans: BTreeSet<String>,
    allowed_ids: BTreeSet<i64>,
}

impl CitationAllowlistTrie {
    pub fn from_retained_ids(ids: &[i64]) -> Self {
        let mut allowed_spans = BTreeSet::new();
        let mut allowed_ids = BTreeSet::new();
        for &id in ids {
            if id >= 0 {
                allowed_ids.insert(id);
                allowed_spans.insert(format!("[mem:{id}]"));
            }
        }
        Self {
            allowed_spans,
            allowed_ids,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.allowed_ids.is_empty()
    }

    /// Return true iff `prefix` is a valid prefix of at least one allowed `[mem:<ID>]` span.
    pub fn accepts_prefix(&self, prefix: &str) -> bool {
        self.allowed_spans.iter().any(|s| s.starts_with(prefix))
    }

    /// Return true iff `span` matches an exact allowed `[mem:<ID>]` citation.
    pub fn is_complete_valid(&self, span: &str) -> bool {
        self.allowed_spans.contains(span)
    }

    /// Audit all `[mem:...` occurrences inside `text` against the allowlist.
    pub fn audit_answer_citations(&self, text: &str) -> CitationTrieAudit {
        let mut audit = CitationTrieAudit::default();
        let mut rest = text;
        while let Some(pos) = rest.find("[mem:") {
            let after = &rest[pos..];
            let Some(close_rel) = after.find(']') else {
                audit.malformed_count += 1;
                break;
            };
            let span = &after[..=close_rel];
            let inner = &after[5..close_rel];
            if !inner.is_empty() && inner.bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(id) = inner.parse::<i64>() {
                    if self.allowed_spans.contains(span) {
                        audit.valid_citations.push(id);
                    } else {
                        audit.unauthorized_citations.push(id);
                    }
                } else {
                    audit.malformed_count += 1;
                }
            } else {
                audit.malformed_count += 1;
            }
            rest = &after[close_rel + 1..];
        }
        audit
    }

    /// Audit all `[mem:...` occurrences inside `text` against the allowlist and
    /// fail-closed repair comma-grouped citations (e.g. `[mem:1, 2]` -> `[mem:1] [mem:2]`)
    /// **only** when every ID in the group is strictly present in the allowlist.
    ///
    /// Unauthorized IDs inside a comma group are never stripped or rewritten; the
    /// entire group is preserved verbatim, counted in `malformed_count`, recorded in
    /// `rejected_groups`, and its unauthorized IDs are flagged in `unauthorized_citations`.
    /// The abstention sentinel `[mem:none]` is accepted as non-malformed.
    pub fn audit_and_repair_citations(&self, text: &str) -> (String, CitationTrieAudit) {
        let mut audit = CitationTrieAudit::default();
        let mut out = String::with_capacity(text.len());
        let mut rest = text;

        while let Some(pos) = rest.find("[mem:") {
            out.push_str(&rest[..pos]);
            let after = &rest[pos..];
            let Some(close_rel) = after.find(']') else {
                audit.malformed_count += 1;
                out.push_str(after);
                return (out, audit);
            };
            let span = &after[..=close_rel];
            let inner = &after[5..close_rel];

            if inner == "none" {
                out.push_str(span);
            } else if !inner.is_empty() && inner.bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(id) = inner.parse::<i64>() {
                    if self.allowed_spans.contains(span) {
                        audit.valid_citations.push(id);
                    } else {
                        audit.unauthorized_citations.push(id);
                    }
                } else {
                    audit.malformed_count += 1;
                }
                out.push_str(span);
            } else if let Some((id_str, _rest_attrs)) = inner
                .split_once(|c: char| c.is_ascii_whitespace())
                .filter(|(id_s, attrs)| {
                    let attrs_trimmed = attrs.trim();
                    !id_s.is_empty()
                        && id_s.bytes().all(|b| b.is_ascii_digit())
                        && !attrs_trimmed.is_empty()
                        && !attrs_trimmed.contains("[mem:")
                        && attrs_trimmed.split_ascii_whitespace().any(|tok| {
                            tok.split_once('=').is_some_and(|(k, v)| {
                                !k.is_empty()
                                    && !v.is_empty()
                                    && k.bytes().all(|b| {
                                        b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
                                    })
                            })
                        })
                })
            {
                let has_leading_zero = id_str.len() > 1 && id_str.starts_with('0');
                if has_leading_zero {
                    audit.malformed_count += 1;
                    audit.rejected_groups.push(span.to_string());
                    out.push_str(span);
                } else if let Ok(id) = id_str.parse::<i64>() {
                    let canonical = format!("[mem:{id}]");
                    if self.allowed_spans.contains(&canonical) {
                        out.push_str(&canonical);
                        audit.valid_citations.push(id);
                        audit.repaired_groups.push(CitationGroupRepair {
                            original: span.to_string(),
                            replacement: canonical,
                            authorized_ids: vec![id],
                        });
                    } else {
                        audit.malformed_count += 1;
                        audit.rejected_groups.push(span.to_string());
                        audit.unauthorized_citations.push(id);
                        out.push_str(span);
                    }
                } else {
                    audit.malformed_count += 1;
                    audit.rejected_groups.push(span.to_string());
                    out.push_str(span);
                }
            } else if inner.contains(',') {
                let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
                let parsed: Option<Vec<i64>> = if parts.len() >= 2
                    && parts
                        .iter()
                        .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
                {
                    parts.iter().map(|p| p.parse::<i64>().ok()).collect()
                } else {
                    None
                };

                if let Some(ids) = parsed {
                    let all_allowed = parts
                        .iter()
                        .all(|p| self.allowed_spans.contains(&format!("[mem:{p}]")));
                    if all_allowed {
                        let replacement = ids
                            .iter()
                            .map(|id| format!("[mem:{id}]"))
                            .collect::<Vec<_>>()
                            .join(" ");
                        out.push_str(&replacement);
                        audit.valid_citations.extend(&ids);
                        audit.repaired_groups.push(CitationGroupRepair {
                            original: span.to_string(),
                            replacement,
                            authorized_ids: ids,
                        });
                    } else {
                        audit.malformed_count += 1;
                        audit.rejected_groups.push(span.to_string());
                        for (p, &id) in parts.iter().zip(ids.iter()) {
                            if !self.allowed_spans.contains(&format!("[mem:{p}]")) {
                                audit.unauthorized_citations.push(id);
                            }
                        }
                        out.push_str(span);
                    }
                } else {
                    audit.malformed_count += 1;
                    out.push_str(span);
                }
            } else {
                audit.malformed_count += 1;
                out.push_str(span);
            }
            rest = &after[close_rel + 1..];
        }
        out.push_str(rest);
        (out, audit)
    }
}
