use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::protocol::{exact_atom_matches_bytes, ExactAtom, ExactQueryKind};

/// Structural metadata attached to an indexed memory record (P2.3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuralMetadata {
    pub memory_id: i64,
    pub symbol_path: String,
    pub entity_kind: String,
    pub language: String,
    pub parent_symbol: Option<String>,
    pub origin_lineage_id: i64,
    pub normalized_identifiers: Vec<String>,
}

/// Exact-atom coverage certificate for a matched memory revision (P2.3).
///
/// Certifies *only* exact atom byte coverage on the inspected revision; it does not
/// certify general semantic correctness of downstream answers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoverageCertificate {
    pub required_atoms: Vec<String>,
    pub matched_atoms: Vec<String>,
    pub memory_id: i64,
    pub revision_ts: i64,
    pub byte_intervals: Vec<(usize, usize)>,
    pub matching_method: String,
    pub complete: bool,
}

/// Stage-1 candidate augmented with structural metadata and bounded graph bonus (P2.3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructuralCandidate {
    pub memory_id: i64,
    pub base_score: f64,
    pub graph_bonus: f64,
    pub metadata: StructuralMetadata,
    pub content: String,
    pub revision_ts: i64,
}

/// Candidate-level structural constraints for intersection and reranking (P2.3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructuralQueryConstraints {
    pub required_atoms: Vec<String>,
    pub entity_kinds: Vec<String>,
    pub language: Option<String>,
    pub path_prefix: Option<String>,
    pub parent_symbol: Option<String>,
    pub lineage_id: Option<i64>,
    pub max_graph_bonus: f64,
}

impl Default for StructuralQueryConstraints {
    fn default() -> Self {
        Self {
            required_atoms: Vec::new(),
            entity_kinds: Vec::new(),
            language: None,
            path_prefix: None,
            parent_symbol: None,
            lineage_id: None,
            max_graph_bonus: 0.25,
        }
    }
}

/// Single predicate step in a selectivity-ordered intersection plan (P2.3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectivityStep {
    pub predicate: String,
    pub estimated_cardinality: usize,
}

/// Order intersection predicates strictly ascending by estimated cardinality,
/// tie-broken lexicographically for deterministic query planning (P2.3).
pub fn plan_selectivity_order(estimated_cardinalities: &[(&str, usize)]) -> Vec<SelectivityStep> {
    let mut steps: Vec<SelectivityStep> = estimated_cardinalities
        .iter()
        .map(|(pred, card)| SelectivityStep {
            predicate: (*pred).to_string(),
            estimated_cardinality: *card,
        })
        .collect();
    steps.sort_by(|a, b| {
        a.estimated_cardinality
            .cmp(&b.estimated_cardinality)
            .then_with(|| a.predicate.cmp(&b.predicate))
    });
    steps
}

fn find_exact_interval(haystack: &str, atom: &ExactAtom) -> Option<(usize, usize)> {
    let needle = atom.text.as_str();
    if needle.is_empty() {
        return None;
    }
    let hay_bytes = haystack.as_bytes();
    let needle_bytes = needle.as_bytes();
    let mut pos = 0usize;
    while pos + needle_bytes.len() <= hay_bytes.len() {
        let end = pos + needle_bytes.len();
        if &hay_bytes[pos..end] == needle_bytes {
            let start_ok = pos == 0 || !is_word_byte(hay_bytes[pos - 1]);
            let end_ok = end == hay_bytes.len() || !is_word_byte(hay_bytes[end]);
            match atom.kind {
                ExactQueryKind::QuotedLiteral
                | ExactQueryKind::Path
                | ExactQueryKind::RawPhrase => return Some((pos, end)),
                ExactQueryKind::Identifier
                | ExactQueryKind::QualifiedIdent
                | ExactQueryKind::HexHash => {
                    if start_ok && end_ok {
                        return Some((pos, end));
                    }
                }
            }
        }
        pos += 1;
    }
    None
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Build an exact-atom coverage certificate over `symbol_path` and `content` (P2.3).
pub fn certify_exact_atom_coverage(
    memory_id: i64,
    revision_ts: i64,
    symbol_path: &str,
    content: &str,
    atoms: &[ExactAtom],
) -> CoverageCertificate {
    let mut required_atoms = Vec::with_capacity(atoms.len());
    let mut matched_atoms = Vec::new();
    let mut byte_intervals = Vec::new();

    for atom in atoms {
        required_atoms.push(atom.text.clone());
        let in_sym = exact_atom_matches_bytes(atom, symbol_path);
        let in_content = exact_atom_matches_bytes(atom, content);
        if in_sym || in_content {
            matched_atoms.push(atom.text.clone());
            if in_content {
                if let Some(iv) = find_exact_interval(content, atom) {
                    byte_intervals.push(iv);
                }
            } else if let Some(iv) = find_exact_interval(symbol_path, atom) {
                byte_intervals.push(iv);
            }
        }
    }

    let complete = matched_atoms.len() == required_atoms.len();
    CoverageCertificate {
        required_atoms,
        matched_atoms,
        memory_id,
        revision_ts,
        byte_intervals,
        matching_method: "exact_atom_bytes_conjunction".to_string(),
        complete,
    }
}

fn classify_atom(raw: &str) -> ExactAtom {
    let kind = if raw.contains('/') {
        ExactQueryKind::Path
    } else if raw.contains("::") {
        ExactQueryKind::QualifiedIdent
    } else if raw.len() >= 7 && raw.bytes().all(|b| b.is_ascii_hexdigit()) {
        ExactQueryKind::HexHash
    } else if !raw.is_empty()
        && raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        ExactQueryKind::Identifier
    } else {
        ExactQueryKind::RawPhrase
    };
    ExactAtom {
        text: raw.to_string(),
        kind,
    }
}

/// Filter, certify, and score structural candidates deterministically (P2.3).
///
/// Hard filters reject candidates failing `entity_kinds`, `language`, `path_prefix`,
/// `parent_symbol`, `lineage_id`, or `required_atoms` conjunction. Surviving candidates
/// receive a clamped graph bonus and identifier-match bonus, sorted by descending finite
/// score then ascending `memory_id`.
pub fn score_structural_candidates(
    candidates: &[StructuralCandidate],
    constraints: &StructuralQueryConstraints,
) -> Vec<(i64, f64, CoverageCertificate)> {
    let kind_set: BTreeSet<&str> = constraints
        .entity_kinds
        .iter()
        .map(String::as_str)
        .collect();
    let atoms: Vec<ExactAtom> = constraints
        .required_atoms
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| classify_atom(s))
        .collect();
    let lower_atoms: BTreeSet<String> = atoms.iter().map(|a| a.text.to_ascii_lowercase()).collect();
    let bonus_cap = if constraints.max_graph_bonus.is_finite() {
        constraints.max_graph_bonus.max(0.0)
    } else {
        0.0
    };

    // Deduplicate by memory_id keeping the highest-scoring candidate record if duplicates appear.
    let mut best_by_id: BTreeMap<i64, (f64, CoverageCertificate)> = BTreeMap::new();

    for cand in candidates {
        if !kind_set.is_empty() && !kind_set.contains(cand.metadata.entity_kind.as_str()) {
            continue;
        }
        if let Some(ref lang) = constraints.language {
            if !cand.metadata.language.eq_ignore_ascii_case(lang) {
                continue;
            }
        }
        if let Some(ref prefix) = constraints.path_prefix {
            if !cand.metadata.symbol_path.starts_with(prefix.as_str()) {
                continue;
            }
        }
        if let Some(ref parent) = constraints.parent_symbol {
            if cand.metadata.parent_symbol.as_deref() != Some(parent.as_str()) {
                continue;
            }
        }
        if let Some(lineage) = constraints.lineage_id {
            if cand.metadata.origin_lineage_id != lineage {
                continue;
            }
        }

        let cert = certify_exact_atom_coverage(
            cand.memory_id,
            cand.revision_ts,
            &cand.metadata.symbol_path,
            &cand.content,
            &atoms,
        );
        if !atoms.is_empty() && !cert.complete {
            continue;
        }

        let base = if cand.base_score.is_finite() {
            cand.base_score
        } else {
            0.0
        };
        let graph = if cand.graph_bonus.is_finite() {
            cand.graph_bonus.clamp(0.0, bonus_cap)
        } else {
            0.0
        };
        let ident_bonus = if lower_atoms.is_empty() {
            0.0
        } else {
            let hits = cand
                .metadata
                .normalized_identifiers
                .iter()
                .filter(|id| lower_atoms.contains(&id.to_ascii_lowercase()))
                .count();
            (hits as f64 / lower_atoms.len() as f64).min(1.0) * 0.15
        };
        let total = base + graph + ident_bonus;

        match best_by_id.get(&cand.memory_id) {
            Some((prev, _)) if *prev >= total => {}
            _ => {
                best_by_id.insert(cand.memory_id, (total, cert));
            }
        }
    }

    let mut ranked: Vec<(i64, f64, CoverageCertificate)> = best_by_id
        .into_iter()
        .map(|(id, (score, cert))| (id, score, cert))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked
}
