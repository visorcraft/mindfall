use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::capability::CapabilityKey;
use crate::error::{MindfallError, Result};

/// Append-only JSONL ledger filename persisted inside the store directory (P1.3).
pub const TURN_LEDGER_FILENAME: &str = "_mindfall_turn_ledger.jsonl";

/// Signed/anchored chain-head summary filename (P1.3).
pub const TURN_LEDGER_HEAD_FILENAME: &str = "_mindfall_turn_ledger.head.json";

/// Advisory lock file coordinating concurrent writers and readers (P1.3).
pub const TURN_LEDGER_LOCK_FILENAME: &str = "_mindfall_turn_ledger.lock";

const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// Stable idempotency identity for a single operation within a turn.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct OpIdentity {
    pub principal: String,
    pub turn_id: String,
    pub op_ordinal: u32,
}

/// Input submitted to `TurnLedger::record_or_replay`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LedgerRecordInput {
    pub identity: OpIdentity,
    pub op_kind: String,
    pub canonical_payload: Vec<u8>,
    pub model_version: String,
    pub policy_generation: u64,
    pub evidence_revisions: Vec<(i64, i64)>,
    pub outcome_json: String,
    pub recorded_at_ns: i64,
}

/// Durable hash-chained entry written to `_mindfall_turn_ledger.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LedgerEntry {
    pub seq: u64,
    pub identity: OpIdentity,
    pub payload_sha256: String,
    pub op_kind: String,
    pub model_version: String,
    pub policy_generation: u64,
    pub evidence_revisions: Vec<(i64, i64)>,
    pub outcome_json: String,
    pub recorded_at_ns: i64,
    pub prev_hash: String,
    pub entry_hash: String,
}

/// Result of submitting an operation to `TurnLedger`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LedgerDecision {
    Recorded(LedgerEntry),
    Replayed(LedgerEntry),
}

/// Persisted chain head with optional HMAC-SHA256 anchor tag.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LedgerHead {
    pub last_seq: u64,
    pub head_hash: String,
    pub anchor_tag_hex: Option<String>,
}

/// Verification summary returned by `TurnLedger::verify_chain`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainVerificationReport {
    pub entries_verified: usize,
    pub head_hash: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

pub(crate) fn hmac_sha256_hex(key: &[u8], msg: &[u8]) -> String {
    const BLOCK_SIZE: usize = 64;
    let mut k_block = [0u8; BLOCK_SIZE];
    if key.len() > BLOCK_SIZE {
        let hashed = Sha256::digest(key);
        k_block[..32].copy_from_slice(&hashed);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; BLOCK_SIZE];
    let mut opad = [0x5cu8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    let out = outer.finalize();
    let mut s = String::with_capacity(64);
    for b in out {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Constant-time byte-slice equality check for MAC tags.
pub(crate) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn compute_entry_hash(prev_hash: &str, entry: &LedgerEntry) -> Result<String> {
    let mut unsigned = entry.clone();
    unsigned.entry_hash.clear();
    let canonical = serde_json::to_vec(&unsigned)?;
    let mut hasher = Sha256::new();
    hasher.update(prev_hash.as_bytes());
    hasher.update(&canonical);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    Ok(out)
}

/// Atomic, retry-safe turn ledger with canonical SHA-256 hash chaining (P1.3).
pub struct TurnLedger {
    dir: PathBuf,
    anchor_key: Option<CapabilityKey>,
    last_seq: u64,
    head_hash: String,
    index: HashMap<OpIdentity, LedgerEntry>,
}

impl TurnLedger {
    /// Open (or create) a ledger inside `dir`, verifying the existing hash chain
    /// and optional HMAC head anchor fail-closed.
    pub fn open(dir: impl AsRef<Path>, anchor_key: Option<CapabilityKey>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)
            .map_err(|e| MindfallError::Runtime(format!("create {}: {e}", dir.display())))?;
        let _lock = Self::acquire_shared_lock_if_exists(&dir)?;
        let mut ledger = Self {
            dir,
            anchor_key,
            last_seq: 0,
            head_hash: GENESIS_HASH.to_string(),
            index: HashMap::new(),
        };
        let (entries, head_hash, last_seq) = ledger.read_and_verify_disk()?;
        ledger.head_hash = head_hash;
        ledger.last_seq = last_seq;
        for entry in entries {
            ledger.index.insert(entry.identity.clone(), entry);
        }
        Ok(ledger)
    }

    /// Open a writer ledger and heal an append-before-head crash window ONLY when
    /// `head.last_seq < log.len()`, the prefix matches `head` (and HMAC anchor), and
    /// every trailing entry strictly matches a pending `turn_ledger_outbox` receipt.
    /// Any unexplained extension, truncation, or bad anchor fails closed (Codex R8 P1-01).
    pub fn open_and_recover(
        dir: impl AsRef<Path>,
        anchor_key: Option<CapabilityKey>,
        pending_outbox: &[LedgerRecordInput],
    ) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)
            .map_err(|e| MindfallError::Runtime(format!("create {}: {e}", dir.display())))?;
        let lock_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(dir.join(TURN_LEDGER_LOCK_FILENAME))
            .map_err(|e| MindfallError::Runtime(format!("open ledger lock: {e}")))?;
        lock_file
            .lock()
            .map_err(|e| MindfallError::Runtime(format!("lock ledger: {e}")))?;

        let mut ledger = Self {
            dir: dir.clone(),
            anchor_key: anchor_key.clone(),
            last_seq: 0,
            head_hash: GENESIS_HASH.to_string(),
            index: HashMap::new(),
        };
        let (entries, head_hash, last_seq) = match ledger.read_and_verify_disk() {
            Ok(ok) => ok,
            Err(orig_err) => {
                // Attempt bounded writer-only recovery only if a valid log extension
                // beyond a valid authenticated head matches pending outbox receipts.
                let lp = ledger.ledger_path();
                let hp = ledger.head_path();
                let (Some(lf), Some(mut hf)) = (File::open(&lp).ok(), File::open(&hp).ok()) else {
                    return Err(orig_err);
                };
                let mut raw_head = String::new();
                if hf.read_to_string(&mut raw_head).is_err() {
                    return Err(orig_err);
                }
                let head: LedgerHead = match serde_json::from_str(&raw_head) {
                    Ok(h) => h,
                    Err(_) => return Err(orig_err),
                };
                let Ok((all_entries, new_head_hash, new_last_seq)) =
                    Self::verify_from_handles(Some(lf), None, &lp, &hp, false, None)
                else {
                    return Err(orig_err);
                };
                if head.last_seq >= new_last_seq {
                    return Err(orig_err);
                }
                let prefix_hash = if head.last_seq == 0 {
                    GENESIS_HASH
                } else {
                    all_entries[(head.last_seq - 1) as usize]
                        .entry_hash
                        .as_str()
                };
                if prefix_hash != head.head_hash {
                    return Err(orig_err);
                }
                if let Some(key) = anchor_key.as_ref() {
                    let expected_tag = hmac_sha256_hex(
                        key.as_bytes(),
                        format!("{}:{}", head.last_seq, head.head_hash).as_bytes(),
                    );
                    match head.anchor_tag_hex {
                        Some(ref got)
                            if constant_time_eq(expected_tag.as_bytes(), got.as_bytes()) => {}
                        _ => return Err(orig_err),
                    }
                } else if head.anchor_tag_hex.is_some() {
                    return Err(orig_err);
                }
                let tail = &all_entries[head.last_seq as usize..];
                for te in tail {
                    let matched = pending_outbox.iter().any(|p| {
                        p.identity == te.identity
                            && sha256_hex(&p.canonical_payload) == te.payload_sha256
                            && p.op_kind == te.op_kind
                            && p.outcome_json == te.outcome_json
                            && p.recorded_at_ns == te.recorded_at_ns
                    });
                    if !matched {
                        return Err(orig_err);
                    }
                }
                ledger.persist_head(new_last_seq, &new_head_hash)?;
                (all_entries, new_head_hash, new_last_seq)
            }
        };
        ledger.head_hash = head_hash;
        ledger.last_seq = last_seq;
        for entry in entries {
            ledger.index.insert(entry.identity.clone(), entry);
        }
        Ok(ledger)
    }

    pub fn last_seq(&self) -> u64 {
        self.last_seq
    }

    pub fn head_hash(&self) -> &str {
        &self.head_hash
    }

    pub fn ledger_path(&self) -> PathBuf {
        self.dir.join(TURN_LEDGER_FILENAME)
    }

    pub fn head_path(&self) -> PathBuf {
        self.dir.join(TURN_LEDGER_HEAD_FILENAME)
    }

    pub fn lock_path(&self) -> PathBuf {
        self.dir.join(TURN_LEDGER_LOCK_FILENAME)
    }

    fn acquire_shared_lock_if_exists(dir: &Path) -> Result<Option<File>> {
        let lp = dir.join(TURN_LEDGER_LOCK_FILENAME);
        for attempt in 0..2 {
            match File::open(&lp) {
                Ok(f) => {
                    f.lock_shared().map_err(|e| {
                        MindfallError::Runtime(format!("lock_shared {}: {e}", lp.display()))
                    })?;
                    return Ok(Some(f));
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {
                    // Retry once if the first writer created the lock/ledger concurrently.
                    if attempt == 0
                        && (dir.join(TURN_LEDGER_FILENAME).exists()
                            || dir.join(TURN_LEDGER_HEAD_FILENAME).exists())
                    {
                        continue;
                    }
                    return Ok(None);
                }
                Err(e) => {
                    return Err(MindfallError::Runtime(format!(
                        "open {}: {e}",
                        lp.display()
                    )));
                }
            }
        }
        Ok(None)
    }

    /// Verify the full on-disk chain and optional HMAC head anchor fail-closed.
    pub fn verify_chain(&self) -> Result<ChainVerificationReport> {
        let _lock = Self::acquire_shared_lock_if_exists(&self.dir)?;
        let (entries, head_hash, _last_seq) = self.read_and_verify_disk()?;
        Ok(ChainVerificationReport {
            entries_verified: entries.len(),
            head_hash,
        })
    }

    /// Verify an ALREADY-EXISTING ledger using opened file handles (eliminating the
    /// previous existence-check/reopen race). Coordinates with writers via a shared
    /// lock if the lock file already exists (never creating any file). Requires a valid
    /// head file for any non-empty ledger and, whenever `anchor_key` is supplied,
    /// requires an authenticated head even for empty or whitespace-only ledgers.
    pub fn verify_existing_dir(
        dir: impl AsRef<Path>,
        anchor_key: Option<CapabilityKey>,
    ) -> Result<(ChainVerificationReport, bool)> {
        let dir = dir.as_ref().to_path_buf();
        let _lock = Self::acquire_shared_lock_if_exists(&dir)?;
        let ledger_path = dir.join(TURN_LEDGER_FILENAME);
        let head_path = dir.join(TURN_LEDGER_HEAD_FILENAME);
        let ledger_file = File::open(&ledger_path).map_err(|e| {
            MindfallError::Validation(format!(
                "missing or unreadable ledger file '{}': {e}",
                ledger_path.display()
            ))
        })?;
        let head_file = match File::open(&head_path) {
            Ok(f) => Some(f),
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            Err(e) => {
                return Err(MindfallError::Runtime(format!(
                    "open {}: {e}",
                    head_path.display()
                )));
            }
        };
        let head_present = head_file.is_some();
        let (entries, head_hash, _last_seq) = Self::verify_from_handles(
            Some(ledger_file),
            head_file,
            &ledger_path,
            &head_path,
            true,
            anchor_key.as_ref(),
        )?;
        Ok((
            ChainVerificationReport {
                entries_verified: entries.len(),
                head_hash,
            },
            head_present,
        ))
    }

    fn head_anchor_tag(&self, last_seq: u64, head_hash: &str) -> Option<String> {
        self.anchor_key.as_ref().map(|key| {
            let msg = format!("{last_seq}:{head_hash}");
            hmac_sha256_hex(key.as_bytes(), msg.as_bytes())
        })
    }

    fn persist_head(&self, last_seq: u64, head_hash: &str) -> Result<()> {
        let head = LedgerHead {
            last_seq,
            head_hash: head_hash.to_string(),
            anchor_tag_hex: self.head_anchor_tag(last_seq, head_hash),
        };
        let body = serde_json::to_string_pretty(&head)?;
        let tmp = self.dir.join(format!(
            "{TURN_LEDGER_HEAD_FILENAME}.{}.{last_seq}.tmp",
            std::process::id()
        ));
        let dst = self.head_path();
        {
            let mut tf = File::create(&tmp)
                .map_err(|e| MindfallError::Runtime(format!("write {}: {e}", tmp.display())))?;
            tf.write_all(format!("{body}\n").as_bytes())
                .map_err(|e| MindfallError::Runtime(format!("write {}: {e}", tmp.display())))?;
            tf.sync_all()
                .map_err(|e| MindfallError::Runtime(format!("sync {}: {e}", tmp.display())))?;
        }
        fs::rename(&tmp, &dst)
            .map_err(|e| MindfallError::Runtime(format!("rename {}: {e}", dst.display())))?;
        #[cfg(unix)]
        if let Ok(dir_f) = File::open(&self.dir) {
            let _ = dir_f.sync_all();
        }
        Ok(())
    }

    fn read_and_verify_disk(&self) -> Result<(Vec<LedgerEntry>, String, u64)> {
        let ledger_path = self.ledger_path();
        let head_path = self.head_path();
        let ledger_file = match File::open(&ledger_path) {
            Ok(f) => Some(f),
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            Err(e) => {
                return Err(MindfallError::Runtime(format!(
                    "open {}: {e}",
                    ledger_path.display()
                )));
            }
        };
        let head_file = match File::open(&head_path) {
            Ok(f) => Some(f),
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            Err(e) => {
                return Err(MindfallError::Runtime(format!(
                    "open {}: {e}",
                    head_path.display()
                )));
            }
        };
        Self::verify_from_handles(
            ledger_file,
            head_file,
            &ledger_path,
            &head_path,
            true,
            self.anchor_key.as_ref(),
        )
    }

    fn verify_from_handles(
        ledger_file: Option<File>,
        head_file: Option<File>,
        ledger_path: &Path,
        head_path: &Path,
        require_head_when_nonempty: bool,
        anchor_key: Option<&CapabilityKey>,
    ) -> Result<(Vec<LedgerEntry>, String, u64)> {
        let ledger_existed = ledger_file.is_some();
        let mut entries = Vec::new();
        let mut prev_hash = GENESIS_HASH.to_string();
        let mut expected_seq = 1u64;
        let mut seen_ids: BTreeMap<OpIdentity, String> = BTreeMap::new();

        if let Some(file) = ledger_file {
            for (line_no, line_res) in BufReader::new(file).lines().enumerate() {
                let line = line_res.map_err(|e| {
                    MindfallError::Runtime(format!(
                        "read {} line {}: {e}",
                        ledger_path.display(),
                        line_no + 1
                    ))
                })?;
                if line.trim().is_empty() {
                    continue;
                }
                let entry: LedgerEntry = serde_json::from_str(&line).map_err(|e| {
                    MindfallError::Validation(format!(
                        "corrupt ledger JSON at line {}: {e}",
                        line_no + 1
                    ))
                })?;
                if entry.seq != expected_seq {
                    return Err(MindfallError::Validation(format!(
                        "ledger sequence break at line {}: expected {expected_seq}, got {}",
                        line_no + 1,
                        entry.seq
                    )));
                }
                if entry.prev_hash != prev_hash {
                    return Err(MindfallError::Validation(format!(
                        "ledger prev_hash mismatch at seq {}",
                        entry.seq
                    )));
                }
                let recomputed = compute_entry_hash(&prev_hash, &entry)?;
                if !constant_time_eq(recomputed.as_bytes(), entry.entry_hash.as_bytes()) {
                    return Err(MindfallError::Validation(format!(
                        "ledger hash tamper detected at seq {}",
                        entry.seq
                    )));
                }
                if let Some(existing_fp) = seen_ids.get(&entry.identity) {
                    return Err(MindfallError::Validation(format!(
                        "duplicate ledger identity {:?} (prev fp={existing_fp})",
                        entry.identity
                    )));
                }
                seen_ids.insert(entry.identity.clone(), entry.payload_sha256.clone());
                prev_hash = entry.entry_hash.clone();
                expected_seq += 1;
                entries.push(entry);
            }
        }

        let last_seq = entries.len() as u64;
        if let Some(mut hf) = head_file {
            let mut raw = String::new();
            hf.read_to_string(&mut raw).map_err(|e| {
                MindfallError::Runtime(format!("read {}: {e}", head_path.display()))
            })?;
            let head: LedgerHead = serde_json::from_str(&raw)?;
            if head.last_seq != last_seq || head.head_hash != prev_hash {
                return Err(MindfallError::Validation(format!(
                    "ledger head mismatch (truncation/rollback detected): head seq={} hash={}, log seq={} hash={}",
                    head.last_seq, head.head_hash, last_seq, prev_hash
                )));
            }
            if let Some(key) = anchor_key {
                let expected_tag =
                    hmac_sha256_hex(key.as_bytes(), format!("{last_seq}:{prev_hash}").as_bytes());
                match head.anchor_tag_hex {
                    Some(ref got) if constant_time_eq(expected_tag.as_bytes(), got.as_bytes()) => {}
                    _ => {
                        return Err(MindfallError::Validation(
                            "ledger head HMAC anchor verification failed".to_string(),
                        ));
                    }
                }
            } else if head.anchor_tag_hex.is_some() {
                return Err(MindfallError::Validation(
                    "refusing to open HMAC-anchored ledger without anchor key".to_string(),
                ));
            }
        } else if require_head_when_nonempty
            && (last_seq > 0 || (anchor_key.is_some() && ledger_existed))
        {
            return Err(MindfallError::Validation(format!(
                "missing head file '{}' for ledger (entries={last_seq}, keyed={})",
                head_path.display(),
                anchor_key.is_some()
            )));
        }

        Ok((entries, prev_hash, last_seq))
    }

    /// Record a new operation atomically or replay an identical retry.
    /// Serializes concurrent in-process and cross-process writers via an exclusive
    /// advisory lock and re-syncs disk state before assigning the next sequence.
    /// Rejects conflicting payloads under the same `(principal, turn_id, op_ordinal)`.
    pub fn record_or_replay(&mut self, input: LedgerRecordInput) -> Result<LedgerDecision> {
        let lock_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(self.lock_path())
            .map_err(|e| MindfallError::Runtime(format!("open ledger lock: {e}")))?;
        lock_file
            .lock()
            .map_err(|e| MindfallError::Runtime(format!("lock ledger: {e}")))?;

        // Re-sync disk state under exclusive lock so independent TurnLedger instances
        // never emit duplicate sequences or overwrite each other's head.
        let (entries, disk_head_hash, disk_last_seq) = self.read_and_verify_disk()?;
        let mut disk_index: HashMap<OpIdentity, LedgerEntry> =
            HashMap::with_capacity(entries.len());
        for e in entries {
            disk_index.insert(e.identity.clone(), e);
        }
        self.head_hash = disk_head_hash;
        self.last_seq = disk_last_seq;
        self.index = disk_index;

        let payload_sha256 = sha256_hex(&input.canonical_payload);
        if let Some(existing) = self.index.get(&input.identity) {
            if existing.payload_sha256 == payload_sha256 {
                return Ok(LedgerDecision::Replayed(existing.clone()));
            }
            return Err(MindfallError::Validation(format!(
                "idempotency conflict for ({}, {}, {}): payload digest mismatch",
                input.identity.principal, input.identity.turn_id, input.identity.op_ordinal
            )));
        }

        let seq = self
            .last_seq
            .checked_add(1)
            .ok_or_else(|| MindfallError::Validation("ledger sequence overflow".to_string()))?;
        let mut entry = LedgerEntry {
            seq,
            identity: input.identity,
            payload_sha256,
            op_kind: input.op_kind,
            model_version: input.model_version,
            policy_generation: input.policy_generation,
            evidence_revisions: input.evidence_revisions,
            outcome_json: input.outcome_json,
            recorded_at_ns: input.recorded_at_ns,
            prev_hash: self.head_hash.clone(),
            entry_hash: String::new(),
        };
        entry.entry_hash = compute_entry_hash(&self.head_hash, &entry)?;

        let line = serde_json::to_string(&entry)?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.ledger_path())
            .map_err(|e| MindfallError::Runtime(format!("open ledger for append: {e}")))?;
        writeln!(file, "{line}")
            .map_err(|e| MindfallError::Runtime(format!("append ledger: {e}")))?;
        file.sync_all()
            .map_err(|e| MindfallError::Runtime(format!("sync ledger: {e}")))?;

        self.persist_head(seq, &entry.entry_hash)?;
        self.last_seq = seq;
        self.head_hash = entry.entry_hash.clone();
        self.index.insert(entry.identity.clone(), entry.clone());
        Ok(LedgerDecision::Recorded(entry))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn sample_input(turn_id: &str) -> LedgerRecordInput {
        LedgerRecordInput {
            identity: OpIdentity {
                principal: "u1".into(),
                turn_id: turn_id.into(),
                op_ordinal: 1,
            },
            op_kind: "write".into(),
            canonical_payload: b"payload".to_vec(),
            model_version: "v4.1".into(),
            policy_generation: 1,
            evidence_revisions: vec![],
            outcome_json: "{}".into(),
            recorded_at_ns: 100,
        }
    }

    #[test]
    fn verify_existing_dir_fails_closed_without_toctou() {
        let dir = tempdir().unwrap();
        // Missing ledger fails closed and creates no file.
        assert!(TurnLedger::verify_existing_dir(dir.path(), None).is_err());
        assert!(!dir.path().join(TURN_LEDGER_FILENAME).exists());

        // Valid unanchored ledger passes with head_present = true.
        let mut ledger = TurnLedger::open(dir.path(), None).unwrap();
        ledger.record_or_replay(sample_input("t1")).unwrap();
        let (rep, head_present) = TurnLedger::verify_existing_dir(dir.path(), None).unwrap();
        assert_eq!(rep.entries_verified, 1);
        assert!(head_present);

        // Removing head file on non-empty ledger fails closed.
        fs::remove_file(dir.path().join(TURN_LEDGER_HEAD_FILENAME)).unwrap();
        assert!(TurnLedger::verify_existing_dir(dir.path(), None).is_err());

        // HMAC-anchored ledger passes with matching key and fails with wrong key.
        let hmac_dir = tempdir().unwrap();
        let key = CapabilityKey::from_bytes([0xAB; 32]);
        let wrong_key = CapabilityKey::from_bytes([0xCD; 32]);
        let mut h_ledger = TurnLedger::open(hmac_dir.path(), Some(key.clone())).unwrap();
        h_ledger.record_or_replay(sample_input("t2")).unwrap();
        let (h_rep, h_head) =
            TurnLedger::verify_existing_dir(hmac_dir.path(), Some(key.clone())).unwrap();
        assert_eq!(h_rep.entries_verified, 1);
        assert!(h_head);
        assert!(TurnLedger::verify_existing_dir(hmac_dir.path(), Some(wrong_key)).is_err());

        // Tampering with the ledger JSONL fails closed.
        let raw = fs::read_to_string(hmac_dir.path().join(TURN_LEDGER_FILENAME)).unwrap();
        fs::write(
            hmac_dir.path().join(TURN_LEDGER_FILENAME),
            raw.replace("payload", "tampered"),
        )
        .unwrap();
        assert!(TurnLedger::verify_existing_dir(hmac_dir.path(), Some(key.clone())).is_err());

        // Anchored ledger MUST refuse unkeyed open (prevents silent HMAC downgrade).
        let dg_dir = tempdir().unwrap();
        let mut dg_ledger = TurnLedger::open(dg_dir.path(), Some(key.clone())).unwrap();
        dg_ledger.record_or_replay(sample_input("t_dg")).unwrap();
        assert!(TurnLedger::open(dg_dir.path(), None).is_err());

        // Empty or whitespace-only ledger with anchor key and missing head MUST fail closed.
        let empty_dir = tempdir().unwrap();
        fs::write(empty_dir.path().join(TURN_LEDGER_FILENAME), "   \n").unwrap();
        assert!(TurnLedger::verify_existing_dir(empty_dir.path(), Some(key)).is_err());
    }

    #[test]
    fn concurrent_writers_and_verifier_stay_consistent() {
        use std::sync::Arc;
        use std::thread;

        let dir = tempdir().unwrap();
        let path = Arc::new(dir.path().to_path_buf());
        let key = Arc::new(CapabilityKey::from_bytes([0x77; 32]));

        // Seed 1 entry so verifier always observes an existing ledger.
        let mut seed = TurnLedger::open(&*path, Some((*key).clone())).unwrap();
        seed.record_or_replay(sample_input("seed")).unwrap();

        let mut handles = Vec::new();
        for t in 0..4usize {
            let p = Arc::clone(&path);
            let k = Arc::clone(&key);
            handles.push(thread::spawn(move || {
                let mut l = TurnLedger::open(&*p, Some((*k).clone())).unwrap();
                for i in 0..4usize {
                    let inp = sample_input(&format!("t{t}_op{i}"));
                    match l.record_or_replay(inp).unwrap() {
                        LedgerDecision::Recorded(_) => {}
                        LedgerDecision::Replayed(e) => panic!("unexpected replay: {e:?}"),
                    }
                }
            }));
        }

        let vp = Arc::clone(&path);
        let vk = Arc::clone(&key);
        let verifier = thread::spawn(move || {
            for _ in 0..20 {
                let (rep, head_ok) =
                    TurnLedger::verify_existing_dir(&*vp, Some((*vk).clone())).unwrap();
                assert!(head_ok);
                assert!(rep.entries_verified >= 1);
            }
        });

        for h in handles {
            h.join().unwrap();
        }
        verifier.join().unwrap();

        let (final_rep, head_ok) =
            TurnLedger::verify_existing_dir(&*path, Some((*key).clone())).unwrap();
        assert!(head_ok);
        assert_eq!(final_rep.entries_verified, 17);
    }
}
