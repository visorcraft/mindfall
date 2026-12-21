use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{MindfallError, Result};
use crate::store::MemoryRecord;

/// Permitted operations carried on a turn authorization context and capability token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermittedOps {
    pub read: bool,
    pub write: bool,
    pub supersede: bool,
    pub retire: bool,
    pub draft: bool,
    pub attach_device: bool,
}

impl PermittedOps {
    pub fn read_only() -> Self {
        Self {
            read: true,
            write: false,
            supersede: false,
            retire: false,
            draft: false,
            attach_device: false,
        }
    }

    pub fn full_access() -> Self {
        Self {
            read: true,
            write: true,
            supersede: true,
            retire: true,
            draft: true,
            attach_device: true,
        }
    }

    pub fn intersection(&self, other: &Self) -> Self {
        Self {
            read: self.read && other.read,
            write: self.write && other.write,
            supersede: self.supersede && other.supersede,
            retire: self.retire && other.retire,
            draft: self.draft && other.draft,
            attach_device: self.attach_device && other.attach_device,
        }
    }

    /// Returns `true` iff every permission requested by `self` is granted by `superset`.
    pub fn is_subset_of(&self, superset: &Self) -> bool {
        (!self.read || superset.read)
            && (!self.write || superset.write)
            && (!self.supersede || superset.supersede)
            && (!self.retire || superset.retire)
            && (!self.draft || superset.draft)
            && (!self.attach_device || superset.attach_device)
    }
}

/// Immutable per-turn authorization context separating transaction time (`txn_snapshot_hlc`)
/// from valid time (`valid_time_ns`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnAuthContext {
    pub principal: String,
    pub tenant_id: i64,
    pub permitted_repos: BTreeSet<i64>,
    pub permitted_ops: PermittedOps,
    pub policy_generation: u64,
    pub auth_expires_at_ns: i64,
    pub txn_snapshot_hlc: u64,
    pub valid_time_ns: Option<i64>,
    pub model_fingerprint: String,
    pub tokenizer_fingerprint: String,
    pub turn_id: String,
}

/// Close an adjacent valid-time interval `[valid_from_ts, next_valid_from_ts - 1]` safely.
///
/// Rejects integer underflow (`i64::MIN`) and non-increasing timestamps (identical or
/// inverted concurrent revisions).
pub fn close_interval_end(valid_from_ts: i64, next_valid_from_ts: i64) -> Result<i64> {
    let closed_end = next_valid_from_ts.checked_sub(1).ok_or_else(|| {
        MindfallError::Validation(format!(
            "valid_to_ts underflow closing interval before {next_valid_from_ts}"
        ))
    })?;
    if next_valid_from_ts <= valid_from_ts || closed_end < valid_from_ts {
        return Err(MindfallError::Validation(format!(
            "cannot close valid-time interval [{valid_from_ts}, {next_valid_from_ts}): non-increasing timestamps"
        )));
    }
    Ok(closed_end)
}

/// Verify that `rec` is eligible under `auth` before candidate disclosure, scoring,
/// traversal, aggregation, or device attachment.
pub fn check_row_eligibility(
    rec: &MemoryRecord,
    auth: &TurnAuthContext,
    now_ns: i64,
    active_policy_generation: u64,
) -> Result<()> {
    if now_ns > auth.auth_expires_at_ns {
        return Err(MindfallError::Authorization(
            "turn authorization has expired".to_string(),
        ));
    }
    if auth.policy_generation != active_policy_generation {
        return Err(MindfallError::Authorization(format!(
            "stale policy_generation {} (active={})",
            auth.policy_generation, active_policy_generation
        )));
    }
    if !auth.permitted_ops.read {
        return Err(MindfallError::Authorization(
            "principal lacks read permission".to_string(),
        ));
    }
    if rec.tenant_id != auth.tenant_id {
        return Err(MindfallError::Authorization(
            "cross-tenant memory access denied".to_string(),
        ));
    }
    if !auth.permitted_repos.contains(&rec.repo_id) {
        return Err(MindfallError::Authorization(format!(
            "repository {} is not authorized for principal '{}'",
            rec.repo_id, auth.principal
        )));
    }
    match auth.valid_time_ns {
        Some(tv) => {
            if rec.valid_from_ts > tv || rec.valid_to_ts < tv {
                return Err(MindfallError::Authorization(format!(
                    "memory {} is outside valid_time_ns={tv}",
                    rec.id
                )));
            }
        }
        None => {
            if rec.state != "active" {
                return Err(MindfallError::Authorization(format!(
                    "memory {} is not active (state='{}')",
                    rec.id, rec.state
                )));
            }
        }
    }
    Ok(())
}

/// Secret signing key for authenticating opaque `MemoryCapability` handles.
#[derive(Clone, PartialEq, Eq)]
pub struct CapabilityKey([u8; 32]);

impl CapabilityKey {
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// Standard RFC 2104 HMAC-SHA256 using the workspace's existing `sha2` crate.
fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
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
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&out);
    arr
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Opaque HMAC-authenticated capability binding memory identity, scope, snapshot,
/// model/tokenizer fingerprints, page generation, and byte/token slices.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryCapability {
    pub handle_id: String,
    pub memory_ids: Vec<i64>,
    pub revisions: Vec<u64>,
    pub content_sha256: String,
    pub principal: String,
    pub tenant_id: i64,
    pub permitted_repos: BTreeSet<i64>,
    pub permitted_ops: PermittedOps,
    pub policy_generation: u64,
    pub txn_snapshot_hlc: u64,
    pub valid_time_ns: Option<i64>,
    pub byte_range: Option<(usize, usize)>,
    pub token_range: Option<(usize, usize)>,
    pub expires_at_ns: i64,
    pub model_fingerprint: String,
    pub tokenizer_fingerprint: String,
    pub adapter_fingerprint: String,
    pub page_generation: u64,
    pub tag_hex: String,
}

impl MemoryCapability {
    fn canonical_payload(&self) -> Result<Vec<u8>> {
        let mut unsigned = self.clone();
        unsigned.tag_hex.clear();
        Ok(serde_json::to_vec(&unsigned)?)
    }
}

/// Input parameters for minting a new `MemoryCapability`.
#[derive(Debug, Clone)]
pub struct MintRequest {
    pub handle_id: String,
    pub memory_ids: Vec<i64>,
    pub revisions: Vec<u64>,
    pub content_sha256: String,
    pub byte_range: Option<(usize, usize)>,
    pub token_range: Option<(usize, usize)>,
    pub expires_at_ns: i64,
    pub adapter_fingerprint: String,
}

/// Mints, verifies, revokes, and intersects `MemoryCapability` handles fail-closed.
pub struct CapabilityIssuer {
    key: CapabilityKey,
    active_policy_generation: u64,
    active_page_generation: u64,
    revoked_handles: BTreeSet<String>,
}

impl CapabilityIssuer {
    pub fn new(
        key: CapabilityKey,
        active_policy_generation: u64,
        active_page_generation: u64,
    ) -> Self {
        Self {
            key,
            active_policy_generation,
            active_page_generation,
            revoked_handles: BTreeSet::new(),
        }
    }

    pub fn active_policy_generation(&self) -> u64 {
        self.active_policy_generation
    }

    pub fn active_page_generation(&self) -> u64 {
        self.active_page_generation
    }

    pub fn revoke(&mut self, handle_id: impl Into<String>) {
        self.revoked_handles.insert(handle_id.into());
    }

    pub fn bump_policy_generation(&mut self) -> u64 {
        self.active_policy_generation = self.active_policy_generation.saturating_add(1);
        self.active_policy_generation
    }

    pub fn bump_page_generation(&mut self) -> u64 {
        self.active_page_generation = self.active_page_generation.saturating_add(1);
        self.active_page_generation
    }

    fn sign(&self, cap: &MemoryCapability) -> Result<String> {
        let payload = cap.canonical_payload()?;
        let mac = hmac_sha256(self.key.as_bytes(), &payload);
        Ok(to_hex(&mac))
    }

    fn validate_ranges(
        byte_range: Option<(usize, usize)>,
        token_range: Option<(usize, usize)>,
    ) -> Result<()> {
        if let Some((start, end)) = byte_range {
            if start > end {
                return Err(MindfallError::Validation(format!(
                    "invalid byte_range ({start}, {end})"
                )));
            }
        }
        if let Some((start, end)) = token_range {
            if start > end {
                return Err(MindfallError::Validation(format!(
                    "invalid token_range ({start}, {end})"
                )));
            }
        }
        Ok(())
    }

    pub fn mint(&self, auth: &TurnAuthContext, req: MintRequest) -> Result<MemoryCapability> {
        if req.handle_id.trim().is_empty() {
            return Err(MindfallError::Validation(
                "capability handle_id must not be empty".to_string(),
            ));
        }
        if req.memory_ids.len() != req.revisions.len() {
            return Err(MindfallError::Validation(
                "memory_ids and revisions length mismatch".to_string(),
            ));
        }
        if auth.policy_generation != self.active_policy_generation {
            return Err(MindfallError::Authorization(
                "cannot mint capability under stale policy_generation".to_string(),
            ));
        }
        Self::validate_ranges(req.byte_range, req.token_range)?;
        let capped_expiry = req.expires_at_ns.min(auth.auth_expires_at_ns);
        let mut cap = MemoryCapability {
            handle_id: req.handle_id,
            memory_ids: req.memory_ids,
            revisions: req.revisions,
            content_sha256: req.content_sha256,
            principal: auth.principal.clone(),
            tenant_id: auth.tenant_id,
            permitted_repos: auth.permitted_repos.clone(),
            permitted_ops: auth.permitted_ops,
            policy_generation: auth.policy_generation,
            txn_snapshot_hlc: auth.txn_snapshot_hlc,
            valid_time_ns: auth.valid_time_ns,
            byte_range: req.byte_range,
            token_range: req.token_range,
            expires_at_ns: capped_expiry,
            model_fingerprint: auth.model_fingerprint.clone(),
            tokenizer_fingerprint: auth.tokenizer_fingerprint.clone(),
            adapter_fingerprint: req.adapter_fingerprint,
            page_generation: self.active_page_generation,
            tag_hex: String::new(),
        };
        cap.tag_hex = self.sign(&cap)?;
        Ok(cap)
    }

    /// Fail-closed verification checking HMAC authenticity, revocation, expiry,
    /// policy/page generation, principal/tenant/repo/op scope, snapshot, and model bindings.
    pub fn verify(
        &self,
        cap: &MemoryCapability,
        auth: &TurnAuthContext,
        now_ns: i64,
        required_op: &PermittedOps,
    ) -> Result<()> {
        let expected_tag = self.sign(cap)?;
        if !constant_time_eq(expected_tag.as_bytes(), cap.tag_hex.as_bytes()) {
            return Err(MindfallError::Authorization(
                "forged or tampered memory capability tag".to_string(),
            ));
        }
        Self::validate_ranges(cap.byte_range, cap.token_range)?;
        if self.revoked_handles.contains(&cap.handle_id) {
            return Err(MindfallError::Authorization(format!(
                "capability '{}' has been revoked",
                cap.handle_id
            )));
        }
        if now_ns > cap.expires_at_ns || now_ns > auth.auth_expires_at_ns {
            return Err(MindfallError::Authorization(format!(
                "capability '{}' has expired",
                cap.handle_id
            )));
        }
        if cap.policy_generation != self.active_policy_generation
            || auth.policy_generation != self.active_policy_generation
        {
            return Err(MindfallError::Authorization(
                "capability policy_generation does not match active policy".to_string(),
            ));
        }
        if cap.page_generation != self.active_page_generation {
            return Err(MindfallError::Authorization(format!(
                "stale capability page_generation {} (active={})",
                cap.page_generation, self.active_page_generation
            )));
        }
        if cap.tenant_id != auth.tenant_id {
            return Err(MindfallError::Authorization(
                "capability tenant mismatch".to_string(),
            ));
        }
        if cap.principal != auth.principal {
            return Err(MindfallError::Authorization(
                "capability principal mismatch".to_string(),
            ));
        }
        if cap.txn_snapshot_hlc != auth.txn_snapshot_hlc {
            return Err(MindfallError::Authorization(
                "capability txn_snapshot_hlc mismatch".to_string(),
            ));
        }
        if cap.valid_time_ns != auth.valid_time_ns {
            return Err(MindfallError::Authorization(
                "capability valid_time_ns mismatch".to_string(),
            ));
        }
        if cap.model_fingerprint != auth.model_fingerprint {
            return Err(MindfallError::Authorization(
                "capability model_fingerprint mismatch".to_string(),
            ));
        }
        if cap.tokenizer_fingerprint != auth.tokenizer_fingerprint {
            return Err(MindfallError::Authorization(
                "capability tokenizer_fingerprint mismatch".to_string(),
            ));
        }
        if !required_op.is_subset_of(&cap.permitted_ops)
            || !required_op.is_subset_of(&auth.permitted_ops)
        {
            return Err(MindfallError::Authorization(
                "capability does not permit requested operation".to_string(),
            ));
        }
        if !cap.permitted_repos.is_subset(&auth.permitted_repos) {
            return Err(MindfallError::Authorization(
                "capability repository scope exceeds turn authorization".to_string(),
            ));
        }
        Ok(())
    }

    /// Derive a capability for evidence aggregated from multiple source capabilities.
    /// The derived handle inherits strictly the intersection of source permissions and repos.
    pub fn derive_intersection_capability(
        &self,
        parents: &[&MemoryCapability],
        auth: &TurnAuthContext,
        now_ns: i64,
        new_handle_id: String,
        new_content_sha256: String,
        adapter_fingerprint: String,
    ) -> Result<MemoryCapability> {
        if parents.is_empty() {
            return Err(MindfallError::Validation(
                "cannot derive intersection capability from empty parent list".to_string(),
            ));
        }
        let read_req = PermittedOps::read_only();
        for p in parents {
            self.verify(p, auth, now_ns, &read_req)?;
        }
        let mut repos = parents[0].permitted_repos.clone();
        let mut ops = parents[0].permitted_ops;
        let mut min_expiry = parents[0].expires_at_ns;
        let mut mem_ids = Vec::new();
        let mut revs = Vec::new();
        for p in parents {
            repos = repos
                .intersection(&p.permitted_repos)
                .copied()
                .collect::<BTreeSet<i64>>();
            ops = ops.intersection(&p.permitted_ops);
            min_expiry = min_expiry.min(p.expires_at_ns);
            mem_ids.extend_from_slice(&p.memory_ids);
            revs.extend_from_slice(&p.revisions);
        }
        let mut cap = MemoryCapability {
            handle_id: new_handle_id,
            memory_ids: mem_ids,
            revisions: revs,
            content_sha256: new_content_sha256,
            principal: auth.principal.clone(),
            tenant_id: auth.tenant_id,
            permitted_repos: repos,
            permitted_ops: ops,
            policy_generation: auth.policy_generation,
            txn_snapshot_hlc: auth.txn_snapshot_hlc,
            valid_time_ns: auth.valid_time_ns,
            byte_range: None,
            token_range: None,
            expires_at_ns: min_expiry.min(auth.auth_expires_at_ns),
            model_fingerprint: auth.model_fingerprint.clone(),
            tokenizer_fingerprint: auth.tokenizer_fingerprint.clone(),
            adapter_fingerprint,
            page_generation: self.active_page_generation,
            tag_hex: String::new(),
        };
        cap.tag_hex = self.sign(&cap)?;
        Ok(cap)
    }
}
