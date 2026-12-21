use std::sync::atomic::{compiler_fence, Ordering};

use serde::{Deserialize, Serialize};

use crate::error::{MindfallError, Result};

/// Explicit lifecycle states for capability-pinned memory pages (P4.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PageState {
    Created,
    Authenticated,
    Authorized,
    Leased,
    Mapped,
    Attached,
    Executing,
    Fenced,
    Detached,
    Scrubbed,
    Released,
}

/// Security header validated before any buffer mapping or attachment (P4.2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageSecurityHeader {
    pub page_id: u64,
    pub principal_id: i64,
    pub policy_generation: u64,
    pub representation_fp: String,
    pub dims: Vec<usize>,
    pub element_bytes: usize,
    pub payload_len: usize,
    pub signature_hex: String,
}

/// Generation-tagged lease handle binding a caller to one authorized page lifecycle (P4.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PageLeaseHandle {
    pub page_id: u64,
    pub lease_generation: u64,
    pub principal_id: i64,
    pub policy_generation: u64,
}

/// Capability-pinned software-isolated memory page enforcing strict lifecycle ordering
/// and zero-fill scrubbing before reuse or release (P4.2).
#[derive(Debug, Clone)]
pub struct ManagedMemoryPage {
    header: PageSecurityHeader,
    state: PageState,
    lease_generation: u64,
    active_leases: usize,
    buffer: Vec<u8>,
}

/// Validate page security metadata with overflow-checked dimension arithmetic before
/// mapping any payload bytes into execution memory (P4.2).
pub fn validate_header_before_map(
    header: &PageSecurityHeader,
    expected_fp: &str,
    expected_sig: &str,
    min_policy_gen: u64,
) -> Result<usize> {
    if header.signature_hex.is_empty() || expected_sig.is_empty() {
        return Err(MindfallError::Authorization(
            "missing page signature (fail closed)".to_string(),
        ));
    }
    if header.signature_hex != expected_sig {
        return Err(MindfallError::Authorization(format!(
            "page {} signature mismatch",
            header.page_id
        )));
    }
    if header.representation_fp != expected_fp {
        return Err(MindfallError::Validation(format!(
            "page {} representation fingerprint mismatch: got '{}', expected '{}'",
            header.page_id, header.representation_fp, expected_fp
        )));
    }
    if header.policy_generation < min_policy_gen {
        return Err(MindfallError::Authorization(format!(
            "page {} policy_generation {} revoked (min required {min_policy_gen})",
            header.page_id, header.policy_generation
        )));
    }
    if header.element_bytes == 0 || header.dims.is_empty() {
        return Err(MindfallError::Validation(format!(
            "page {} dims and element_bytes must be non-empty/non-zero",
            header.page_id
        )));
    }
    let mut total_elems: usize = 1;
    for &d in &header.dims {
        if d == 0 {
            return Err(MindfallError::Validation(format!(
                "page {} contains zero dimension",
                header.page_id
            )));
        }
        total_elems = total_elems.checked_mul(d).ok_or_else(|| {
            MindfallError::Validation(format!(
                "page {} dimension product overflow",
                header.page_id
            ))
        })?;
    }
    let computed_bytes = total_elems
        .checked_mul(header.element_bytes)
        .ok_or_else(|| {
            MindfallError::Validation(format!("page {} byte length overflow", header.page_id))
        })?;
    if header.payload_len != computed_bytes {
        return Err(MindfallError::Validation(format!(
            "page {} payload_len {} != computed {} bytes",
            header.page_id, header.payload_len, computed_bytes
        )));
    }
    Ok(computed_bytes)
}

impl ManagedMemoryPage {
    pub fn new(header: PageSecurityHeader, buffer: Vec<u8>) -> Result<Self> {
        if buffer.len() != header.payload_len {
            return Err(MindfallError::Validation(format!(
                "page {} buffer len {} != header payload_len {}",
                header.page_id,
                buffer.len(),
                header.payload_len
            )));
        }
        Ok(Self {
            header,
            state: PageState::Created,
            lease_generation: 0,
            active_leases: 0,
            buffer,
        })
    }

    pub fn state(&self) -> PageState {
        self.state
    }

    pub fn header(&self) -> &PageSecurityHeader {
        &self.header
    }

    pub fn buffer(&self) -> &[u8] {
        &self.buffer
    }

    pub fn active_leases(&self) -> usize {
        self.active_leases
    }

    pub fn authenticate(&mut self, expected_sig: &str, expected_fp: &str) -> Result<()> {
        if self.state != PageState::Created {
            return Err(MindfallError::Validation(format!(
                "page {} cannot authenticate from {:?}",
                self.header.page_id, self.state
            )));
        }
        validate_header_before_map(&self.header, expected_fp, expected_sig, 0)?;
        self.state = PageState::Authenticated;
        Ok(())
    }

    pub fn authorize(&mut self, req_principal: i64, min_policy_gen: u64) -> Result<()> {
        if self.state != PageState::Authenticated {
            return Err(MindfallError::Validation(format!(
                "page {} cannot authorize from {:?}",
                self.header.page_id, self.state
            )));
        }
        if req_principal != self.header.principal_id {
            return Err(MindfallError::Authorization(format!(
                "page {} principal mismatch: caller={req_principal}, owner={}",
                self.header.page_id, self.header.principal_id
            )));
        }
        if self.header.policy_generation < min_policy_gen {
            return Err(MindfallError::Authorization(format!(
                "page {} policy_generation {} revoked (min={min_policy_gen})",
                self.header.page_id, self.header.policy_generation
            )));
        }
        self.state = PageState::Authorized;
        Ok(())
    }

    pub fn lease(&mut self, req_principal: i64, min_policy_gen: u64) -> Result<PageLeaseHandle> {
        if self.state != PageState::Authorized && self.state != PageState::Leased {
            return Err(MindfallError::Validation(format!(
                "page {} cannot lease from {:?}",
                self.header.page_id, self.state
            )));
        }
        if req_principal != self.header.principal_id
            || self.header.policy_generation < min_policy_gen
        {
            return Err(MindfallError::Authorization(format!(
                "page {} lease denied for principal={req_principal}, min_policy={min_policy_gen}",
                self.header.page_id
            )));
        }
        self.lease_generation = self.lease_generation.saturating_add(1);
        self.active_leases = self.active_leases.saturating_add(1);
        self.state = PageState::Leased;
        Ok(PageLeaseHandle {
            page_id: self.header.page_id,
            lease_generation: self.lease_generation,
            principal_id: req_principal,
            policy_generation: self.header.policy_generation,
        })
    }

    fn verify_handle(&self, handle: PageLeaseHandle, min_policy_gen: u64) -> Result<()> {
        if handle.page_id != self.header.page_id
            || handle.lease_generation != self.lease_generation
            || handle.principal_id != self.header.principal_id
            || handle.policy_generation < min_policy_gen
            || self.header.policy_generation < min_policy_gen
        {
            return Err(MindfallError::Authorization(format!(
                "page {} lease handle rejected (stale, cross-principal, or revoked)",
                self.header.page_id
            )));
        }
        Ok(())
    }

    pub fn map(&mut self, handle: PageLeaseHandle, min_policy_gen: u64) -> Result<()> {
        if self.state != PageState::Leased {
            return Err(MindfallError::Validation(format!(
                "page {} cannot map from {:?}",
                self.header.page_id, self.state
            )));
        }
        self.verify_handle(handle, min_policy_gen)?;
        self.state = PageState::Mapped;
        Ok(())
    }

    pub fn attach(&mut self, handle: PageLeaseHandle, min_policy_gen: u64) -> Result<()> {
        if self.state != PageState::Mapped {
            return Err(MindfallError::Validation(format!(
                "page {} cannot attach from {:?}",
                self.header.page_id, self.state
            )));
        }
        self.verify_handle(handle, min_policy_gen)?;
        self.state = PageState::Attached;
        Ok(())
    }

    pub fn begin_execute(&mut self, handle: PageLeaseHandle, min_policy_gen: u64) -> Result<()> {
        if self.state != PageState::Attached {
            return Err(MindfallError::Validation(format!(
                "page {} cannot execute from {:?}",
                self.header.page_id, self.state
            )));
        }
        self.verify_handle(handle, min_policy_gen)?;
        self.state = PageState::Executing;
        Ok(())
    }

    pub fn fence(&mut self) -> Result<()> {
        if self.state != PageState::Executing {
            return Err(MindfallError::Validation(format!(
                "page {} cannot fence from {:?}",
                self.header.page_id, self.state
            )));
        }
        compiler_fence(Ordering::SeqCst);
        self.state = PageState::Fenced;
        Ok(())
    }

    pub fn detach(&mut self) -> Result<()> {
        if self.state != PageState::Fenced {
            return Err(MindfallError::Validation(format!(
                "page {} cannot detach from {:?} (must fence first)",
                self.header.page_id, self.state
            )));
        }
        self.active_leases = 0;
        self.state = PageState::Detached;
        Ok(())
    }

    /// Zero-fill every byte of the backing buffer and verify zero residual data before
    /// permitting release or reuse across principals (P4.2).
    pub fn scrub(&mut self) -> Result<()> {
        if self.state != PageState::Detached {
            return Err(MindfallError::Validation(format!(
                "page {} cannot scrub from {:?} (must detach first)",
                self.header.page_id, self.state
            )));
        }
        for byte in &mut self.buffer {
            unsafe {
                std::ptr::write_volatile(byte, 0u8);
            }
        }
        compiler_fence(Ordering::SeqCst);
        if self.buffer.iter().any(|&b| b != 0) {
            return Err(MindfallError::Runtime(format!(
                "page {} scrub verification failed",
                self.header.page_id
            )));
        }
        self.state = PageState::Scrubbed;
        Ok(())
    }

    pub fn release(&mut self) -> Result<()> {
        if self.state != PageState::Scrubbed {
            return Err(MindfallError::Validation(format!(
                "page {} cannot release from {:?} (must scrub first)",
                self.header.page_id, self.state
            )));
        }
        self.state = PageState::Released;
        Ok(())
    }
}
