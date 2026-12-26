//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 25 runtime:
//! - **Capability-Gated Cross-Container IPC Portal** ([`VtxIpcPortal`]): directional grant tokens,
//!   explicit & crash-triggered revocation, bounded frame payloads, SHA-256 content-addressed
//!   artifact receipt binding, and fail-closed rejection of revoked, forged, wrong-domain, or
//!   oversized transfers with `0` steady-state heap allocations.
//! - **3-Generation Transactional Checkpoint & Rollback Ledger** ([`CrnVtx25RollbackLedger`]):
//!   immutable `Recovery`, last-known-good `Stable`, and trial `Candidate` slots with strict
//!   monotonic anti-rollback generation counters, AES-256-GCM authenticated 128-byte `CRNVTX25`
//!   receipts, zero-allocation receipt verification ([`verify_crnvtx25_receipt_noalloc`]), and
//!   automatic fail-closed revert (`Candidate -> Stable` and `Stable -> Recovery`).
//! - **Interactive 60 Hz Priority & Track-F Build-Worker Cancellation Arbiter**
//!   ([`VtxWorkerBudgetArbiter`]): enforces `< 16.6 ms` interactive p99 frame/input latency budget,
//!   blocks worker resource starvation, performs `< 100 ms` deterministic worker cancellation with
//!   immediate IPC grant revocation, and tracks zero-leak page/handle/grant accounting across
//!   100+ cancelled worker cycles.
//! - Fail-closed [`VtxIpcBuildBudgetSummary`] with zero-allocation JSON serialization
//!   ([`VtxIpcBuildBudgetSummary::write_json_into`]).

#![forbid(unsafe_code)]

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};
use sha2::{Digest, Sha256};

use crate::vtx_host_services::crc32_ieee_fast;

// ============================================================================
// Phase 25 Architectural Constants
// ============================================================================

/// Maximum inline capability grants in [`VtxIpcPortal`].
pub const VTX_IPC_MAX_GRANTS: usize = 16;
/// Maximum inline queued frames in [`VtxIpcPortal`].
pub const VTX_IPC_RING_SLOTS: usize = 16;
/// Maximum bounded payload bytes per cross-container IPC frame (`512 B`).
pub const VTX_IPC_MAX_FRAME_BYTES: usize = 512;

/// Magic header for AEAD-authenticated 3-generation rollback receipts (`"CRNVTX25"`).
pub const CRNVTX25_MAGIC: [u8; 8] = *b"CRNVTX25";
/// Format version for `CRNVTX25` receipts.
pub const CRNVTX25_VERSION: u32 = 1;
/// Exact wire size of one authenticated `CRNVTX25` ledger receipt (`128 B`).
pub const CRNVTX25_RECEIPT_BYTES: usize = 128;

/// Interactive 60 Hz desktop/VR frame & input latency ceiling (`16,600 µs` = 16.6 ms).
pub const VTX_INTERACTIVE_FRAME_BUDGET_US: u64 = 16_600;
/// Track-F build-worker cancellation + grant revocation latency ceiling (`100,000 µs` = 100 ms).
pub const VTX_WORKER_CANCEL_BUDGET_US: u64 = 100_000;
/// Maximum concurrent Track-F build workers tracked inline.
pub const VTX_MAX_ACTIVE_WORKERS: usize = 8;
/// Inline circular sample window for exact zero-allocation p99 interactive latency calculation.
pub const VTX_LATENCY_WINDOW: usize = 64;

/// Fixed container IDs used in Phase 25 live silicon verification.
pub const VTX_P25_LINUX_INTERACTIVE_ID: u32 = 10;
/// OVMF Windows-ready container exchanging capability-granted IPC with Linux interactive container.
pub const VTX_P25_OVMF_PEER_ID: u32 = 20;
/// Rogue unauthorized container probing cross-domain IPC isolation.
pub const VTX_P25_ROGUE_ID: u32 = 30;
/// Base ID for disposable Track-F build worker lifecycles (`100..`).
pub const VTX_P25_WORKER_BASE_ID: u32 = 100;

fn is_all_zero(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b == 0)
}

/// Computes content-addressed SHA-256 digest of `data` with zero heap allocations.
#[inline]
pub fn sha256_noalloc(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    let d = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&d);
    out
}

/// Verifies that `payload` matches its content-addressed SHA-256 artifact receipt (`0` allocs).
#[inline]
pub fn verify_artifact_receipt(payload: &[u8], expected_sha256: &[u8; 32]) -> bool {
    !payload.is_empty()
        && !is_all_zero(expected_sha256)
        && sha256_noalloc(payload) == *expected_sha256
}

// ============================================================================
// Part 1: Capability-Gated Zero-Copy Cross-Container IPC Portal (`VtxIpcPortal`)
// ============================================================================

/// Fail-closed error returned by [`VtxIpcPortal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxIpcError {
    InvalidParams,
    GrantTableFull,
    GrantNotFound,
    GrantRevoked,
    WrongSender,
    WrongReceiver,
    FrameTooLarge,
    RingFull,
    RingEmpty,
    OutputBufferTooSmall,
    ReceiptDigestMismatch,
}

/// One inline directional cross-container IPC capability grant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxIpcGrant {
    pub active: bool,
    pub revoked: bool,
    pub token: u64,
    pub sender_container: u32,
    pub receiver_container: u32,
    pub max_frame_bytes: u16,
    pub sends_ok: u64,
    pub recvs_ok: u64,
}

/// Content-addressed receipt returned on every verified cross-container IPC transfer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxIpcReceipt {
    pub seq: u64,
    pub grant_token: u64,
    pub sender_container: u32,
    pub receiver_container: u32,
    pub len: u16,
    pub crc32: u32,
    pub sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IpcRingSlot {
    occupied: bool,
    receipt: VtxIpcReceipt,
    data: [u8; VTX_IPC_MAX_FRAME_BYTES],
}

impl Default for IpcRingSlot {
    fn default() -> Self {
        Self {
            occupied: false,
            receipt: VtxIpcReceipt::default(),
            data: [0u8; VTX_IPC_MAX_FRAME_BYTES],
        }
    }
}

/// Zero-allocation capability-gated cross-container ring/page IPC portal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxIpcPortal {
    grants: [VtxIpcGrant; VTX_IPC_MAX_GRANTS],
    ring: [IpcRingSlot; VTX_IPC_RING_SLOTS],
    next_token_seq: u64,
    next_frame_seq: u64,
    pub grants_issued: u64,
    pub grants_revoked: u64,
    pub frames_sent: u64,
    pub frames_received: u64,
    pub frames_purged_on_revoke: u64,
    pub unauthorized_rejected: u64,
}

impl VtxIpcPortal {
    /// Creates an empty zero-allocation cross-container IPC portal.
    pub fn new() -> Self {
        Self {
            grants: [VtxIpcGrant::default(); VTX_IPC_MAX_GRANTS],
            ring: [IpcRingSlot::default(); VTX_IPC_RING_SLOTS],
            next_token_seq: 1,
            next_frame_seq: 1,
            grants_issued: 0,
            grants_revoked: 0,
            frames_sent: 0,
            frames_received: 0,
            frames_purged_on_revoke: 0,
            unauthorized_rejected: 0,
        }
    }

    /// Returns the number of currently active (non-revoked) capability grants.
    #[inline]
    pub fn active_grant_count(&self) -> usize {
        self.grants
            .iter()
            .filter(|g| g.active && !g.revoked)
            .count()
    }

    /// Returns the number of currently queued frames across all rings.
    #[inline]
    pub fn pending_frame_count(&self) -> usize {
        self.ring.iter().filter(|s| s.occupied).count()
    }

    /// Returns active (non-revoked) grants belonging to `container_id`.
    #[inline]
    pub fn container_active_grants(&self, container_id: u32) -> usize {
        self.grants
            .iter()
            .filter(|g| {
                g.active
                    && !g.revoked
                    && (g.sender_container == container_id || g.receiver_container == container_id)
            })
            .count()
    }

    /// Issues a directional capability grant token allowing `sender_container -> receiver_container`
    /// transfers up to `max_frame_bytes` with `0` heap allocations.
    pub fn issue_grant(
        &mut self,
        sender_container: u32,
        receiver_container: u32,
        max_frame_bytes: u16,
    ) -> Result<u64, VtxIpcError> {
        if sender_container == 0
            || receiver_container == 0
            || sender_container == receiver_container
            || max_frame_bytes == 0
            || usize::from(max_frame_bytes) > VTX_IPC_MAX_FRAME_BYTES
        {
            self.unauthorized_rejected = self.unauthorized_rejected.saturating_add(1);
            return Err(VtxIpcError::InvalidParams);
        }
        // Reuse free or previously-revoked slot so long-lived worker churn never exhausts table!
        let Some(slot) = self.grants.iter_mut().find(|g| !g.active || g.revoked) else {
            return Err(VtxIpcError::GrantTableFull);
        };
        let seq = self.next_token_seq;
        self.next_token_seq = self.next_token_seq.wrapping_add(1).max(1);
        let token = (seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xC4A0_2500_0000_0001) | 1;
        *slot = VtxIpcGrant {
            active: true,
            revoked: false,
            token,
            sender_container,
            receiver_container,
            max_frame_bytes,
            sends_ok: 0,
            recvs_ok: 0,
        };
        self.grants_issued = self.grants_issued.saturating_add(1);
        Ok(token)
    }

    /// Sends one bounded frame through an owned active grant token, computing its content-addressed
    /// SHA-256 and IEEE CRC32 receipt with `0` heap allocations.
    pub fn send_frame(
        &mut self,
        sender_container: u32,
        grant_token: u64,
        payload: &[u8],
    ) -> Result<VtxIpcReceipt, VtxIpcError> {
        if sender_container == 0 || grant_token == 0 || payload.is_empty() {
            self.unauthorized_rejected = self.unauthorized_rejected.saturating_add(1);
            return Err(VtxIpcError::InvalidParams);
        }
        let Some(gidx) = self
            .grants
            .iter()
            .position(|g| g.active && g.token == grant_token)
        else {
            self.unauthorized_rejected = self.unauthorized_rejected.saturating_add(1);
            return Err(VtxIpcError::GrantNotFound);
        };
        let g = self.grants[gidx];
        if g.revoked {
            self.unauthorized_rejected = self.unauthorized_rejected.saturating_add(1);
            return Err(VtxIpcError::GrantRevoked);
        }
        if g.sender_container != sender_container {
            self.unauthorized_rejected = self.unauthorized_rejected.saturating_add(1);
            return Err(VtxIpcError::WrongSender);
        }
        if payload.len() > usize::from(g.max_frame_bytes) {
            self.unauthorized_rejected = self.unauthorized_rejected.saturating_add(1);
            return Err(VtxIpcError::FrameTooLarge);
        }
        let Some(slot) = self.ring.iter_mut().find(|s| !s.occupied) else {
            return Err(VtxIpcError::RingFull);
        };
        let seq = self.next_frame_seq;
        self.next_frame_seq = self.next_frame_seq.wrapping_add(1).max(1);
        let receipt = VtxIpcReceipt {
            seq,
            grant_token,
            sender_container: g.sender_container,
            receiver_container: g.receiver_container,
            len: payload.len() as u16,
            crc32: crc32_ieee_fast(payload),
            sha256: sha256_noalloc(payload),
        };
        slot.occupied = true;
        slot.receipt = receipt;
        slot.data[..payload.len()].copy_from_slice(payload);
        self.grants[gidx].sends_ok = self.grants[gidx].sends_ok.saturating_add(1);
        self.frames_sent = self.frames_sent.saturating_add(1);
        Ok(receipt)
    }

    /// Receives the oldest queued frame addressed to `receiver_container` under `grant_token`,
    /// re-verifying its SHA-256 content digest before returning with `0` heap allocations.
    pub fn recv_frame(
        &mut self,
        receiver_container: u32,
        grant_token: u64,
        out_buf: &mut [u8],
    ) -> Result<(VtxIpcReceipt, usize), VtxIpcError> {
        if receiver_container == 0 || grant_token == 0 {
            self.unauthorized_rejected = self.unauthorized_rejected.saturating_add(1);
            return Err(VtxIpcError::InvalidParams);
        }
        let Some(gidx) = self
            .grants
            .iter()
            .position(|g| g.active && g.token == grant_token)
        else {
            self.unauthorized_rejected = self.unauthorized_rejected.saturating_add(1);
            return Err(VtxIpcError::GrantNotFound);
        };
        let g = self.grants[gidx];
        if g.revoked {
            self.unauthorized_rejected = self.unauthorized_rejected.saturating_add(1);
            return Err(VtxIpcError::GrantRevoked);
        }
        if g.receiver_container != receiver_container {
            self.unauthorized_rejected = self.unauthorized_rejected.saturating_add(1);
            return Err(VtxIpcError::WrongReceiver);
        }
        // Pick lowest sequence number matching this grant (strict FIFO ordering).
        let mut best_idx: Option<usize> = None;
        let mut best_seq = u64::MAX;
        for (i, s) in self.ring.iter().enumerate() {
            if s.occupied && s.receipt.grant_token == grant_token && s.receipt.seq < best_seq {
                best_seq = s.receipt.seq;
                best_idx = Some(i);
            }
        }
        let Some(ridx) = best_idx else {
            return Err(VtxIpcError::RingEmpty);
        };
        let slot = &mut self.ring[ridx];
        let len = usize::from(slot.receipt.len);
        if out_buf.len() < len {
            return Err(VtxIpcError::OutputBufferTooSmall);
        }
        if sha256_noalloc(&slot.data[..len]) != slot.receipt.sha256 {
            return Err(VtxIpcError::ReceiptDigestMismatch);
        }
        let receipt = slot.receipt;
        out_buf[..len].copy_from_slice(&slot.data[..len]);
        slot.data[..len].fill(0);
        slot.occupied = false;
        slot.receipt = VtxIpcReceipt::default();
        self.grants[gidx].recvs_ok = self.grants[gidx].recvs_ok.saturating_add(1);
        self.frames_received = self.frames_received.saturating_add(1);
        Ok((receipt, len))
    }

    /// Explicitly revokes `grant_token` and purges all queued unread frames for that grant.
    pub fn revoke_grant(&mut self, grant_token: u64) -> Result<u32, VtxIpcError> {
        if grant_token == 0 {
            return Err(VtxIpcError::InvalidParams);
        }
        let Some(g) = self
            .grants
            .iter_mut()
            .find(|g| g.active && g.token == grant_token)
        else {
            return Err(VtxIpcError::GrantNotFound);
        };
        if g.revoked {
            return Err(VtxIpcError::GrantRevoked);
        }
        g.revoked = true;
        self.grants_revoked = self.grants_revoked.saturating_add(1);
        let mut purged = 0u32;
        for s in &mut self.ring {
            if s.occupied && s.receipt.grant_token == grant_token {
                let len = usize::from(s.receipt.len);
                s.data[..len].fill(0);
                s.occupied = false;
                s.receipt = VtxIpcReceipt::default();
                purged += 1;
            }
        }
        self.frames_purged_on_revoke = self
            .frames_purged_on_revoke
            .saturating_add(u64::from(purged));
        Ok(purged)
    }

    /// Revokes 100% of grants involving `container_id` and purges all its queued frames without
    /// touching sibling containers. Returns `(grants_revoked, frames_purged)`.
    pub fn revoke_all_for_container(&mut self, container_id: u32) -> (u32, u32) {
        let mut g_rev = 0u32;
        let mut f_purged = 0u32;
        for g in &mut self.grants {
            if g.active
                && !g.revoked
                && (g.sender_container == container_id || g.receiver_container == container_id)
            {
                let tok = g.token;
                g.revoked = true;
                g_rev += 1;
                for s in &mut self.ring {
                    if s.occupied && s.receipt.grant_token == tok {
                        let len = usize::from(s.receipt.len);
                        s.data[..len].fill(0);
                        s.occupied = false;
                        s.receipt = VtxIpcReceipt::default();
                        f_purged += 1;
                    }
                }
            }
        }
        self.grants_revoked = self.grants_revoked.saturating_add(u64::from(g_rev));
        self.frames_purged_on_revoke = self
            .frames_purged_on_revoke
            .saturating_add(u64::from(f_purged));
        (g_rev, f_purged)
    }
}

impl Default for VtxIpcPortal {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Part 2: 3-Generation Transactional Rollback Ledger (`CrnVtx25RollbackLedger`)
// ============================================================================

/// CranOS Track-F 3-generation slot identity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum GenerationSlotKind {
    #[default]
    Recovery = 0,
    Stable = 1,
    Candidate = 2,
}

impl GenerationSlotKind {
    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Recovery),
            1 => Some(Self::Stable),
            2 => Some(Self::Candidate),
            _ => None,
        }
    }
}

/// Fail-closed error returned by [`CrnVtx25RollbackLedger`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RollbackError {
    InvalidParams,
    RecoveryImmutable,
    CandidateNotStaged,
    RollbackGenerationViolation { attempted: u64, min_required: u64 },
    ReceiptTampered,
    HealthCheckFailed,
    CryptoAuthFailed,
    BufferTooSmall,
}

/// Authenticated slot record stored inline inside [`CrnVtx25RollbackLedger`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GenerationRecord {
    pub occupied: bool,
    pub slot: GenerationSlotKind,
    pub generation: u64,
    pub image_sha256: [u8; 32],
    pub config_crc32: u32,
    pub verified_boot: bool,
    pub auth_tag: [u8; 16],
}

/// Parsed and AEAD-verified `CRNVTX25` 128-byte ledger receipt summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnVtx25ReceiptInfo {
    pub active_slot: GenerationSlotKind,
    pub highest_generation: u64,
    pub recovery_generation: u64,
    pub stable_generation: u64,
    pub candidate_generation: u64,
    pub active_sha256: [u8; 32],
    pub promotions_ok: u32,
    pub auto_rollbacks_to_stable: u32,
    pub auto_rollbacks_to_recovery: u32,
}

fn slot_auth_tag(
    cipher: &Aes256Gcm,
    slot: GenerationSlotKind,
    generation: u64,
    image_sha256: &[u8; 32],
    config_crc32: u32,
    verified_boot: bool,
) -> [u8; 16] {
    let mut aad = [0u8; 56];
    aad[0..8].copy_from_slice(&CRNVTX25_MAGIC);
    aad[8] = slot as u8;
    aad[9] = u8::from(verified_boot);
    aad[12..16].copy_from_slice(&config_crc32.to_le_bytes());
    aad[16..24].copy_from_slice(&generation.to_le_bytes());
    aad[24..56].copy_from_slice(image_sha256);
    let mut nonce = [0u8; 12];
    nonce[0..4].copy_from_slice(b"SL25");
    nonce[4..12].copy_from_slice(&generation.to_le_bytes());
    nonce[4] ^= (slot as u8).wrapping_add(1);
    let mut empty = [0u8; 0];
    let tag = cipher
        .encrypt_in_place_detached(Nonce::from_slice(&nonce), &aad, &mut empty)
        .expect("empty AEAD tag computation cannot exceed GCM limit");
    let mut out = [0u8; 16];
    out.copy_from_slice(&tag);
    out
}

/// 3-generation (`Recovery` / `Stable` / `Candidate`) transactional rollback ledger with
/// monotonic anti-rollback generation counters and AES-256-GCM authenticated receipts (`0` allocs).
pub struct CrnVtx25RollbackLedger {
    seal_key: [u8; 32],
    cipher: Aes256Gcm,
    recovery: GenerationRecord,
    stable: GenerationRecord,
    candidate: GenerationRecord,
    pub active_slot: GenerationSlotKind,
    pub highest_generation: u64,
    pub promotions_ok: u32,
    pub auto_rollbacks_to_stable: u32,
    pub auto_rollbacks_to_recovery: u32,
    pub rollback_attacks_rejected: u32,
    receipt_seq: u64,
}

impl Clone for CrnVtx25RollbackLedger {
    fn clone(&self) -> Self {
        Self {
            seal_key: self.seal_key,
            cipher: Aes256Gcm::new((&self.seal_key).into()),
            recovery: self.recovery,
            stable: self.stable,
            candidate: self.candidate,
            active_slot: self.active_slot,
            highest_generation: self.highest_generation,
            promotions_ok: self.promotions_ok,
            auto_rollbacks_to_stable: self.auto_rollbacks_to_stable,
            auto_rollbacks_to_recovery: self.auto_rollbacks_to_recovery,
            rollback_attacks_rejected: self.rollback_attacks_rejected,
            receipt_seq: self.receipt_seq,
        }
    }
}

impl core::fmt::Debug for CrnVtx25RollbackLedger {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CrnVtx25RollbackLedger")
            .field("active_slot", &self.active_slot)
            .field("highest_generation", &self.highest_generation)
            .field("promotions_ok", &self.promotions_ok)
            .field("auto_rollbacks_to_stable", &self.auto_rollbacks_to_stable)
            .field(
                "auto_rollbacks_to_recovery",
                &self.auto_rollbacks_to_recovery,
            )
            .field("rollback_attacks_rejected", &self.rollback_attacks_rejected)
            .finish()
    }
}

impl PartialEq for CrnVtx25RollbackLedger {
    fn eq(&self, other: &Self) -> bool {
        self.seal_key == other.seal_key
            && self.recovery == other.recovery
            && self.stable == other.stable
            && self.candidate == other.candidate
            && self.active_slot == other.active_slot
            && self.highest_generation == other.highest_generation
            && self.promotions_ok == other.promotions_ok
            && self.auto_rollbacks_to_stable == other.auto_rollbacks_to_stable
            && self.auto_rollbacks_to_recovery == other.auto_rollbacks_to_recovery
            && self.rollback_attacks_rejected == other.rollback_attacks_rejected
            && self.receipt_seq == other.receipt_seq
    }
}

impl Eq for CrnVtx25RollbackLedger {}

impl CrnVtx25RollbackLedger {
    /// Initializes a 3-generation ledger from the immutable factory `Recovery` image digest.
    pub fn new(
        seal_key: [u8; 32],
        factory_sha256: [u8; 32],
        factory_config_crc: u32,
    ) -> Result<Self, RollbackError> {
        if is_all_zero(&seal_key) || is_all_zero(&factory_sha256) {
            return Err(RollbackError::InvalidParams);
        }
        let cipher = Aes256Gcm::new((&seal_key).into());
        let rec_tag = slot_auth_tag(
            &cipher,
            GenerationSlotKind::Recovery,
            1,
            &factory_sha256,
            factory_config_crc,
            true,
        );
        let stb_tag = slot_auth_tag(
            &cipher,
            GenerationSlotKind::Stable,
            1,
            &factory_sha256,
            factory_config_crc,
            true,
        );
        Ok(Self {
            seal_key,
            cipher,
            recovery: GenerationRecord {
                occupied: true,
                slot: GenerationSlotKind::Recovery,
                generation: 1,
                image_sha256: factory_sha256,
                config_crc32: factory_config_crc,
                verified_boot: true,
                auth_tag: rec_tag,
            },
            stable: GenerationRecord {
                occupied: true,
                slot: GenerationSlotKind::Stable,
                generation: 1,
                image_sha256: factory_sha256,
                config_crc32: factory_config_crc,
                verified_boot: true,
                auth_tag: stb_tag,
            },
            candidate: GenerationRecord::default(),
            active_slot: GenerationSlotKind::Stable,
            highest_generation: 1,
            promotions_ok: 0,
            auto_rollbacks_to_stable: 0,
            auto_rollbacks_to_recovery: 0,
            rollback_attacks_rejected: 0,
            receipt_seq: 1,
        })
    }

    /// Returns the immutable `Recovery` record.
    #[inline]
    pub const fn recovery(&self) -> &GenerationRecord {
        &self.recovery
    }

    /// Returns the current `Stable` record.
    #[inline]
    pub const fn stable(&self) -> &GenerationRecord {
        &self.stable
    }

    /// Returns the staged `Candidate` record (if any).
    #[inline]
    pub fn candidate(&self) -> Option<&GenerationRecord> {
        self.candidate.occupied.then_some(&self.candidate)
    }

    /// Returns the currently active slot's record.
    #[inline]
    pub const fn active_record(&self) -> &GenerationRecord {
        match self.active_slot {
            GenerationSlotKind::Recovery => &self.recovery,
            GenerationSlotKind::Stable => &self.stable,
            GenerationSlotKind::Candidate => &self.candidate,
        }
    }

    /// Always refuses any attempt to mutate the immutable factory `Recovery` slot.
    pub fn attempt_overwrite_recovery(&mut self) -> Result<(), RollbackError> {
        self.rollback_attacks_rejected = self.rollback_attacks_rejected.saturating_add(1);
        Err(RollbackError::RecoveryImmutable)
    }

    /// Stages a new trial `Candidate` with strictly monotonic `generation > highest_generation`.
    pub fn stage_candidate(
        &mut self,
        generation: u64,
        image_sha256: [u8; 32],
        config_crc32: u32,
    ) -> Result<GenerationRecord, RollbackError> {
        if is_all_zero(&image_sha256) {
            return Err(RollbackError::InvalidParams);
        }
        if generation <= self.highest_generation {
            self.rollback_attacks_rejected = self.rollback_attacks_rejected.saturating_add(1);
            return Err(RollbackError::RollbackGenerationViolation {
                attempted: generation,
                min_required: self.highest_generation + 1,
            });
        }
        let tag = slot_auth_tag(
            &self.cipher,
            GenerationSlotKind::Candidate,
            generation,
            &image_sha256,
            config_crc32,
            false,
        );
        self.candidate = GenerationRecord {
            occupied: true,
            slot: GenerationSlotKind::Candidate,
            generation,
            image_sha256,
            config_crc32,
            verified_boot: false,
            auth_tag: tag,
        };
        self.highest_generation = generation;
        self.active_slot = GenerationSlotKind::Candidate;
        Ok(self.candidate)
    }

    /// Verifies the staged `Candidate`'s AEAD integrity, runtime SHA-256 digest, and health gate.
    /// Promotes `Candidate -> Stable` on success; AUTOMATICALLY reverts `Candidate -> Stable`
    /// fail-closed if tampered, digest-mismatched, or unhealthy!
    pub fn verify_and_promote_candidate(
        &mut self,
        health_ok: bool,
        observed_runtime_sha256: &[u8; 32],
    ) -> Result<u64, RollbackError> {
        if !self.candidate.occupied {
            return Err(RollbackError::CandidateNotStaged);
        }
        let expected_tag = slot_auth_tag(
            &self.cipher,
            GenerationSlotKind::Candidate,
            self.candidate.generation,
            &self.candidate.image_sha256,
            self.candidate.config_crc32,
            self.candidate.verified_boot,
        );
        if expected_tag != self.candidate.auth_tag
            || *observed_runtime_sha256 != self.candidate.image_sha256
        {
            // Automatic fail-closed revert Candidate -> Stable!
            self.candidate = GenerationRecord::default();
            self.active_slot = GenerationSlotKind::Stable;
            self.auto_rollbacks_to_stable = self.auto_rollbacks_to_stable.saturating_add(1);
            return Err(RollbackError::ReceiptTampered);
        }
        if !health_ok {
            self.candidate = GenerationRecord::default();
            self.active_slot = GenerationSlotKind::Stable;
            self.auto_rollbacks_to_stable = self.auto_rollbacks_to_stable.saturating_add(1);
            return Err(RollbackError::HealthCheckFailed);
        }
        let cand_gen = self.candidate.generation;
        let stb_tag = slot_auth_tag(
            &self.cipher,
            GenerationSlotKind::Stable,
            cand_gen,
            &self.candidate.image_sha256,
            self.candidate.config_crc32,
            true,
        );
        self.stable = GenerationRecord {
            occupied: true,
            slot: GenerationSlotKind::Stable,
            generation: cand_gen,
            image_sha256: self.candidate.image_sha256,
            config_crc32: self.candidate.config_crc32,
            verified_boot: true,
            auth_tag: stb_tag,
        };
        self.candidate = GenerationRecord::default();
        self.active_slot = GenerationSlotKind::Stable;
        self.promotions_ok = self.promotions_ok.saturating_add(1);
        Ok(cand_gen)
    }

    /// Reverts a degraded `Stable` slot back to the verified immutable factory `Recovery` slot.
    pub fn revert_stable_to_recovery(&mut self) -> Result<u64, RollbackError> {
        let rec_tag = slot_auth_tag(
            &self.cipher,
            GenerationSlotKind::Recovery,
            self.recovery.generation,
            &self.recovery.image_sha256,
            self.recovery.config_crc32,
            true,
        );
        if rec_tag != self.recovery.auth_tag {
            return Err(RollbackError::ReceiptTampered);
        }
        self.candidate = GenerationRecord::default();
        self.active_slot = GenerationSlotKind::Recovery;
        self.auto_rollbacks_to_recovery = self.auto_rollbacks_to_recovery.saturating_add(1);
        Ok(self.recovery.generation)
    }

    /// Encodes an AEAD-authenticated 128-byte `CRNVTX25` receipt into `out` with `0` heap allocs,
    /// reusing the ledger's pre-expanded AES-256-GCM key schedule.
    pub fn encode_receipt_into(
        &mut self,
        out: &mut [u8; CRNVTX25_RECEIPT_BYTES],
    ) -> Result<(), RollbackError> {
        let seq = self.receipt_seq;
        self.receipt_seq = self.receipt_seq.wrapping_add(1).max(1);
        let active = self.active_record();
        out.fill(0);
        out[0..8].copy_from_slice(&CRNVTX25_MAGIC);
        out[8..12].copy_from_slice(&CRNVTX25_VERSION.to_le_bytes());
        out[12..16].copy_from_slice(&u32::from(self.active_slot as u8).to_le_bytes());
        out[16..24].copy_from_slice(&self.highest_generation.to_le_bytes());
        out[24..32].copy_from_slice(&self.recovery.generation.to_le_bytes());
        out[32..40].copy_from_slice(&self.stable.generation.to_le_bytes());
        out[40..48].copy_from_slice(&self.candidate.generation.to_le_bytes());
        out[48..80].copy_from_slice(&active.image_sha256);
        out[80..84].copy_from_slice(&self.promotions_ok.to_le_bytes());
        out[84..88].copy_from_slice(&self.auto_rollbacks_to_stable.to_le_bytes());
        out[88..92].copy_from_slice(&self.auto_rollbacks_to_recovery.to_le_bytes());
        out[92..96].copy_from_slice(&self.rollback_attacks_rejected.to_le_bytes());
        let crc = crc32_ieee_fast(&out[0..96]);
        out[96..100].copy_from_slice(&crc.to_le_bytes());
        let mut nonce = [0u8; 12];
        nonce[0..4].copy_from_slice(b"RC25");
        nonce[4..12].copy_from_slice(&seq.to_le_bytes());
        out[100..112].copy_from_slice(&nonce);

        let mut empty = [0u8; 0];
        let tag = self
            .cipher
            .encrypt_in_place_detached(Nonce::from_slice(&nonce), &out[0..112], &mut empty)
            .map_err(|_| RollbackError::CryptoAuthFailed)?;
        out[112..128].copy_from_slice(&tag);
        Ok(())
    }

    /// Zero-allocation header, CRC32, and 128-bit AES-256-GCM AEAD verifier reusing the
    /// ledger's pre-expanded cipher schedule (avoids redundant per-call AES/GHASH setup).
    #[inline]
    pub fn verify_receipt_noalloc(
        &self,
        receipt: &[u8],
    ) -> Result<CrnVtx25ReceiptInfo, RollbackError> {
        verify_crnvtx25_receipt_with_cipher(&self.cipher, receipt)
    }
}

#[inline]
fn verify_crnvtx25_receipt_with_cipher(
    cipher: &Aes256Gcm,
    receipt: &[u8],
) -> Result<CrnVtx25ReceiptInfo, RollbackError> {
    if receipt.len() != CRNVTX25_RECEIPT_BYTES {
        return Err(RollbackError::BufferTooSmall);
    }
    if receipt[0..8] != CRNVTX25_MAGIC {
        return Err(RollbackError::ReceiptTampered);
    }
    let ver = u32::from_le_bytes(receipt[8..12].try_into().unwrap());
    if ver != CRNVTX25_VERSION {
        return Err(RollbackError::ReceiptTampered);
    }
    let expected_crc = u32::from_le_bytes(receipt[96..100].try_into().unwrap());
    if crc32_ieee_fast(&receipt[0..96]) != expected_crc {
        return Err(RollbackError::ReceiptTampered);
    }
    let nonce = &receipt[100..112];
    if is_all_zero(nonce) {
        return Err(RollbackError::ReceiptTampered);
    }
    let tag = &receipt[112..128];
    let mut empty = [0u8; 0];
    cipher
        .decrypt_in_place_detached(
            Nonce::from_slice(nonce),
            &receipt[0..112],
            &mut empty,
            Tag::from_slice(tag),
        )
        .map_err(|_| RollbackError::CryptoAuthFailed)?;

    let slot_u32 = u32::from_le_bytes(receipt[12..16].try_into().unwrap());
    let active_slot = GenerationSlotKind::from_u8(slot_u32 as u8)
        .filter(|_| slot_u32 <= 2)
        .ok_or(RollbackError::ReceiptTampered)?;
    let mut active_sha256 = [0u8; 32];
    active_sha256.copy_from_slice(&receipt[48..80]);
    if is_all_zero(&active_sha256) {
        return Err(RollbackError::ReceiptTampered);
    }
    Ok(CrnVtx25ReceiptInfo {
        active_slot,
        highest_generation: u64::from_le_bytes(receipt[16..24].try_into().unwrap()),
        recovery_generation: u64::from_le_bytes(receipt[24..32].try_into().unwrap()),
        stable_generation: u64::from_le_bytes(receipt[32..40].try_into().unwrap()),
        candidate_generation: u64::from_le_bytes(receipt[40..48].try_into().unwrap()),
        active_sha256,
        promotions_ok: u32::from_le_bytes(receipt[80..84].try_into().unwrap()),
        auto_rollbacks_to_stable: u32::from_le_bytes(receipt[84..88].try_into().unwrap()),
        auto_rollbacks_to_recovery: u32::from_le_bytes(receipt[88..92].try_into().unwrap()),
    })
}

/// Zero-allocation header, CRC32, and 128-bit AES-256-GCM AEAD verifier for `CRNVTX25` receipts.
#[inline]
pub fn verify_crnvtx25_receipt_noalloc(
    seal_key: &[u8; 32],
    receipt: &[u8],
) -> Result<CrnVtx25ReceiptInfo, RollbackError> {
    if is_all_zero(seal_key) {
        return Err(RollbackError::InvalidParams);
    }
    let cipher = Aes256Gcm::new(seal_key.into());
    verify_crnvtx25_receipt_with_cipher(&cipher, receipt)
}

// ============================================================================
// Part 3: 60 Hz Priority & Track-F Build-Worker Cancellation Arbiter
// ============================================================================

/// Fail-closed error returned by [`VtxWorkerBudgetArbiter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArbiterError {
    InvalidParams,
    WorkerTableFull,
    DuplicateWorker,
    WorkerNotFound,
    PageBudgetExceeded,
    HandleBudgetExceeded,
    InteractiveHeadroomProtected,
    CancelSlaExceeded { observed_us: u64, budget_us: u64 },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ActiveWorkerSlot {
    active: bool,
    worker_id: u32,
    pages: u32,
    handles: u16,
    core_mask: u8,
}

/// Resource-reclaim receipt returned on every cancelled Track-F build worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerReclaimReceipt {
    pub worker_id: u32,
    pub pages_reclaimed: u32,
    pub handles_reclaimed: u16,
    pub grants_revoked: u32,
    pub frames_purged: u32,
    pub cancel_latency_us: u64,
}

/// Interactive 60 Hz priority + Track-F isolated build-worker cancellation & zero-leak arbiter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxWorkerBudgetArbiter {
    pub worker_page_cap: u32,
    pub worker_handle_cap: u16,
    pub interactive_core_mask: u8,
    pub allocated_pages: u32,
    pub allocated_handles: u16,
    workers: [ActiveWorkerSlot; VTX_MAX_ACTIVE_WORKERS],
    lat_samples: [u64; VTX_LATENCY_WINDOW],
    lat_count: usize,
    lat_head: usize,
    pub interactive_samples_total: u64,
    pub interactive_budget_violations: u64,
    pub max_interactive_us: u64,
    pub workers_spawned: u64,
    pub workers_cancelled_ok: u64,
    pub max_cancel_latency_us: u64,
    pub starvation_attempts_blocked: u64,
}

impl VtxWorkerBudgetArbiter {
    /// Creates an arbiter capping disposable worker memory/handles and shielding interactive cores.
    pub fn new(
        worker_page_cap: u32,
        worker_handle_cap: u16,
        interactive_core_mask: u8,
    ) -> Result<Self, ArbiterError> {
        if worker_page_cap == 0 || worker_handle_cap == 0 || interactive_core_mask == 0 {
            return Err(ArbiterError::InvalidParams);
        }
        Ok(Self {
            worker_page_cap,
            worker_handle_cap,
            interactive_core_mask,
            allocated_pages: 0,
            allocated_handles: 0,
            workers: [ActiveWorkerSlot::default(); VTX_MAX_ACTIVE_WORKERS],
            lat_samples: [0u64; VTX_LATENCY_WINDOW],
            lat_count: 0,
            lat_head: 0,
            interactive_samples_total: 0,
            interactive_budget_violations: 0,
            max_interactive_us: 0,
            workers_spawned: 0,
            workers_cancelled_ok: 0,
            max_cancel_latency_us: 0,
            starvation_attempts_blocked: 0,
        })
    }

    /// Returns the number of currently live Track-F build workers.
    #[inline]
    pub fn active_worker_count(&self) -> usize {
        self.workers.iter().filter(|w| w.active).count()
    }

    /// Records one interactive 60 Hz frame/input latency measurement (`0` allocs).
    /// Returns `true` if within the `< 16.6 ms` budget, `false` if it breached the budget.
    #[inline]
    pub fn record_interactive_sample_us(&mut self, latency_us: u64) -> bool {
        self.lat_samples[self.lat_head] = latency_us;
        self.lat_head = (self.lat_head + 1) % VTX_LATENCY_WINDOW;
        if self.lat_count < VTX_LATENCY_WINDOW {
            self.lat_count += 1;
        }
        self.interactive_samples_total = self.interactive_samples_total.saturating_add(1);
        if latency_us > self.max_interactive_us {
            self.max_interactive_us = latency_us;
        }
        if latency_us >= VTX_INTERACTIVE_FRAME_BUDGET_US {
            self.interactive_budget_violations =
                self.interactive_budget_violations.saturating_add(1);
            false
        } else {
            true
        }
    }

    /// Computes exact p99 interactive latency over the inline ring with `0` heap allocations.
    pub fn p99_interactive_us(&self) -> u64 {
        if self.lat_count == 0 {
            return 0;
        }
        let n = self.lat_count;
        let mut sorted = [0u64; VTX_LATENCY_WINDOW];
        sorted[..n].copy_from_slice(&self.lat_samples[..n]);
        // Insertion sort on <= 64 u64s (zero alloc, deterministic, cache-hot).
        for i in 1..n {
            let key = sorted[i];
            let mut j = i;
            while j > 0 && sorted[j - 1] > key {
                sorted[j] = sorted[j - 1];
                j -= 1;
            }
            sorted[j] = key;
        }
        let idx = ((n * 99).saturating_sub(1)) / 100;
        sorted[idx.min(n - 1)]
    }

    /// Spawns a disposable Track-F build worker strictly outside interactive core headroom and
    /// within global page/handle caps (`0` heap allocs).
    pub fn spawn_worker(
        &mut self,
        worker_id: u32,
        pages: u32,
        handles: u16,
        core_mask: u8,
    ) -> Result<(), ArbiterError> {
        if worker_id == 0 || pages == 0 || handles == 0 || core_mask == 0 {
            return Err(ArbiterError::InvalidParams);
        }
        if (core_mask & self.interactive_core_mask) != 0 {
            self.starvation_attempts_blocked = self.starvation_attempts_blocked.saturating_add(1);
            return Err(ArbiterError::InteractiveHeadroomProtected);
        }
        if self
            .workers
            .iter()
            .any(|w| w.active && w.worker_id == worker_id)
        {
            return Err(ArbiterError::DuplicateWorker);
        }
        let next_pages = self
            .allocated_pages
            .checked_add(pages)
            .ok_or(ArbiterError::PageBudgetExceeded)?;
        if next_pages > self.worker_page_cap {
            self.starvation_attempts_blocked = self.starvation_attempts_blocked.saturating_add(1);
            return Err(ArbiterError::PageBudgetExceeded);
        }
        let next_handles = self
            .allocated_handles
            .checked_add(handles)
            .ok_or(ArbiterError::HandleBudgetExceeded)?;
        if next_handles > self.worker_handle_cap {
            self.starvation_attempts_blocked = self.starvation_attempts_blocked.saturating_add(1);
            return Err(ArbiterError::HandleBudgetExceeded);
        }
        let Some(slot) = self.workers.iter_mut().find(|w| !w.active) else {
            return Err(ArbiterError::WorkerTableFull);
        };
        *slot = ActiveWorkerSlot {
            active: true,
            worker_id,
            pages,
            handles,
            core_mask,
        };
        self.allocated_pages = next_pages;
        self.allocated_handles = next_handles;
        self.workers_spawned = self.workers_spawned.saturating_add(1);
        Ok(())
    }

    /// Cancels `worker_id`, immediately revokes 100% of its IPC grants & frames in `portal`,
    /// reclaims 100% of its pages & handles, and enforces `< 100 ms` cancellation SLA (`0` allocs).
    pub fn cancel_worker(
        &mut self,
        worker_id: u32,
        cancel_latency_us: u64,
        portal: &mut VtxIpcPortal,
    ) -> Result<WorkerReclaimReceipt, ArbiterError> {
        let Some(slot) = self
            .workers
            .iter_mut()
            .find(|w| w.active && w.worker_id == worker_id)
        else {
            return Err(ArbiterError::WorkerNotFound);
        };
        let pages = slot.pages;
        let handles = slot.handles;
        *slot = ActiveWorkerSlot::default();
        self.allocated_pages = self.allocated_pages.saturating_sub(pages);
        self.allocated_handles = self.allocated_handles.saturating_sub(handles);
        let (grants_revoked, frames_purged) = portal.revoke_all_for_container(worker_id);
        if cancel_latency_us > self.max_cancel_latency_us {
            self.max_cancel_latency_us = cancel_latency_us;
        }
        if cancel_latency_us >= VTX_WORKER_CANCEL_BUDGET_US {
            return Err(ArbiterError::CancelSlaExceeded {
                observed_us: cancel_latency_us,
                budget_us: VTX_WORKER_CANCEL_BUDGET_US,
            });
        }
        self.workers_cancelled_ok = self.workers_cancelled_ok.saturating_add(1);
        Ok(WorkerReclaimReceipt {
            worker_id,
            pages_reclaimed: pages,
            handles_reclaimed: handles,
            grants_revoked,
            frames_purged,
            cancel_latency_us,
        })
    }
}

// ============================================================================
// Part 4: Fail-Closed Summary + Zero-Allocation JSON Serializer
// ============================================================================

/// Complete fail-closed verdict summary for Intel VT-x Phase 25
/// (`POST /vm/vtx_ipc_build_budget_probe`) with zero-allocation JSON encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxIpcBuildBudgetSummary {
    pub real_linux_present: bool,
    pub ovmf_present: bool,
    pub arena_bytes_mid: u64,
    pub all_3_simultaneous: bool,
    pub interactive_host_apic: u32,
    pub ovmf_host_apic: u32,
    pub worker_host_apic: u32,
    pub interactive_vpid: u16,
    pub ovmf_vpid: u16,
    pub interactive_ok: bool,
    pub ovmf_ok: bool,
    pub ovmf_pid: u32,
    pub interactive_p99_us: u64,
    pub interactive_budget_violations: u64,
    pub ipc_transfers_ok: u64,
    pub ipc_artifact_receipt_ok: bool,
    pub ipc_rogue_rejected: u64,
    pub ipc_revoked_rejected: bool,
    pub rollback_promotions_ok: u32,
    pub rollback_candidate_reverted_ok: bool,
    pub rollback_recovery_immutable_ok: bool,
    pub rollback_anti_rollback_ok: bool,
    pub crnvtx25_receipt_noalloc_ok: bool,
    pub crnvtx25_tamper_rejected: bool,
    pub worker_crash_trapped: bool,
    pub worker_cancel_cycles_ok: u64,
    pub max_worker_cancel_us: u64,
    pub starvation_blocked: u64,
    pub leaked_pages: u32,
    pub leaked_handles: u16,
    pub leaked_grants: u32,
    pub arena_bytes_after: u64,
}

impl VtxIpcBuildBudgetSummary {
    /// Returns `true` ONLY when every Capability IPC, 3-generation `CRNVTX25` transactional
    /// rollback, 60 Hz interactive budget, Track-F 100× worker cancellation, and zero-leak
    /// invariant passes.
    pub fn passed(&self) -> bool {
        let distinct_apics = self.interactive_host_apic != self.ovmf_host_apic
            && self.interactive_host_apic != self.worker_host_apic
            && self.ovmf_host_apic != self.worker_host_apic;
        self.arena_bytes_mid == 0
            && self.all_3_simultaneous
            && distinct_apics
            && self.interactive_vpid != 0
            && self.ovmf_vpid != 0
            && self.interactive_vpid != self.ovmf_vpid
            && self.interactive_ok
            && self.ovmf_ok
            && self.ovmf_pid == 4001
            && self.interactive_p99_us > 0
            && self.interactive_p99_us < VTX_INTERACTIVE_FRAME_BUDGET_US
            && self.interactive_budget_violations == 0
            && self.ipc_transfers_ok >= 2
            && self.ipc_artifact_receipt_ok
            && self.ipc_rogue_rejected >= 3
            && self.ipc_revoked_rejected
            && self.rollback_promotions_ok >= 1
            && self.rollback_candidate_reverted_ok
            && self.rollback_recovery_immutable_ok
            && self.rollback_anti_rollback_ok
            && self.crnvtx25_receipt_noalloc_ok
            && self.crnvtx25_tamper_rejected
            && self.worker_crash_trapped
            && self.worker_cancel_cycles_ok >= 100
            && self.max_worker_cancel_us < VTX_WORKER_CANCEL_BUDGET_US
            && self.starvation_blocked >= 2
            && self.leaked_pages == 0
            && self.leaked_handles == 0
            && self.leaked_grants == 0
            && self.arena_bytes_after == 0
    }

    /// Serializes `self` as compact JSON directly into caller-provided `out` with **0 heap allocs**.
    pub fn write_json_into(&self, out: &mut [u8]) -> Option<usize> {
        let mut cur = JsonSliceWriter { buf: out, pos: 0 };
        let ok = self.passed();
        cur.put_bytes(b"{\"supported\":true,\"ok\":")?;
        cur.put_bool(ok)?;
        cur.put_kv_bool(b"real_linux_present", self.real_linux_present)?;
        cur.put_kv_bool(b"ovmf_present", self.ovmf_present)?;
        cur.put_kv_u64(b"arena_bytes_mid", self.arena_bytes_mid)?;
        cur.put_kv_bool(b"all_3_simultaneous", self.all_3_simultaneous)?;
        cur.put_kv_u64(
            b"interactive_host_apic",
            u64::from(self.interactive_host_apic),
        )?;
        cur.put_kv_u64(b"ovmf_host_apic", u64::from(self.ovmf_host_apic))?;
        cur.put_kv_u64(b"worker_host_apic", u64::from(self.worker_host_apic))?;
        cur.put_kv_u64(b"interactive_vpid", u64::from(self.interactive_vpid))?;
        cur.put_kv_u64(b"ovmf_vpid", u64::from(self.ovmf_vpid))?;
        cur.put_kv_bool(b"interactive_ok", self.interactive_ok)?;
        cur.put_kv_bool(b"ovmf_ok", self.ovmf_ok)?;
        cur.put_kv_u64(b"ovmf_pid", u64::from(self.ovmf_pid))?;
        cur.put_kv_u64(b"interactive_p99_us", self.interactive_p99_us)?;
        cur.put_kv_u64(
            b"interactive_budget_violations",
            self.interactive_budget_violations,
        )?;
        cur.put_kv_u64(b"ipc_transfers_ok", self.ipc_transfers_ok)?;
        cur.put_kv_bool(b"ipc_artifact_receipt_ok", self.ipc_artifact_receipt_ok)?;
        cur.put_kv_u64(b"ipc_rogue_rejected", self.ipc_rogue_rejected)?;
        cur.put_kv_bool(b"ipc_revoked_rejected", self.ipc_revoked_rejected)?;
        cur.put_kv_u64(
            b"rollback_promotions_ok",
            u64::from(self.rollback_promotions_ok),
        )?;
        cur.put_kv_bool(
            b"rollback_candidate_reverted_ok",
            self.rollback_candidate_reverted_ok,
        )?;
        cur.put_kv_bool(
            b"rollback_recovery_immutable_ok",
            self.rollback_recovery_immutable_ok,
        )?;
        cur.put_kv_bool(b"rollback_anti_rollback_ok", self.rollback_anti_rollback_ok)?;
        cur.put_kv_bool(
            b"crnvtx25_receipt_noalloc_ok",
            self.crnvtx25_receipt_noalloc_ok,
        )?;
        cur.put_kv_bool(b"crnvtx25_tamper_rejected", self.crnvtx25_tamper_rejected)?;
        cur.put_kv_bool(b"worker_crash_trapped", self.worker_crash_trapped)?;
        cur.put_kv_u64(b"worker_cancel_cycles_ok", self.worker_cancel_cycles_ok)?;
        cur.put_kv_u64(b"max_worker_cancel_us", self.max_worker_cancel_us)?;
        cur.put_kv_u64(b"starvation_blocked", self.starvation_blocked)?;
        cur.put_kv_u64(b"leaked_pages", u64::from(self.leaked_pages))?;
        cur.put_kv_u64(b"leaked_handles", u64::from(self.leaked_handles))?;
        cur.put_kv_u64(b"leaked_grants", u64::from(self.leaked_grants))?;
        cur.put_kv_u64(b"arena_bytes_after", self.arena_bytes_after)?;
        if ok {
            cur.put_bytes(b",\"error\":null}\n")?;
        } else {
            cur.put_bytes(
                b",\"error\":\"Phase 25 IPC/Rollback/Worker-Budget invariant failed\"}\n",
            )?;
        }
        Some(cur.pos)
    }
}

struct JsonSliceWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl JsonSliceWriter<'_> {
    #[inline]
    fn put_bytes(&mut self, s: &[u8]) -> Option<()> {
        let end = self.pos.checked_add(s.len())?;
        if end > self.buf.len() {
            return None;
        }
        self.buf[self.pos..end].copy_from_slice(s);
        self.pos = end;
        Some(())
    }

    #[inline]
    fn put_bool(&mut self, v: bool) -> Option<()> {
        self.put_bytes(if v { b"true" } else { b"false" })
    }

    #[inline]
    fn put_u64(&mut self, mut v: u64) -> Option<()> {
        let mut tmp = [0u8; 20];
        let mut i = tmp.len();
        if v == 0 {
            return self.put_bytes(b"0");
        }
        while v > 0 {
            i -= 1;
            tmp[i] = b'0' + (v % 10) as u8;
            v /= 10;
        }
        self.put_bytes(&tmp[i..])
    }

    #[inline]
    fn put_kv_bool(&mut self, key: &[u8], val: bool) -> Option<()> {
        self.put_bytes(b",\"")?;
        self.put_bytes(key)?;
        self.put_bytes(b"\":")?;
        self.put_bool(val)
    }

    #[inline]
    fn put_kv_u64(&mut self, key: &[u8], val: u64) -> Option<()> {
        self.put_bytes(b",\"")?;
        self.put_bytes(key)?;
        self.put_bytes(b"\":")?;
        self.put_u64(val)
    }
}
