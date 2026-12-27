#![forbid(unsafe_code)]

//! Measured boot SHA-256 PCR-extension chain, artifact attestation ledger, and PCR-bound
//! fail-closed unseal gate (`#173`, `#2`, `#602`).
//!
//! Provides TPM 2.0-compatible boot measurement and verification without `unsafe` or hot-path
//! heap allocations:
//! - **8-register SHA-256 [`PcrBank`]**: monotonic `pcr[slot] = SHA256(pcr[slot] || digest)`
//!   with irreversible boot finalization and fail-closed rejection of zero digests or post-seal
//!   extensions.
//! - **Inline [`MeasuredBootLog`]**: fixed 64-entry event log with full zero-allocation
//!   [`MeasuredBootLog::replay_and_verify`] proving exact event-to-PCR consistency.
//! - **Constant-time attestation & unseal gate**: [`ExpectedPcrPolicy::attest`],
//!   [`evaluate_unseal`], and [`check_unseal_policy`] gate automatic secret unsealing strictly
//!   on finalized boot, verified log replay, non-empty required PCR mask, and constant-time PCR
//!   digest equality, supporting owner-authorized kernel update promotions.
//! - **CRC32-authenticated persistence (`CRNMBA01`)**: encodes/decodes [`ExpectedPcrPolicy`]
//!   with IEEE CRC32 integrity verification and fail-closed [`ExpectedPcrPolicy::decode_or_default`].

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::hint::black_box;

use sha2::{Digest, Sha256};

use crate::block_volume::crc32_ieee;
use crate::openai_sse::push_u64_dec;

/// Total number of semantic SHA-256 PCR registers tracked by CranOS measured boot.
pub const PCR_COUNT: usize = 8;
/// SHA-256 digest length in bytes.
pub const DIGEST_LEN: usize = 32;
/// Maximum number of inline boot measurement events retained in [`MeasuredBootLog`].
pub const MAX_BOOT_EVENTS: usize = 64;
/// Maximum ASCII length of one inline component identifier tag.
pub const MAX_COMPONENT_ID_LEN: usize = 24;
/// Bitmask covering core boot chain registers (`PCR 0..=3`).
pub const CORE_BOOT_PCR_MASK: u8 = 0b0000_1111;
/// Bitmask covering strict full-system registers (`PCR 0..=6`).
pub const STRICT_SYSTEM_PCR_MASK: u8 = 0b0111_1111;
/// Bitmask covering all 8 PCR registers (`PCR 0..=7`).
pub const ALL_PCR_MASK: u8 = 0b1111_1111;
/// Magic header for CRC32-authenticated measured-boot policy blobs.
pub const MEASURED_BOOT_MAGIC: [u8; 8] = *b"CRNMBA01";
/// Binary schema version for `CRNMBA01` payloads.
pub const MEASURED_BOOT_VERSION: u16 = 1;
/// Exact serialized byte length of a `CRNMBA01` policy blob.
pub const MEASURED_BOOT_WIRE_LEN: usize = 8 + 2 + 2 + 8 + 1 + 1 + 2 + (PCR_COUNT * DIGEST_LEN) + 4;

/// Semantic SHA-256 Platform Configuration Register slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PcrSlot {
    /// PCR 0: UEFI firmware tables, ACPI RSDP/FADT/DMAR/IVRS, and platform identity.
    #[default]
    Pcr0FirmwareAcpi = 0,
    /// PCR 1: `cranos.efi` bootloader image and A/B boot slot state.
    Pcr1BootloaderSlots = 1,
    /// PCR 2: `cranos-kernel` ELF binary and verified kernel arguments.
    Pcr2KernelElf = 2,
    /// PCR 3: Embedded system payloads (`STORAGE.CPO`, `guest-tools`, `bzImage`, `gpu-service.img`).
    Pcr3SystemPayloads = 3,
    /// PCR 4: Native drivers, GPU firmware blobs, and precompiled shader packs.
    Pcr4DriversAndShaders = 4,
    /// PCR 5: Pinned local LLM GGUF/draft model manifests and digests.
    Pcr5LocalLlmModels = 5,
    /// PCR 6: Security, firewall, capability, and sandbox policy digests.
    Pcr6SecurityPolicies = 6,
    /// PCR 7: Owner recovery key binding and administrative mode state.
    Pcr7OwnerRecovery = 7,
}

impl PcrSlot {
    /// All 8 PCR slots in ascending register order.
    pub const ALL: [Self; PCR_COUNT] = [
        Self::Pcr0FirmwareAcpi,
        Self::Pcr1BootloaderSlots,
        Self::Pcr2KernelElf,
        Self::Pcr3SystemPayloads,
        Self::Pcr4DriversAndShaders,
        Self::Pcr5LocalLlmModels,
        Self::Pcr6SecurityPolicies,
        Self::Pcr7OwnerRecovery,
    ];

    /// Zero-based PCR register index (`0..PCR_COUNT`).
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Single-bit mask (`1u8 << index`) representing this PCR in `pcr_mask` bitfields.
    #[inline]
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }

    /// Converts a raw register index (`0..=7`) into [`PcrSlot`].
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Pcr0FirmwareAcpi),
            1 => Some(Self::Pcr1BootloaderSlots),
            2 => Some(Self::Pcr2KernelElf),
            3 => Some(Self::Pcr3SystemPayloads),
            4 => Some(Self::Pcr4DriversAndShaders),
            5 => Some(Self::Pcr5LocalLlmModels),
            6 => Some(Self::Pcr6SecurityPolicies),
            7 => Some(Self::Pcr7OwnerRecovery),
            _ => None,
        }
    }

    /// Stable machine-readable register name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pcr0FirmwareAcpi => "pcr0_firmware_acpi",
            Self::Pcr1BootloaderSlots => "pcr1_bootloader_slots",
            Self::Pcr2KernelElf => "pcr2_kernel_elf",
            Self::Pcr3SystemPayloads => "pcr3_system_payloads",
            Self::Pcr4DriversAndShaders => "pcr4_drivers_and_shaders",
            Self::Pcr5LocalLlmModels => "pcr5_local_llm_models",
            Self::Pcr6SecurityPolicies => "pcr6_security_policies",
            Self::Pcr7OwnerRecovery => "pcr7_owner_recovery",
        }
    }
}

/// Constant-time 32-byte digest equality check without data-dependent early exit.
#[inline]
pub fn ct_eq_32(a: &[u8; DIGEST_LEN], b: &[u8; DIGEST_LEN]) -> bool {
    let mut diff = 0u64;
    for chunk in 0..4 {
        let off = chunk * 8;
        let va = u64::from_ne_bytes(a[off..off + 8].try_into().unwrap());
        let vb = u64::from_ne_bytes(b[off..off + 8].try_into().unwrap());
        diff |= va ^ vb;
    }
    black_box(diff) == 0
}

/// Returns `true` iff every byte of `digest` is zero (constant-time scan).
#[inline]
pub fn is_zero_digest(digest: &[u8; DIGEST_LEN]) -> bool {
    let mut acc = 0u64;
    for chunk in 0..4 {
        let off = chunk * 8;
        acc |= u64::from_ne_bytes(digest[off..off + 8].try_into().unwrap());
    }
    black_box(acc) == 0
}

/// Computes SHA-256 over arbitrary artifact bytes without heap allocation.
pub fn sha256_bytes(data: &[u8]) -> [u8; DIGEST_LEN] {
    Sha256::digest(data).into()
}

/// Computes the TPM 2.0 standard SHA-256 PCR extension: `SHA256(current || event_digest)`.
pub fn pcr_extend_digest(
    current: &[u8; DIGEST_LEN],
    event_digest: &[u8; DIGEST_LEN],
) -> [u8; DIGEST_LEN] {
    let mut block = [0u8; DIGEST_LEN * 2];
    block[..DIGEST_LEN].copy_from_slice(current);
    block[DIGEST_LEN..].copy_from_slice(event_digest);
    Sha256::digest(block).into()
}

/// Fail-closed error returned by PCR extension, log replay, or `CRNMBA01` policy operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeasuredBootError {
    /// Attempted to extend a PCR with an all-zero digest.
    ZeroDigest,
    /// Attempted to extend a PCR register already sealed against mutation.
    PcrSealed(PcrSlot),
    /// Attempted to extend a PCR bank after [`PcrBank::finalize_boot`] locked the boot chain.
    BankFinalized,
    /// Inline boot event log reached [`MAX_BOOT_EVENTS`].
    LogFull,
    /// Component identifier was empty, too long, or contained disallowed characters.
    InvalidComponentId,
    /// Untrusted event log had non-monotonic sequence numbering.
    NonMonotonicEventSeq {
        /// Expected 1-based sequence number.
        expected: u32,
        /// Observed sequence number in the event log.
        actual: u32,
    },
    /// Replaying the event log from zero did not match the live [`PcrBank`].
    LogReplayMismatch {
        /// First PCR register where replay diverged from the live bank.
        first_bad_pcr: PcrSlot,
        /// Bitmask of all PCR registers whose digest or extend count diverged.
        mismatch_mask: u8,
    },
    /// Policy invariant failed validation (e.g. empty mask, zero digest for required PCR, overflow).
    InvalidPolicy(&'static str),
    /// Serialized `CRNMBA01` blob failed magic, version, CRC32, length, or structural checks.
    CorruptPolicy(String),
    /// Built-in selftest observed an invariant failure.
    SelftestFailed(String),
}

impl MeasuredBootError {
    /// Machine-readable diagnostic error code.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::ZeroDigest => "zero_digest",
            Self::PcrSealed(_) => "pcr_sealed",
            Self::BankFinalized => "bank_finalized",
            Self::LogFull => "log_full",
            Self::InvalidComponentId => "invalid_component_id",
            Self::NonMonotonicEventSeq { .. } => "non_monotonic_event_seq",
            Self::LogReplayMismatch { .. } => "log_replay_mismatch",
            Self::InvalidPolicy(_) => "invalid_policy",
            Self::CorruptPolicy(_) => "corrupt_policy",
            Self::SelftestFailed(_) => "selftest_failed",
        }
    }
}

fn fmt_u64_dec(f: &mut fmt::Formatter<'_>, mut val: u64) -> fmt::Result {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (val % 10) as u8;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    f.write_str(core::str::from_utf8(&buf[i..]).unwrap_or("0"))
}

fn fmt_u8_hex_prefixed(f: &mut fmt::Formatter<'_>, val: u8) -> fmt::Result {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let buf = [
        b'0',
        b'x',
        HEX[(val >> 4) as usize],
        HEX[(val & 0x0f) as usize],
    ];
    f.write_str(core::str::from_utf8(&buf).unwrap_or("0x00"))
}

fn push_u32_hex_prefixed(out: &mut String, val: u32) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let buf = [
        b'0',
        b'x',
        HEX[((val >> 28) & 0x0f) as usize],
        HEX[((val >> 24) & 0x0f) as usize],
        HEX[((val >> 20) & 0x0f) as usize],
        HEX[((val >> 16) & 0x0f) as usize],
        HEX[((val >> 12) & 0x0f) as usize],
        HEX[((val >> 8) & 0x0f) as usize],
        HEX[((val >> 4) & 0x0f) as usize],
        HEX[(val & 0x0f) as usize],
    ];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

impl fmt::Display for MeasuredBootError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDigest => f.write_str("refused to extend PCR with all-zero digest"),
            Self::PcrSealed(slot) => {
                f.write_str("PCR ")?;
                f.write_str(slot.as_str())?;
                f.write_str(" is sealed")
            }
            Self::BankFinalized => f.write_str("PCR bank is finalized"),
            Self::LogFull => f.write_str("measured boot event log full"),
            Self::InvalidComponentId => f.write_str("invalid measured boot component_id"),
            Self::NonMonotonicEventSeq { expected, actual } => {
                f.write_str("non-monotonic boot event seq: expected ")?;
                fmt_u64_dec(f, u64::from(*expected))?;
                f.write_str(", got ")?;
                fmt_u64_dec(f, u64::from(*actual))
            }
            Self::LogReplayMismatch {
                first_bad_pcr,
                mismatch_mask,
            } => {
                f.write_str("measured boot replay mismatch starting at ")?;
                f.write_str(first_bad_pcr.as_str())?;
                f.write_str(" (mask=")?;
                fmt_u8_hex_prefixed(f, *mismatch_mask)?;
                f.write_str(")")
            }
            Self::InvalidPolicy(msg) => {
                f.write_str("invalid measured boot policy: ")?;
                f.write_str(msg)
            }
            Self::CorruptPolicy(msg) => {
                f.write_str("corrupt CRNMBA01 policy: ")?;
                f.write_str(msg)
            }
            Self::SelftestFailed(msg) => {
                f.write_str("measured boot selftest failed: ")?;
                f.write_str(msg)
            }
        }
    }
}

/// 8-register TPM 2.0-compatible SHA-256 PCR bank with irreversible boot finalization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcrBank {
    pcrs: [[u8; DIGEST_LEN]; PCR_COUNT],
    extend_counts: [u32; PCR_COUNT],
    sealed_mask: u8,
    boot_finalized: bool,
}

impl Default for PcrBank {
    fn default() -> Self {
        Self::new()
    }
}

impl PcrBank {
    /// Creates a power-on reset PCR bank with all 8 registers zeroed and unsealed.
    pub const fn new() -> Self {
        Self {
            pcrs: [[0u8; DIGEST_LEN]; PCR_COUNT],
            extend_counts: [0u32; PCR_COUNT],
            sealed_mask: 0,
            boot_finalized: false,
        }
    }

    /// Extends `slot` via `pcr[slot] = SHA256(pcr[slot] || event_digest)` with zero heap
    /// allocations. Fails closed if `boot_finalized`, `slot` is sealed, or `event_digest` is zero.
    pub fn extend_pcr(
        &mut self,
        slot: PcrSlot,
        event_digest: [u8; DIGEST_LEN],
    ) -> Result<[u8; DIGEST_LEN], MeasuredBootError> {
        if self.boot_finalized {
            return Err(MeasuredBootError::BankFinalized);
        }
        if (self.sealed_mask & slot.bit()) != 0 {
            return Err(MeasuredBootError::PcrSealed(slot));
        }
        if is_zero_digest(&event_digest) {
            return Err(MeasuredBootError::ZeroDigest);
        }
        let idx = slot.index();
        let next = pcr_extend_digest(&self.pcrs[idx], &event_digest);
        self.pcrs[idx] = next;
        self.extend_counts[idx] = self.extend_counts[idx].saturating_add(1);
        Ok(next)
    }

    /// Irreversibly seals one PCR slot against any further extension.
    pub fn seal_pcr(&mut self, slot: PcrSlot) {
        self.sealed_mask |= slot.bit();
    }

    /// Irreversibly finalizes boot measurements and locks every PCR slot against further mutation.
    pub fn finalize_boot(&mut self) {
        self.boot_finalized = true;
        self.sealed_mask = ALL_PCR_MASK;
    }

    /// Returns `true` after [`Self::finalize_boot`] has locked the bank.
    #[inline]
    pub const fn is_boot_finalized(&self) -> bool {
        self.boot_finalized
    }

    /// Returns `true` if `slot` is sealed against further extensions.
    #[inline]
    pub const fn is_pcr_sealed(&self, slot: PcrSlot) -> bool {
        (self.sealed_mask & slot.bit()) != 0
    }

    /// Bitmask of currently sealed PCR registers.
    #[inline]
    pub const fn sealed_mask(&self) -> u8 {
        self.sealed_mask
    }

    /// Current SHA-256 register value for `slot`.
    #[inline]
    pub const fn value(&self, slot: PcrSlot) -> [u8; DIGEST_LEN] {
        self.pcrs[slot.index()]
    }

    /// Read-only reference to the current SHA-256 register value for `slot`.
    #[inline]
    pub const fn value_ref(&self, slot: PcrSlot) -> &[u8; DIGEST_LEN] {
        &self.pcrs[slot.index()]
    }

    /// Number of extensions applied to `slot` since reset.
    #[inline]
    pub const fn extend_count(&self, slot: PcrSlot) -> u32 {
        self.extend_counts[slot.index()]
    }

    /// Read-only view of all 8 PCR digests.
    #[inline]
    pub const fn values(&self) -> &[[u8; DIGEST_LEN]; PCR_COUNT] {
        &self.pcrs
    }
}

/// Single inline measured-boot event stored inside [`MeasuredBootLog`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeasurementEvent {
    /// Strictly monotonic 1-based sequence number.
    pub seq: u32,
    /// Target PCR register extended by this event.
    pub pcr_slot: PcrSlot,
    component_id: [u8; MAX_COMPONENT_ID_LEN],
    component_len: u8,
    /// SHA-256 digest extended into `pcr_slot`.
    pub digest: [u8; DIGEST_LEN],
    /// Monotonic microsecond timestamp recorded at measurement time.
    pub timestamp_us: u64,
}

impl MeasurementEvent {
    /// Creates one validated inline measurement event without heap allocation.
    pub fn new(
        seq: u32,
        pcr_slot: PcrSlot,
        component_id: &str,
        digest: [u8; DIGEST_LEN],
        timestamp_us: u64,
    ) -> Result<Self, MeasuredBootError> {
        let bytes = component_id.as_bytes();
        if bytes.is_empty()
            || bytes.len() > MAX_COMPONENT_ID_LEN
            || !bytes
                .iter()
                .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        {
            return Err(MeasuredBootError::InvalidComponentId);
        }
        if is_zero_digest(&digest) {
            return Err(MeasuredBootError::ZeroDigest);
        }
        let mut buf = [0u8; MAX_COMPONENT_ID_LEN];
        buf[..bytes.len()].copy_from_slice(bytes);
        Ok(Self {
            seq,
            pcr_slot,
            component_id: buf,
            component_len: bytes.len() as u8,
            digest,
            timestamp_us,
        })
    }

    /// Validated ASCII component tag (e.g. `"cranos-kernel"`, `"STORAGE.CPO"`).
    pub fn component_id(&self) -> &str {
        let n = usize::from(self.component_len).min(MAX_COMPONENT_ID_LEN);
        core::str::from_utf8(&self.component_id[..n]).unwrap_or("")
    }

    const fn empty() -> Self {
        Self {
            seq: 0,
            pcr_slot: PcrSlot::Pcr0FirmwareAcpi,
            component_id: [0u8; MAX_COMPONENT_ID_LEN],
            component_len: 0,
            digest: [0u8; DIGEST_LEN],
            timestamp_us: 0,
        }
    }
}

/// Fixed-capacity inline append-only boot measurement log (`MAX_BOOT_EVENTS = 64`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeasuredBootLog {
    events: [MeasurementEvent; MAX_BOOT_EVENTS],
    len: usize,
}

impl Default for MeasuredBootLog {
    fn default() -> Self {
        Self::new()
    }
}

impl MeasuredBootLog {
    /// Creates an empty inline boot measurement log with zero heap allocations.
    pub const fn new() -> Self {
        Self {
            events: [MeasurementEvent::empty(); MAX_BOOT_EVENTS],
            len: 0,
        }
    }

    /// Constructs a log from a slice of candidate/handoff events (for verification or replay).
    pub fn from_events(events: &[MeasurementEvent]) -> Result<Self, MeasuredBootError> {
        if events.len() > MAX_BOOT_EVENTS {
            return Err(MeasuredBootError::LogFull);
        }
        let mut log = Self::new();
        for (i, &ev) in events.iter().enumerate() {
            log.events[i] = ev;
        }
        log.len = events.len();
        Ok(log)
    }

    /// Number of recorded measurement events (`0..=MAX_BOOT_EVENTS`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when zero events have been recorded.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Slice of recorded measurement events in chronological order.
    #[inline]
    pub fn events(&self) -> &[MeasurementEvent] {
        &self.events[..self.len]
    }

    /// Atomically validates `component_id`, `digest`, capacity, and `bank` lock state, extends
    /// `bank`, and appends the event inline with zero heap allocations.
    pub fn append_and_extend(
        &mut self,
        bank: &mut PcrBank,
        slot: PcrSlot,
        component_id: &str,
        digest: [u8; DIGEST_LEN],
        timestamp_us: u64,
    ) -> Result<u32, MeasuredBootError> {
        if self.len >= MAX_BOOT_EVENTS {
            return Err(MeasuredBootError::LogFull);
        }
        let seq = (self.len + 1) as u32;
        let event = MeasurementEvent::new(seq, slot, component_id, digest, timestamp_us)?;
        let _ = bank.extend_pcr(slot, digest)?;
        self.events[self.len] = event;
        self.len += 1;
        Ok(seq)
    }

    /// Replays all logged events from an all-zero power-on [`PcrBank`] without heap allocation.
    pub fn replay_bank(&self) -> Result<PcrBank, MeasuredBootError> {
        let mut replayed = PcrBank::new();
        for (idx, ev) in self.events[..self.len].iter().enumerate() {
            let expected_seq = (idx + 1) as u32;
            if ev.seq != expected_seq {
                return Err(MeasuredBootError::NonMonotonicEventSeq {
                    expected: expected_seq,
                    actual: ev.seq,
                });
            }
            let _ = replayed.extend_pcr(ev.pcr_slot, ev.digest)?;
        }
        Ok(replayed)
    }

    /// Replays all logged events from zero and verifies constant-time equality of all 8 PCR
    /// digests and extension counts against `live_bank` with zero heap allocations.
    pub fn replay_and_verify(&self, live_bank: &PcrBank) -> Result<(), MeasuredBootError> {
        let replayed = self.replay_bank()?;
        let mut mismatch_mask = 0u8;
        let mut first_bad: Option<PcrSlot> = None;
        for slot in PcrSlot::ALL {
            let digest_ok = ct_eq_32(replayed.value_ref(slot), live_bank.value_ref(slot));
            let count_ok = replayed.extend_count(slot) == live_bank.extend_count(slot);
            if !digest_ok || !count_ok {
                mismatch_mask |= slot.bit();
                if first_bad.is_none() {
                    first_bad = Some(slot);
                }
            }
        }
        if let Some(first_bad_pcr) = first_bad {
            return Err(MeasuredBootError::LogReplayMismatch {
                first_bad_pcr,
                mismatch_mask,
            });
        }
        Ok(())
    }
}

/// Result of comparing a live [`PcrBank`] against an owner-pinned [`ExpectedPcrPolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttestationVerdict {
    /// Every checked PCR register matched the pinned baseline in constant time.
    VerifiedTrusted,
    /// One or more checked PCR registers differed from the pinned baseline.
    Mismatch {
        /// Lowest-numbered PCR register that diverged.
        first_bad_pcr: PcrSlot,
        /// Bitmask of all checked PCR registers that diverged.
        mismatch_mask: u8,
    },
    /// Caller supplied an empty (`0`) PCR check mask.
    InvalidMask,
}

/// Specific reason an automatic unseal request was denied fail-closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnsealDenyReason {
    /// Required PCR mask was zero (`0`).
    EmptyPcrMask,
    /// Live PCR bank had not been finalized before attempting secret unseal.
    BootNotFinalized,
    /// Event log replay verification did not pass.
    EventLogNotVerified,
    /// Owner-pinned PCR policy failed validation (e.g. unpinned default fallback).
    InvalidPolicy,
    /// One or more required PCRs did not match the pinned baseline.
    PcrMismatch {
        /// Lowest-numbered PCR register that diverged.
        first_bad_pcr: PcrSlot,
        /// Bitmask of all diverging PCR registers.
        mismatch_mask: u8,
    },
}

impl UnsealDenyReason {
    /// Stable machine-readable denial code.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EmptyPcrMask => "empty_pcr_mask",
            Self::BootNotFinalized => "boot_not_finalized",
            Self::EventLogNotVerified => "event_log_not_verified",
            Self::InvalidPolicy => "invalid_policy",
            Self::PcrMismatch { .. } => "pcr_mismatch",
        }
    }
}

/// Fail-closed decision produced by [`evaluate_unseal`] and [`check_unseal_policy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnsealDecision {
    /// Automatic secret unsealing is authorized under the verified PCR mask and policy generation.
    GrantedAutoUnseal {
        /// Effective PCR mask verified in constant time.
        verified_pcr_mask: u8,
        /// Monotonic generation of the matching [`ExpectedPcrPolicy`].
        policy_generation: u64,
    },
    /// Automatic unsealing is denied; owner interactive passphrase / recovery approval is required.
    DeniedRequireOwnerPassphrase {
        /// Exact fail-closed denial reason.
        reason: UnsealDenyReason,
    },
}

/// Owner-pinned expected PCR baseline policy persisted via CRC32-authenticated `CRNMBA01`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpectedPcrPolicy {
    /// Monotonic owner-approved policy generation (`>= 1`).
    pub policy_generation: u64,
    /// Required PCR bitmask enforced on every unseal check.
    pub required_pcr_mask: u8,
    /// Whether strict event ordering must hold (enforced by SHA-256 chain replay).
    pub strict_order_enforced: bool,
    /// Expected SHA-256 digest for each of the 8 PCR registers.
    pub expected_pcrs: [[u8; DIGEST_LEN]; PCR_COUNT],
}

impl Default for ExpectedPcrPolicy {
    fn default() -> Self {
        Self {
            policy_generation: 1,
            required_pcr_mask: CORE_BOOT_PCR_MASK,
            strict_order_enforced: true,
            expected_pcrs: [[0u8; DIGEST_LEN]; PCR_COUNT],
        }
    }
}

impl ExpectedPcrPolicy {
    /// Captures a verified [`PcrBank`] into an owner-pinned [`ExpectedPcrPolicy`].
    pub fn from_verified_bank(
        policy_generation: u64,
        required_pcr_mask: u8,
        bank: &PcrBank,
    ) -> Result<Self, MeasuredBootError> {
        let policy = Self {
            policy_generation,
            required_pcr_mask,
            strict_order_enforced: true,
            expected_pcrs: *bank.values(),
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Validates that `policy_generation > 0`, `required_pcr_mask != 0`, and every required PCR
    /// holds a non-zero pinned digest.
    pub fn validate(&self) -> Result<(), MeasuredBootError> {
        if self.policy_generation == 0 {
            return Err(MeasuredBootError::InvalidPolicy(
                "policy_generation must be > 0",
            ));
        }
        if self.required_pcr_mask == 0 {
            return Err(MeasuredBootError::InvalidPolicy(
                "required_pcr_mask must be non-zero",
            ));
        }
        for slot in PcrSlot::ALL {
            if (self.required_pcr_mask & slot.bit()) != 0
                && is_zero_digest(&self.expected_pcrs[slot.index()])
            {
                return Err(MeasuredBootError::InvalidPolicy(
                    "required PCR slot has unpinned zero digest",
                ));
            }
        }
        Ok(())
    }

    /// Atomically promotes owner-approved PCR digests (e.g. after a verified Slot B kernel
    /// promotion), incrementing `policy_generation` only after full validation passes.
    pub fn approve_new_kernel_update(
        &mut self,
        updated_pcr_mask: u8,
        new_pcr_values: &[[u8; DIGEST_LEN]; PCR_COUNT],
    ) -> Result<u64, MeasuredBootError> {
        if updated_pcr_mask == 0 {
            return Err(MeasuredBootError::InvalidPolicy(
                "updated_pcr_mask must be non-zero",
            ));
        }
        let next_gen =
            self.policy_generation
                .checked_add(1)
                .ok_or(MeasuredBootError::InvalidPolicy(
                    "policy_generation overflow",
                ))?;
        let mut candidate = *self;
        candidate.policy_generation = next_gen;
        for slot in PcrSlot::ALL {
            if (updated_pcr_mask & slot.bit()) != 0 {
                let d = new_pcr_values[slot.index()];
                if is_zero_digest(&d) {
                    return Err(MeasuredBootError::InvalidPolicy(
                        "updated PCR value cannot be zero",
                    ));
                }
                candidate.expected_pcrs[slot.index()] = d;
            }
        }
        candidate.validate()?;
        *self = candidate;
        Ok(next_gen)
    }

    /// Compares `live_bank` against `self` across every bit in `check_mask` using constant-time
    /// 32-byte comparisons with zero heap allocations.
    pub fn attest(&self, live_bank: &PcrBank, check_mask: u8) -> AttestationVerdict {
        if check_mask == 0 {
            return AttestationVerdict::InvalidMask;
        }
        let mut mismatch_mask = 0u8;
        let mut first_bad: Option<PcrSlot> = None;
        for slot in PcrSlot::ALL {
            if (check_mask & slot.bit()) != 0 {
                let expected = &self.expected_pcrs[slot.index()];
                let actual = live_bank.value_ref(slot);
                let ok = !is_zero_digest(expected) && ct_eq_32(expected, actual);
                if !ok {
                    mismatch_mask |= slot.bit();
                    if first_bad.is_none() {
                        first_bad = Some(slot);
                    }
                }
            }
        }
        match first_bad {
            None => AttestationVerdict::VerifiedTrusted,
            Some(first_bad_pcr) => AttestationVerdict::Mismatch {
                first_bad_pcr,
                mismatch_mask,
            },
        }
    }

    /// Encodes this policy directly into a fixed 284-byte CRC32-authenticated `CRNMBA01` array
    /// with zero heap allocations.
    pub fn encode_to_array(&self) -> Result<[u8; MEASURED_BOOT_WIRE_LEN], MeasuredBootError> {
        self.validate()?;
        let mut out = [0u8; MEASURED_BOOT_WIRE_LEN];
        out[0..8].copy_from_slice(&MEASURED_BOOT_MAGIC);
        out[8..10].copy_from_slice(&MEASURED_BOOT_VERSION.to_le_bytes());
        // Bytes 10..12 remain zero (header reserved).
        out[12..20].copy_from_slice(&self.policy_generation.to_le_bytes());
        out[20] = self.required_pcr_mask;
        out[21] = u8::from(self.strict_order_enforced);
        // Bytes 22..24 remain zero (padding).
        for (i, pcr) in self.expected_pcrs.iter().enumerate() {
            let off = 24 + i * DIGEST_LEN;
            out[off..off + DIGEST_LEN].copy_from_slice(pcr);
        }
        let body_len = MEASURED_BOOT_WIRE_LEN - 4;
        let crc = crc32_ieee(&out[..body_len]);
        out[body_len..].copy_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Encodes this policy into caller-owned `out` with zero allocations once reserved.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), MeasuredBootError> {
        let encoded = self.encode_to_array()?;
        out.clear();
        out.extend_from_slice(&encoded);
        Ok(())
    }

    /// Encodes this policy into a fixed 284-byte CRC32-authenticated `CRNMBA01` payload.
    pub fn encode(&self) -> Result<Vec<u8>, MeasuredBootError> {
        Ok(self.encode_to_array()?.to_vec())
    }

    fn decode_zero_alloc(bytes: &[u8]) -> Result<Self, DecodeCorruptReason> {
        if bytes.len() != MEASURED_BOOT_WIRE_LEN {
            return Err(DecodeCorruptReason::Length(bytes.len()));
        }
        let body_len = bytes.len() - 4;
        let expected_crc = u32::from_le_bytes(bytes[body_len..].try_into().unwrap());
        let actual_crc = crc32_ieee(&bytes[..body_len]);
        if actual_crc != expected_crc {
            return Err(DecodeCorruptReason::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        if bytes[0..8] != MEASURED_BOOT_MAGIC {
            return Err(DecodeCorruptReason::BadMagic);
        }
        let version = u16::from_le_bytes(bytes[8..10].try_into().unwrap());
        if version != MEASURED_BOOT_VERSION {
            return Err(DecodeCorruptReason::UnsupportedVersion(version));
        }
        if bytes[10..12] != [0, 0] {
            return Err(DecodeCorruptReason::NonZeroHeaderReserved);
        }
        let policy_generation = u64::from_le_bytes(bytes[12..20].try_into().unwrap());
        let required_pcr_mask = bytes[20];
        let strict_order_enforced = match bytes[21] {
            0 => false,
            1 => true,
            _ => return Err(DecodeCorruptReason::InvalidStrictOrderByte),
        };
        if bytes[22..24] != [0, 0] {
            return Err(DecodeCorruptReason::NonZeroPadding);
        }
        let mut expected_pcrs = [[0u8; DIGEST_LEN]; PCR_COUNT];
        for (i, slot) in expected_pcrs.iter_mut().enumerate() {
            let off = 24 + i * DIGEST_LEN;
            slot.copy_from_slice(&bytes[off..off + DIGEST_LEN]);
        }
        let policy = Self {
            policy_generation,
            required_pcr_mask,
            strict_order_enforced,
            expected_pcrs,
        };
        policy
            .validate()
            .map_err(DecodeCorruptReason::from_validate)?;
        Ok(policy)
    }

    /// Decodes and verifies a `CRNMBA01` blob fail-closed on any length, CRC32, magic, version,
    /// padding, or validation failure.
    pub fn decode(bytes: &[u8]) -> Result<Self, MeasuredBootError> {
        Self::decode_zero_alloc(bytes).map_err(DecodeCorruptReason::into_error)
    }

    /// Decodes a `CRNMBA01` blob or falls back fail-closed to [`Self::default`] (which denies
    /// automatic unsealing), returning `(policy, used_default_fallback)`. Performs zero heap
    /// allocations on both valid and corrupted inputs.
    pub fn decode_or_default(bytes: &[u8]) -> (Self, bool) {
        match Self::decode_zero_alloc(bytes) {
            Ok(policy) => (policy, false),
            Err(_) => (Self::default(), true),
        }
    }
}

#[derive(Clone, Copy)]
enum DecodeCorruptReason {
    Length(usize),
    CrcMismatch { expected: u32, actual: u32 },
    BadMagic,
    UnsupportedVersion(u16),
    NonZeroHeaderReserved,
    InvalidStrictOrderByte,
    NonZeroPadding,
    InvalidPolicy(&'static str),
}

impl DecodeCorruptReason {
    fn from_validate(err: MeasuredBootError) -> Self {
        match err {
            MeasuredBootError::InvalidPolicy(msg) => Self::InvalidPolicy(msg),
            _ => Self::InvalidPolicy("invalid policy"),
        }
    }

    fn into_error(self) -> MeasuredBootError {
        match self {
            Self::Length(len) => {
                let mut msg = String::with_capacity(64);
                msg.push_str("invalid CRNMBA01 length: expected ");
                push_u64_dec(&mut msg, MEASURED_BOOT_WIRE_LEN as u64);
                msg.push_str(", got ");
                push_u64_dec(&mut msg, len as u64);
                MeasuredBootError::CorruptPolicy(msg)
            }
            Self::CrcMismatch { expected, actual } => {
                let mut msg = String::with_capacity(56);
                msg.push_str("CRC32 mismatch: expected ");
                push_u32_hex_prefixed(&mut msg, expected);
                msg.push_str(", got ");
                push_u32_hex_prefixed(&mut msg, actual);
                MeasuredBootError::CorruptPolicy(msg)
            }
            Self::BadMagic => {
                MeasuredBootError::CorruptPolicy(String::from("invalid CRNMBA01 magic"))
            }
            Self::UnsupportedVersion(version) => {
                let mut msg = String::with_capacity(40);
                msg.push_str("unsupported CRNMBA01 version ");
                push_u64_dec(&mut msg, u64::from(version));
                MeasuredBootError::CorruptPolicy(msg)
            }
            Self::NonZeroHeaderReserved => MeasuredBootError::CorruptPolicy(String::from(
                "non-zero CRNMBA01 header reserved bytes",
            )),
            Self::InvalidStrictOrderByte => MeasuredBootError::CorruptPolicy(String::from(
                "invalid strict_order_enforced boolean byte",
            )),
            Self::NonZeroPadding => {
                MeasuredBootError::CorruptPolicy(String::from("non-zero CRNMBA01 padding bytes"))
            }
            Self::InvalidPolicy(msg) => MeasuredBootError::InvalidPolicy(msg),
        }
    }
}

/// Evaluates whether automatic secret unsealing is permitted under `required_pcr_mask`, `policy`,
/// `live_bank`, and pre-verified `log_verified` status with zero heap allocations.
///
/// Fails closed if `required_pcr_mask == 0`, `!live_bank.is_boot_finalized()`, `!log_verified`,
/// `policy` is invalid/unpinned, or any bit in `required_pcr_mask | policy.required_pcr_mask`
/// diverges from `policy`.
pub fn evaluate_unseal(
    required_pcr_mask: u8,
    policy: &ExpectedPcrPolicy,
    live_bank: &PcrBank,
    log_verified: bool,
) -> UnsealDecision {
    if required_pcr_mask == 0 {
        return UnsealDecision::DeniedRequireOwnerPassphrase {
            reason: UnsealDenyReason::EmptyPcrMask,
        };
    }
    if !live_bank.is_boot_finalized() {
        return UnsealDecision::DeniedRequireOwnerPassphrase {
            reason: UnsealDenyReason::BootNotFinalized,
        };
    }
    if !log_verified {
        return UnsealDecision::DeniedRequireOwnerPassphrase {
            reason: UnsealDenyReason::EventLogNotVerified,
        };
    }
    if policy.validate().is_err() {
        return UnsealDecision::DeniedRequireOwnerPassphrase {
            reason: UnsealDenyReason::InvalidPolicy,
        };
    }
    let effective_mask = required_pcr_mask | policy.required_pcr_mask;
    match policy.attest(live_bank, effective_mask) {
        AttestationVerdict::VerifiedTrusted => UnsealDecision::GrantedAutoUnseal {
            verified_pcr_mask: effective_mask,
            policy_generation: policy.policy_generation,
        },
        AttestationVerdict::Mismatch {
            first_bad_pcr,
            mismatch_mask,
        } => UnsealDecision::DeniedRequireOwnerPassphrase {
            reason: UnsealDenyReason::PcrMismatch {
                first_bad_pcr,
                mismatch_mask,
            },
        },
        AttestationVerdict::InvalidMask => UnsealDecision::DeniedRequireOwnerPassphrase {
            reason: UnsealDenyReason::EmptyPcrMask,
        },
    }
}

/// End-to-end zero-allocation unseal check that replays `log` against `live_bank` and runs
/// [`evaluate_unseal`].
pub fn check_unseal_policy(
    required_pcr_mask: u8,
    policy: &ExpectedPcrPolicy,
    live_bank: &PcrBank,
    log: &MeasuredBootLog,
) -> UnsealDecision {
    let log_verified = log.replay_and_verify(live_bank).is_ok();
    evaluate_unseal(required_pcr_mask, policy, live_bank, log_verified)
}

/// Deterministic summary returned by [`run_selftest`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeasuredBootSelftestReport {
    /// Number of boot stages measured in the canonical boot chain check.
    pub boot_events_measured: usize,
    /// Whether full event-log replay matched all 8 live PCR registers.
    pub replay_verified: bool,
    /// Whether swapping measurement order produced a distinct PCR digest.
    pub order_swap_detected: bool,
    /// Whether exact-match finalized boot granted unseal while single-bit drift / unfinalized /
    /// unverified log failed closed.
    pub unseal_gate_verified: bool,
    /// Whether owner-authorized kernel update promotion updated pinned PCRs atomically.
    pub kernel_promotion_verified: bool,
    /// Whether `CRNMBA01` round-trip and tamper fail-closed fallback passed.
    pub codec_verified: bool,
}

impl MeasuredBootSelftestReport {
    /// Streams the self-test report as compact JSON directly into `out` without allocating.
    pub fn write_json_into(&self, out: &mut String) {
        out.reserve(192);
        out.push_str("{\"boot_events_measured\":");
        push_u64_dec(out, self.boot_events_measured as u64);
        out.push_str(",\"replay_verified\":");
        out.push_str(if self.replay_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"order_swap_detected\":");
        out.push_str(if self.order_swap_detected {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"unseal_gate_verified\":");
        out.push_str(if self.unseal_gate_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"kernel_promotion_verified\":");
        out.push_str(if self.kernel_promotion_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"codec_verified\":");
        out.push_str(if self.codec_verified { "true" } else { "false" });
        out.push('}');
    }

    /// Serializes this self-test report into compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(192);
        self.write_json_into(&mut out);
        out
    }
}

/// Runs a deterministic end-to-end self-verification of the 8-PCR SHA-256 chain, log replay,
/// order-swap detection, fail-closed unseal gate, kernel-update promotion, and `CRNMBA01` codec.
pub fn run_selftest() -> Result<MeasuredBootSelftestReport, MeasuredBootError> {
    // 1. Canonical 7-stage CranOS boot chain measurement + replay verification.
    let mut bank = PcrBank::new();
    let mut log = MeasuredBootLog::new();
    let stages: [(PcrSlot, &str, &[u8]); 10] = [
        (PcrSlot::Pcr0FirmwareAcpi, "uefi-acpi-rsdp", b"ACPI_RSDP_V2"),
        (
            PcrSlot::Pcr1BootloaderSlots,
            "cranos.efi",
            b"CRANOS_EFI_SLOT_A",
        ),
        (
            PcrSlot::Pcr2KernelElf,
            "cranos-kernel",
            b"CRANOS_KERNEL_ELF_V1",
        ),
        (
            PcrSlot::Pcr3SystemPayloads,
            "STORAGE.CPO",
            b"STORAGE_CPO_V1",
        ),
        (
            PcrSlot::Pcr3SystemPayloads,
            "guest-tools.cpio.gz",
            b"GUEST_TOOLS_V1",
        ),
        (PcrSlot::Pcr3SystemPayloads, "bzImage", b"LINUX_BZIMAGE_V1"),
        (
            PcrSlot::Pcr3SystemPayloads,
            "gpu-service.img",
            b"GPU_SERVICE_V1",
        ),
        (
            PcrSlot::Pcr4DriversAndShaders,
            "gpu-shaders-pack",
            b"SHADERS_V1",
        ),
        (
            PcrSlot::Pcr5LocalLlmModels,
            "qwen4-q4km-manifest",
            b"QWEN4_GGUF_V1",
        ),
        (
            PcrSlot::Pcr6SecurityPolicies,
            "capability-policy",
            b"SEC_POLICY_V1",
        ),
    ];
    for (idx, &(slot, tag, payload)) in stages.iter().enumerate() {
        let digest = sha256_bytes(payload);
        log.append_and_extend(&mut bank, slot, tag, digest, (idx as u64 + 1) * 1_000)?;
    }

    // Must deny unseal before boot is finalized.
    let mut policy = ExpectedPcrPolicy::from_verified_bank(1, STRICT_SYSTEM_PCR_MASK, &bank)?;
    let pre_final = check_unseal_policy(STRICT_SYSTEM_PCR_MASK, &policy, &bank, &log);
    bank.finalize_boot();
    let replay_verified = log.replay_and_verify(&bank).is_ok();
    if !replay_verified {
        return Err(MeasuredBootError::SelftestFailed(String::from(
            "boot event log replay mismatch",
        )));
    }

    // 2. Order-swap detection: extend(A); extend(B) != extend(B); extend(A).
    let d_a = sha256_bytes(b"PAYLOAD_ALPHA");
    let d_b = sha256_bytes(b"PAYLOAD_BETA");
    let mut bank_ab = PcrBank::new();
    bank_ab.extend_pcr(PcrSlot::Pcr3SystemPayloads, d_a)?;
    bank_ab.extend_pcr(PcrSlot::Pcr3SystemPayloads, d_b)?;
    let mut bank_ba = PcrBank::new();
    bank_ba.extend_pcr(PcrSlot::Pcr3SystemPayloads, d_b)?;
    bank_ba.extend_pcr(PcrSlot::Pcr3SystemPayloads, d_a)?;
    let order_swap_detected = !ct_eq_32(
        &bank_ab.value(PcrSlot::Pcr3SystemPayloads),
        &bank_ba.value(PcrSlot::Pcr3SystemPayloads),
    );
    if !order_swap_detected {
        return Err(MeasuredBootError::SelftestFailed(String::from(
            "order swap did not alter PCR digest",
        )));
    }

    // 3. Unseal gate: granted on finalized exact match; denied on pre-finalize, unverified log, or bit flip.
    let granted = check_unseal_policy(STRICT_SYSTEM_PCR_MASK, &policy, &bank, &log);
    let unverified_log = evaluate_unseal(STRICT_SYSTEM_PCR_MASK, &policy, &bank, false);
    let mut drifted_policy = policy;
    drifted_policy.expected_pcrs[PcrSlot::Pcr2KernelElf.index()][0] ^= 0x01;
    let drifted = check_unseal_policy(STRICT_SYSTEM_PCR_MASK, &drifted_policy, &bank, &log);

    let unseal_gate_verified = matches!(
        pre_final,
        UnsealDecision::DeniedRequireOwnerPassphrase {
            reason: UnsealDenyReason::BootNotFinalized
        }
    ) && matches!(
        granted,
        UnsealDecision::GrantedAutoUnseal {
            verified_pcr_mask: STRICT_SYSTEM_PCR_MASK,
            policy_generation: 1
        }
    ) && matches!(
        unverified_log,
        UnsealDecision::DeniedRequireOwnerPassphrase {
            reason: UnsealDenyReason::EventLogNotVerified
        }
    ) && matches!(
        drifted,
        UnsealDecision::DeniedRequireOwnerPassphrase {
            reason: UnsealDenyReason::PcrMismatch {
                first_bad_pcr: PcrSlot::Pcr2KernelElf,
                ..
            }
        }
    );
    if !unseal_gate_verified {
        return Err(MeasuredBootError::SelftestFailed(String::from(
            "unseal gate check failed",
        )));
    }

    // 4. Owner-authorized Slot B kernel promotion.
    let mut bank_v2 = PcrBank::new();
    let mut log_v2 = MeasuredBootLog::new();
    for (idx, &(slot, tag, payload)) in stages.iter().enumerate() {
        let data = if slot == PcrSlot::Pcr2KernelElf {
            b"CRANOS_KERNEL_ELF_V2".as_slice()
        } else {
            payload
        };
        log_v2.append_and_extend(&mut bank_v2, slot, tag, sha256_bytes(data), idx as u64)?;
    }
    bank_v2.finalize_boot();
    let before_promote = check_unseal_policy(STRICT_SYSTEM_PCR_MASK, &policy, &bank_v2, &log_v2);
    let new_gen =
        policy.approve_new_kernel_update(PcrSlot::Pcr2KernelElf.bit(), bank_v2.values())?;
    let after_promote = check_unseal_policy(STRICT_SYSTEM_PCR_MASK, &policy, &bank_v2, &log_v2);
    let kernel_promotion_verified = new_gen == 2
        && matches!(
            before_promote,
            UnsealDecision::DeniedRequireOwnerPassphrase {
                reason: UnsealDenyReason::PcrMismatch {
                    first_bad_pcr: PcrSlot::Pcr2KernelElf,
                    ..
                }
            }
        )
        && matches!(
            after_promote,
            UnsealDecision::GrantedAutoUnseal {
                policy_generation: 2,
                ..
            }
        );
    if !kernel_promotion_verified {
        return Err(MeasuredBootError::SelftestFailed(String::from(
            "owner kernel update promotion check failed",
        )));
    }

    // 5. CRNMBA01 codec round-trip + tamper fail-closed fallback.
    let encoded = policy.encode()?;
    let decoded = ExpectedPcrPolicy::decode(&encoded)?;
    let mut tampered = encoded;
    tampered[25] ^= 0x80;
    let (fallback, used_default) = ExpectedPcrPolicy::decode_or_default(&tampered);
    let fallback_denies = matches!(
        check_unseal_policy(CORE_BOOT_PCR_MASK, &fallback, &bank_v2, &log_v2),
        UnsealDecision::DeniedRequireOwnerPassphrase {
            reason: UnsealDenyReason::InvalidPolicy
        }
    );
    let codec_verified = decoded == policy && used_default && fallback_denies;
    if !codec_verified {
        return Err(MeasuredBootError::SelftestFailed(String::from(
            "CRNMBA01 codec verification failed",
        )));
    }

    Ok(MeasuredBootSelftestReport {
        boot_events_measured: log.len(),
        replay_verified,
        order_swap_detected,
        unseal_gate_verified,
        kernel_promotion_verified,
        codec_verified,
    })
}
