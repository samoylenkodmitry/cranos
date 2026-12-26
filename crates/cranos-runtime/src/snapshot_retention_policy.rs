//! Snapshot store retention, fragmentation compaction, safe-growth guard, and
//! user-memory protection policy for persistent `snapshots.img` storage.
//!
//! Pure `#![no_std]` + `alloc` module with `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Reverse;
use core::fmt;

use crate::block_volume::crc32_ieee;
use crate::snapshot_store_init::SLOT_ALIGN;

/// Binary magic header for persisted snapshot retention policy envelopes.
pub const SNAPSHOT_RETENTION_MAGIC: &[u8; 8] = b"CRNSNP01";
/// Wire format version for `CRNSNP01`.
pub const SNAPSHOT_RETENTION_VERSION: u32 = 1;
/// Exact byte length of an encoded `CRNSNP01` snapshot retention policy envelope.
pub const SNAPSHOT_RETENTION_ENCODED_LEN: usize = 59;
/// Snapshot chunk / slot alignment unit in bytes (2 MiB).
pub const SNAPSHOT_CHUNK_BYTES: u64 = SLOT_ALIGN;
/// One mebibyte in bytes.
pub const MIB: u64 = 1024 * 1024;
/// Default number of newest historical revisions retained per application.
pub const DEFAULT_KEEP_REVISIONS_PER_APP: u16 = 1;
/// Maximum allowed per-app historical revisions cap.
pub const MAX_KEEP_REVISIONS_PER_APP: u16 = 64;
/// Default dead-space compaction trigger threshold (250,000 ppm = 25%).
pub const DEFAULT_COMPACTION_THRESHOLD_PPM: u32 = 250_000;
/// Minimum configurable dead-space compaction threshold (5%).
pub const MIN_COMPACTION_THRESHOLD_PPM: u32 = 50_000;
/// Maximum configurable dead-space compaction threshold (90%).
pub const MAX_COMPACTION_THRESHOLD_PPM: u32 = 900_000;
/// Default maximum 2 MiB chunks moved/freed per compaction tick to protect desktop latency.
pub const DEFAULT_MAX_COMPACTION_CHUNKS_PER_TICK: u32 = 16;
/// Upper bound on chunks compacted per tick.
pub const MAX_COMPACTION_CHUNKS_PER_TICK: u32 = 1024;
/// Default incremental store growth step in MiB.
pub const DEFAULT_GROW_STEP_MIB: u64 = 1024;
/// Minimum valid incremental growth step in MiB.
pub const MIN_GROW_STEP_MIB: u64 = 64;
/// Maximum valid incremental growth step in MiB.
pub const MAX_GROW_STEP_MIB: u64 = 16_384;
/// Default upper capacity cap for `snapshots.img` in MiB (32 GiB).
pub const DEFAULT_MAX_STORE_CAPACITY_MIB: u64 = 32_768;
/// Minimum valid upper capacity cap in MiB.
pub const MIN_STORE_CAPACITY_MIB: u64 = 256;
/// Maximum valid upper capacity cap in MiB (1 TiB).
pub const MAX_STORE_CAPACITY_MIB: u64 = 1_048_576;
/// Default free reserve preserved on host NVMe before any `snapshots.img` growth (4096 MiB).
pub const DEFAULT_MIN_HOST_FREE_RESERVE_MIB: u64 = 4096;
/// Hard floor below which `min_host_free_reserve_mib` cannot be lowered (512 MiB).
pub const MIN_HOST_FREE_RESERVE_FLOOR_MIB: u64 = 512;
/// Maximum slot count supported by the zero-heap stack-only eviction planner.
pub const MAX_STACK_PLANNER_SLOTS: usize = 512;

/// Errors returned by `CRNSNP01` policy validation and decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetentionPolicyError {
    Truncated,
    TrailingBytes,
    BadMagic,
    UnsupportedVersion(u32),
    CorruptCrc,
    MalformedField(&'static str),
    InvalidPolicy(&'static str),
}

impl fmt::Display for RetentionPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => f.write_str("snapshot retention policy payload truncated"),
            Self::TrailingBytes => f.write_str("snapshot retention policy has trailing bytes"),
            Self::BadMagic => f.write_str("snapshot retention policy bad CRNSNP01 magic"),
            Self::UnsupportedVersion(v) => {
                write!(f, "snapshot retention policy unsupported version {v}")
            }
            Self::CorruptCrc => f.write_str("snapshot retention policy CRC32 mismatch"),
            Self::MalformedField(name) => write!(f, "malformed policy field: {name}"),
            Self::InvalidPolicy(msg) => write!(f, "invalid retention policy: {msg}"),
        }
    }
}

/// Snapshot slot protection class ordered from highest durability priority to lowest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum SnapshotClass {
    FactoryRecovery = 0,
    EncryptedLockedUserMemory = 1,
    UserSavedAppState = 2,
    PinnedPrewarmBase = 3,
    OptionalPrewarmCache = 4,
    SupersededGeneration = 5,
    EphemeralScratch = 6,
}

impl SnapshotClass {
    /// Returns true for user/factory classes that MUST NEVER be auto-evicted under space pressure.
    pub const fn is_protected_user_data(self) -> bool {
        matches!(
            self,
            Self::FactoryRecovery | Self::EncryptedLockedUserMemory | Self::UserSavedAppState
        )
    }

    /// Returns the reclaim pass index (`0` = drained first, `3` = drained last), or `None` if protected.
    pub const fn reclaim_tier(self) -> Option<u8> {
        match self {
            Self::EphemeralScratch => Some(0),
            Self::SupersededGeneration => Some(1),
            Self::OptionalPrewarmCache => Some(2),
            Self::PinnedPrewarmBase => Some(3),
            Self::FactoryRecovery | Self::EncryptedLockedUserMemory | Self::UserSavedAppState => {
                None
            }
        }
    }

    /// Canonical label for diagnostics and JSON status output.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FactoryRecovery => "factory_recovery",
            Self::EncryptedLockedUserMemory => "encrypted_locked_user_memory",
            Self::UserSavedAppState => "user_saved_app_state",
            Self::PinnedPrewarmBase => "pinned_prewarm_base",
            Self::OptionalPrewarmCache => "optional_prewarm_cache",
            Self::SupersededGeneration => "superseded_generation",
            Self::EphemeralScratch => "ephemeral_scratch",
        }
    }

    /// Classifies a CranOS snapshot slot key fail-safely, defaulting unknown app keys to
    /// [`SnapshotClass::UserSavedAppState`].
    pub fn classify_slot_key(
        app_key: &str,
        pinned: bool,
        encrypted_locked: bool,
        superseded: bool,
    ) -> Self {
        if encrypted_locked {
            return Self::EncryptedLockedUserMemory;
        }
        if app_key.starts_with("factory:") || app_key == "factory_recovery" {
            return Self::FactoryRecovery;
        }
        if superseded {
            return Self::SupersededGeneration;
        }
        if app_key.starts_with("base:") || (pinned && app_key.starts_with("prewarm:")) {
            return Self::PinnedPrewarmBase;
        }
        if app_key.starts_with("scratch:") || app_key.starts_with("tmp:") {
            return Self::EphemeralScratch;
        }
        if app_key.starts_with("prep:")
            || app_key.starts_with("prewarm:")
            || app_key.starts_with("cache:")
        {
            return Self::OptionalPrewarmCache;
        }
        Self::UserSavedAppState
    }
}

/// Borrowed per-slot metadata consumed without heap allocation by eviction planners.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotSlotMeta<'a> {
    pub slot_id: u64,
    pub app_key: &'a str,
    pub class: SnapshotClass,
    pub bytes: u64,
    pub generation: u64,
    pub last_used_seq: u64,
    pub pinned: bool,
    pub encrypted_locked: bool,
}

/// Reason a snapshot slot is protected from automatic eviction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetentionGuard {
    /// Factory recovery, encrypted locked memory, or active user saved application state.
    ProtectedUserData,
    /// Explicitly pinned prewarm base image (such as `base:@linux` / `base:@windows`).
    PinnedBaseImage,
    /// One of the newest `keep_revisions_per_app` historical revisions kept for rollback safety.
    KeepRevisionFloor,
    /// Policy disabled automatic eviction of optional prewarm caches.
    PrewarmEvictionDisabled,
    /// Incoming write is a disposable cache that cannot displace higher-importance base slots.
    LowerPriorityRequester,
}

impl RetentionGuard {
    /// Canonical label for diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProtectedUserData => "protected_user_data",
            Self::PinnedBaseImage => "pinned_base_image",
            Self::KeepRevisionFloor => "keep_revision_floor",
            Self::PrewarmEvictionDisabled => "prewarm_eviction_disabled",
            Self::LowerPriorityRequester => "lower_priority_requester",
        }
    }
}

/// Authorization proof required to delete [`SnapshotClass::EncryptedLockedUserMemory`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LockedMemoryRemovalAuth {
    /// Automatic space-pressure reclaim path (always rejected).
    AutoSpacePressure,
    /// Password / key became available and decrypted or unlocked this slot.
    ExplicitUnlock { key_matches: bool },
    /// User explicitly confirmed permanent deletion on the lock/recovery prompt.
    OwnerConfirmedDelete {
        confirmation_nonce: u64,
        expected_nonce: u64,
    },
}

/// Verifies fail-closed whether removing an encrypted locked memory slot is authorized.
pub const fn authorize_locked_memory_removal(
    slot: &SnapshotSlotMeta<'_>,
    auth: LockedMemoryRemovalAuth,
) -> Result<(), RetentionGuard> {
    if !matches!(slot.class, SnapshotClass::EncryptedLockedUserMemory) && !slot.encrypted_locked {
        return Ok(());
    }
    match auth {
        LockedMemoryRemovalAuth::AutoSpacePressure => Err(RetentionGuard::ProtectedUserData),
        LockedMemoryRemovalAuth::ExplicitUnlock { key_matches: true } => Ok(()),
        LockedMemoryRemovalAuth::ExplicitUnlock { key_matches: false } => {
            Err(RetentionGuard::ProtectedUserData)
        }
        LockedMemoryRemovalAuth::OwnerConfirmedDelete {
            confirmation_nonce,
            expected_nonce,
        } if confirmation_nonce != 0 && confirmation_nonce == expected_nonce => Ok(()),
        LockedMemoryRemovalAuth::OwnerConfirmedDelete { .. } => {
            Err(RetentionGuard::ProtectedUserData)
        }
    }
}

/// Caller context driving an eviction planning pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReclaimRequester {
    /// Reclaim driven by general store pressure or saving user memory.
    SpacePressure,
    /// Reclaim driven by an incoming snapshot write of a specific class.
    IncomingSave(SnapshotClass),
}

/// Result of evaluating a single slot during eviction planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvictionDecision {
    /// Evict this slot to recover `reclaimed_bytes`.
    Evict {
        slot_index: usize,
        slot_id: u64,
        class: SnapshotClass,
        tier: u8,
        reclaimed_bytes: u64,
        generation: u64,
        last_used_seq: u64,
    },
    /// Preserve this slot untouched under `guard`.
    Retain {
        slot_index: usize,
        slot_id: u64,
        class: SnapshotClass,
        guard: RetentionGuard,
    },
}

impl EvictionDecision {
    /// Returns true if this decision evicts the slot.
    pub const fn is_evict(&self) -> bool {
        matches!(self, Self::Evict { .. })
    }

    /// Returns the targeted slot index in the input slice.
    pub const fn slot_index(&self) -> usize {
        match *self {
            Self::Evict { slot_index, .. } | Self::Retain { slot_index, .. } => slot_index,
        }
    }

    /// Returns the targeted slot ID.
    pub const fn slot_id(&self) -> u64 {
        match *self {
            Self::Evict { slot_id, .. } | Self::Retain { slot_id, .. } => slot_id,
        }
    }
}

/// Aggregate statistics returned after a reclaim planning pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReclaimPlanSummary {
    pub requested_bytes: u64,
    pub reclaimed_bytes: u64,
    pub shortfall_bytes: u64,
    pub selected_count: usize,
    pub decisions_written: usize,
    pub output_truncated: bool,
    pub protected_user_slots_skipped: usize,
    pub encrypted_locked_skipped: usize,
    pub revision_floor_skipped: usize,
    pub pinned_base_skipped: usize,
}

impl ReclaimPlanSummary {
    /// Returns true if planned evictions cover the entire `requested_bytes` demand.
    pub const fn satisfied(&self) -> bool {
        self.shortfall_bytes == 0
    }
}

/// Physical size, live/dead allocation balance, and safety flags for `snapshots.img`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreGeometry {
    pub capacity_mib: u64,
    pub live_bytes: u64,
    pub dead_reclaimable_bytes: u64,
    pub free_contiguous_bytes: u64,
    pub host_volume_free_mib: u64,
    pub store_wipes_in_progress: bool,
    pub open_copies_sealing: bool,
}

impl StoreGeometry {
    /// Total store capacity in bytes.
    pub const fn capacity_bytes(&self) -> u64 {
        self.capacity_mib.saturating_mul(MIB)
    }

    /// Fraction of store capacity currently occupied by dead reclaimable chunks, in parts per
    /// million (`0..=1_000_000`).
    pub const fn dead_ratio_ppm(&self) -> u32 {
        let cap = self.capacity_bytes();
        if cap == 0 {
            return 0;
        }
        let clamped = if self.dead_reclaimable_bytes > cap {
            cap
        } else {
            self.dead_reclaimable_bytes
        };
        ((clamped as u128).saturating_mul(1_000_000) / cap as u128) as u32
    }
}

/// Reason background compaction is deferred for this tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompactionDeferReason {
    StoreUnmountedOrEmpty,
    StoreWipesInProgress,
    OpenCopiesSealing,
}

/// Online fragmentation compaction plan bounded per tick to preserve desktop frame pacing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompactionAction {
    NoCompactionNeeded,
    Deferred(CompactionDeferReason),
    CompactDeadChunks {
        estimated_reclaim_bytes: u64,
        max_chunk_budget_per_tick: u32,
    },
}

/// Reason `snapshots.img` growth cannot proceed on this tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrowthBlockReason {
    InvalidPolicy,
    StoreNotMounted,
    StoreWipesInProgress,
    OpenCopiesSealing,
    MaxCapacityReached {
        current_capacity_mib: u64,
        max_store_capacity_mib: u64,
    },
    InsufficientHostFreeReserve {
        host_volume_free_mib: u64,
        min_host_free_reserve_mib: u64,
        required_host_free_mib: u64,
    },
}

/// Bounded safe-growth decision for `snapshots.img`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrowthDecision {
    NoGrowthNeeded,
    ReclaimBeforeGrowth {
        deficit_bytes: u64,
        available_reclaim_bytes: u64,
    },
    GrowStore {
        delta_mib: u64,
        new_capacity_mib: u64,
    },
    Blocked(GrowthBlockReason),
}

/// Existing slot baseline used when verifying monotonic generation replacement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotPromotionBaseline<'a> {
    pub app_key: &'a str,
    pub generation: u64,
    pub sha256: [u8; 32],
    pub header_seal_valid: bool,
}

/// Candidate slot commit awaiting promotion in the A/B `CRANIDX1` directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotPromotionCandidate<'a> {
    pub app_key: &'a str,
    pub generation: u64,
    pub prev_generation: u64,
    pub sha256: [u8; 32],
    pub parent_sha256: [u8; 32],
    pub chunks: u32,
    pub byte_len: u64,
    pub header_seal_valid: bool,
    pub parent_seal_valid: bool,
}

/// Verified promotion proof emitted on success.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromotionReceipt {
    pub promoted_generation: u64,
    pub previous_generation: u64,
    pub sha256: [u8; 32],
    pub chunks: u32,
}

/// Failure reason returned by [`verify_slot_promotion`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromotionError {
    EmptyAppKey,
    AppKeyMismatch,
    NonMonotonicGeneration {
        candidate: u64,
        previous: u64,
    },
    PrevGenerationMismatch {
        candidate_prev: u64,
        actual_prev: u64,
    },
    ZeroPayloadSha256,
    EmptyChunksOrBytes,
    CorruptHeaderSeal,
    CorruptParentSeal,
    ParentDigestMismatch,
}

/// Persistent snapshot retention, compaction, and safe-growth policy (`CRNSNP01`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotRetentionPolicy {
    pub generation: u64,
    pub keep_revisions_per_app: u16,
    pub compaction_threshold_ppm: u32,
    pub max_compaction_chunks_per_tick: u32,
    pub grow_step_mib: u64,
    pub max_store_capacity_mib: u64,
    pub min_host_free_reserve_mib: u64,
    pub auto_evict_optional_prewarm: bool,
}

impl Default for SnapshotRetentionPolicy {
    fn default() -> Self {
        Self {
            generation: 1,
            keep_revisions_per_app: DEFAULT_KEEP_REVISIONS_PER_APP,
            compaction_threshold_ppm: DEFAULT_COMPACTION_THRESHOLD_PPM,
            max_compaction_chunks_per_tick: DEFAULT_MAX_COMPACTION_CHUNKS_PER_TICK,
            grow_step_mib: DEFAULT_GROW_STEP_MIB,
            max_store_capacity_mib: DEFAULT_MAX_STORE_CAPACITY_MIB,
            min_host_free_reserve_mib: DEFAULT_MIN_HOST_FREE_RESERVE_MIB,
            auto_evict_optional_prewarm: true,
        }
    }
}

impl SnapshotRetentionPolicy {
    /// Validates all thresholds, alignment rules, and host-reserve floors.
    pub const fn validate(&self) -> Result<(), RetentionPolicyError> {
        if self.keep_revisions_per_app > MAX_KEEP_REVISIONS_PER_APP {
            return Err(RetentionPolicyError::InvalidPolicy(
                "keep_revisions_per_app exceeds limit",
            ));
        }
        if self.compaction_threshold_ppm < MIN_COMPACTION_THRESHOLD_PPM
            || self.compaction_threshold_ppm > MAX_COMPACTION_THRESHOLD_PPM
        {
            return Err(RetentionPolicyError::InvalidPolicy(
                "compaction_threshold_ppm outside [50_000, 900_000]",
            ));
        }
        if self.max_compaction_chunks_per_tick == 0
            || self.max_compaction_chunks_per_tick > MAX_COMPACTION_CHUNKS_PER_TICK
        {
            return Err(RetentionPolicyError::InvalidPolicy(
                "max_compaction_chunks_per_tick outside [1, 1024]",
            ));
        }
        if self.grow_step_mib < MIN_GROW_STEP_MIB
            || self.grow_step_mib > MAX_GROW_STEP_MIB
            || !self.grow_step_mib.is_multiple_of(2)
        {
            return Err(RetentionPolicyError::InvalidPolicy(
                "grow_step_mib must be even MiB within [64, 16384]",
            ));
        }
        if self.max_store_capacity_mib < MIN_STORE_CAPACITY_MIB
            || self.max_store_capacity_mib > MAX_STORE_CAPACITY_MIB
            || !self.max_store_capacity_mib.is_multiple_of(2)
            || self.max_store_capacity_mib < self.grow_step_mib
        {
            return Err(RetentionPolicyError::InvalidPolicy(
                "max_store_capacity_mib invalid or smaller than grow_step_mib",
            ));
        }
        if self.min_host_free_reserve_mib < MIN_HOST_FREE_RESERVE_FLOOR_MIB {
            return Err(RetentionPolicyError::InvalidPolicy(
                "min_host_free_reserve_mib below 512 MiB floor",
            ));
        }
        Ok(())
    }

    /// Serializes this policy into a fixed 59-byte CRC32-authenticated `CRNSNP01` envelope (`0` allocs).
    pub fn encode_array(
        &self,
    ) -> Result<[u8; SNAPSHOT_RETENTION_ENCODED_LEN], RetentionPolicyError> {
        self.validate()?;
        let mut out = [0u8; SNAPSHOT_RETENTION_ENCODED_LEN];
        out[0..8].copy_from_slice(SNAPSHOT_RETENTION_MAGIC);
        out[8..12].copy_from_slice(&SNAPSHOT_RETENTION_VERSION.to_le_bytes());
        out[12..20].copy_from_slice(&self.generation.to_le_bytes());
        out[20..22].copy_from_slice(&self.keep_revisions_per_app.to_le_bytes());
        out[22..26].copy_from_slice(&self.compaction_threshold_ppm.to_le_bytes());
        out[26..30].copy_from_slice(&self.max_compaction_chunks_per_tick.to_le_bytes());
        out[30..38].copy_from_slice(&self.grow_step_mib.to_le_bytes());
        out[38..46].copy_from_slice(&self.max_store_capacity_mib.to_le_bytes());
        out[46..54].copy_from_slice(&self.min_host_free_reserve_mib.to_le_bytes());
        out[54] = u8::from(self.auto_evict_optional_prewarm);
        let crc = crc32_ieee(&out[..55]);
        out[55..59].copy_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Serializes this policy directly into caller-owned `out` (`0` allocs once sized).
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), RetentionPolicyError> {
        let arr = self.encode_array()?;
        out.clear();
        out.extend_from_slice(&arr);
        Ok(())
    }

    /// Serializes this policy into a CRC32-authenticated `CRNSNP01` envelope.
    pub fn encode(&self) -> Result<Vec<u8>, RetentionPolicyError> {
        Ok(self.encode_array()?.to_vec())
    }

    /// Decodes and CRC32-authenticates a `CRNSNP01` binary envelope.
    pub fn decode(raw: &[u8]) -> Result<Self, RetentionPolicyError> {
        const EXPECTED_LEN: usize = 8 + 4 + 8 + 2 + 4 + 4 + 8 + 8 + 8 + 1 + 4;
        if raw.len() < EXPECTED_LEN {
            return Err(RetentionPolicyError::Truncated);
        }
        if raw.len() > EXPECTED_LEN {
            let body_check = &raw[..raw.len() - 4];
            let crc_check = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
            if crc32_ieee(body_check) != crc_check {
                return Err(RetentionPolicyError::CorruptCrc);
            }
            return Err(RetentionPolicyError::TrailingBytes);
        }
        let body = &raw[..raw.len() - 4];
        let expected_crc = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
        if crc32_ieee(body) != expected_crc {
            return Err(RetentionPolicyError::CorruptCrc);
        }
        let mut cur = PolicyCursor::new(body);
        if cur.take(8)? != SNAPSHOT_RETENTION_MAGIC {
            return Err(RetentionPolicyError::BadMagic);
        }
        let version = cur.u32()?;
        if version != SNAPSHOT_RETENTION_VERSION {
            return Err(RetentionPolicyError::UnsupportedVersion(version));
        }
        let policy = Self {
            generation: cur.u64()?,
            keep_revisions_per_app: cur.u16()?,
            compaction_threshold_ppm: cur.u32()?,
            max_compaction_chunks_per_tick: cur.u32()?,
            grow_step_mib: cur.u64()?,
            max_store_capacity_mib: cur.u64()?,
            min_host_free_reserve_mib: cur.u64()?,
            auto_evict_optional_prewarm: cur.bool()?,
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Decodes `raw`, returning safe defaults fail-closed on any corruption or validation error.
    pub fn decode_or_default(raw: &[u8]) -> (Self, Option<RetentionPolicyError>) {
        match Self::decode(raw) {
            Ok(cfg) => (cfg, None),
            Err(err) => (Self::default(), Some(err)),
        }
    }
}

struct PolicyCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> PolicyCursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], RetentionPolicyError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or(RetentionPolicyError::Truncated)?;
        let out = &self.buf[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8, RetentionPolicyError> {
        Ok(self.take(1)?[0])
    }

    fn bool(&mut self) -> Result<bool, RetentionPolicyError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(RetentionPolicyError::MalformedField(
                "auto_evict_optional_prewarm",
            )),
        }
    }

    fn u16(&mut self) -> Result<u16, RetentionPolicyError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, RetentionPolicyError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, RetentionPolicyError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

const GUARD_BIT_PROTECTED_USER: u8 = 0x80;
const GUARD_BIT_PINNED_BASE: u8 = 0x80 | 1;
const GUARD_BIT_KEEP_REV: u8 = 0x80 | 2;
const GUARD_BIT_PREWARM_OFF: u8 = 0x80 | 3;
const GUARD_BIT_LOWER_PRIORITY: u8 = 0x80 | 4;

fn encode_eval_code(res: Result<u8, RetentionGuard>) -> u8 {
    match res {
        Ok(tier) => tier,
        Err(RetentionGuard::ProtectedUserData) => GUARD_BIT_PROTECTED_USER,
        Err(RetentionGuard::PinnedBaseImage) => GUARD_BIT_PINNED_BASE,
        Err(RetentionGuard::KeepRevisionFloor) => GUARD_BIT_KEEP_REV,
        Err(RetentionGuard::PrewarmEvictionDisabled) => GUARD_BIT_PREWARM_OFF,
        Err(RetentionGuard::LowerPriorityRequester) => GUARD_BIT_LOWER_PRIORITY,
    }
}

fn decode_eval_code(code: u8) -> Result<u8, RetentionGuard> {
    match code {
        0..=3 => Ok(code),
        GUARD_BIT_PINNED_BASE => Err(RetentionGuard::PinnedBaseImage),
        GUARD_BIT_KEEP_REV => Err(RetentionGuard::KeepRevisionFloor),
        GUARD_BIT_PREWARM_OFF => Err(RetentionGuard::PrewarmEvictionDisabled),
        GUARD_BIT_LOWER_PRIORITY => Err(RetentionGuard::LowerPriorityRequester),
        _ => Err(RetentionGuard::ProtectedUserData),
    }
}

fn eval_base_guard_without_revision(
    slot: &SnapshotSlotMeta<'_>,
    policy: &SnapshotRetentionPolicy,
    requester: ReclaimRequester,
) -> Result<u8, RetentionGuard> {
    // Encrypted locked user memory is unconditionally protected regardless of slot tag.
    if slot.encrypted_locked || slot.class.is_protected_user_data() {
        return Err(RetentionGuard::ProtectedUserData);
    }
    let Some(tier) = slot.class.reclaim_tier() else {
        return Err(RetentionGuard::ProtectedUserData);
    };
    if slot.pinned && slot.class != SnapshotClass::EphemeralScratch {
        return Err(RetentionGuard::PinnedBaseImage);
    }
    match slot.class {
        SnapshotClass::EphemeralScratch => Ok(tier),
        SnapshotClass::SupersededGeneration => Ok(tier),
        SnapshotClass::OptionalPrewarmCache => {
            if !policy.auto_evict_optional_prewarm {
                return Err(RetentionGuard::PrewarmEvictionDisabled);
            }
            if matches!(
                requester,
                ReclaimRequester::IncomingSave(
                    SnapshotClass::EphemeralScratch | SnapshotClass::SupersededGeneration
                )
            ) {
                return Err(RetentionGuard::LowerPriorityRequester);
            }
            Ok(tier)
        }
        SnapshotClass::PinnedPrewarmBase => {
            if !policy.auto_evict_optional_prewarm {
                return Err(RetentionGuard::PrewarmEvictionDisabled);
            }
            if matches!(
                requester,
                ReclaimRequester::IncomingSave(
                    SnapshotClass::EphemeralScratch
                        | SnapshotClass::SupersededGeneration
                        | SnapshotClass::OptionalPrewarmCache
                )
            ) {
                return Err(RetentionGuard::LowerPriorityRequester);
            }
            Ok(tier)
        }
        _ => Err(RetentionGuard::ProtectedUserData),
    }
}

fn counts_toward_revision_floor(slot: &SnapshotSlotMeta<'_>) -> bool {
    slot.class == SnapshotClass::SupersededGeneration && !slot.encrypted_locked && !slot.pinned
}

fn count_newer_superseded_in_slice(slots: &[SnapshotSlotMeta<'_>], target_idx: usize) -> usize {
    let target = &slots[target_idx];
    if target.app_key.is_empty() || !counts_toward_revision_floor(target) {
        return 0;
    }
    let target_key = (target.generation, target.last_used_seq, target_idx);
    let mut newer = 0usize;
    for (idx, other) in slots.iter().enumerate() {
        if idx != target_idx
            && counts_toward_revision_floor(other)
            && other.app_key == target.app_key
            && (other.generation, other.last_used_seq, idx) > target_key
        {
            newer += 1;
        }
    }
    newer
}

/// Evaluates whether a specific slot in `slots` may be evicted or must be protected.
pub fn evaluate_slot_guard(
    slots: &[SnapshotSlotMeta<'_>],
    slot_idx: usize,
    policy: &SnapshotRetentionPolicy,
    requester: ReclaimRequester,
) -> Result<u8, RetentionGuard> {
    let slot = &slots[slot_idx];
    let tier = eval_base_guard_without_revision(slot, policy, requester)?;
    if slot.class == SnapshotClass::SupersededGeneration
        && !slot.app_key.is_empty()
        && count_newer_superseded_in_slice(slots, slot_idx)
            < usize::from(policy.keep_revisions_per_app)
    {
        return Err(RetentionGuard::KeepRevisionFloor);
    }
    Ok(tier)
}

fn record_skip(
    slot: &SnapshotSlotMeta<'_>,
    guard: RetentionGuard,
    summary: &mut ReclaimPlanSummary,
) {
    if slot.encrypted_locked || slot.class == SnapshotClass::EncryptedLockedUserMemory {
        summary.encrypted_locked_skipped += 1;
    }
    match guard {
        RetentionGuard::ProtectedUserData => summary.protected_user_slots_skipped += 1,
        RetentionGuard::KeepRevisionFloor => summary.revision_floor_skipped += 1,
        RetentionGuard::PinnedBaseImage => summary.pinned_base_skipped += 1,
        RetentionGuard::PrewarmEvictionDisabled | RetentionGuard::LowerPriorityRequester => {}
    }
}

/// Plans evictions with zero heap allocations up to [`MAX_STACK_PLANNER_SLOTS`] slots, writing
/// chosen evictions in strict priority order into caller-owned `decisions_out`.
pub fn plan_evictions_no_alloc(
    slots: &[SnapshotSlotMeta<'_>],
    policy: &SnapshotRetentionPolicy,
    requester: ReclaimRequester,
    needed_bytes: u64,
    decisions_out: &mut [EvictionDecision],
) -> ReclaimPlanSummary {
    let mut summary = ReclaimPlanSummary {
        requested_bytes: needed_bytes,
        ..ReclaimPlanSummary::default()
    };
    let bound = slots.len().min(MAX_STACK_PLANNER_SLOTS);
    let mut eval_codes = [GUARD_BIT_PROTECTED_USER; MAX_STACK_PLANNER_SLOTS];
    let keep = usize::from(policy.keep_revisions_per_app);

    if slots.len() <= MAX_STACK_PLANNER_SLOTS {
        let mut sup_idx = [0u16; MAX_STACK_PLANNER_SLOTS];
        let mut sup_len = 0usize;
        for (idx, slot) in slots.iter().enumerate() {
            let base = eval_base_guard_without_revision(slot, policy, requester);
            eval_codes[idx] = encode_eval_code(base);
            if keep > 0
                && base.is_ok()
                && counts_toward_revision_floor(slot)
                && !slot.app_key.is_empty()
            {
                sup_idx[sup_len] = idx as u16;
                sup_len += 1;
            }
        }
        if keep > 0 && sup_len > 0 {
            if sup_len > 1 {
                sup_idx[..sup_len].sort_unstable_by(|&a_u16, &b_u16| {
                    let a = a_u16 as usize;
                    let b = b_u16 as usize;
                    slots[a]
                        .app_key
                        .cmp(slots[b].app_key)
                        .then_with(|| {
                            Reverse(slots[a].generation).cmp(&Reverse(slots[b].generation))
                        })
                        .then_with(|| {
                            Reverse(slots[a].last_used_seq).cmp(&Reverse(slots[b].last_used_seq))
                        })
                        .then_with(|| Reverse(a).cmp(&Reverse(b)))
                });
            }
            let mut current_app: Option<&str> = None;
            let mut newer_in_app = 0usize;
            for &idx_u16 in &sup_idx[..sup_len] {
                let idx = idx_u16 as usize;
                let key = slots[idx].app_key;
                if current_app == Some(key) {
                    newer_in_app += 1;
                } else {
                    current_app = Some(key);
                    newer_in_app = 0;
                }
                if newer_in_app < keep {
                    eval_codes[idx] = GUARD_BIT_KEEP_REV;
                }
            }
        }
    } else {
        for (idx, code_slot) in eval_codes.iter_mut().enumerate().take(bound) {
            let res = evaluate_slot_guard(slots, idx, policy, requester);
            *code_slot = encode_eval_code(res);
        }
        for slot in &slots[bound..] {
            record_skip(slot, RetentionGuard::ProtectedUserData, &mut summary);
        }
    }

    let mut cand_idx = [0u16; MAX_STACK_PLANNER_SLOTS];
    let mut cand_len = 0usize;
    for (idx, slot) in slots[..bound].iter().enumerate() {
        match decode_eval_code(eval_codes[idx]) {
            Ok(_) => {
                if needed_bytes > 0 {
                    cand_idx[cand_len] = idx as u16;
                    cand_len += 1;
                }
            }
            Err(guard) => record_skip(slot, guard, &mut summary),
        }
    }

    if needed_bytes == 0 || cand_len == 0 {
        summary.shortfall_bytes = needed_bytes;
        return summary;
    }

    if cand_len > 1 {
        cand_idx[..cand_len].sort_unstable_by_key(|&idx_u16| {
            let idx = idx_u16 as usize;
            let slot = &slots[idx];
            (eval_codes[idx], slot.last_used_seq, slot.generation, idx)
        });
    }

    for &idx_u16 in &cand_idx[..cand_len] {
        if summary.reclaimed_bytes >= needed_bytes {
            break;
        }
        let idx = idx_u16 as usize;
        let tier = eval_codes[idx];
        let slot = &slots[idx];
        summary.selected_count += 1;
        summary.reclaimed_bytes = summary.reclaimed_bytes.saturating_add(slot.bytes);
        if summary.decisions_written < decisions_out.len() {
            decisions_out[summary.decisions_written] = EvictionDecision::Evict {
                slot_index: idx,
                slot_id: slot.slot_id,
                class: slot.class,
                tier,
                reclaimed_bytes: slot.bytes,
                generation: slot.generation,
                last_used_seq: slot.last_used_seq,
            };
            summary.decisions_written += 1;
        } else {
            summary.output_truncated = true;
        }
    }

    summary.shortfall_bytes = needed_bytes.saturating_sub(summary.reclaimed_bytes);
    summary
}

/// Reusable eviction planner with pre-reserved scratch buffers so steady-state planning performs
/// zero heap allocations for arbitrary slot counts.
#[derive(Clone, Debug, Default)]
pub struct RetentionPlanner {
    eval_codes: Vec<u8>,
    superseded_order: Vec<usize>,
    evictable_order: Vec<usize>,
}

impl RetentionPlanner {
    /// Creates a planner with scratch capacity reserved for `slot_capacity` slots.
    pub fn with_capacity(slot_capacity: usize) -> Self {
        Self {
            eval_codes: Vec::with_capacity(slot_capacity),
            superseded_order: Vec::with_capacity(slot_capacity),
            evictable_order: Vec::with_capacity(slot_capacity),
        }
    }

    /// Evaluates every slot and writes ordered [`EvictionDecision`] entries into `decisions_out`,
    /// reusing existing heap capacity with zero hot-path allocations once sized.
    pub fn plan_evictions_into(
        &mut self,
        slots: &[SnapshotSlotMeta<'_>],
        policy: &SnapshotRetentionPolicy,
        requester: ReclaimRequester,
        needed_bytes: u64,
        decisions_out: &mut Vec<EvictionDecision>,
    ) -> ReclaimPlanSummary {
        decisions_out.clear();
        self.eval_codes.clear();
        self.superseded_order.clear();
        self.evictable_order.clear();
        self.eval_codes.reserve(slots.len());

        let mut summary = ReclaimPlanSummary {
            requested_bytes: needed_bytes,
            ..ReclaimPlanSummary::default()
        };
        let keep = usize::from(policy.keep_revisions_per_app);

        for (idx, slot) in slots.iter().enumerate() {
            let base = eval_base_guard_without_revision(slot, policy, requester);
            self.eval_codes.push(encode_eval_code(base));
            if keep > 0
                && base.is_ok()
                && counts_toward_revision_floor(slot)
                && !slot.app_key.is_empty()
            {
                self.superseded_order.push(idx);
            }
        }

        // Group identical non-empty app keys together from newest to oldest so revision floor runs in O(N log N).
        if keep > 0 && !self.superseded_order.is_empty() {
            if self.superseded_order.len() > 1 {
                self.superseded_order.sort_unstable_by(|&a, &b| {
                    slots[a]
                        .app_key
                        .cmp(slots[b].app_key)
                        .then_with(|| {
                            Reverse(slots[a].generation).cmp(&Reverse(slots[b].generation))
                        })
                        .then_with(|| {
                            Reverse(slots[a].last_used_seq).cmp(&Reverse(slots[b].last_used_seq))
                        })
                        .then_with(|| Reverse(a).cmp(&Reverse(b)))
                });
            }

            let mut current_app: Option<&str> = None;
            let mut newer_in_app = 0usize;
            for &idx in &self.superseded_order {
                let key = slots[idx].app_key;
                if current_app == Some(key) {
                    newer_in_app += 1;
                } else {
                    current_app = Some(key);
                    newer_in_app = 0;
                }
                if newer_in_app < keep {
                    self.eval_codes[idx] = GUARD_BIT_KEEP_REV;
                }
            }
        }

        for (idx, slot) in slots.iter().enumerate() {
            match decode_eval_code(self.eval_codes[idx]) {
                Ok(_) => {
                    if needed_bytes > 0 {
                        self.evictable_order.push(idx);
                    }
                }
                Err(guard) => record_skip(slot, guard, &mut summary),
            }
        }

        if needed_bytes == 0 || self.evictable_order.is_empty() {
            summary.shortfall_bytes = needed_bytes;
            return summary;
        }

        if self.evictable_order.len() > 1 {
            self.evictable_order.sort_unstable_by_key(|&idx| {
                let tier = self.eval_codes[idx];
                let s = &slots[idx];
                (tier, s.last_used_seq, s.generation, idx)
            });
        }

        for &idx in &self.evictable_order {
            if summary.reclaimed_bytes >= needed_bytes {
                break;
            }
            let tier = self.eval_codes[idx];
            let slot = &slots[idx];
            summary.selected_count += 1;
            summary.reclaimed_bytes = summary.reclaimed_bytes.saturating_add(slot.bytes);
            decisions_out.push(EvictionDecision::Evict {
                slot_index: idx,
                slot_id: slot.slot_id,
                class: slot.class,
                tier,
                reclaimed_bytes: slot.bytes,
                generation: slot.generation,
                last_used_seq: slot.last_used_seq,
            });
            summary.decisions_written += 1;
        }

        summary.shortfall_bytes = needed_bytes.saturating_sub(summary.reclaimed_bytes);
        summary
    }
}

/// Computes total evictable cache bytes permitted under `policy` and `requester` without
/// allocating on the heap up to [`MAX_STACK_PLANNER_SLOTS`] slots (`O(N log N)`).
pub fn evictable_bytes_for_policy(
    slots: &[SnapshotSlotMeta<'_>],
    policy: &SnapshotRetentionPolicy,
    requester: ReclaimRequester,
) -> u64 {
    let keep = usize::from(policy.keep_revisions_per_app);
    if slots.len() <= MAX_STACK_PLANNER_SLOTS {
        let mut total = 0u64;
        let mut sup_idx = [0u16; MAX_STACK_PLANNER_SLOTS];
        let mut sup_len = 0usize;
        for (idx, slot) in slots.iter().enumerate() {
            if eval_base_guard_without_revision(slot, policy, requester).is_err() {
                continue;
            }
            if keep > 0 && counts_toward_revision_floor(slot) && !slot.app_key.is_empty() {
                sup_idx[sup_len] = idx as u16;
                sup_len += 1;
            } else {
                total = total.saturating_add(slot.bytes);
            }
        }
        if sup_len > 0 {
            if sup_len > 1 {
                sup_idx[..sup_len].sort_unstable_by(|&a_u16, &b_u16| {
                    let a = a_u16 as usize;
                    let b = b_u16 as usize;
                    slots[a]
                        .app_key
                        .cmp(slots[b].app_key)
                        .then_with(|| {
                            Reverse(slots[a].generation).cmp(&Reverse(slots[b].generation))
                        })
                        .then_with(|| {
                            Reverse(slots[a].last_used_seq).cmp(&Reverse(slots[b].last_used_seq))
                        })
                        .then_with(|| Reverse(a).cmp(&Reverse(b)))
                });
            }
            let mut current_app: Option<&str> = None;
            let mut newer_in_app = 0usize;
            for &idx_u16 in &sup_idx[..sup_len] {
                let idx = idx_u16 as usize;
                let key = slots[idx].app_key;
                if current_app == Some(key) {
                    newer_in_app += 1;
                } else {
                    current_app = Some(key);
                    newer_in_app = 0;
                }
                if newer_in_app >= keep {
                    total = total.saturating_add(slots[idx].bytes);
                }
            }
        }
        return total;
    }

    let mut total = 0u64;
    for (idx, slot) in slots.iter().enumerate() {
        if evaluate_slot_guard(slots, idx, policy, requester).is_ok() {
            total = total.saturating_add(slot.bytes);
        }
    }
    total
}

/// Plans online chunk compaction from current `StoreGeometry`, pacing budget when interactive
/// desktop work is busy and deferring while wipes or sealing copies are active.
pub const fn plan_compaction(
    geometry: &StoreGeometry,
    policy: &SnapshotRetentionPolicy,
    interactive_busy: bool,
) -> CompactionAction {
    if geometry.capacity_mib == 0 {
        return CompactionAction::Deferred(CompactionDeferReason::StoreUnmountedOrEmpty);
    }
    if geometry.store_wipes_in_progress {
        return CompactionAction::Deferred(CompactionDeferReason::StoreWipesInProgress);
    }
    if geometry.open_copies_sealing {
        return CompactionAction::Deferred(CompactionDeferReason::OpenCopiesSealing);
    }
    if geometry.dead_reclaimable_bytes == 0
        || geometry.dead_ratio_ppm() < policy.compaction_threshold_ppm
    {
        return CompactionAction::NoCompactionNeeded;
    }

    let cap = geometry.capacity_bytes();
    let estimated_reclaim_bytes = if geometry.dead_reclaimable_bytes > cap {
        cap
    } else {
        geometry.dead_reclaimable_bytes
    };
    let configured_budget = if policy.max_compaction_chunks_per_tick == 0 {
        1
    } else {
        policy.max_compaction_chunks_per_tick
    };
    let paced_budget = if interactive_busy {
        let half = configured_budget / 2;
        if half == 0 { 1 } else { half }
    } else {
        configured_budget
    };
    let dead_chunks = estimated_reclaim_bytes.div_ceil(SNAPSHOT_CHUNK_BYTES);
    let max_chunk_budget_per_tick = if dead_chunks < paced_budget as u64 {
        let c = dead_chunks as u32;
        if c == 0 { 1 } else { c }
    } else {
        paced_budget
    };

    CompactionAction::CompactDeadChunks {
        estimated_reclaim_bytes,
        max_chunk_budget_per_tick,
    }
}

/// Plans bounded safe growth of `snapshots.img` only when dead compaction + evictable caches
/// cannot satisfy `incoming_save_bytes` and host volume reserve remains strictly above floor.
pub const fn plan_growth(
    geometry: &StoreGeometry,
    policy: &SnapshotRetentionPolicy,
    evictable_cache_bytes: u64,
    incoming_save_bytes: u64,
) -> GrowthDecision {
    if policy.validate().is_err() {
        return GrowthDecision::Blocked(GrowthBlockReason::InvalidPolicy);
    }
    if incoming_save_bytes == 0 {
        return GrowthDecision::NoGrowthNeeded;
    }
    if geometry.capacity_mib == 0 {
        return GrowthDecision::Blocked(GrowthBlockReason::StoreNotMounted);
    }
    if geometry.free_contiguous_bytes >= incoming_save_bytes {
        return GrowthDecision::NoGrowthNeeded;
    }

    let deficit_bytes = incoming_save_bytes.saturating_sub(geometry.free_contiguous_bytes);
    let available_reclaim_bytes = geometry
        .dead_reclaimable_bytes
        .saturating_add(evictable_cache_bytes);
    if available_reclaim_bytes >= deficit_bytes {
        return GrowthDecision::ReclaimBeforeGrowth {
            deficit_bytes,
            available_reclaim_bytes,
        };
    }

    if geometry.store_wipes_in_progress {
        return GrowthDecision::Blocked(GrowthBlockReason::StoreWipesInProgress);
    }
    if geometry.open_copies_sealing {
        return GrowthDecision::Blocked(GrowthBlockReason::OpenCopiesSealing);
    }

    let unmet_bytes = deficit_bytes.saturating_sub(available_reclaim_bytes);
    let raw_needed_mib = unmet_bytes.div_ceil(MIB);
    let needed_mib = if raw_needed_mib == 0 {
        1
    } else {
        raw_needed_mib
    };
    let needed_aligned_mib = needed_mib.next_multiple_of(2);

    let raw_headroom_mib = policy
        .max_store_capacity_mib
        .saturating_sub(geometry.capacity_mib);
    let max_headroom_mib = raw_headroom_mib - (raw_headroom_mib % 2);
    if max_headroom_mib < needed_aligned_mib {
        return GrowthDecision::Blocked(GrowthBlockReason::MaxCapacityReached {
            current_capacity_mib: geometry.capacity_mib,
            max_store_capacity_mib: policy.max_store_capacity_mib,
        });
    }

    let delta_mib = if needed_aligned_mib <= policy.grow_step_mib {
        if policy.grow_step_mib <= max_headroom_mib {
            policy.grow_step_mib
        } else {
            max_headroom_mib
        }
    } else {
        needed_aligned_mib
    };

    let required_host_free_mib = delta_mib.saturating_add(policy.min_host_free_reserve_mib);
    if geometry.host_volume_free_mib < required_host_free_mib {
        return GrowthDecision::Blocked(GrowthBlockReason::InsufficientHostFreeReserve {
            host_volume_free_mib: geometry.host_volume_free_mib,
            min_host_free_reserve_mib: policy.min_host_free_reserve_mib,
            required_host_free_mib,
        });
    }

    GrowthDecision::GrowStore {
        delta_mib,
        new_capacity_mib: geometry.capacity_mib.saturating_add(delta_mib),
    }
}

/// Verifies atomic generation promotion invariants fail-closed before committing to `CRANIDX1`.
pub fn verify_slot_promotion(
    prev: Option<&SlotPromotionBaseline<'_>>,
    candidate: &SlotPromotionCandidate<'_>,
) -> Result<PromotionReceipt, PromotionError> {
    if candidate.app_key.trim().is_empty() {
        return Err(PromotionError::EmptyAppKey);
    }
    if !candidate.header_seal_valid {
        return Err(PromotionError::CorruptHeaderSeal);
    }
    if !candidate.parent_seal_valid {
        return Err(PromotionError::CorruptParentSeal);
    }
    if candidate.sha256 == [0u8; 32] {
        return Err(PromotionError::ZeroPayloadSha256);
    }
    if candidate.chunks == 0 || candidate.byte_len == 0 {
        return Err(PromotionError::EmptyChunksOrBytes);
    }
    if candidate.generation == 0 || candidate.generation <= candidate.prev_generation {
        return Err(PromotionError::NonMonotonicGeneration {
            candidate: candidate.generation,
            previous: candidate.prev_generation,
        });
    }

    let previous_generation = if let Some(prev_slot) = prev {
        if !prev_slot.header_seal_valid {
            return Err(PromotionError::CorruptParentSeal);
        }
        if prev_slot.app_key != candidate.app_key {
            return Err(PromotionError::AppKeyMismatch);
        }
        if candidate.prev_generation != prev_slot.generation {
            return Err(PromotionError::PrevGenerationMismatch {
                candidate_prev: candidate.prev_generation,
                actual_prev: prev_slot.generation,
            });
        }
        if candidate.generation <= prev_slot.generation {
            return Err(PromotionError::NonMonotonicGeneration {
                candidate: candidate.generation,
                previous: prev_slot.generation,
            });
        }
        if prev_slot.sha256 == [0u8; 32] {
            return Err(PromotionError::CorruptParentSeal);
        }
        if candidate.parent_sha256 != prev_slot.sha256 {
            return Err(PromotionError::ParentDigestMismatch);
        }
        prev_slot.generation
    } else {
        if candidate.prev_generation != 0 {
            return Err(PromotionError::PrevGenerationMismatch {
                candidate_prev: candidate.prev_generation,
                actual_prev: 0,
            });
        }
        0
    };

    Ok(PromotionReceipt {
        promoted_generation: candidate.generation,
        previous_generation,
        sha256: candidate.sha256,
        chunks: candidate.chunks,
    })
}

/// Deterministic self-test report returned by [`run_selftest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotRetentionSelftestReport {
    pub passed: bool,
    pub reclaim_priority_order_verified: bool,
    pub user_memory_protection_verified: bool,
    pub compaction_budget_verified: bool,
    pub safe_growth_guard_verified: bool,
    pub promotion_integrity_verified: bool,
    pub codec_crc_verified: bool,
    pub detail: String,
}

impl SnapshotRetentionSelftestReport {
    /// Serializes this report into caller-owned `out` without `format!` or temp allocations.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        out.reserve(288 + self.detail.len());
        out.push_str("{\"ok\":");
        out.push_str(if self.passed { "true" } else { "false" });
        out.push_str(",\"passed\":");
        out.push_str(if self.passed { "true" } else { "false" });
        out.push_str(",\"reclaim_priority_order_verified\":");
        out.push_str(if self.reclaim_priority_order_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"user_memory_protection_verified\":");
        out.push_str(if self.user_memory_protection_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"compaction_budget_verified\":");
        out.push_str(if self.compaction_budget_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"safe_growth_guard_verified\":");
        out.push_str(if self.safe_growth_guard_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"promotion_integrity_verified\":");
        out.push_str(if self.promotion_integrity_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"codec_crc_verified\":");
        out.push_str(if self.codec_crc_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"detail\":\"");
        for ch in self.detail.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                _ => out.push(ch),
            }
        }
        out.push_str("\"}");
    }

    /// Serializes this report into compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(288 + self.detail.len());
        self.write_json_into(&mut out);
        out
    }
}

/// Executes deterministic in-memory verification of reclaim order, absolute user-memory
/// protection, bounded compaction, safe host-reserve growth guards, generation promotion
/// integrity, and `CRNSNP01` CRC32 tampering detection.
pub fn run_selftest() -> SnapshotRetentionSelftestReport {
    let policy = SnapshotRetentionPolicy::default();

    let slots = [
        SnapshotSlotMeta {
            slot_id: 1,
            app_key: "factory:recovery",
            class: SnapshotClass::FactoryRecovery,
            bytes: 512 * MIB,
            generation: 1,
            last_used_seq: 1,
            pinned: true,
            encrypted_locked: false,
        },
        SnapshotSlotMeta {
            slot_id: 2,
            app_key: "user:locked_wallet",
            class: SnapshotClass::EncryptedLockedUserMemory,
            bytes: 512 * MIB,
            generation: 3,
            last_used_seq: 2,
            pinned: false,
            encrypted_locked: true,
        },
        SnapshotSlotMeta {
            slot_id: 3,
            app_key: "user:chromium",
            class: SnapshotClass::UserSavedAppState,
            bytes: 512 * MIB,
            generation: 9,
            last_used_seq: 5,
            pinned: true,
            encrypted_locked: false,
        },
        SnapshotSlotMeta {
            slot_id: 4,
            app_key: "base:@linux",
            class: SnapshotClass::PinnedPrewarmBase,
            bytes: 256 * MIB,
            generation: 4,
            last_used_seq: 8,
            pinned: false,
            encrypted_locked: false,
        },
        SnapshotSlotMeta {
            slot_id: 5,
            app_key: "cache:gimp",
            class: SnapshotClass::OptionalPrewarmCache,
            bytes: 128 * MIB,
            generation: 2,
            last_used_seq: 10,
            pinned: false,
            encrypted_locked: false,
        },
        SnapshotSlotMeta {
            slot_id: 6,
            app_key: "user:chromium",
            class: SnapshotClass::SupersededGeneration,
            bytes: 128 * MIB,
            generation: 7,
            last_used_seq: 3,
            pinned: false,
            encrypted_locked: false,
        },
        SnapshotSlotMeta {
            slot_id: 7,
            app_key: "user:chromium",
            class: SnapshotClass::SupersededGeneration,
            bytes: 128 * MIB,
            generation: 8,
            last_used_seq: 4,
            pinned: false,
            encrypted_locked: false,
        },
        SnapshotSlotMeta {
            slot_id: 8,
            app_key: "scratch:compile",
            class: SnapshotClass::EphemeralScratch,
            bytes: 128 * MIB,
            generation: 1,
            last_used_seq: 20,
            pinned: false,
            encrypted_locked: false,
        },
    ];

    let mut out = [EvictionDecision::Retain {
        slot_index: 0,
        slot_id: 0,
        class: SnapshotClass::FactoryRecovery,
        guard: RetentionGuard::ProtectedUserData,
    }; 16];

    let summary = plan_evictions_no_alloc(
        &slots,
        &policy,
        ReclaimRequester::SpacePressure,
        2 * 1024 * MIB,
        &mut out,
    );
    let order: Vec<u64> = out[..summary.decisions_written]
        .iter()
        .map(EvictionDecision::slot_id)
        .collect();
    let reclaim_priority_order_verified = order == [8, 6, 5, 4]
        && summary.reclaimed_bytes == 640 * MIB
        && summary.shortfall_bytes == 2 * 1024 * MIB - 640 * MIB
        && summary.revision_floor_skipped == 1;

    let mut cache_req_out = [out[0]; 8];
    let cache_req_summary = plan_evictions_no_alloc(
        &slots,
        &policy,
        ReclaimRequester::IncomingSave(SnapshotClass::OptionalPrewarmCache),
        2 * 1024 * MIB,
        &mut cache_req_out,
    );
    let cache_ids: Vec<u64> = cache_req_out[..cache_req_summary.decisions_written]
        .iter()
        .map(EvictionDecision::slot_id)
        .collect();
    let locked_denied =
        authorize_locked_memory_removal(&slots[1], LockedMemoryRemovalAuth::AutoSpacePressure)
            == Err(RetentionGuard::ProtectedUserData);
    let user_memory_protection_verified = summary.protected_user_slots_skipped == 3
        && summary.encrypted_locked_skipped == 1
        && !order.iter().any(|&id| matches!(id, 1 | 2 | 3 | 7))
        && cache_ids == [8, 6, 5]
        && locked_denied;

    let geom_frag = StoreGeometry {
        capacity_mib: 4096,
        live_bytes: 2048 * MIB,
        dead_reclaimable_bytes: 1024 * MIB,
        free_contiguous_bytes: 0,
        host_volume_free_mib: 12_288,
        store_wipes_in_progress: false,
        open_copies_sealing: false,
    };
    let geom_wiping = StoreGeometry {
        store_wipes_in_progress: true,
        ..geom_frag
    };
    let geom_low_dead = StoreGeometry {
        dead_reclaimable_bytes: 256 * MIB,
        ..geom_frag
    };
    let compaction_budget_verified = plan_compaction(&geom_frag, &policy, false)
        == CompactionAction::CompactDeadChunks {
            estimated_reclaim_bytes: 1024 * MIB,
            max_chunk_budget_per_tick: 16,
        }
        && plan_compaction(&geom_frag, &policy, true)
            == CompactionAction::CompactDeadChunks {
                estimated_reclaim_bytes: 1024 * MIB,
                max_chunk_budget_per_tick: 8,
            }
        && plan_compaction(&geom_wiping, &policy, false)
            == CompactionAction::Deferred(CompactionDeferReason::StoreWipesInProgress)
        && plan_compaction(&geom_low_dead, &policy, false) == CompactionAction::NoCompactionNeeded;

    let geom_grow_ok = StoreGeometry {
        capacity_mib: 4096,
        live_bytes: 3900 * MIB,
        dead_reclaimable_bytes: 100 * MIB,
        free_contiguous_bytes: 0,
        host_volume_free_mib: 5120,
        store_wipes_in_progress: false,
        open_copies_sealing: false,
    };
    let geom_low_host = StoreGeometry {
        host_volume_free_mib: 5119,
        ..geom_grow_ok
    };
    let geom_sealing = StoreGeometry {
        open_copies_sealing: true,
        ..geom_grow_ok
    };
    let safe_growth_guard_verified = plan_growth(&geom_grow_ok, &policy, 0, 256 * MIB)
        == GrowthDecision::GrowStore {
            delta_mib: 1024,
            new_capacity_mib: 5120,
        }
        && matches!(
            plan_growth(&geom_low_host, &policy, 0, 256 * MIB),
            GrowthDecision::Blocked(GrowthBlockReason::InsufficientHostFreeReserve { .. })
        )
        && plan_growth(&geom_sealing, &policy, 0, 256 * MIB)
            == GrowthDecision::Blocked(GrowthBlockReason::OpenCopiesSealing)
        && matches!(
            plan_growth(&geom_grow_ok, &policy, 200 * MIB, 256 * MIB),
            GrowthDecision::ReclaimBeforeGrowth { .. }
        );

    let prev = SlotPromotionBaseline {
        app_key: "user:chromium",
        generation: 4,
        sha256: [0x11; 32],
        header_seal_valid: true,
    };
    let good_cand = SlotPromotionCandidate {
        app_key: "user:chromium",
        generation: 5,
        prev_generation: 4,
        sha256: [0x22; 32],
        parent_sha256: [0x11; 32],
        chunks: 12,
        byte_len: 24 * MIB,
        header_seal_valid: true,
        parent_seal_valid: true,
    };
    let bad_downgrade = SlotPromotionCandidate {
        generation: 4,
        ..good_cand
    };
    let bad_zero_sha = SlotPromotionCandidate {
        sha256: [0u8; 32],
        ..good_cand
    };
    let bad_seal = SlotPromotionCandidate {
        header_seal_valid: false,
        ..good_cand
    };
    let promotion_integrity_verified = verify_slot_promotion(Some(&prev), &good_cand).is_ok()
        && matches!(
            verify_slot_promotion(Some(&prev), &bad_downgrade),
            Err(PromotionError::NonMonotonicGeneration { .. })
        )
        && verify_slot_promotion(Some(&prev), &bad_zero_sha)
            == Err(PromotionError::ZeroPayloadSha256)
        && verify_slot_promotion(Some(&prev), &bad_seal) == Err(PromotionError::CorruptHeaderSeal);

    let custom_policy = SnapshotRetentionPolicy {
        generation: 7,
        keep_revisions_per_app: 3,
        compaction_threshold_ppm: 300_000,
        max_compaction_chunks_per_tick: 24,
        grow_step_mib: 512,
        max_store_capacity_mib: 16_384,
        min_host_free_reserve_mib: 6144,
        auto_evict_optional_prewarm: false,
    };
    let codec_crc_verified = match custom_policy.encode() {
        Ok(mut raw) => {
            let roundtrip = SnapshotRetentionPolicy::decode(&raw) == Ok(custom_policy);
            raw[10] ^= 0x01;
            let (fallback, err) = SnapshotRetentionPolicy::decode_or_default(&raw);
            roundtrip
                && err == Some(RetentionPolicyError::CorruptCrc)
                && fallback == SnapshotRetentionPolicy::default()
        }
        Err(_) => false,
    };

    let passed = reclaim_priority_order_verified
        && user_memory_protection_verified
        && compaction_budget_verified
        && safe_growth_guard_verified
        && promotion_integrity_verified
        && codec_crc_verified;
    let detail = if passed {
        String::from(
            "all snapshot retention, compaction, growth-reserve, promotion, and CRNSNP01 checks passed",
        )
    } else {
        format!(
            "selftest failed: order={reclaim_priority_order_verified} user_prot={user_memory_protection_verified} compact={compaction_budget_verified} growth={safe_growth_guard_verified} promo={promotion_integrity_verified} codec={codec_crc_verified}"
        )
    };

    SnapshotRetentionSelftestReport {
        passed,
        reclaim_priority_order_verified,
        user_memory_protection_verified,
        compaction_budget_verified,
        safe_growth_guard_verified,
        promotion_integrity_verified,
        codec_crc_verified,
        detail,
    }
}
