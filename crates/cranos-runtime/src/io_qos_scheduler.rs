#![forbid(unsafe_code)]
//! Bare-metal NVMe & storage I/O QoS scheduler, adaptive sequential read-ahead prefetcher,
//! and snapshot-first preemption arbiter (`#7`, `#274`, `#1`).
//!
//! Pure safe `no_std + alloc` zero-allocation hot-path storage arbiter coordinating four
//! contending NVMe workloads:
//! 1. `CriticalBootSnapshot` (Tier 0): prewarmed Linux/Windows snapshot restore pages and
//!    demand-paged CoW faults with strictly reserved emergency queue slots.
//! 2. `InteractiveUiAndVr` (Tier 1): desktop/CranVR assets, audio streams, foreground app I/O.
//! 3. `LlmModelStreaming` (Tier 2): large GGUF model streaming and MoE expert cache fills that
//!    saturate idle NVMe sequentially yet yield immediately to high-priority faults.
//! 4. `BackgroundMaintenance` (Tier 3): snapshot store growth, dirty writeback, package builds,
//!    and indexing, protected from permanent starvation via bounded wait-age promotion.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::block_volume::crc32_ieee;

/// Telemetry and policy schema version.
pub const IO_QOS_VERSION: u32 = 1;
/// Binary magic header for CRC32-authenticated [`IoQosPolicy`] envelopes.
pub const IO_QOS_CODEC_MAGIC: &[u8; 8] = b"CRNIOQ01";
/// Current on-disk binary format version for `CRNIOQ01`.
pub const IO_QOS_CODEC_VERSION: u32 = 1;
/// Fixed encoded byte length of a `CRNIOQ01` policy blob (56-byte body + 4-byte IEEE CRC32).
pub const IO_QOS_POLICY_WIRE_LEN: usize = 60;
/// Logical NVMe block size in bytes (4 KiB).
pub const NVME_SECTOR_BYTES: u32 = 4096;
/// Default total NVMe hardware queue depth managed by the arbiter.
pub const DEFAULT_MAX_INFLIGHT_CMDS: u16 = 64;
/// Minimum configurable total hardware queue depth.
pub const MIN_INFLIGHT_CMDS: u16 = 4;
/// Maximum configurable total hardware queue depth.
pub const MAX_INFLIGHT_CMDS: u16 = 256;
/// Default emergency queue slots reserved exclusively for `CriticalBootSnapshot`.
pub const DEFAULT_RESERVED_SNAPSHOT_SLOTS: u16 = 8;
/// Fixed preallocated pending request capacity per priority tier.
pub const MAX_PENDING_PER_TIER: usize = 256;
/// Maximum blocks permitted in a single I/O command (4096 * 4 KiB = 16 MiB).
pub const MAX_BLOCKS_PER_IO: u32 = 4096;
/// Default initial sequential read-ahead window (`64 KiB`).
pub const READAHEAD_MIN_BYTES: u32 = 64 * 1024;
/// Default maximum sequential read-ahead window (`2 MiB`).
pub const READAHEAD_MAX_BYTES: u32 = 2 * 1024 * 1024;
/// Upper bound on configurable sequential read-ahead window (`4 MiB`).
pub const READAHEAD_ABS_MAX_BYTES: u32 = 4 * 1024 * 1024;
/// Fixed number of priority tiers.
pub const TIER_COUNT: usize = 4;
/// Fixed concurrent sequential streams tracked without heap allocation.
pub const MAX_TRACKED_STREAMS: usize = 32;
/// Fixed per-tier latency ring capacity for zero-allocation percentile calculation.
pub const LATENCY_RING_LEN: usize = 128;

/// Strict four-tier NVMe I/O priority classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum IoPriorityClass {
    /// Prewarmed snapshot restore pages and demand-paged CoW faults (reserved queue slots).
    CriticalBootSnapshot = 0,
    /// Desktop/CranVR assets, audio streams, and active foreground application I/O.
    InteractiveUiAndVr = 1,
    /// Large GGUF model streaming and MoE expert cache fills.
    LlmModelStreaming = 2,
    /// Snapshot store growth, dirty-page writeback, package builds, and indexing.
    BackgroundMaintenance = 3,
}

impl IoPriorityClass {
    /// All four tiers ordered from highest to lowest priority.
    pub const ALL: [Self; TIER_COUNT] = [
        Self::CriticalBootSnapshot,
        Self::InteractiveUiAndVr,
        Self::LlmModelStreaming,
        Self::BackgroundMaintenance,
    ];

    /// Zero-based array index (`0..4`).
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Decodes a wire `u8` tier index.
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::CriticalBootSnapshot),
            1 => Some(Self::InteractiveUiAndVr),
            2 => Some(Self::LlmModelStreaming),
            3 => Some(Self::BackgroundMaintenance),
            _ => None,
        }
    }

    /// Canonical lowercase tier identifier string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CriticalBootSnapshot => "critical_boot_snapshot",
            Self::InteractiveUiAndVr => "interactive_ui_and_vr",
            Self::LlmModelStreaming => "llm_model_streaming",
            Self::BackgroundMaintenance => "background_maintenance",
        }
    }
}

/// Storage operation kind submitted to [`IoQosScheduler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IoOpKind {
    /// Logical block read.
    Read = 0,
    /// Logical block write.
    Write = 1,
    /// Durable media cache flush.
    Flush = 2,
}

/// Unique non-zero identifier for one queued or inflight I/O request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IoRequestId(pub u64);

/// Logical stream identifier grouping sequential reads for [`ReadAheadTracker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StreamKey(pub u64);

/// One storage I/O request submitted to the QoS arbiter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IoRequest {
    /// Unique non-zero request identifier.
    pub id: IoRequestId,
    /// Scheduling priority tier.
    pub priority: IoPriorityClass,
    /// Operation kind (`Read`, `Write`, or `Flush`).
    pub op: IoOpKind,
    /// Stream key used by sequential read-ahead tracking.
    pub stream: StreamKey,
    /// Starting 4 KiB logical block address.
    pub lba: u64,
    /// Number of 4 KiB blocks (`0` allowed only for `Flush`).
    pub blocks: u32,
    /// Enqueue timestamp in monotonic microseconds.
    pub enqueue_us: u64,
}

impl IoRequest {
    /// Validates request identifier and block-count bounds.
    pub fn validate(self) -> Result<(), IoQosError> {
        if self.id.0 == 0 {
            return Err(IoQosError::InvalidRequest("request id must be non-zero"));
        }
        if self.op != IoOpKind::Flush && (self.blocks == 0 || self.blocks > MAX_BLOCKS_PER_IO) {
            return Err(IoQosError::InvalidRequest(
                "read/write blocks must be in 1..=MAX_BLOCKS_PER_IO",
            ));
        }
        if self.op == IoOpKind::Flush && self.blocks != 0 {
            return Err(IoQosError::InvalidRequest("flush must have 0 blocks"));
        }
        Ok(())
    }
}

/// Dispatched command handed off to the NVMe submission queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchedIo {
    /// Original request metadata.
    pub request: IoRequest,
    /// Dispatch timestamp in monotonic microseconds.
    pub dispatch_us: u64,
    /// Queue wait time before hardware dispatch (`dispatch_us - enqueue_us`).
    pub wait_us: u64,
    /// `true` when dispatched into the emergency slots reserved for `CriticalBootSnapshot`.
    pub used_reserved_slot: bool,
    /// `true` when dispatched via anti-starvation wait-age promotion.
    pub aged_promotion: bool,
}

/// Completion accounting emitted when an inflight NVMe command finishes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompletedIo {
    /// Completed request identifier.
    pub id: IoRequestId,
    /// Priority tier of the completed request.
    pub priority: IoPriorityClass,
    /// Queue wait time in microseconds.
    pub wait_us: u64,
    /// Device service time in microseconds (`complete_us - dispatch_us`).
    pub service_us: u64,
    /// End-to-end latency in microseconds (`complete_us - enqueue_us`).
    pub total_latency_us: u64,
}

/// Congestion level signaled to background maintenance and writeback throttlers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CongestionLevel {
    /// Queues and latency are well within budgets; background I/O may run normally.
    #[default]
    Clear,
    /// Moderate queue depth or latency pressure; background maintenance should throttle.
    Elevated,
    /// Saturated NVMe queues or tail-latency spike; background maintenance must yield.
    Saturated,
}

impl CongestionLevel {
    /// Canonical lowercase congestion label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Clear => "clear",
            Self::Elevated => "elevated",
            Self::Saturated => "saturated",
        }
    }
}

/// Fail-closed error returned by [`IoQosPolicy`], [`IoQosScheduler`], or codec validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IoQosError {
    /// Policy parameter violated safety or range invariants.
    InvalidPolicy(&'static str),
    /// Submitted I/O request failed structural validation.
    InvalidRequest(&'static str),
    /// Pending queue for the requested priority tier is full.
    QueueFull(IoPriorityClass),
    /// Completion referenced an unknown or already-completed request ID.
    UnknownInflightRequest(IoRequestId),
    /// Enqueued or dispatched request duplicated an active inflight ID.
    DuplicateInflightRequest(IoRequestId),
    /// `CRNIOQ01` policy codec failed length, magic, version, or CRC32 verification.
    CodecError(String),
    /// Built-in selftest detected an invariant failure.
    SelftestFailed(String),
}

impl IoQosError {
    /// Machine-readable diagnostic error code.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::InvalidPolicy(_) => "invalid_policy",
            Self::InvalidRequest(_) => "invalid_request",
            Self::QueueFull(_) => "queue_full",
            Self::UnknownInflightRequest(_) => "unknown_inflight_request",
            Self::DuplicateInflightRequest(_) => "duplicate_inflight_request",
            Self::CodecError(_) => "codec_error",
            Self::SelftestFailed(_) => "selftest_failed",
        }
    }
}

impl fmt::Display for IoQosError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPolicy(msg) => write!(f, "invalid I/O QoS policy: {msg}"),
            Self::InvalidRequest(msg) => write!(f, "invalid I/O request: {msg}"),
            Self::QueueFull(tier) => write!(f, "pending queue full for tier {}", tier.as_str()),
            Self::UnknownInflightRequest(id) => write!(f, "unknown inflight request {}", id.0),
            Self::DuplicateInflightRequest(id) => write!(f, "duplicate inflight request {}", id.0),
            Self::CodecError(msg) => write!(f, "I/O QoS policy codec error: {msg}"),
            Self::SelftestFailed(msg) => write!(f, "I/O QoS selftest failed: {msg}"),
        }
    }
}

/// Configurable NVMe queue-depth, reservation, aging, read-ahead, and latency budgets
/// persisted with CRC32-authenticated `CRNIOQ01` encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IoQosPolicy {
    /// Maximum total simultaneous inflight NVMe commands (`4..=256`).
    pub max_inflight_cmds: u16,
    /// Emergency queue slots reserved strictly for `CriticalBootSnapshot`.
    pub reserved_snapshot_slots: u16,
    /// Per-tier maximum simultaneous inflight command caps.
    pub tier_inflight_caps: [u16; TIER_COUNT],
    /// Wait-age threshold in microseconds after which lower tiers gain anti-starvation promotion.
    pub starvation_age_us: u64,
    /// Maximum consecutive aged low-priority promotions before yielding back to higher tiers.
    pub aged_burst_limit: u16,
    /// Initial sequential read-ahead window in bytes (power of two, `>= 4 KiB`).
    pub readahead_min_bytes: u32,
    /// Maximum sequential read-ahead window in bytes (power of two, `<= 4 MiB`).
    pub readahead_max_bytes: u32,
    /// Target p99 latency budget in microseconds for `CriticalBootSnapshot`.
    pub snapshot_p99_budget_us: u32,
    /// Latency threshold in microseconds signaling [`CongestionLevel::Elevated`].
    pub elevated_latency_us: u32,
    /// Latency threshold in microseconds signaling [`CongestionLevel::Saturated`].
    pub saturated_latency_us: u32,
}

impl Default for IoQosPolicy {
    fn default() -> Self {
        Self {
            max_inflight_cmds: DEFAULT_MAX_INFLIGHT_CMDS,
            reserved_snapshot_slots: DEFAULT_RESERVED_SNAPSHOT_SLOTS,
            tier_inflight_caps: [64, 32, 48, 16],
            starvation_age_us: 25_000,
            aged_burst_limit: 2,
            readahead_min_bytes: READAHEAD_MIN_BYTES,
            readahead_max_bytes: READAHEAD_MAX_BYTES,
            snapshot_p99_budget_us: 2_000,
            elevated_latency_us: 1_500,
            saturated_latency_us: 4_000,
        }
    }
}

impl IoQosPolicy {
    /// Validates queue depth, emergency snapshot slot reservations, caps, aging, and prefetch bounds.
    pub fn validate(self) -> Result<(), IoQosError> {
        if !(MIN_INFLIGHT_CMDS..=MAX_INFLIGHT_CMDS).contains(&self.max_inflight_cmds) {
            return Err(IoQosError::InvalidPolicy(
                "max_inflight_cmds must be in 4..=256",
            ));
        }
        if self.reserved_snapshot_slots == 0
            || self.reserved_snapshot_slots > self.max_inflight_cmds / 2
        {
            return Err(IoQosError::InvalidPolicy(
                "reserved_snapshot_slots must be in 1..=max_inflight_cmds/2",
            ));
        }
        for cap in self.tier_inflight_caps {
            if cap == 0 || cap > self.max_inflight_cmds {
                return Err(IoQosError::InvalidPolicy(
                    "tier_inflight_caps must be in 1..=max_inflight_cmds",
                ));
            }
        }
        if self.tier_inflight_caps[0] < self.reserved_snapshot_slots {
            return Err(IoQosError::InvalidPolicy(
                "snapshot tier cap must be >= reserved_snapshot_slots",
            ));
        }
        if self.starvation_age_us == 0 || self.aged_burst_limit == 0 {
            return Err(IoQosError::InvalidPolicy(
                "starvation_age_us and aged_burst_limit must be non-zero",
            ));
        }
        if self.readahead_min_bytes < NVME_SECTOR_BYTES
            || !self.readahead_min_bytes.is_power_of_two()
            || !self.readahead_max_bytes.is_power_of_two()
            || self.readahead_max_bytes < self.readahead_min_bytes
            || self.readahead_max_bytes > READAHEAD_ABS_MAX_BYTES
        {
            return Err(IoQosError::InvalidPolicy(
                "readahead bounds must be powers of two within 4 KiB..=4 MiB",
            ));
        }
        if self.snapshot_p99_budget_us == 0
            || self.elevated_latency_us == 0
            || self.saturated_latency_us <= self.elevated_latency_us
        {
            return Err(IoQosError::InvalidPolicy(
                "invalid latency/congestion thresholds",
            ));
        }
        Ok(())
    }

    fn write_wire_bytes(self, buf: &mut [u8; IO_QOS_POLICY_WIRE_LEN]) -> Result<(), IoQosError> {
        self.validate()?;
        buf[0..8].copy_from_slice(IO_QOS_CODEC_MAGIC);
        buf[8..12].copy_from_slice(&IO_QOS_CODEC_VERSION.to_le_bytes());
        buf[12..14].copy_from_slice(&self.max_inflight_cmds.to_le_bytes());
        buf[14..16].copy_from_slice(&self.reserved_snapshot_slots.to_le_bytes());
        buf[16..18].copy_from_slice(&self.tier_inflight_caps[0].to_le_bytes());
        buf[18..20].copy_from_slice(&self.tier_inflight_caps[1].to_le_bytes());
        buf[20..22].copy_from_slice(&self.tier_inflight_caps[2].to_le_bytes());
        buf[22..24].copy_from_slice(&self.tier_inflight_caps[3].to_le_bytes());
        buf[24..32].copy_from_slice(&self.starvation_age_us.to_le_bytes());
        buf[32..34].copy_from_slice(&self.aged_burst_limit.to_le_bytes());
        buf[34..36].copy_from_slice(&[0u8; 2]);
        buf[36..40].copy_from_slice(&self.readahead_min_bytes.to_le_bytes());
        buf[40..44].copy_from_slice(&self.readahead_max_bytes.to_le_bytes());
        buf[44..48].copy_from_slice(&self.snapshot_p99_budget_us.to_le_bytes());
        buf[48..52].copy_from_slice(&self.elevated_latency_us.to_le_bytes());
        buf[52..56].copy_from_slice(&self.saturated_latency_us.to_le_bytes());
        let crc = crc32_ieee(&buf[..56]);
        buf[56..60].copy_from_slice(&crc.to_le_bytes());
        Ok(())
    }

    /// Computes the `CRNIOQ01` IEEE CRC32 digest on the stack with zero heap allocations.
    pub fn crc32(self) -> Result<u32, IoQosError> {
        let mut buf = [0u8; IO_QOS_POLICY_WIRE_LEN];
        self.write_wire_bytes(&mut buf)?;
        Ok(u32::from_le_bytes(buf[56..60].try_into().unwrap()))
    }

    /// Encodes the validated policy into caller-owned `out` (`out.clear()` first) with zero
    /// heap allocations when `out` has capacity for [`IO_QOS_POLICY_WIRE_LEN`].
    pub fn encode_into(self, out: &mut Vec<u8>) -> Result<(), IoQosError> {
        let mut buf = [0u8; IO_QOS_POLICY_WIRE_LEN];
        self.write_wire_bytes(&mut buf)?;
        out.clear();
        out.extend_from_slice(&buf);
        Ok(())
    }

    /// Encodes the validated policy into a 60-byte CRC32-authenticated `CRNIOQ01` binary envelope.
    pub fn encode(self) -> Result<Vec<u8>, IoQosError> {
        let mut buf = [0u8; IO_QOS_POLICY_WIRE_LEN];
        self.write_wire_bytes(&mut buf)?;
        Ok(buf.to_vec())
    }

    /// Strictly decodes and validates a `CRNIOQ01` policy envelope (exact length, magic, version,
    /// zero reserved bytes, IEEE CRC32, and invariant validation).
    pub fn decode(raw: &[u8]) -> Result<Self, IoQosError> {
        if raw.len() != IO_QOS_POLICY_WIRE_LEN {
            return Err(IoQosError::CodecError(fmt_expected_wire_len(raw.len())));
        }
        let body = &raw[..raw.len() - 4];
        let want_crc = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
        if crc32_ieee(body) != want_crc {
            return Err(IoQosError::CodecError(String::from("CRC32 mismatch")));
        }
        if &body[0..8] != IO_QOS_CODEC_MAGIC {
            return Err(IoQosError::CodecError(String::from("magic mismatch")));
        }
        let version = u32::from_le_bytes(body[8..12].try_into().unwrap());
        if version != IO_QOS_CODEC_VERSION {
            return Err(IoQosError::CodecError(fmt_unsupported_codec_version(
                version,
            )));
        }
        let max_inflight_cmds = u16::from_le_bytes(body[12..14].try_into().unwrap());
        let reserved_snapshot_slots = u16::from_le_bytes(body[14..16].try_into().unwrap());
        let tier_inflight_caps = [
            u16::from_le_bytes(body[16..18].try_into().unwrap()),
            u16::from_le_bytes(body[18..20].try_into().unwrap()),
            u16::from_le_bytes(body[20..22].try_into().unwrap()),
            u16::from_le_bytes(body[22..24].try_into().unwrap()),
        ];
        let starvation_age_us = u64::from_le_bytes(body[24..32].try_into().unwrap());
        let aged_burst_limit = u16::from_le_bytes(body[32..34].try_into().unwrap());
        if body[34..36] != [0, 0] {
            return Err(IoQosError::CodecError(String::from(
                "non-zero reserved padding bytes",
            )));
        }
        let readahead_min_bytes = u32::from_le_bytes(body[36..40].try_into().unwrap());
        let readahead_max_bytes = u32::from_le_bytes(body[40..44].try_into().unwrap());
        let snapshot_p99_budget_us = u32::from_le_bytes(body[44..48].try_into().unwrap());
        let elevated_latency_us = u32::from_le_bytes(body[48..52].try_into().unwrap());
        let saturated_latency_us = u32::from_le_bytes(body[52..56].try_into().unwrap());
        let policy = Self {
            max_inflight_cmds,
            reserved_snapshot_slots,
            tier_inflight_caps,
            starvation_age_us,
            aged_burst_limit,
            readahead_min_bytes,
            readahead_max_bytes,
            snapshot_p99_budget_us,
            elevated_latency_us,
            saturated_latency_us,
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Decodes a `CRNIOQ01` policy envelope, falling back fail-closed to [`IoQosPolicy::default`]
    /// on any corruption or validation error (`(policy, valid)`).
    pub fn decode_or_default(raw: &[u8]) -> (Self, bool) {
        match Self::decode(raw) {
            Ok(p) => (p, true),
            Err(_) => (Self::default(), false),
        }
    }
}

/// Prefetch recommendation produced by [`ReadAheadTracker::observe_read`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefetchPlan {
    /// Logical stream identifier.
    pub stream: StreamKey,
    /// Next contiguous LBA where prefetch read begins.
    pub start_lba: u64,
    /// Recommended prefetch window in bytes (`0` on random access or snapshot suppression).
    pub prefetch_bytes: u32,
    /// Recommended prefetch block count (`prefetch_bytes / 4096`).
    pub prefetch_blocks: u32,
    /// Consecutive contiguous stride hits observed on this stream.
    pub contiguous_hits: u32,
    /// `true` when lower-priority prefetch was suppressed by active `CriticalBootSnapshot` traffic.
    pub suppressed_by_snapshot: bool,
}

#[derive(Clone, Copy, Debug)]
struct StreamState {
    stream: StreamKey,
    last_end_lba: u64,
    contiguous_hits: u32,
    window_bytes: u32,
    last_tick: u64,
}

/// Zero-allocation adaptive sequential read-ahead prefetcher tracking up to
/// [`MAX_TRACKED_STREAMS`] concurrent storage streams.
#[derive(Clone, Debug)]
pub struct ReadAheadTracker {
    min_bytes: u32,
    max_bytes: u32,
    tick: u64,
    active_len: u8,
    streams: [Option<StreamState>; MAX_TRACKED_STREAMS],
    buckets: [u8; 64],
    suppressed_prefetches: u64,
}

impl ReadAheadTracker {
    /// Constructs a tracker bounded to `[min_bytes ..= max_bytes]` (powers of two).
    pub const fn new(min_bytes: u32, max_bytes: u32) -> Self {
        Self {
            min_bytes,
            max_bytes,
            tick: 1,
            active_len: 0,
            streams: [None; MAX_TRACKED_STREAMS],
            buckets: [0; 64],
            suppressed_prefetches: 0,
        }
    }

    /// Resets tracked streams and suppression counters in place without zeroing untouched slots.
    pub fn reset(&mut self) {
        if self.active_len > 0 {
            let n = usize::from(self.active_len);
            self.streams[..n].fill(None);
            self.buckets.fill(0);
            self.active_len = 0;
        }
        self.tick = 1;
        self.suppressed_prefetches = 0;
    }

    /// Total low-priority prefetch requests suppressed due to active snapshot restore traffic.
    pub const fn suppressed_prefetches(&self) -> u64 {
        self.suppressed_prefetches
    }

    #[inline]
    const fn hash_stream(stream: StreamKey) -> usize {
        (stream.0.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize
    }

    fn insert_bucket(&mut self, stream: StreamKey, slot_idx: usize) {
        let mut pos = Self::hash_stream(stream) & 63;
        while self.buckets[pos] != 0 {
            pos = (pos + 1) & 63;
        }
        self.buckets[pos] = (slot_idx + 1) as u8;
    }

    fn remove_bucket(&mut self, stream: StreamKey) {
        let mut pos = Self::hash_stream(stream) & 63;
        loop {
            let entry = self.buckets[pos];
            if entry == 0 {
                return;
            }
            let slot_idx = usize::from(entry - 1);
            if self.streams[slot_idx].is_some_and(|st| st.stream == stream) {
                break;
            }
            pos = (pos + 1) & 63;
        }
        let mut hole = pos;
        let mut scan = (hole + 1) & 63;
        loop {
            let entry = self.buckets[scan];
            if entry == 0 {
                self.buckets[hole] = 0;
                break;
            }
            let slot_idx = usize::from(entry - 1);
            let st_key = self.streams[slot_idx].unwrap().stream;
            let home = Self::hash_stream(st_key) & 63;
            if (scan.wrapping_sub(home) & 63) >= (scan.wrapping_sub(hole) & 63) {
                self.buckets[hole] = entry;
                hole = scan;
            }
            scan = (scan + 1) & 63;
        }
    }

    /// Records a read of `(stream, lba, blocks)` and returns the adaptive [`PrefetchPlan`]:
    /// - Expands window exponentially (`64 KiB -> 128 KiB -> 256 KiB -> 512 KiB -> 1 MiB -> 2 MiB`)
    ///   on contiguous LBA stride hits.
    /// - Collapses window immediately to `0` on random seeks.
    /// - Suppresses `LlmModelStreaming` / `BackgroundMaintenance` prefetch while `snapshot_active`.
    pub fn observe_read(
        &mut self,
        stream: StreamKey,
        priority: IoPriorityClass,
        lba: u64,
        blocks: u32,
        snapshot_active: bool,
    ) -> PrefetchPlan {
        let now_tick = self.tick;
        self.tick = self.tick.saturating_add(1);
        let end_lba = lba.saturating_add(u64::from(blocks));

        let slot_idx = self.find_or_evict_slot(stream);
        let (hits, raw_window) = match self.streams[slot_idx] {
            Some(mut st) if st.stream == stream => {
                if lba == st.last_end_lba {
                    st.contiguous_hits = st.contiguous_hits.saturating_add(1);
                    st.window_bytes = if st.window_bytes == 0 {
                        self.min_bytes
                    } else {
                        st.window_bytes.saturating_mul(2).min(self.max_bytes)
                    };
                } else {
                    st.contiguous_hits = 0;
                    st.window_bytes = 0;
                }
                st.last_end_lba = end_lba;
                st.last_tick = now_tick;
                self.streams[slot_idx] = Some(st);
                (st.contiguous_hits, st.window_bytes)
            }
            old_slot => {
                if let Some(evicted) = old_slot {
                    self.remove_bucket(evicted.stream);
                }
                self.streams[slot_idx] = Some(StreamState {
                    stream,
                    last_end_lba: end_lba,
                    contiguous_hits: 0,
                    window_bytes: 0,
                    last_tick: now_tick,
                });
                self.insert_bucket(stream, slot_idx);
                (0, 0)
            }
        };

        let suppress = snapshot_active
            && matches!(
                priority,
                IoPriorityClass::LlmModelStreaming | IoPriorityClass::BackgroundMaintenance
            )
            && raw_window > 0;
        let prefetch_bytes = if suppress {
            self.suppressed_prefetches = self.suppressed_prefetches.saturating_add(1);
            0
        } else {
            raw_window
        };
        PrefetchPlan {
            stream,
            start_lba: end_lba,
            prefetch_bytes,
            prefetch_blocks: prefetch_bytes / NVME_SECTOR_BYTES,
            contiguous_hits: hits,
            suppressed_by_snapshot: suppress,
        }
    }

    fn find_or_evict_slot(&mut self, stream: StreamKey) -> usize {
        let mut pos = Self::hash_stream(stream) & 63;
        while self.buckets[pos] != 0 {
            let slot_idx = usize::from(self.buckets[pos] - 1);
            if self.streams[slot_idx].is_some_and(|st| st.stream == stream) {
                return slot_idx;
            }
            pos = (pos + 1) & 63;
        }
        if usize::from(self.active_len) < MAX_TRACKED_STREAMS {
            let idx = usize::from(self.active_len);
            self.active_len += 1;
            return idx;
        }
        let mut oldest_idx = 0usize;
        let mut oldest_tick = u64::MAX;
        for (i, slot) in self.streams.iter().enumerate() {
            if let Some(st) = slot
                && st.last_tick < oldest_tick
            {
                oldest_tick = st.last_tick;
                oldest_idx = i;
            }
        }
        oldest_idx
    }
}

/// Tail-latency percentiles computed with zero heap allocations for one priority tier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IoLatencyStats {
    /// Total completions recorded for this tier.
    pub samples: u64,
    /// Median end-to-end latency in microseconds.
    pub p50_us: u32,
    /// 95th-percentile end-to-end latency in microseconds.
    pub p95_us: u32,
    /// 99th-percentile end-to-end latency in microseconds.
    pub p99_us: u32,
    /// Maximum end-to-end latency observed in microseconds.
    pub max_us: u32,
}

#[derive(Clone, Debug)]
struct LatencyRing {
    samples: [u32; LATENCY_RING_LEN],
    sorted: [u32; LATENCY_RING_LEN],
    len: usize,
    cursor: usize,
    total_count: u64,
    max_us: u32,
    last_us: u32,
}

impl LatencyRing {
    const fn new() -> Self {
        Self {
            samples: [0; LATENCY_RING_LEN],
            sorted: [0; LATENCY_RING_LEN],
            len: 0,
            cursor: 0,
            total_count: 0,
            max_us: 0,
            last_us: 0,
        }
    }

    fn record(&mut self, latency_us: u32) {
        if self.len < LATENCY_RING_LEN {
            let n = self.len;
            let ins = self.sorted[..n].partition_point(|&v| v <= latency_us);
            if ins < n {
                self.sorted.copy_within(ins..n, ins + 1);
            }
            self.sorted[ins] = latency_us;
            self.samples[self.cursor] = latency_us;
            self.cursor = (self.cursor + 1) & (LATENCY_RING_LEN - 1);
            self.len = n + 1;
        } else {
            let old = self.samples[self.cursor];
            self.samples[self.cursor] = latency_us;
            self.cursor = (self.cursor + 1) & (LATENCY_RING_LEN - 1);
            if old != latency_us {
                let old_idx = self
                    .sorted
                    .binary_search(&old)
                    .expect("sorted latency ring invariant");
                if latency_us < old {
                    let new_idx = self.sorted[..old_idx].partition_point(|&v| v < latency_us);
                    if new_idx < old_idx {
                        self.sorted.copy_within(new_idx..old_idx, new_idx + 1);
                    }
                    self.sorted[new_idx] = latency_us;
                } else {
                    let rel = self.sorted[old_idx + 1..].partition_point(|&v| v < latency_us);
                    let dst = old_idx + rel;
                    if old_idx < dst {
                        self.sorted.copy_within(old_idx + 1..=dst, old_idx);
                    }
                    self.sorted[dst] = latency_us;
                }
            }
        }
        self.total_count = self.total_count.saturating_add(1);
        self.last_us = latency_us;
        if latency_us > self.max_us {
            self.max_us = latency_us;
        }
    }

    fn reset(&mut self) {
        self.len = 0;
        self.cursor = 0;
        self.total_count = 0;
        self.max_us = 0;
        self.last_us = 0;
    }

    #[inline]
    fn stats(&self) -> IoLatencyStats {
        if self.len == 0 {
            return IoLatencyStats::default();
        }
        let n = self.len;
        IoLatencyStats {
            samples: self.total_count,
            p50_us: self.sorted[((n - 1) * 50) / 100],
            p95_us: self.sorted[((n - 1) * 95) / 100],
            p99_us: self.sorted[((n - 1) * 99) / 100],
            max_us: self.max_us,
        }
    }
}

#[derive(Clone, Debug)]
struct FixedIoQueue {
    buf: Vec<Option<IoRequest>>,
    mask: usize,
    head: usize,
    tail: usize,
    len: usize,
}

impl FixedIoQueue {
    fn new(capacity: usize) -> Self {
        debug_assert!(capacity.is_power_of_two());
        Self {
            buf: vec![None; capacity],
            mask: capacity - 1,
            head: 0,
            tail: 0,
            len: 0,
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn peek(&self) -> Option<IoRequest> {
        if self.len == 0 {
            None
        } else {
            self.buf[self.head]
        }
    }

    fn push(&mut self, req: IoRequest) -> bool {
        if self.len >= self.buf.len() {
            return false;
        }
        self.buf[self.tail] = Some(req);
        self.tail = (self.tail + 1) & self.mask;
        self.len += 1;
        true
    }

    fn pop(&mut self) -> Option<IoRequest> {
        if self.len == 0 {
            return None;
        }
        let item = self.buf[self.head].take();
        self.head = (self.head + 1) & self.mask;
        self.len -= 1;
        item
    }

    fn clear(&mut self) {
        while self.len > 0 {
            self.buf[self.head] = None;
            self.head = (self.head + 1) & self.mask;
            self.len -= 1;
        }
        self.head = 0;
        self.tail = 0;
    }
}

#[derive(Clone, Copy, Debug)]
struct InflightSlot {
    request: IoRequest,
    dispatch_us: u64,
    wait_us: u64,
}

/// Complete live telemetry snapshot of [`IoQosScheduler`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QosTelemetry {
    /// Current NVMe congestion state.
    pub congestion: CongestionLevel,
    /// Whether background maintenance should throttle right now.
    pub throttle_background: bool,
    /// Total simultaneous inflight commands across all priority tiers.
    pub total_inflight: u16,
    /// Maximum hardware queue depth configured.
    pub max_inflight_cmds: u16,
    /// Reserved emergency queue slots for `CriticalBootSnapshot`.
    pub reserved_snapshot_slots: u16,
    /// Live inflight commands per tier.
    pub tier_inflight: [u16; TIER_COUNT],
    /// Live queued pending commands per tier.
    pub tier_pending: [usize; TIER_COUNT],
    /// Cumulative dispatched commands per tier.
    pub tier_dispatched: [u64; TIER_COUNT],
    /// Cumulative completed commands per tier.
    pub tier_completed: [u64; TIER_COUNT],
    /// Dispatches served from emergency reserved snapshot slots while lower tiers saturated main depth.
    pub reserved_slot_dispatches: u64,
    /// Lower-tier dispatches granted via anti-starvation wait-age promotion.
    pub aged_promotions: u64,
    /// Low-priority read-ahead prefetches suppressed while snapshot restore traffic was active.
    pub suppressed_prefetches: u64,
    /// Per-tier zero-allocation tail-latency percentiles.
    pub tier_latency: [IoLatencyStats; TIER_COUNT],
    /// Whether `CriticalBootSnapshot` p99 latency is within configured budget.
    pub snapshot_p99_within_budget: bool,
}

/// Zero-allocation hot-path NVMe I/O QoS scheduler combining priority preemption, reserved
/// snapshot emergency slots, anti-starvation aging, adaptive read-ahead, and latency backpressure.
#[derive(Clone, Debug)]
pub struct IoQosScheduler {
    policy: IoQosPolicy,
    non_snapshot_limit: u16,
    non_empty_mask: u8,
    queues: [FixedIoQueue; TIER_COUNT],
    pending_total: usize,
    inflight: Vec<Option<InflightSlot>>,
    free_slots: Vec<u16>,
    id_buckets: Vec<u16>,
    id_mask: usize,
    total_inflight: u16,
    tier_inflight: [u16; TIER_COUNT],
    tier_dispatched: [u64; TIER_COUNT],
    tier_completed: [u64; TIER_COUNT],
    reserved_slot_dispatches: u64,
    aged_promotions: u64,
    consecutive_aged: u16,
    latency: [LatencyRing; TIER_COUNT],
    readahead: ReadAheadTracker,
}

impl IoQosScheduler {
    /// Allocates fixed-capacity queues and inflight tables once upfront so subsequent enqueue,
    /// dispatch, completion, and prefetch calls perform zero heap allocations.
    pub fn new(policy: IoQosPolicy) -> Result<Self, IoQosError> {
        policy.validate()?;
        let cap = usize::from(policy.max_inflight_cmds);
        let table_len = (cap * 2).next_power_of_two().max(16);
        let mut free_slots = Vec::with_capacity(cap);
        for idx in (0..cap).rev() {
            free_slots.push(idx as u16);
        }
        let non_snapshot_limit = policy
            .max_inflight_cmds
            .saturating_sub(policy.reserved_snapshot_slots);
        Ok(Self {
            policy,
            non_snapshot_limit,
            non_empty_mask: 0,
            queues: [
                FixedIoQueue::new(MAX_PENDING_PER_TIER),
                FixedIoQueue::new(MAX_PENDING_PER_TIER),
                FixedIoQueue::new(MAX_PENDING_PER_TIER),
                FixedIoQueue::new(MAX_PENDING_PER_TIER),
            ],
            pending_total: 0,
            inflight: vec![None; cap],
            free_slots,
            id_buckets: vec![0; table_len],
            id_mask: table_len - 1,
            total_inflight: 0,
            tier_inflight: [0; TIER_COUNT],
            tier_dispatched: [0; TIER_COUNT],
            tier_completed: [0; TIER_COUNT],
            reserved_slot_dispatches: 0,
            aged_promotions: 0,
            consecutive_aged: 0,
            latency: [
                LatencyRing::new(),
                LatencyRing::new(),
                LatencyRing::new(),
                LatencyRing::new(),
            ],
            readahead: ReadAheadTracker::new(
                policy.readahead_min_bytes,
                policy.readahead_max_bytes,
            ),
        })
    }

    /// Resets all queues, inflight tables, latency rings, read-ahead state, and counters in place
    /// while preserving every preallocated buffer (zero heap allocations).
    pub fn reset(&mut self) {
        let mut mask = self.non_empty_mask;
        while mask != 0 {
            let tier = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            self.queues[tier].clear();
        }
        self.non_empty_mask = 0;
        self.pending_total = 0;
        if self.total_inflight > 0 {
            self.inflight.fill(None);
            self.free_slots.clear();
            let cap = self.inflight.len();
            for idx in (0..cap).rev() {
                self.free_slots.push(idx as u16);
            }
            self.id_buckets.fill(0);
            self.total_inflight = 0;
            self.tier_inflight = [0; TIER_COUNT];
        }
        self.tier_dispatched = [0; TIER_COUNT];
        self.tier_completed = [0; TIER_COUNT];
        self.reserved_slot_dispatches = 0;
        self.aged_promotions = 0;
        self.consecutive_aged = 0;
        for ring in &mut self.latency {
            ring.reset();
        }
        self.readahead.reset();
    }

    #[inline]
    const fn hash_id(id: IoRequestId) -> usize {
        (id.0.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize
    }

    fn find_inflight_slot(&self, id: IoRequestId) -> Option<usize> {
        let mut pos = Self::hash_id(id) & self.id_mask;
        loop {
            let entry = self.id_buckets[pos];
            if entry == 0 {
                return None;
            }
            let slot_idx = usize::from(entry - 1);
            if self.inflight[slot_idx].is_some_and(|s| s.request.id == id) {
                return Some(slot_idx);
            }
            pos = (pos + 1) & self.id_mask;
        }
    }

    fn insert_inflight_key(&mut self, id: IoRequestId, slot_idx: usize) {
        let mut pos = Self::hash_id(id) & self.id_mask;
        while self.id_buckets[pos] != 0 {
            pos = (pos + 1) & self.id_mask;
        }
        self.id_buckets[pos] = (slot_idx + 1) as u16;
    }

    fn remove_inflight_key(&mut self, id: IoRequestId) -> Option<usize> {
        let mut pos = Self::hash_id(id) & self.id_mask;
        let slot_idx = loop {
            let entry = self.id_buckets[pos];
            if entry == 0 {
                return None;
            }
            let idx = usize::from(entry - 1);
            if self.inflight[idx].is_some_and(|s| s.request.id == id) {
                break idx;
            }
            pos = (pos + 1) & self.id_mask;
        };

        let mask = self.id_mask;
        let mut hole = pos;
        let mut scan = (hole + 1) & mask;
        loop {
            let entry = self.id_buckets[scan];
            if entry == 0 {
                self.id_buckets[hole] = 0;
                break;
            }
            let idx = usize::from(entry - 1);
            let key_id = self.inflight[idx].unwrap().request.id;
            let home = Self::hash_id(key_id) & mask;
            if (scan.wrapping_sub(home) & mask) >= (scan.wrapping_sub(hole) & mask) {
                self.id_buckets[hole] = entry;
                hole = scan;
            }
            scan = (scan + 1) & mask;
        }
        Some(slot_idx)
    }

    /// Returns the active validated [`IoQosPolicy`].
    pub const fn policy(&self) -> IoQosPolicy {
        self.policy
    }

    /// Returns `true` when any `CriticalBootSnapshot` request is pending or inflight.
    #[inline]
    pub fn snapshot_active(&self) -> bool {
        self.tier_inflight[0] > 0 || (self.non_empty_mask & 1) != 0
    }

    /// Total simultaneous inflight commands currently executing on NVMe queues.
    pub const fn total_inflight(&self) -> u16 {
        self.total_inflight
    }

    /// Enqueues a validated I/O request into its priority tier without allocating.
    pub fn enqueue(&mut self, req: IoRequest) -> Result<(), IoQosError> {
        req.validate()?;
        if self.total_inflight > 0 && self.find_inflight_slot(req.id).is_some() {
            return Err(IoQosError::DuplicateInflightRequest(req.id));
        }
        let tier = req.priority.index();
        if !self.queues[tier].push(req) {
            return Err(IoQosError::QueueFull(req.priority));
        }
        self.non_empty_mask |= 1u8 << tier;
        self.pending_total = self.pending_total.saturating_add(1);
        Ok(())
    }

    /// Evaluates adaptive sequential read-ahead for a read request, automatically suppressing
    /// lower-priority LLM/background prefetch while `CriticalBootSnapshot` traffic is active.
    pub fn plan_readahead(
        &mut self,
        stream: StreamKey,
        priority: IoPriorityClass,
        lba: u64,
        blocks: u32,
    ) -> PrefetchPlan {
        let snap_active = self.snapshot_active();
        self.readahead
            .observe_read(stream, priority, lba, blocks, snap_active)
    }

    /// Selects and dispatches the next highest-priority eligible I/O request onto NVMe queues:
    /// - `CriticalBootSnapshot` always preempts lower tiers and may claim the reserved emergency
    ///   queue slots even when lower tiers have saturated `max_inflight_cmds - reserved_snapshot_slots`.
    /// - Lower tiers (`InteractiveUiAndVr`, `LlmModelStreaming`, `BackgroundMaintenance`) can NEVER
    ///   consume the emergency reserved snapshot slots.
    /// - Starving low-priority requests (`age >= starvation_age_us`) receive bounded anti-starvation
    ///   promotions when no emergency snapshot traffic is waiting/inflight.
    pub fn dispatch_next(&mut self, now_us: u64) -> Option<DispatchedIo> {
        if self.pending_total == 0 || self.total_inflight >= self.policy.max_inflight_cmds {
            return None;
        }
        let non_snapshot_limit = self.non_snapshot_limit;

        // 1. CriticalBootSnapshot: unconditional first priority + exclusive access to reserved slots.
        if (self.non_empty_mask & 1) != 0
            && self.tier_inflight[0] < self.policy.tier_inflight_caps[0]
        {
            let used_reserved = self.total_inflight >= non_snapshot_limit;
            self.consecutive_aged = 0;
            return self.commit_dispatch(0, now_us, used_reserved, false);
        }

        // 2. Hard barrier: lower tiers may NEVER consume reserved emergency snapshot slots.
        if self.total_inflight >= non_snapshot_limit {
            return None;
        }

        // 3. Anti-starvation wait-age check for lower tiers (only when no snapshot restore is active).
        let snap_idle = self.tier_inflight[0] == 0;
        if snap_idle
            && (self.non_empty_mask & 0b1100) != 0
            && self.consecutive_aged < self.policy.aged_burst_limit
            && let Some(aged_tier) = self.find_oldest_starving_lower_tier(now_us)
        {
            self.consecutive_aged = self.consecutive_aged.saturating_add(1);
            return self.commit_dispatch(aged_tier, now_us, false, true);
        }
        self.consecutive_aged = 0;

        // 4. Strict priority order for tiers 1 -> 2 -> 3 within per-tier inflight caps.
        let mut candidates = self.non_empty_mask & 0b1110;
        while candidates != 0 {
            let tier = candidates.trailing_zeros() as usize;
            candidates &= candidates - 1;
            if self.tier_inflight[tier] < self.policy.tier_inflight_caps[tier] {
                return self.commit_dispatch(tier, now_us, false, false);
            }
        }
        None
    }

    /// Dispatches up to `max_count` ready requests directly into caller-owned `out` (`out.clear()`
    /// first) with zero heap allocations once `out` has capacity.
    pub fn dispatch_batch_into(
        &mut self,
        now_us: u64,
        max_count: usize,
        out: &mut Vec<DispatchedIo>,
    ) -> usize {
        out.clear();
        let mut n = 0usize;
        while n < max_count
            && let Some(d) = self.dispatch_next(now_us)
        {
            out.push(d);
            n += 1;
        }
        n
    }

    /// Completes an inflight I/O command, frees its hardware slot, and records tail latency.
    pub fn complete(
        &mut self,
        id: IoRequestId,
        complete_us: u64,
    ) -> Result<CompletedIo, IoQosError> {
        let Some(idx) = self.remove_inflight_key(id) else {
            return Err(IoQosError::UnknownInflightRequest(id));
        };
        let slot = self.inflight[idx].take().unwrap();
        self.free_slots.push(idx as u16);
        let tier = slot.request.priority.index();
        self.total_inflight = self.total_inflight.saturating_sub(1);
        self.tier_inflight[tier] = self.tier_inflight[tier].saturating_sub(1);
        self.tier_completed[tier] = self.tier_completed[tier].saturating_add(1);

        let service_us = complete_us.saturating_sub(slot.dispatch_us);
        let total_latency_us = complete_us.saturating_sub(slot.request.enqueue_us);
        let lat_u32 = total_latency_us.min(u64::from(u32::MAX)) as u32;
        self.latency[tier].record(lat_u32);

        Ok(CompletedIo {
            id,
            priority: slot.request.priority,
            wait_us: slot.wait_us,
            service_us,
            total_latency_us,
        })
    }

    fn congestion_from_hi_p99(&self, snap_p99: u32, ui_p99: u32) -> CongestionLevel {
        if self.total_inflight == 0 && self.pending_total == 0 {
            return CongestionLevel::Clear;
        }
        let non_snapshot_limit = self
            .policy
            .max_inflight_cmds
            .saturating_sub(self.policy.reserved_snapshot_slots);
        let max_hi_lat = snap_p99
            .max(ui_p99)
            .max(self.latency[0].last_us)
            .max(self.latency[1].last_us);

        if self.total_inflight >= non_snapshot_limit
            || max_hi_lat >= self.policy.saturated_latency_us
            || self.pending_total >= usize::from(self.policy.max_inflight_cmds) * 2
        {
            CongestionLevel::Saturated
        } else if self.total_inflight >= self.policy.max_inflight_cmds / 2
            || max_hi_lat >= self.policy.elevated_latency_us
            || !self.queues[0].is_empty()
            || !self.queues[1].is_empty()
        {
            CongestionLevel::Elevated
        } else {
            CongestionLevel::Clear
        }
    }

    /// Evaluates current NVMe congestion level from queue depth, backlog, and tail latencies.
    pub fn congestion_level(&self) -> CongestionLevel {
        if self.total_inflight == 0 && self.pending_total == 0 {
            return CongestionLevel::Clear;
        }
        self.congestion_from_hi_p99(
            self.latency[0].stats().p99_us,
            self.latency[1].stats().p99_us,
        )
    }

    /// Returns `true` when background maintenance / snapshot store growth should throttle.
    pub fn should_throttle_background(&self) -> bool {
        self.snapshot_active() || self.congestion_level() != CongestionLevel::Clear
    }

    /// Captures a complete zero-allocation telemetry snapshot across all four tiers.
    pub fn telemetry(&self) -> QosTelemetry {
        let tier_latency = [
            self.latency[0].stats(),
            self.latency[1].stats(),
            self.latency[2].stats(),
            self.latency[3].stats(),
        ];
        let snapshot_p99_within_budget = tier_latency[0].samples == 0
            || tier_latency[0].p99_us <= self.policy.snapshot_p99_budget_us;
        let congestion =
            self.congestion_from_hi_p99(tier_latency[0].p99_us, tier_latency[1].p99_us);
        QosTelemetry {
            congestion,
            throttle_background: self.snapshot_active() || congestion != CongestionLevel::Clear,
            total_inflight: self.total_inflight,
            max_inflight_cmds: self.policy.max_inflight_cmds,
            reserved_snapshot_slots: self.policy.reserved_snapshot_slots,
            tier_inflight: self.tier_inflight,
            tier_pending: [
                self.queues[0].len(),
                self.queues[1].len(),
                self.queues[2].len(),
                self.queues[3].len(),
            ],
            tier_dispatched: self.tier_dispatched,
            tier_completed: self.tier_completed,
            reserved_slot_dispatches: self.reserved_slot_dispatches,
            aged_promotions: self.aged_promotions,
            suppressed_prefetches: self.readahead.suppressed_prefetches(),
            tier_latency,
            snapshot_p99_within_budget,
        }
    }

    fn find_oldest_starving_lower_tier(&self, now_us: u64) -> Option<usize> {
        let mut best: Option<(u64, usize)> = None;
        for tier in [2usize, 3usize] {
            if self.tier_inflight[tier] >= self.policy.tier_inflight_caps[tier] {
                continue;
            }
            if let Some(front) = self.queues[tier].peek() {
                let age = now_us.saturating_sub(front.enqueue_us);
                if age >= self.policy.starvation_age_us
                    && best.is_none_or(|(best_age, _)| age > best_age)
                {
                    best = Some((age, tier));
                }
            }
        }
        best.map(|(_, tier)| tier)
    }

    fn commit_dispatch(
        &mut self,
        tier: usize,
        now_us: u64,
        used_reserved_slot: bool,
        aged_promotion: bool,
    ) -> Option<DispatchedIo> {
        let free_idx = usize::from(self.free_slots.pop()?);
        let req = match self.queues[tier].pop() {
            Some(r) => r,
            None => {
                self.free_slots.push(free_idx as u16);
                return None;
            }
        };
        if self.queues[tier].is_empty() {
            self.non_empty_mask &= !(1u8 << tier);
        }
        self.pending_total = self.pending_total.saturating_sub(1);
        let wait_us = now_us.saturating_sub(req.enqueue_us);
        self.inflight[free_idx] = Some(InflightSlot {
            request: req,
            dispatch_us: now_us,
            wait_us,
        });
        self.insert_inflight_key(req.id, free_idx);
        self.total_inflight = self.total_inflight.saturating_add(1);
        self.tier_inflight[tier] = self.tier_inflight[tier].saturating_add(1);
        self.tier_dispatched[tier] = self.tier_dispatched[tier].saturating_add(1);
        if used_reserved_slot {
            self.reserved_slot_dispatches = self.reserved_slot_dispatches.saturating_add(1);
        }
        if aged_promotion {
            self.aged_promotions = self.aged_promotions.saturating_add(1);
        }
        Some(DispatchedIo {
            request: req,
            dispatch_us: now_us,
            wait_us,
            used_reserved_slot,
            aged_promotion,
        })
    }
}

/// Summary returned by [`run_selftest`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IoQosSelftestReport {
    /// Snapshot dispatches served immediately from reserved slots under saturated lower-tier load.
    pub reserved_slot_dispatches: u64,
    /// Snapshot p99 latency observed during selftest in microseconds.
    pub snapshot_p99_us: u32,
    /// Whether snapshot p99 stayed strictly inside configured budget.
    pub snapshot_p99_within_budget: bool,
    /// Anti-starvation low-priority promotions executed.
    pub aged_promotions: u64,
    /// Peak sequential read-ahead window reached in bytes (`2 MiB`).
    pub peak_readahead_bytes: u32,
    /// Whether random 4K access collapsed read-ahead window to `0`.
    pub random_collapse_verified: bool,
    /// Low-priority prefetches suppressed while snapshot restore traffic was active.
    pub suppressed_prefetches: u64,
    /// Whether `CRNIOQ01` round-trip and corrupt-CRC fail-closed fallback passed.
    pub codec_verified: bool,
    /// Inflight slots remaining after full drain (must be `0`).
    pub leaked_inflight_slots: u16,
}

/// Runs a deterministic verification of snapshot-first reserved-slot preemption, anti-starvation
/// aging, sequential read-ahead ramp/collapse/suppression, congestion backpressure, and `CRNIOQ01`
/// codec integrity.
pub fn run_selftest() -> Result<IoQosSelftestReport, IoQosError> {
    let policy = IoQosPolicy::default();
    let encoded = policy.encode()?;
    let decoded = IoQosPolicy::decode(&encoded)?;
    let mut bad = encoded.clone();
    bad[20] ^= 0xFF;
    let (fallback, valid) = IoQosPolicy::decode_or_default(&bad);
    let codec_verified = decoded == policy && !valid && fallback == IoQosPolicy::default();
    if !codec_verified {
        return Err(IoQosError::SelftestFailed(String::from(
            "CRNIOQ01 codec round-trip or tamper fallback failed",
        )));
    }

    let mut sched = IoQosScheduler::new(policy)?;
    let mut next_id = 1u64;
    let mut active_ids = Vec::new();

    // 1. Saturate all 56 non-reserved slots with LLM streaming (48) + background maintenance (8).
    for i in 0..48u64 {
        let id = IoRequestId(next_id);
        next_id += 1;
        sched.enqueue(IoRequest {
            id,
            priority: IoPriorityClass::LlmModelStreaming,
            op: IoOpKind::Read,
            stream: StreamKey(10),
            lba: i * 16,
            blocks: 16,
            enqueue_us: 1_000,
        })?;
        let d = sched
            .dispatch_next(1_000)
            .ok_or_else(|| IoQosError::SelftestFailed(String::from("llm dispatch failed")))?;
        active_ids.push(d.request.id);
    }
    for i in 0..10u64 {
        let id = IoRequestId(next_id);
        next_id += 1;
        sched.enqueue(IoRequest {
            id,
            priority: IoPriorityClass::BackgroundMaintenance,
            op: IoOpKind::Write,
            stream: StreamKey(20),
            lba: 1000 + i,
            blocks: 4,
            enqueue_us: 1_000,
        })?;
    }
    while let Some(d) = sched.dispatch_next(1_000) {
        active_ids.push(d.request.id);
    }
    // Verify lower tiers stopped strictly at 56 (`64 - 8` reserved snapshot slots).
    if sched.total_inflight() != 56 || sched.congestion_level() != CongestionLevel::Saturated {
        return Err(IoQosError::SelftestFailed(String::from(
            "lower tiers violated reserved snapshot slot barrier",
        )));
    }

    // 2. Arrival of 4 CriticalBootSnapshot faults dispatches IMMEDIATELY with 0 us wait!
    let mut snap_ids = Vec::new();
    for i in 0..4u64 {
        let id = IoRequestId(next_id);
        next_id += 1;
        sched.enqueue(IoRequest {
            id,
            priority: IoPriorityClass::CriticalBootSnapshot,
            op: IoOpKind::Read,
            stream: StreamKey(1),
            lba: i,
            blocks: 1,
            enqueue_us: 2_000,
        })?;
        let d = sched
            .dispatch_next(2_000)
            .ok_or_else(|| IoQosError::SelftestFailed(String::from("snapshot dispatch blocked")))?;
        if !d.used_reserved_slot || d.wait_us != 0 {
            return Err(IoQosError::SelftestFailed(String::from(
                "snapshot did not dispatch immediately via reserved slot",
            )));
        }
        snap_ids.push(d.request.id);
    }

    // 3. Test read-ahead: suppress LLM prefetch while snapshot active, then ramp 64K -> 2M and collapse.
    let mut peak_ra = 0u32;
    let _ = sched.plan_readahead(StreamKey(10), IoPriorityClass::LlmModelStreaming, 0, 16);
    let sup = sched.plan_readahead(StreamKey(10), IoPriorityClass::LlmModelStreaming, 16, 16);
    if !sup.suppressed_by_snapshot || sup.prefetch_bytes != 0 {
        return Err(IoQosError::SelftestFailed(String::from(
            "LLM prefetch was not suppressed during snapshot restore",
        )));
    }
    for sid in snap_ids {
        sched.complete(sid, 2_350)?;
    }
    let mut lba = 0u64;
    for _ in 0..8 {
        let plan = sched.plan_readahead(StreamKey(99), IoPriorityClass::LlmModelStreaming, lba, 16);
        peak_ra = peak_ra.max(plan.prefetch_bytes);
        lba += 16;
    }
    let rand_plan = sched.plan_readahead(
        StreamKey(99),
        IoPriorityClass::LlmModelStreaming,
        999_999,
        1,
    );
    let random_collapse_verified = peak_ra == READAHEAD_MAX_BYTES && rand_plan.prefetch_bytes == 0;
    if !random_collapse_verified {
        return Err(IoQosError::SelftestFailed(String::from(
            "read-ahead ramp or random collapse failed",
        )));
    }

    // 4. Drain some inflight slots and verify anti-starvation aging promotes waiting background I/O
    // ahead of fresh InteractiveUiAndVr traffic once age >= starvation_age_us.
    for id in active_ids.drain(..4) {
        sched.complete(id, 30_000)?;
    }
    let ui_id = IoRequestId(next_id);
    sched.enqueue(IoRequest {
        id: ui_id,
        priority: IoPriorityClass::InteractiveUiAndVr,
        op: IoOpKind::Read,
        stream: StreamKey(5),
        lba: 50,
        blocks: 2,
        enqueue_us: 30_000,
    })?;
    let aged = sched
        .dispatch_next(30_000)
        .ok_or_else(|| IoQosError::SelftestFailed(String::from("aged dispatch failed")))?;
    if !aged.aged_promotion || aged.request.priority != IoPriorityClass::BackgroundMaintenance {
        return Err(IoQosError::SelftestFailed(String::from(
            "anti-starvation aging did not promote waiting background request",
        )));
    }
    active_ids.push(aged.request.id);
    while let Some(d) = sched.dispatch_next(30_100) {
        active_ids.push(d.request.id);
    }
    for id in active_ids {
        sched.complete(id, 30_500)?;
    }

    let tel = sched.telemetry();
    Ok(IoQosSelftestReport {
        reserved_slot_dispatches: tel.reserved_slot_dispatches,
        snapshot_p99_us: tel.tier_latency[0].p99_us,
        snapshot_p99_within_budget: tel.snapshot_p99_within_budget,
        aged_promotions: tel.aged_promotions,
        peak_readahead_bytes: peak_ra,
        random_collapse_verified,
        suppressed_prefetches: tel.suppressed_prefetches,
        codec_verified,
        leaked_inflight_slots: tel.total_inflight,
    })
}

fn push_u64_dec(out: &mut String, mut n: u64) {
    if n == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut pos = 20usize;
    while n > 0 {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn fmt_expected_wire_len(got: usize) -> String {
    let mut out = String::with_capacity(32);
    out.push_str("expected ");
    push_u64_dec(&mut out, IO_QOS_POLICY_WIRE_LEN as u64);
    out.push_str(" bytes, got ");
    push_u64_dec(&mut out, got as u64);
    out
}

fn fmt_unsupported_codec_version(version: u32) -> String {
    let mut out = String::with_capacity(36);
    out.push_str("unsupported codec version ");
    push_u64_dec(&mut out, u64::from(version));
    out
}
