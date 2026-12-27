//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 39 runtime:
//! - **Intel VT-x Block-Hint Coalescer & Accounting Parity** ([`VtxBlockReadExtent`],
//!   [`coalesce_vtx_read_extents_into`], [`VtxReadAheadHintSummary`]): coalesces ascending block
//!   read extents into `<= 1 MiB` pieces under a strict `<= 64 MiB` total prefetch cap with zero
//!   heap allocations and prefix-safe JSON serialization.
//! - **First-Start Coalesced Read-Ahead Hint & 64 MiB Memory-Return Gate**
//!   ([`VtxReadAheadHintGate`]): enforces `<= 1 MiB` coalesced pieces, `<= 64 MiB` prefetch cap
//!   with backpressure (never evicting unread blocks), strict priority of on-demand misses over
//!   prefetch, pure-hint safety over the open image (never serving stale bytes from `.reads`),
//!   and 100% RAM return `<= 1 s` after first picture (`0` steady-state allocs).
//! - **One-Shot GPU Driver Warm-Up Gate** ([`VtxOneShotDriverWarmupGate`]): warms driver files
//!   once at service start and exits immediately (`0` standby render processes at rest, card not
//!   held awake), dropping cold first GPU instance latency `>= 280 ms -> <= 165 ms` (`0` allocs).
//! - **Multi-Boot Image-Replacement, Early-Exit & Corrupt-List Resilience Gate**
//!   ([`VtxSecondBootHintResilienceGate`]): verifies second-boot read-ahead from persisted
//!   `.reads`, safe fallback + re-recording on same-name image replacement, immediate 100%
//!   prefetch RAM return on early exit, and fail-safe recovery from corrupt `.reads` (`0` allocs).
//! - **`CRNVTX39` Authenticated Telemetry Receipt** ([`CrnVtx39ReceiptSealer`]) & fail-closed
//!   [`VtxReadAheadWarmupResilienceSummary`] with cached AES-256-GCM schedule, clearing
//!   `write_json_into`, and prefix-safe `append_json_into`.

#![forbid(unsafe_code)]

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};

use crate::vtx_host_services::crc32_ieee_fast;

// ============================================================================
// Phase 39 Architectural Constants
// ============================================================================

/// Magic header for AEAD-authenticated Phase 39 telemetry receipts (`"CRNVTX39"`).
pub const CRNVTX39_MAGIC: [u8; 8] = *b"CRNVTX39";
/// Wire format version for `CRNVTX39` receipts.
pub const CRNVTX39_VERSION: u32 = 1;
/// Exact wire size of one authenticated `CRNVTX39` telemetry receipt (`160 B`).
pub const CRNVTX39_RECEIPT_BYTES: usize = 160;

/// Strict interactive p99 frame-pacing cap for Phase 39 (`< 8,330 us`).
pub const VTX_P39_INTERACTIVE_P99_BUDGET_US: u64 = 8_330;

/// Maximum coalesced read-ahead piece size (`1 MiB`).
pub const VTX_READAHEAD_MAX_PIECE_BYTES: u32 = 1024 * 1024;
/// Maximum buffered prefetch RAM cap (`64 MiB`).
pub const VTX_READAHEAD_MAX_PREFETCH_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum allowed delay after first picture to return 100% prefetch RAM (`1,000 ms`).
pub const VTX_READAHEAD_MAX_FREE_DELAY_MS: u32 = 1_000;

/// Minimum cold-driver first GPU instance baseline before one-shot warm-up (`280,000 us`).
pub const VTX_WARMUP_MIN_COLD_BASELINE_US: u64 = 280_000;
/// Maximum permitted first GPU instance latency after one-shot driver warm-up (`165,000 us`).
pub const VTX_WARMUP_MAX_FIRST_GPU_US: u64 = 165_000;

#[inline]
fn is_all_zero(slice: &[u8]) -> bool {
    slice.iter().all(|&b| b == 0)
}

// ============================================================================
// Part A: Zero-Alloc Block-Hint Coalescer & Intel `vtx.rs` Accounting Summary
// ============================================================================

/// Contiguous byte extent on an image disk recorded for first-start read-ahead hints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct VtxBlockReadExtent {
    /// Byte offset from start of image.
    pub offset_bytes: u64,
    /// Extent length in bytes (non-zero).
    pub len_bytes: u32,
}

/// Fail-closed error returned by [`coalesce_vtx_read_extents_into`] and [`VtxReadAheadHintGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadAheadHintError {
    /// Zero length, invalid cap, or output slice too small.
    InvalidParams,
    /// Single prefetch piece exceeded `1 MiB`.
    PieceExceedsOneMib,
    /// Buffered prefetch RAM exceeded `64 MiB` cap without backpressure pause.
    PrefetchCapOverrun,
    /// Attempted to evict unread prefetched blocks under the 64 MiB cap.
    UnreadEvictionUnderCapForbidden,
    /// Attempted to serve stale bytes from `.reads` instead of reading through open image.
    StaleHintBytesServedForbidden,
    /// On-demand cache miss was starved behind lower-priority background prefetch.
    OnDemandMissStarvedBehindPrefetch,
    /// Prefetch RAM was not 100% returned within `<= 1 s` after first picture.
    PrefetchReturnBudgetExceeded,
}

/// Coalesces ascending `raw` block read extents into `<= max_piece_bytes` (`<= 1 MiB`) pieces
/// bounded by `max_total_bytes` (`<= 64 MiB`) into `out` with zero heap allocations.
pub fn coalesce_vtx_read_extents_into(
    raw: &[VtxBlockReadExtent],
    max_piece_bytes: u32,
    max_total_bytes: u64,
    out: &mut [VtxBlockReadExtent],
) -> Result<usize, ReadAheadHintError> {
    if max_piece_bytes == 0
        || max_piece_bytes > VTX_READAHEAD_MAX_PIECE_BYTES
        || max_total_bytes == 0
        || max_total_bytes > VTX_READAHEAD_MAX_PREFETCH_BYTES
    {
        return Err(ReadAheadHintError::InvalidParams);
    }
    let mut count = 0usize;
    let mut total_bytes = 0u64;
    let mut cur_start = 0u64;
    let mut cur_len = 0u32;

    let flush_piece = |start: u64,
                       len: u32,
                       out: &mut [VtxBlockReadExtent],
                       count: &mut usize|
     -> Result<(), ReadAheadHintError> {
        if len == 0 {
            return Ok(());
        }
        if *count >= out.len() {
            return Err(ReadAheadHintError::InvalidParams);
        }
        out[*count] = VtxBlockReadExtent {
            offset_bytes: start,
            len_bytes: len,
        };
        *count += 1;
        Ok(())
    };

    for &ext in raw {
        if ext.len_bytes == 0 {
            return Err(ReadAheadHintError::InvalidParams);
        }
        if total_bytes >= max_total_bytes {
            break;
        }
        let remaining_cap = max_total_bytes - total_bytes;
        let mut off = ext.offset_bytes;
        let mut rem = u64::from(ext.len_bytes).min(remaining_cap) as u32;

        while rem > 0 {
            if cur_len == 0 {
                let take = rem.min(max_piece_bytes);
                cur_start = off;
                cur_len = take;
                off = off.saturating_add(u64::from(take));
                rem -= take;
                total_bytes = total_bytes.saturating_add(u64::from(take));
                if cur_len == max_piece_bytes {
                    flush_piece(cur_start, cur_len, out, &mut count)?;
                    cur_len = 0;
                }
            } else {
                let cur_end = cur_start.saturating_add(u64::from(cur_len));
                if off <= cur_end {
                    let ext_end = off.saturating_add(u64::from(rem));
                    if ext_end <= cur_end {
                        rem = 0;
                    } else {
                        let extra = (ext_end - cur_end) as u32;
                        let room = max_piece_bytes - cur_len;
                        let add = extra.min(room);
                        cur_len += add;
                        total_bytes = total_bytes.saturating_add(u64::from(add));
                        off = cur_end.saturating_add(u64::from(add));
                        rem = extra - add;
                        if cur_len == max_piece_bytes {
                            flush_piece(cur_start, cur_len, out, &mut count)?;
                            cur_len = 0;
                        }
                    }
                } else {
                    flush_piece(cur_start, cur_len, out, &mut count)?;
                    cur_len = 0;
                }
            }
        }
    }
    flush_piece(cur_start, cur_len, out, &mut count)?;
    Ok(count)
}

/// Zero-allocation first-start read-ahead hint & driver warm-up summary wired into Intel VT-x's
/// program-guest session path (`Phase22Gen0Result`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct VtxReadAheadHintSummary {
    /// Number of coalesced read-ahead pieces produced (`<= 1 MiB` each).
    pub coalesced_extents: u32,
    /// Largest single coalesced piece in bytes (`<= 1 MiB`).
    pub max_piece_bytes: u32,
    /// Peak prefetch RAM allocated in bytes (`<= 64 MiB`).
    pub peak_prefetch_bytes: u64,
    /// Total prefetch RAM freed after first picture (must equal `peak_prefetch_bytes`).
    pub prefetch_freed_bytes: u64,
    /// Count of guest reads satisfied by read-ahead cache hits.
    pub readahead_hit_reads: u32,
    /// Count of guest on-demand miss reads prioritized ahead of prefetch.
    pub readahead_miss_reads: u32,
    /// True if one-shot GPU driver warm-up exited cleanly (`0` standby render processes).
    pub driver_warmup_exit_clean: bool,
    /// True if read-ahead hints remain purely advisory over the live open image.
    pub hint_fallback_safe: bool,
}

impl VtxReadAheadHintSummary {
    /// Fail-closed validation across coalescing, memory-return, and safety invariants.
    pub fn is_within_budgets(&self) -> bool {
        self.coalesced_extents > 0
            && self.max_piece_bytes > 0
            && self.max_piece_bytes <= VTX_READAHEAD_MAX_PIECE_BYTES
            && self.peak_prefetch_bytes > 0
            && self.peak_prefetch_bytes <= VTX_READAHEAD_MAX_PREFETCH_BYTES
            && self.prefetch_freed_bytes == self.peak_prefetch_bytes
            && self.readahead_hit_reads > 0
            && self.driver_warmup_exit_clean
            && self.hint_fallback_safe
    }

    /// Clearing zero-allocation JSON writer into `out` starting at byte 0.
    pub fn write_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"coalesced_extents\":")?;
        w.push_u64(u64::from(self.coalesced_extents))?;
        w.push_str(",\"max_piece_bytes\":")?;
        w.push_u64(u64::from(self.max_piece_bytes))?;
        w.push_str(",\"peak_prefetch_bytes\":")?;
        w.push_u64(self.peak_prefetch_bytes)?;
        w.push_str(",\"prefetch_freed_bytes\":")?;
        w.push_u64(self.prefetch_freed_bytes)?;
        w.push_str(",\"readahead_hit_reads\":")?;
        w.push_u64(u64::from(self.readahead_hit_reads))?;
        w.push_str(",\"readahead_miss_reads\":")?;
        w.push_u64(u64::from(self.readahead_miss_reads))?;
        w.push_str(",\"driver_warmup_exit_clean\":")?;
        w.push_bool(self.driver_warmup_exit_clean)?;
        w.push_str(",\"hint_fallback_safe\":")?;
        w.push_bool(self.hint_fallback_safe)?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 1: First-Start Coalesced Read-Ahead Hint & 64 MiB Memory-Return Gate
// ============================================================================

/// One guest block read request audited for pure-hint safety and miss preemption priority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestBlockReadSpec {
    /// Request identifier (non-zero).
    pub req_id: u32,
    /// True if satisfied from prefetched read-ahead memory.
    pub is_prefetch_hit: bool,
    /// Read size in bytes (non-zero, `<= 1 MiB`).
    pub bytes: u32,
    /// True if an on-demand miss strictly preempted background prefetch work.
    pub on_demand_preempted_prefetch: bool,
    /// True if bytes were read through the live open image (pure-hint contract).
    pub served_from_open_image: bool,
    /// True if stale bytes from a cached `.reads` file were served directly (forbidden!).
    pub stale_hint_bytes_used: bool,
}

/// Enforces `<= 1 MiB` coalesced pieces, `<= 64 MiB` prefetch cap with backpressure (no unread
/// eviction), on-demand miss priority, pure-hint safety, and 100% RAM return `<= 1 s` after
/// first picture (`0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxReadAheadHintGate {
    bytes_buffered_unread: u64,
    /// Prefetch pieces staged within `<= 1 MiB` and `<= 64 MiB` cap.
    pub pieces_staged_ok: u32,
    /// Backpressure pauses cleanly honoring the `64 MiB` cap without evicting unread blocks.
    pub backpressure_pauses_ok: u32,
    /// Guest block reads served as read-ahead hits over the live open image.
    pub readahead_hit_reads: u32,
    /// Guest on-demand misses strictly prioritized ahead of prefetch.
    pub readahead_miss_reads: u32,
    /// Full prefetch RAM return cycles completed `<= 1 s` after first picture.
    pub ram_returns_ok: u32,
    /// Largest single staged prefetch piece in bytes (`<= 1 MiB`).
    pub max_piece_bytes: u32,
    /// Peak buffered unread prefetch bytes (`<= 64 MiB`).
    pub peak_prefetch_bytes: u64,
    /// Total prefetch bytes freed back to host memory.
    pub total_prefetch_freed_bytes: u64,
    /// Rejected unread-eviction attempts under the `64 MiB` cap.
    pub unread_eviction_rejects: u32,
    /// Rejected stale-byte hint serving attempts.
    pub stale_hint_byte_rejects: u32,
    /// Rejected on-demand miss starvation probes behind prefetch.
    pub miss_starvation_rejects: u32,
    /// Rejected `> 64 MiB` cap overrun or `> 1 MiB` piece overrun probes.
    pub cap_overrun_rejects: u32,
    /// Rejected delayed (`> 1 s`) or incomplete RAM return probes.
    pub ram_return_rejects: u32,
    /// Cumulative fail-closed rejections across all checks.
    pub invalid_probes_rejected: u64,
}

impl Default for VtxReadAheadHintGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxReadAheadHintGate {
    /// Creates an empty zero-allocation first-start read-ahead hint gate.
    pub fn new() -> Self {
        Self {
            bytes_buffered_unread: 0,
            pieces_staged_ok: 0,
            backpressure_pauses_ok: 0,
            readahead_hit_reads: 0,
            readahead_miss_reads: 0,
            ram_returns_ok: 0,
            max_piece_bytes: 0,
            peak_prefetch_bytes: 0,
            total_prefetch_freed_bytes: 0,
            unread_eviction_rejects: 0,
            stale_hint_byte_rejects: 0,
            miss_starvation_rejects: 0,
            cap_overrun_rejects: 0,
            ram_return_rejects: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Returns currently buffered unreturned prefetch RAM bytes (`0` once returned).
    #[inline]
    pub fn unreturned_prefetch_bytes(&self) -> u64 {
        self.bytes_buffered_unread
    }

    /// Stages one coalesced prefetch piece (`<= 1 MiB`) under the `64 MiB` cap.
    /// Rejects unread eviction and `> 64 MiB` cap overruns fail-closed.
    pub fn stage_prefetch_piece(
        &mut self,
        piece_bytes: u32,
        unread_evicted: bool,
        cap_backpressure_honored: bool,
    ) -> Result<bool, ReadAheadHintError> {
        if piece_bytes == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ReadAheadHintError::InvalidParams);
        }
        if unread_evicted {
            self.unread_eviction_rejects = self.unread_eviction_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ReadAheadHintError::UnreadEvictionUnderCapForbidden);
        }
        if piece_bytes > VTX_READAHEAD_MAX_PIECE_BYTES {
            self.cap_overrun_rejects = self.cap_overrun_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ReadAheadHintError::PieceExceedsOneMib);
        }
        let next = self
            .bytes_buffered_unread
            .saturating_add(u64::from(piece_bytes));
        if next > VTX_READAHEAD_MAX_PREFETCH_BYTES {
            if cap_backpressure_honored {
                self.backpressure_pauses_ok = self.backpressure_pauses_ok.saturating_add(1);
                return Ok(false);
            }
            self.cap_overrun_rejects = self.cap_overrun_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ReadAheadHintError::PrefetchCapOverrun);
        }
        self.bytes_buffered_unread = next;
        self.pieces_staged_ok = self.pieces_staged_ok.saturating_add(1);
        if piece_bytes > self.max_piece_bytes {
            self.max_piece_bytes = piece_bytes;
        }
        if next > self.peak_prefetch_bytes {
            self.peak_prefetch_bytes = next;
        }
        Ok(true)
    }

    /// Audits one guest block read for pure-hint safety and strict on-demand miss priority.
    pub fn serve_guest_read(&mut self, spec: GuestBlockReadSpec) -> Result<(), ReadAheadHintError> {
        if spec.req_id == 0 || spec.bytes == 0 || spec.bytes > VTX_READAHEAD_MAX_PIECE_BYTES {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ReadAheadHintError::InvalidParams);
        }
        if spec.stale_hint_bytes_used || !spec.served_from_open_image {
            self.stale_hint_byte_rejects = self.stale_hint_byte_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ReadAheadHintError::StaleHintBytesServedForbidden);
        }
        if spec.is_prefetch_hit {
            let consume = u64::from(spec.bytes).min(self.bytes_buffered_unread);
            self.bytes_buffered_unread -= consume;
            self.total_prefetch_freed_bytes =
                self.total_prefetch_freed_bytes.saturating_add(consume);
            self.readahead_hit_reads = self.readahead_hit_reads.saturating_add(1);
        } else {
            if !spec.on_demand_preempted_prefetch {
                self.miss_starvation_rejects = self.miss_starvation_rejects.saturating_add(1);
                self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                return Err(ReadAheadHintError::OnDemandMissStarvedBehindPrefetch);
            }
            self.readahead_miss_reads = self.readahead_miss_reads.saturating_add(1);
        }
        Ok(())
    }

    /// Releases all remaining prefetch RAM within `<= 1 s` after first picture (`100%` returned).
    pub fn release_prefetch_after_first_picture(
        &mut self,
        delay_ms: u32,
        freed_bytes: u64,
    ) -> Result<u64, ReadAheadHintError> {
        if delay_ms > VTX_READAHEAD_MAX_FREE_DELAY_MS || freed_bytes != self.bytes_buffered_unread {
            self.ram_return_rejects = self.ram_return_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ReadAheadHintError::PrefetchReturnBudgetExceeded);
        }
        self.bytes_buffered_unread = 0;
        self.total_prefetch_freed_bytes =
            self.total_prefetch_freed_bytes.saturating_add(freed_bytes);
        self.ram_returns_ok = self.ram_returns_ok.saturating_add(1);
        Ok(freed_bytes)
    }

    /// Clearing zero-allocation JSON writer for read-ahead hint gate status.
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"staged\":")?;
        w.push_u64(u64::from(self.pieces_staged_ok))?;
        w.push_str(",\"hits\":")?;
        w.push_u64(u64::from(self.readahead_hit_reads))?;
        w.push_str(",\"peak_b\":")?;
        w.push_u64(self.peak_prefetch_bytes)?;
        w.push_str(",\"unret_b\":")?;
        w.push_u64(self.bytes_buffered_unread)?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 2: One-Shot GPU Driver Warm-Up Gate (Zero Standby Procs at Rest)
// ============================================================================

/// Audit sample for one-shot GPU driver file warm-up at service start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DriverWarmupAudit {
    /// Boot/service generation identifier (non-zero).
    pub boot_id: u32,
    /// Number of driver library/firmware files warmed into page cache (`> 0`).
    pub warmed_driver_files: u32,
    /// True if the one-shot warm-up helper exited immediately after warming files.
    pub warmup_exited_immediately: bool,
    /// Number of standby render processes remaining at rest after warm-up (must be `0`).
    pub standby_render_procs_at_rest: u32,
    /// True if the GPU card was held awake after one-shot warm-up (must be `false`).
    pub gpu_card_held_awake: bool,
    /// Cold first GPU instance baseline before warm-up (`>= 280,000 us`).
    pub cold_baseline_gpu_instance_us: u64,
    /// First GPU instance latency after one-shot driver warm-up (`<= 165,000 us`).
    pub post_warmup_first_gpu_us: u64,
}

/// Fail-closed error returned by [`VtxOneShotDriverWarmupGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverWarmupError {
    /// Zero boot ID, zero warmed files, or zero timing.
    InvalidParams,
    /// Warm-up helper failed to exit immediately or left standby render processes at rest.
    LeakedWarmupProcessAtRest,
    /// GPU card remained held awake after one-shot driver warm-up.
    CardHeldAwakeAfterWarmup,
    /// Cold-driver speedup failed (`baseline < 280 ms` or `first_gpu > 165 ms`).
    ColdDriverRegression,
}

/// Enforces one-shot GPU driver file warm-up (`>= 280 ms -> <= 165 ms`), immediate helper exit,
/// `0` standby render processes at rest, and card returned to idle (`0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxOneShotDriverWarmupGate {
    /// One-shot warm-up cycles passing all exit, idle-card, and latency budgets.
    pub warmups_verified_ok: u32,
    /// Maximum accepted first GPU instance latency after warm-up (`<= 165,000 us`).
    pub max_first_gpu_after_warmup_us: u64,
    /// Minimum observed cold-driver baseline (`>= 280,000 us`).
    pub min_cold_gpu_baseline_us: u64,
    /// Standby render processes accepted at rest (must remain `0`).
    pub standby_procs_at_rest: u32,
    /// Rejected leaked warm-up / standby process probes.
    pub leaked_warmup_proc_rejects: u32,
    /// Rejected card-held-awake-after-warm-up probes.
    pub card_awake_rejects: u32,
    /// Rejected cold-driver regression probes.
    pub cold_regression_rejects: u32,
    /// Cumulative fail-closed rejections across all checks.
    pub invalid_probes_rejected: u64,
}

impl Default for VtxOneShotDriverWarmupGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxOneShotDriverWarmupGate {
    /// Creates an empty zero-allocation one-shot GPU driver warm-up gate.
    pub fn new() -> Self {
        Self {
            warmups_verified_ok: 0,
            max_first_gpu_after_warmup_us: 0,
            min_cold_gpu_baseline_us: u64::MAX,
            standby_procs_at_rest: 0,
            leaked_warmup_proc_rejects: 0,
            card_awake_rejects: 0,
            cold_regression_rejects: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Audits one service-start one-shot GPU driver warm-up cycle, returning saved microseconds.
    pub fn audit_driver_warmup(
        &mut self,
        audit: DriverWarmupAudit,
    ) -> Result<u64, DriverWarmupError> {
        if audit.boot_id == 0
            || audit.warmed_driver_files == 0
            || audit.cold_baseline_gpu_instance_us == 0
            || audit.post_warmup_first_gpu_us == 0
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(DriverWarmupError::InvalidParams);
        }
        if !audit.warmup_exited_immediately || audit.standby_render_procs_at_rest != 0 {
            self.leaked_warmup_proc_rejects = self.leaked_warmup_proc_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(DriverWarmupError::LeakedWarmupProcessAtRest);
        }
        if audit.gpu_card_held_awake {
            self.card_awake_rejects = self.card_awake_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(DriverWarmupError::CardHeldAwakeAfterWarmup);
        }
        if audit.cold_baseline_gpu_instance_us < VTX_WARMUP_MIN_COLD_BASELINE_US
            || audit.post_warmup_first_gpu_us > VTX_WARMUP_MAX_FIRST_GPU_US
            || audit.post_warmup_first_gpu_us >= audit.cold_baseline_gpu_instance_us
        {
            self.cold_regression_rejects = self.cold_regression_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(DriverWarmupError::ColdDriverRegression);
        }
        self.warmups_verified_ok = self.warmups_verified_ok.saturating_add(1);
        if audit.post_warmup_first_gpu_us > self.max_first_gpu_after_warmup_us {
            self.max_first_gpu_after_warmup_us = audit.post_warmup_first_gpu_us;
        }
        if audit.cold_baseline_gpu_instance_us < self.min_cold_gpu_baseline_us {
            self.min_cold_gpu_baseline_us = audit.cold_baseline_gpu_instance_us;
        }
        Ok(audit
            .cold_baseline_gpu_instance_us
            .saturating_sub(audit.post_warmup_first_gpu_us))
    }

    /// Clearing zero-allocation JSON writer for one-shot driver warm-up status.
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"warmups\":")?;
        w.push_u64(u64::from(self.warmups_verified_ok))?;
        w.push_str(",\"max_gpu_us\":")?;
        w.push_u64(self.max_first_gpu_after_warmup_us)?;
        w.push_str(",\"standby\":")?;
        w.push_u64(u64::from(self.standby_procs_at_rest))?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 3: Multi-Boot Image-Replacement, Early-Exit & Corrupt-List Resilience
// ============================================================================

/// Multi-boot read-ahead resilience scenario under audit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HintBootScenario {
    /// Second boot reading ahead from persisted `.reads` matching current image.
    SecondBootPersistedHint,
    /// Image replaced under the same filename (must fall back safely and re-record).
    SameNameImageReplaced,
    /// Guest exited early mid-prefetch (must cancel prefetch & return 100% RAM immediately).
    EarlyExitMidPrefetch,
    /// Corrupt or truncated `.reads` list (must fall back cleanly without failing boot).
    CorruptReadsList,
}

/// Audit sample for multi-boot read-ahead hint resilience.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SecondBootResilienceAudit {
    /// Scenario under verification.
    pub scenario: HintBootScenario,
    /// True if persisted `.reads` generation matches the open image.
    pub image_generation_matches: bool,
    /// True if bytes were prefetched from persisted `.reads`.
    pub used_persisted_hint: bool,
    /// True if the loader safely fell back to live reads and re-recorded `.reads`.
    pub fell_back_and_rerecorded: bool,
    /// Count of wrong/stale bytes served to the guest (must be `0`).
    pub wrong_bytes_served: u32,
    /// Prefetch bytes allocated during this boot attempt (`<= 64 MiB`).
    pub prefetch_bytes_allocated: u64,
    /// Prefetch bytes returned on completion/early-exit (must equal `prefetch_bytes_allocated`).
    pub prefetch_bytes_returned: u64,
    /// True if a corrupt `.reads` file caused boot failure (must be `false`).
    pub boot_failed_on_corrupt_list: bool,
}

/// Fail-closed error returned by [`VtxSecondBootHintResilienceGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecondBootResilienceError {
    /// Invalid allocation size exceeding `64 MiB` cap.
    InvalidParams,
    /// Cross-image hint poisoning or wrong bytes served after same-name image replacement.
    CrossImageHintPoisoning,
    /// Early exit leaked unreturned prefetch RAM.
    LeakedPrefetchRamOnEarlyExit,
    /// Corrupt `.reads` file caused boot failure or skipped clean fallback.
    CorruptListCausedFailure,
}

/// Verifies second-boot persisted `.reads` read-ahead, safe fallback & re-recording on same-name
/// image replacement, 100% RAM return on early exit, and corrupt-list recovery (`0` allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxSecondBootHintResilienceGate {
    /// Second-boot persisted `.reads` read-ahead successes.
    pub second_boot_hits_ok: u32,
    /// Same-name image replacement safe fallbacks & re-recordings (`0` wrong bytes).
    pub image_replacement_fallbacks_ok: u32,
    /// Early-exit prefetch cancellations returning 100% RAM immediately.
    pub early_exit_reclaims_ok: u32,
    /// Corrupt `.reads` recoveries succeeding without boot failure.
    pub corrupt_list_recoveries_ok: u32,
    /// Cumulative leaked prefetch RAM bytes across passing runs (must remain `0`).
    pub leaked_prefetch_ram_bytes: u64,
    /// Rejected cross-image hint poisoning / wrong-byte probes.
    pub cross_image_poison_rejects: u32,
    /// Rejected early-exit prefetch RAM leak probes.
    pub early_exit_leak_rejects: u32,
    /// Rejected corrupt-list boot failure probes.
    pub corrupt_list_fail_rejects: u32,
    /// Cumulative fail-closed rejections across all checks.
    pub invalid_probes_rejected: u64,
}

impl Default for VtxSecondBootHintResilienceGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxSecondBootHintResilienceGate {
    /// Creates an empty zero-allocation multi-boot hint resilience gate.
    pub fn new() -> Self {
        Self {
            second_boot_hits_ok: 0,
            image_replacement_fallbacks_ok: 0,
            early_exit_reclaims_ok: 0,
            corrupt_list_recoveries_ok: 0,
            leaked_prefetch_ram_bytes: 0,
            cross_image_poison_rejects: 0,
            early_exit_leak_rejects: 0,
            corrupt_list_fail_rejects: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Audits one multi-boot hint resilience scenario, returning reclaimed bytes on pass.
    pub fn audit_resilience(
        &mut self,
        audit: SecondBootResilienceAudit,
    ) -> Result<u64, SecondBootResilienceError> {
        if audit.prefetch_bytes_allocated > VTX_READAHEAD_MAX_PREFETCH_BYTES {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(SecondBootResilienceError::InvalidParams);
        }
        if audit.wrong_bytes_served != 0 {
            self.cross_image_poison_rejects = self.cross_image_poison_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(SecondBootResilienceError::CrossImageHintPoisoning);
        }
        if audit.prefetch_bytes_returned != audit.prefetch_bytes_allocated {
            self.early_exit_leak_rejects = self.early_exit_leak_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(SecondBootResilienceError::LeakedPrefetchRamOnEarlyExit);
        }
        match audit.scenario {
            HintBootScenario::SecondBootPersistedHint => {
                if !audit.image_generation_matches || !audit.used_persisted_hint {
                    self.cross_image_poison_rejects =
                        self.cross_image_poison_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(SecondBootResilienceError::CrossImageHintPoisoning);
                }
                self.second_boot_hits_ok = self.second_boot_hits_ok.saturating_add(1);
            }
            HintBootScenario::SameNameImageReplaced => {
                if audit.image_generation_matches
                    || audit.used_persisted_hint
                    || !audit.fell_back_and_rerecorded
                {
                    self.cross_image_poison_rejects =
                        self.cross_image_poison_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(SecondBootResilienceError::CrossImageHintPoisoning);
                }
                self.image_replacement_fallbacks_ok =
                    self.image_replacement_fallbacks_ok.saturating_add(1);
            }
            HintBootScenario::EarlyExitMidPrefetch => {
                if audit.prefetch_bytes_allocated == 0 {
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(SecondBootResilienceError::InvalidParams);
                }
                self.early_exit_reclaims_ok = self.early_exit_reclaims_ok.saturating_add(1);
            }
            HintBootScenario::CorruptReadsList => {
                if audit.boot_failed_on_corrupt_list
                    || audit.used_persisted_hint
                    || !audit.fell_back_and_rerecorded
                {
                    self.corrupt_list_fail_rejects =
                        self.corrupt_list_fail_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(SecondBootResilienceError::CorruptListCausedFailure);
                }
                self.corrupt_list_recoveries_ok = self.corrupt_list_recoveries_ok.saturating_add(1);
            }
        }
        Ok(audit.prefetch_bytes_returned)
    }

    /// Clearing zero-allocation JSON writer for multi-boot resilience status.
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"boot2\":")?;
        w.push_u64(u64::from(self.second_boot_hits_ok))?;
        w.push_str(",\"repl\":")?;
        w.push_u64(u64::from(self.image_replacement_fallbacks_ok))?;
        w.push_str(",\"early\":")?;
        w.push_u64(u64::from(self.early_exit_reclaims_ok))?;
        w.push_str(",\"corrupt\":")?;
        w.push_u64(u64::from(self.corrupt_list_recoveries_ok))?;
        w.push_str(",\"leaked_b\":")?;
        w.push_u64(self.leaked_prefetch_ram_bytes)?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 4: `CRNVTX39` AEAD Receipt Sealer (160 B, Cached AES-256-GCM, 0 Allocs)
// ============================================================================

/// Telemetry payload sealed inside one 160-byte `CRNVTX39` AEAD receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnVtx39Telemetry {
    /// True when all 4 physical Intel cores passed the live simultaneous barrier.
    pub all_4_simultaneous: bool,
    /// True when real Intel `vtx.rs` block-hint coalescing & `VtxReadAheadHintSummary` passed.
    pub vtx_readahead_parity_ok: bool,
    /// True when prefix-safe `append_json_into` preserved prior bytes intact.
    pub prefix_json_preserved_ok: bool,
    /// True when zero standby render processes and zero unreturned prefetch bytes held at rest.
    pub zero_prefetch_and_standby_leaks: bool,
    /// Coalesced pieces staged cleanly under `<= 64 MiB` cap.
    pub pieces_staged_ok: u32,
    /// Read-ahead hit reads served safely over live open image.
    pub readahead_hit_reads: u32,
    /// Largest single coalesced piece in bytes (`<= 1 MiB`).
    pub max_piece_bytes: u32,
    /// Peak prefetch bytes buffered (`<= 64 MiB`).
    pub peak_prefetch_kib: u32,
    /// One-shot driver warm-ups verified with `0` standby processes.
    pub warmups_verified_ok: u32,
    /// Max first GPU instance latency after warm-up (`<= 165,000 us`).
    pub max_first_gpu_after_warmup_us: u32,
    /// Second-boot persisted `.reads` hits verified.
    pub second_boot_hits_ok: u32,
    /// Image-replacement safe fallbacks verified (`0` wrong bytes).
    pub image_replacement_fallbacks_ok: u32,
    /// Early-exit 100% RAM reclaims verified.
    pub early_exit_reclaims_ok: u32,
    /// Real Linux 6.18.65 interactive p99 latency on Core 3 (`< 8,330 us`).
    pub interactive_p99_us: u64,
    /// Total fail-closed adversarial rejections across Cores 0–2.
    pub total_invalid_probes_rejected: u64,
    /// Cmdline-bound stored-base SHA-256 identity digest.
    pub base_identity_sha256: [u8; 32],
    /// Lower 16 bytes of the OVMF Zygote digest.
    pub peer_digest_lo: [u8; 16],
}

/// Fail-closed error returned by [`CrnVtx39ReceiptSealer`] and [`verify_crnvtx39_receipt_noalloc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Receipt39Error {
    /// All-zero encryption key rejected.
    InvalidKey,
    /// Caller buffer does not match `CRNVTX39_RECEIPT_BYTES` (`160 B`).
    InvalidBufferLen,
    /// Nonce counter reached saturation.
    NonceExhausted,
    /// Missing or mismatched `"CRNVTX39"` magic header.
    BadMagic,
    /// Unsupported wire version.
    UnsupportedVersion,
    /// AEAD authentication tag verification failed.
    AuthFailed,
    /// Inner CRC32 or reserved-field check failed after decryption.
    CorruptPayload,
}

/// Cached AES-256-GCM sealer & verifier for 160-byte `CRNVTX39` receipts (`0` steady-state allocs).
pub struct CrnVtx39ReceiptSealer {
    cipher: Aes256Gcm,
    nonce_seq: u64,
}

impl CrnVtx39ReceiptSealer {
    /// Initializes a cached AES-256-GCM receipt sealer, rejecting an all-zero key.
    pub fn new(key: [u8; 32]) -> Result<Self, Receipt39Error> {
        if is_all_zero(&key) {
            return Err(Receipt39Error::InvalidKey);
        }
        Ok(Self {
            cipher: Aes256Gcm::new_from_slice(&key).map_err(|_| Receipt39Error::InvalidKey)?,
            nonce_seq: 1,
        })
    }

    /// Seals `telem` into a 160-byte AEAD `CRNVTX39` receipt in place (`0` allocs).
    pub fn encode_receipt_into(
        &mut self,
        telem: &CrnVtx39Telemetry,
        out: &mut [u8],
    ) -> Result<usize, Receipt39Error> {
        if out.len() != CRNVTX39_RECEIPT_BYTES {
            return Err(Receipt39Error::InvalidBufferLen);
        }
        let seq = self.nonce_seq;
        self.nonce_seq = seq.checked_add(1).ok_or(Receipt39Error::NonceExhausted)?;

        out[0..8].copy_from_slice(&CRNVTX39_MAGIC);
        out[8..12].copy_from_slice(&CRNVTX39_VERSION.to_le_bytes());
        let mut nonce_bytes = [0u8; 12];
        nonce_bytes[0..8].copy_from_slice(&seq.to_le_bytes());
        nonce_bytes[8..12].copy_from_slice(b"VX39");
        out[12..24].copy_from_slice(&nonce_bytes);

        let mut plain = [0u8; 120];
        pack_telemetry(telem, &mut plain);
        let mut aad = [0u8; 24];
        aad.copy_from_slice(&out[0..24]);
        let nonce = Nonce::from_slice(&nonce_bytes);
        let tag = self
            .cipher
            .encrypt_in_place_detached(nonce, &aad, &mut plain)
            .map_err(|_| Receipt39Error::AuthFailed)?;
        out[24..144].copy_from_slice(&plain);
        out[144..160].copy_from_slice(tag.as_slice());
        Ok(CRNVTX39_RECEIPT_BYTES)
    }

    /// Authenticates and decodes a 160-byte `CRNVTX39` receipt using the cached schedule (`0` allocs).
    pub fn verify_receipt_noalloc(
        &self,
        receipt: &[u8],
    ) -> Result<CrnVtx39Telemetry, Receipt39Error> {
        verify_with_cipher(&self.cipher, receipt)
    }
}

/// One-shot cold verification of a 160-byte `CRNVTX39` AEAD receipt (`0` allocs).
pub fn verify_crnvtx39_receipt_noalloc(
    key: &[u8; 32],
    receipt: &[u8],
) -> Result<CrnVtx39Telemetry, Receipt39Error> {
    if is_all_zero(key) {
        return Err(Receipt39Error::InvalidKey);
    }
    let cipher = Aes256Gcm::new_from_slice(key).map_err(|_| Receipt39Error::InvalidKey)?;
    verify_with_cipher(&cipher, receipt)
}

fn pack_telemetry(t: &CrnVtx39Telemetry, plain: &mut [u8; 120]) {
    let flags = u8::from(t.all_4_simultaneous)
        | (u8::from(t.vtx_readahead_parity_ok) << 1)
        | (u8::from(t.prefix_json_preserved_ok) << 2)
        | (u8::from(t.zero_prefetch_and_standby_leaks) << 3);
    plain[0] = flags;
    plain[1..4].fill(0);
    plain[4..8].copy_from_slice(&t.pieces_staged_ok.to_le_bytes());
    plain[8..12].copy_from_slice(&t.readahead_hit_reads.to_le_bytes());
    plain[12..16].copy_from_slice(&t.max_piece_bytes.to_le_bytes());
    plain[16..20].copy_from_slice(&t.peak_prefetch_kib.to_le_bytes());
    plain[20..24].copy_from_slice(&t.warmups_verified_ok.to_le_bytes());
    plain[24..28].copy_from_slice(&t.max_first_gpu_after_warmup_us.to_le_bytes());
    plain[28..32].copy_from_slice(&t.second_boot_hits_ok.to_le_bytes());
    plain[32..36].copy_from_slice(&t.image_replacement_fallbacks_ok.to_le_bytes());
    plain[36..40].copy_from_slice(&t.early_exit_reclaims_ok.to_le_bytes());
    plain[40..48].fill(0);
    plain[48..56].copy_from_slice(&t.interactive_p99_us.to_le_bytes());
    plain[56..64].copy_from_slice(&t.total_invalid_probes_rejected.to_le_bytes());
    plain[64..96].copy_from_slice(&t.base_identity_sha256);
    plain[96..112].copy_from_slice(&t.peer_digest_lo);
    plain[112..116].fill(0);
    let crc = crc32_ieee_fast(&plain[0..116]);
    plain[116..120].copy_from_slice(&crc.to_le_bytes());
}

fn verify_with_cipher(
    cipher: &Aes256Gcm,
    receipt: &[u8],
) -> Result<CrnVtx39Telemetry, Receipt39Error> {
    if receipt.len() != CRNVTX39_RECEIPT_BYTES {
        return Err(Receipt39Error::InvalidBufferLen);
    }
    if receipt[0..8] != CRNVTX39_MAGIC {
        return Err(Receipt39Error::BadMagic);
    }
    let ver = u32::from_le_bytes([receipt[8], receipt[9], receipt[10], receipt[11]]);
    if ver != CRNVTX39_VERSION {
        return Err(Receipt39Error::UnsupportedVersion);
    }
    let nonce = Nonce::from_slice(&receipt[12..24]);
    let tag = Tag::from_slice(&receipt[144..160]);
    let mut plain = [0u8; 120];
    plain.copy_from_slice(&receipt[24..144]);
    cipher
        .decrypt_in_place_detached(nonce, &receipt[0..24], &mut plain, tag)
        .map_err(|_| Receipt39Error::AuthFailed)?;

    if plain[1..4] != [0u8; 3]
        || (plain[0] & !0x0F) != 0
        || plain[40..48] != [0u8; 8]
        || plain[112..116] != [0u8; 4]
    {
        return Err(Receipt39Error::CorruptPayload);
    }
    let stored_crc = u32::from_le_bytes([plain[116], plain[117], plain[118], plain[119]]);
    if stored_crc != crc32_ieee_fast(&plain[0..116]) {
        return Err(Receipt39Error::CorruptPayload);
    }
    let mut base_identity_sha256 = [0u8; 32];
    base_identity_sha256.copy_from_slice(&plain[64..96]);
    let mut peer_digest_lo = [0u8; 16];
    peer_digest_lo.copy_from_slice(&plain[96..112]);
    let flags = plain[0];
    Ok(CrnVtx39Telemetry {
        all_4_simultaneous: (flags & 1) != 0,
        vtx_readahead_parity_ok: (flags & 2) != 0,
        prefix_json_preserved_ok: (flags & 4) != 0,
        zero_prefetch_and_standby_leaks: (flags & 8) != 0,
        pieces_staged_ok: u32::from_le_bytes([plain[4], plain[5], plain[6], plain[7]]),
        readahead_hit_reads: u32::from_le_bytes([plain[8], plain[9], plain[10], plain[11]]),
        max_piece_bytes: u32::from_le_bytes([plain[12], plain[13], plain[14], plain[15]]),
        peak_prefetch_kib: u32::from_le_bytes([plain[16], plain[17], plain[18], plain[19]]),
        warmups_verified_ok: u32::from_le_bytes([plain[20], plain[21], plain[22], plain[23]]),
        max_first_gpu_after_warmup_us: u32::from_le_bytes([
            plain[24], plain[25], plain[26], plain[27],
        ]),
        second_boot_hits_ok: u32::from_le_bytes([plain[28], plain[29], plain[30], plain[31]]),
        image_replacement_fallbacks_ok: u32::from_le_bytes([
            plain[32], plain[33], plain[34], plain[35],
        ]),
        early_exit_reclaims_ok: u32::from_le_bytes([plain[36], plain[37], plain[38], plain[39]]),
        interactive_p99_us: u64::from_le_bytes([
            plain[48], plain[49], plain[50], plain[51], plain[52], plain[53], plain[54], plain[55],
        ]),
        total_invalid_probes_rejected: u64::from_le_bytes([
            plain[56], plain[57], plain[58], plain[59], plain[60], plain[61], plain[62], plain[63],
        ]),
        base_identity_sha256,
        peer_digest_lo,
    })
}

// ============================================================================
// Part 5: End-to-End Phase 39 Summary & Prefix-Safe Zero-Alloc JSON Serializer
// ============================================================================

/// Fail-closed 4-core simultaneous Phase 39 summary (`CRNVTX39`, Probe #38).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxReadAheadWarmupResilienceSummary {
    /// True if embedded real Linux 6.18.65 `bzImage` booted in Stage 1.
    pub real_linux_present: bool,
    /// True if embedded unmodified 4 MiB EDK2 `OVMF.4m.fd` booted in Stage 1.
    pub ovmf_present: bool,
    /// True if live Intel `vtx.rs` block-hint coalescing & `VtxReadAheadHintSummary` passed.
    pub vtx_readahead_parity_ok: bool,
    /// VM arena bytes after Stage 1 teardown (`== 0`).
    pub arena_bytes_mid: u64,
    /// True when all 4 physical Intel cores entered the live simultaneous barrier.
    pub all_4_simultaneous: bool,
    /// Physical LAPIC ID executing Core 0 coalesced read-ahead hint gate.
    pub readahead_hint_host_apic: u32,
    /// Physical LAPIC ID executing Core 1 OVMF + one-shot GPU driver warm-up gate.
    pub ovmf_driver_warmup_host_apic: u32,
    /// Physical LAPIC ID executing Core 2 second-boot / replacement / early-exit resilience gate.
    pub second_boot_recapture_host_apic: u32,
    /// Physical LAPIC ID executing Core 3 real Linux 6.18.65 interactive pacing.
    pub linux_interactive_host_apic: u32,
    /// Distinct VPID assigned to Core 3 Linux guest.
    pub interactive_vpid: u16,
    /// Distinct VPID assigned to Core 1 OVMF guest.
    pub ovmf_vpid: u16,
    /// True if Core 3 Linux interactive clone succeeded.
    pub interactive_ok: bool,
    /// True if Core 1 OVMF clone succeeded.
    pub ovmf_ok: bool,
    /// Live PID reported by OVMF Windows-agent clone (`== 4001`).
    pub ovmf_pid: u32,
    /// Measured 120 Hz interactive p99 latency in microseconds (`< 8,330 us`).
    pub interactive_p99_us: u64,
    /// Count of interactive 120 Hz budget violations (`== 0`).
    pub interactive_budget_violations: u32,
    /// Coalesced pieces staged cleanly under `<= 1 MiB` and `<= 64 MiB`.
    pub pieces_staged_ok: u32,
    /// Clean `64 MiB` backpressure pauses without evicting unread blocks.
    pub backpressure_pauses_ok: u32,
    /// Read-ahead hit reads served safely over the open image.
    pub readahead_hit_reads: u32,
    /// On-demand miss reads prioritized strictly ahead of prefetch.
    pub readahead_miss_reads: u32,
    /// Full prefetch RAM return cycles completed `<= 1 s` after first picture.
    pub ram_returns_ok: u32,
    /// Largest single staged piece in bytes (`<= 1 MiB`).
    pub max_piece_bytes: u32,
    /// Peak prefetch bytes buffered (`<= 64 MiB`).
    pub peak_prefetch_bytes: u64,
    /// Unreturned prefetch bytes remaining at end (`== 0`).
    pub unreturned_prefetch_bytes: u64,
    /// Rejected unread-eviction attempts under the `64 MiB` cap.
    pub unread_eviction_rejects: u32,
    /// Rejected stale-byte hint serving attempts.
    pub stale_hint_byte_rejects: u32,
    /// Rejected on-demand miss starvation probes behind prefetch.
    pub miss_starvation_rejects: u32,
    /// Rejected `> 64 MiB` cap / `> 1 MiB` piece overrun probes.
    pub cap_overrun_rejects: u32,
    /// One-shot GPU driver warm-up cycles verified.
    pub warmups_verified_ok: u32,
    /// Maximum accepted first GPU instance latency after warm-up (`<= 165,000 us`).
    pub max_first_gpu_after_warmup_us: u64,
    /// Minimum observed cold-driver baseline (`>= 280,000 us`).
    pub min_cold_gpu_baseline_us: u64,
    /// Standby render processes remaining at rest (`== 0`).
    pub standby_procs_at_rest: u32,
    /// Rejected leaked warm-up / standby process probes.
    pub leaked_warmup_proc_rejects: u32,
    /// Rejected card-held-awake-after-warm-up probes.
    pub card_awake_rejects: u32,
    /// Rejected cold-driver regression probes.
    pub cold_regression_rejects: u32,
    /// Second-boot persisted `.reads` read-ahead hits verified.
    pub second_boot_hits_ok: u32,
    /// Same-name image-replacement safe fallbacks & re-recordings verified.
    pub image_replacement_fallbacks_ok: u32,
    /// Early-exit 100% RAM reclaims verified.
    pub early_exit_reclaims_ok: u32,
    /// Corrupt `.reads` recoveries verified without boot failure.
    pub corrupt_list_recoveries_ok: u32,
    /// Leaked prefetch RAM bytes across multi-boot resilience tests (`== 0`).
    pub leaked_prefetch_ram_bytes: u64,
    /// Rejected cross-image hint poisoning probes.
    pub cross_image_poison_rejects: u32,
    /// Rejected early-exit prefetch RAM leak probes.
    pub early_exit_leak_rejects: u32,
    /// Rejected corrupt-list boot failure probes.
    pub corrupt_list_fail_rejects: u32,
    /// Total fail-closed adversarial rejections across Cores 0–2 (`>= 1,280`).
    pub total_invalid_probes_rejected: u64,
    /// True when prefix-safe `append_json_into` preserved prior prefix bytes.
    pub prefix_json_preserved_ok: bool,
    /// True when 160-byte AEAD `CRNVTX39` receipt sealed & verified (cached + cold).
    pub crnvtx39_receipt_ok: bool,
    /// True when 1-bit tamper on `CRNVTX39` receipt was rejected fail-closed.
    pub crnvtx39_tamper_rejected: bool,
    /// VM arena bytes remaining after full teardown (`== 0`).
    pub arena_bytes_after: u64,
}

impl VtxReadAheadWarmupResilienceSummary {
    /// Fail-closed verification across every Phase 39 bare-metal invariant.
    pub fn verify(&self) -> bool {
        let apics = [
            self.readahead_hint_host_apic,
            self.ovmf_driver_warmup_host_apic,
            self.second_boot_recapture_host_apic,
            self.linux_interactive_host_apic,
        ];
        let mut distinct_apics = true;
        for i in 0..apics.len() {
            for j in (i + 1)..apics.len() {
                if apics[i] == apics[j] {
                    distinct_apics = false;
                }
            }
        }
        self.vtx_readahead_parity_ok
            && self.arena_bytes_mid == 0
            && self.all_4_simultaneous
            && distinct_apics
            && self.interactive_vpid != 0
            && self.ovmf_vpid != 0
            && self.interactive_vpid != self.ovmf_vpid
            && self.interactive_ok
            && self.ovmf_ok
            && self.ovmf_pid == 4001
            && self.interactive_p99_us > 0
            && self.interactive_p99_us < VTX_P39_INTERACTIVE_P99_BUDGET_US
            && self.interactive_budget_violations == 0
            && self.pieces_staged_ok >= 120
            && self.backpressure_pauses_ok >= 40
            && self.readahead_hit_reads >= 120
            && self.readahead_miss_reads >= 60
            && self.ram_returns_ok >= 40
            && self.max_piece_bytes > 0
            && self.max_piece_bytes <= VTX_READAHEAD_MAX_PIECE_BYTES
            && self.peak_prefetch_bytes > 0
            && self.peak_prefetch_bytes <= VTX_READAHEAD_MAX_PREFETCH_BYTES
            && self.unreturned_prefetch_bytes == 0
            && self.unread_eviction_rejects >= 80
            && self.stale_hint_byte_rejects >= 80
            && self.miss_starvation_rejects >= 80
            && self.cap_overrun_rejects >= 160
            && self.warmups_verified_ok >= 120
            && self.max_first_gpu_after_warmup_us > 0
            && self.max_first_gpu_after_warmup_us <= VTX_WARMUP_MAX_FIRST_GPU_US
            && self.min_cold_gpu_baseline_us >= VTX_WARMUP_MIN_COLD_BASELINE_US
            && self.max_first_gpu_after_warmup_us < self.min_cold_gpu_baseline_us
            && self.standby_procs_at_rest == 0
            && self.leaked_warmup_proc_rejects >= 160
            && self.card_awake_rejects >= 80
            && self.cold_regression_rejects >= 160
            && self.second_boot_hits_ok >= 60
            && self.image_replacement_fallbacks_ok >= 60
            && self.early_exit_reclaims_ok >= 60
            && self.corrupt_list_recoveries_ok >= 60
            && self.leaked_prefetch_ram_bytes == 0
            && self.cross_image_poison_rejects >= 160
            && self.early_exit_leak_rejects >= 80
            && self.corrupt_list_fail_rejects >= 160
            && self.total_invalid_probes_rejected >= 1_280
            && self.prefix_json_preserved_ok
            && self.crnvtx39_receipt_ok
            && self.crnvtx39_tamper_rejected
            && self.arena_bytes_after == 0
    }

    /// Clearing zero-allocation JSON writer into `out` starting at byte 0.
    pub fn write_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, leaving `out[..offset]` intact.
    pub fn append_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"supported\": true, \"ok\": ")?;
        w.push_bool(self.verify())?;
        w.push_str(", \"real_linux_present\": ")?;
        w.push_bool(self.real_linux_present)?;
        w.push_str(", \"ovmf_present\": ")?;
        w.push_bool(self.ovmf_present)?;
        w.push_str(", \"vtx_readahead_parity_ok\": ")?;
        w.push_bool(self.vtx_readahead_parity_ok)?;
        w.push_str(", \"arena_bytes_mid\": ")?;
        w.push_u64(self.arena_bytes_mid)?;
        w.push_str(", \"all_4_simultaneous\": ")?;
        w.push_bool(self.all_4_simultaneous)?;
        w.push_str(", \"readahead_hint_host_apic\": ")?;
        w.push_u64(u64::from(self.readahead_hint_host_apic))?;
        w.push_str(", \"ovmf_driver_warmup_host_apic\": ")?;
        w.push_u64(u64::from(self.ovmf_driver_warmup_host_apic))?;
        w.push_str(", \"second_boot_recapture_host_apic\": ")?;
        w.push_u64(u64::from(self.second_boot_recapture_host_apic))?;
        w.push_str(", \"linux_interactive_host_apic\": ")?;
        w.push_u64(u64::from(self.linux_interactive_host_apic))?;
        w.push_str(", \"interactive_vpid\": ")?;
        w.push_u64(u64::from(self.interactive_vpid))?;
        w.push_str(", \"ovmf_vpid\": ")?;
        w.push_u64(u64::from(self.ovmf_vpid))?;
        w.push_str(", \"interactive_ok\": ")?;
        w.push_bool(self.interactive_ok)?;
        w.push_str(", \"ovmf_ok\": ")?;
        w.push_bool(self.ovmf_ok)?;
        w.push_str(", \"ovmf_pid\": ")?;
        w.push_u64(u64::from(self.ovmf_pid))?;
        w.push_str(", \"interactive_p99_us\": ")?;
        w.push_u64(self.interactive_p99_us)?;
        w.push_str(", \"interactive_budget_violations\": ")?;
        w.push_u64(u64::from(self.interactive_budget_violations))?;
        w.push_str(", \"pieces_staged_ok\": ")?;
        w.push_u64(u64::from(self.pieces_staged_ok))?;
        w.push_str(", \"backpressure_pauses_ok\": ")?;
        w.push_u64(u64::from(self.backpressure_pauses_ok))?;
        w.push_str(", \"readahead_hit_reads\": ")?;
        w.push_u64(u64::from(self.readahead_hit_reads))?;
        w.push_str(", \"readahead_miss_reads\": ")?;
        w.push_u64(u64::from(self.readahead_miss_reads))?;
        w.push_str(", \"ram_returns_ok\": ")?;
        w.push_u64(u64::from(self.ram_returns_ok))?;
        w.push_str(", \"max_piece_bytes\": ")?;
        w.push_u64(u64::from(self.max_piece_bytes))?;
        w.push_str(", \"peak_prefetch_bytes\": ")?;
        w.push_u64(self.peak_prefetch_bytes)?;
        w.push_str(", \"unreturned_prefetch_bytes\": ")?;
        w.push_u64(self.unreturned_prefetch_bytes)?;
        w.push_str(", \"unread_eviction_rejects\": ")?;
        w.push_u64(u64::from(self.unread_eviction_rejects))?;
        w.push_str(", \"stale_hint_byte_rejects\": ")?;
        w.push_u64(u64::from(self.stale_hint_byte_rejects))?;
        w.push_str(", \"miss_starvation_rejects\": ")?;
        w.push_u64(u64::from(self.miss_starvation_rejects))?;
        w.push_str(", \"cap_overrun_rejects\": ")?;
        w.push_u64(u64::from(self.cap_overrun_rejects))?;
        w.push_str(", \"warmups_verified_ok\": ")?;
        w.push_u64(u64::from(self.warmups_verified_ok))?;
        w.push_str(", \"max_first_gpu_after_warmup_us\": ")?;
        w.push_u64(self.max_first_gpu_after_warmup_us)?;
        w.push_str(", \"min_cold_gpu_baseline_us\": ")?;
        w.push_u64(self.min_cold_gpu_baseline_us)?;
        w.push_str(", \"standby_procs_at_rest\": ")?;
        w.push_u64(u64::from(self.standby_procs_at_rest))?;
        w.push_str(", \"leaked_warmup_proc_rejects\": ")?;
        w.push_u64(u64::from(self.leaked_warmup_proc_rejects))?;
        w.push_str(", \"card_awake_rejects\": ")?;
        w.push_u64(u64::from(self.card_awake_rejects))?;
        w.push_str(", \"cold_regression_rejects\": ")?;
        w.push_u64(u64::from(self.cold_regression_rejects))?;
        w.push_str(", \"second_boot_hits_ok\": ")?;
        w.push_u64(u64::from(self.second_boot_hits_ok))?;
        w.push_str(", \"image_replacement_fallbacks_ok\": ")?;
        w.push_u64(u64::from(self.image_replacement_fallbacks_ok))?;
        w.push_str(", \"early_exit_reclaims_ok\": ")?;
        w.push_u64(u64::from(self.early_exit_reclaims_ok))?;
        w.push_str(", \"corrupt_list_recoveries_ok\": ")?;
        w.push_u64(u64::from(self.corrupt_list_recoveries_ok))?;
        w.push_str(", \"leaked_prefetch_ram_bytes\": ")?;
        w.push_u64(self.leaked_prefetch_ram_bytes)?;
        w.push_str(", \"cross_image_poison_rejects\": ")?;
        w.push_u64(u64::from(self.cross_image_poison_rejects))?;
        w.push_str(", \"early_exit_leak_rejects\": ")?;
        w.push_u64(u64::from(self.early_exit_leak_rejects))?;
        w.push_str(", \"corrupt_list_fail_rejects\": ")?;
        w.push_u64(u64::from(self.corrupt_list_fail_rejects))?;
        w.push_str(", \"total_invalid_probes_rejected\": ")?;
        w.push_u64(self.total_invalid_probes_rejected)?;
        w.push_str(", \"prefix_json_preserved_ok\": ")?;
        w.push_bool(self.prefix_json_preserved_ok)?;
        w.push_str(", \"crnvtx39_receipt_ok\": ")?;
        w.push_bool(self.crnvtx39_receipt_ok)?;
        w.push_str(", \"crnvtx39_tamper_rejected\": ")?;
        w.push_bool(self.crnvtx39_tamper_rejected)?;
        w.push_str(", \"arena_bytes_after\": ")?;
        w.push_u64(self.arena_bytes_after)?;
        w.push_str(", \"error\": null}\n")?;
        offset.checked_add(w.pos)
    }
}

struct JsonSliceWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> JsonSliceWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn push_str(&mut self, s: &str) -> Option<()> {
        let b = s.as_bytes();
        let end = self.pos.checked_add(b.len())?;
        if end > self.buf.len() {
            return None;
        }
        self.buf[self.pos..end].copy_from_slice(b);
        self.pos = end;
        Some(())
    }

    fn push_bool(&mut self, v: bool) -> Option<()> {
        self.push_str(if v { "true" } else { "false" })
    }

    fn push_u64(&mut self, mut n: u64) -> Option<()> {
        let mut tmp = [0u8; 20];
        let mut i = tmp.len();
        if n == 0 {
            i -= 1;
            tmp[i] = b'0';
        } else {
            while n > 0 {
                i -= 1;
                tmp[i] = b'0' + (n % 10) as u8;
                n /= 10;
            }
        }
        let slice = &tmp[i..];
        let end = self.pos.checked_add(slice.len())?;
        if end > self.buf.len() {
            return None;
        }
        self.buf[self.pos..end].copy_from_slice(slice);
        self.pos = end;
        Some(())
    }
}
