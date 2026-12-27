#![forbid(unsafe_code)]
//! Pure-safe, `#![no_std]`, zero-allocation hot-path helpers shared by CranOS bare-metal
//! submodules: `vm_snapshot_store/{load,pack,grow,wipe,closed,system}`,
//! `svm_mmio/{device,render_queue}`, `blk_channel`, `guest_room`, `startup`, `serial`,
//! `screen_share_portal`, `private_volume`, and `svm_uefi/stored/disk`.

use alloc::string::String;
use alloc::vec::Vec;
use sha2::{Digest, Sha256};

use crate::openai_sse::{push_json_escape_strict, push_u64_dec};
use crate::screen_share_portal::ScreenShareSelftestReport;

// ============================================================================
// Screen-Share Portal JSON Streamer (`screen_share_portal.rs`)
// ============================================================================

/// Read-only view of live kernel screen-share portal policy & diagnostics used to stream
/// exact `serde_json`-compatible compact JSON without intermediate `Value` tree allocations.
#[derive(Clone, Copy, Debug)]
pub struct ScreenSharePolicyJsonView<'a> {
    /// Total number of status queries served.
    pub queries: u64,
    /// Policy configuration generation counter.
    pub generation: u64,
    /// Screen-share codec protocol version (`SHARE_POLICY_VERSION`).
    pub share_policy_version: u32,
    /// Whether the portal is globally enabled.
    pub portal_enabled: bool,
    /// Whether container monitor shares are permitted.
    pub allow_container_monitor_share: bool,
    /// Whether sensitive windows are automatically masked.
    pub redact_sensitive_windows: bool,
    /// Whether lock screen unconditionally blacks out active shares.
    pub blackout_on_lock_screen: bool,
    /// Maximum frame rate cap for shared captures.
    pub max_share_fps: u16,
    /// Maximum grant TTL in seconds.
    pub max_session_ttl_secs: u32,
    /// Maximum concurrent grants allowed per requester.
    pub max_grants_per_requester: u8,
    /// Total grant table capacity (`MAX_SHARE_GRANTS`).
    pub grant_table_capacity: usize,
    /// Whether the CranOS lock screen is currently active.
    pub lock_screen_active: bool,
    /// Whether VR streaming is currently active.
    pub vr_streaming_active: bool,
    /// Most recent self-test report if executed.
    pub last_selftest: Option<&'a ScreenShareSelftestReport>,
}

#[inline]
fn push_json_bool(out: &mut String, val: bool) {
    out.push_str(if val { "true" } else { "false" });
}

/// Streams `GET /desktop/screen-share/policy` response JSON (including trailing `\n`) into `out`
/// with keys sorted lexicographically to match `serde_json::json!(...)` byte-for-byte.
pub fn write_screen_share_policy_json_line_into(
    view: &ScreenSharePolicyJsonView<'_>,
    out: &mut String,
) {
    out.clear();
    let detail_len = view.last_selftest.map_or(0, |r| r.detail.len());
    out.reserve(960 + detail_len);

    out.push_str("{\"codec\":{\"generation\":");
    push_u64_dec(out, view.generation);
    out.push_str(",\"magic\":\"CRNSHR01\",\"version\":");
    push_u64_dec(out, u64::from(view.share_policy_version));

    out.push_str("},\"last_selftest\":");
    match view.last_selftest {
        None => out.push_str("null"),
        Some(r) => {
            out.push_str("{\"close_auto_revoke_verified\":");
            push_json_bool(out, r.close_auto_revoke_verified);
            out.push_str(",\"codec_crc_verified\":");
            push_json_bool(out, r.codec_crc_verified);
            out.push_str(",\"detail\":\"");
            push_json_escape_strict(out, &r.detail);
            out.push_str("\",\"dynamic_mask_and_lock_blackout_verified\":");
            push_json_bool(out, r.dynamic_mask_and_lock_blackout_verified);
            out.push_str(",\"fps_quota_and_kill_switch_verified\":");
            push_json_bool(out, r.fps_quota_and_kill_switch_verified);
            out.push_str(",\"owner_approval_and_sensitive_deny_verified\":");
            push_json_bool(out, r.owner_approval_and_sensitive_deny_verified);
            out.push_str(",\"passed\":");
            push_json_bool(out, r.passed);
            out.push('}');
        }
    }

    out.push_str(",\"live_environment\":{\"all_shares_blacked_out\":");
    push_json_bool(out, view.lock_screen_active);
    out.push_str(",\"lock_screen_active\":");
    push_json_bool(out, view.lock_screen_active);
    out.push_str(",\"vr_streaming_active\":");
    push_json_bool(out, view.vr_streaming_active);

    out.push_str("},\"ok\":true,\"policy\":{\"allow_container_monitor_share\":");
    push_json_bool(out, view.allow_container_monitor_share);
    out.push_str(",\"blackout_on_lock_screen\":");
    push_json_bool(out, view.blackout_on_lock_screen);
    out.push_str(",\"grant_table_capacity\":");
    push_u64_dec(out, view.grant_table_capacity as u64);
    out.push_str(",\"max_grants_per_requester\":");
    push_u64_dec(out, u64::from(view.max_grants_per_requester));
    out.push_str(",\"max_session_ttl_secs\":");
    push_u64_dec(out, u64::from(view.max_session_ttl_secs));
    out.push_str(",\"max_share_fps\":");
    push_u64_dec(out, u64::from(view.max_share_fps));
    out.push_str(",\"portal_enabled\":");
    push_json_bool(out, view.portal_enabled);
    out.push_str(",\"redact_sensitive_windows\":");
    push_json_bool(out, view.redact_sensitive_windows);

    out.push_str("},\"queries\":");
    push_u64_dec(out, view.queries);

    out.push_str(
        ",\"security_invariants\":{\"lock_screen_full_blackout_unconditional\":true,\
         \"owner_approval_mandatory\":true,\"redaction_overflow_fail_closed_blackout\":true,\
         \"sensitive_window_direct_share_forbidden\":true,\"target_close_auto_revocation\":true}}\n",
    );
}

// ============================================================================
// COM1 Log Ring Tail & Zero-Copy UTF-8 Conversion (`serial.rs`)
// ============================================================================

/// Copies up to `max_take` trailing bytes from circular log buffer `ring` (current write
/// position `pos`, wrap flag `wrapped`) into `out` without modulo division.
pub fn copy_log_ring_tail_into(
    ring: &[u8],
    pos: usize,
    wrapped: bool,
    max_take: usize,
    out: &mut Vec<u8>,
) {
    out.clear();
    let cap = ring.len();
    if cap == 0 || max_take == 0 || pos > cap {
        return;
    }
    let total = if wrapped { cap } else { pos };
    let take = total.min(max_take);
    if take == 0 {
        return;
    }
    if out.capacity() < take {
        out.reserve(take - out.capacity());
    }
    if pos >= take {
        out.extend_from_slice(&ring[pos - take..pos]);
    } else {
        // Wrapped ring buffer with tail before `cap` and head prefix in `0..pos`.
        let tail_start = cap - (take - pos);
        out.extend_from_slice(&ring[tail_start..]);
        out.extend_from_slice(&ring[..pos]);
    }
}

/// Converts owned `bytes` into `String` in O(1) without extra allocation or copying when valid
/// UTF-8, preserving exact `String::from_utf8_lossy` output on invalid sequences.
pub fn vec_into_string_lossy(bytes: Vec<u8>) -> String {
    match String::from_utf8(bytes) {
        Ok(s) => s,
        Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
    }
}

// ============================================================================
// Virtio-MMIO SplitQueue Branchless Ring Index (`svm_mmio/device.rs`)
// ============================================================================

/// Computes `idx % queue_num` using a single bitmask when `queue_num` is a power of two.
#[inline]
pub const fn vring_slot_index(idx: u16, queue_num: u16) -> u16 {
    if queue_num == 0 {
        0
    } else if queue_num.is_power_of_two() {
        idx & (queue_num - 1)
    } else {
        idx % queue_num
    }
}

// ============================================================================
// Stored Guest Processor Digest & Zero-Alloc Page Cursor (`svm_uefi/stored/disk.rs`)
// ============================================================================

/// Computes the SHA-256 fingerprint over `(eax, ebx, ecx, edx)` CPUID leaves with zero heap
/// allocations, matching the concatenated little-endian word digest byte-for-byte.
pub fn compute_processor_fingerprint(cpuid_leaves: &[[u32; 4]]) -> [u8; 32] {
    let mut hash = Sha256::new();
    let mut buf = [0u8; 16];
    for &[a, b, c, d] in cpuid_leaves {
        buf[0..4].copy_from_slice(&a.to_le_bytes());
        buf[4..8].copy_from_slice(&b.to_le_bytes());
        buf[8..12].copy_from_slice(&c.to_le_bytes());
        buf[12..16].copy_from_slice(&d.to_le_bytes());
        hash.update(buf);
    }
    hash.finalize().into()
}

/// Constant-memory cursor distributing packed 2 MiB delta frames across per-disk CoW layers
/// without materializing an intermediate per-page disk index vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoredDiskPageCursor {
    disk: usize,
    remaining_in_disk: usize,
}

impl StoredDiskPageCursor {
    /// Creates a new cursor starting at disk `0` with `first_disk_pages` pages remaining.
    #[inline]
    pub const fn new(first_disk_pages: usize) -> Self {
        Self {
            disk: 0,
            remaining_in_disk: first_disk_pages,
        }
    }

    /// Walks up to `pages_per_chunk` slots inside one frame, yielding `(disk_idx, start_slot, count)`
    /// contiguous runs into `visit_run` with zero heap allocations.
    pub fn step_chunk<C, E>(
        &mut self,
        ctx: &mut C,
        disk_count: usize,
        pages_per_chunk: usize,
        mut disk_pages: impl FnMut(&C, usize) -> usize,
        mut visit_run: impl FnMut(&mut C, usize, usize, usize) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut slot = 0usize;
        while slot < pages_per_chunk {
            while self.remaining_in_disk == 0 {
                self.disk += 1;
                if self.disk >= disk_count {
                    return Ok(());
                }
                self.remaining_in_disk = disk_pages(ctx, self.disk);
            }
            if self.disk >= disk_count {
                return Ok(());
            }
            let take = (pages_per_chunk - slot).min(self.remaining_in_disk);
            visit_run(ctx, self.disk, slot, take)?;
            slot += take;
            self.remaining_in_disk -= take;
        }
        Ok(())
    }
}
