#![forbid(unsafe_code)]

//! Pure-safe, zero-allocation hot-path helpers for bare-metal CranOS kernel
//! storage queues, snapshots, NVMe I/O planners, storage RPC/eject, Ring-3
//! services, chunk writing, last-save notices, and audio router JSON status.

use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec::Vec;

use crate::audio;
use crate::audio_router::{AudioRouterSelftestReport, OutputRouteMode};
use crate::service;
use crate::storage_rpc::EJECT_STILL_SAVES;
use crate::vfs_bridge::{STATUS_EAGAIN, STATUS_OK};

/// NVMe generic status code for "Invalid Namespace or Format".
pub const NVME_INVALID_NAMESPACE_CODE: u32 = 0x0B;

/// Error string returned when an NVMe command targets a non-existent namespace.
pub const NVME_NO_NAMESPACE_ERR: &str = "NVMe namespace does not exist";

/// Storage RPC mailbox state: idle and accepting a new request.
pub const RPC_STATE_IDLE: u32 = 0;
/// Storage RPC mailbox state: host request published and awaiting worker receive.
pub const RPC_STATE_REQUEST_READY: u32 = 1;
/// Storage RPC mailbox state: storage worker received request and is executing it.
pub const RPC_STATE_IN_FLIGHT: u32 = 2;
/// Storage RPC mailbox state: storage worker published a reply.
pub const RPC_STATE_REPLY_READY: u32 = 3;
/// Storage RPC mailbox state: storage session ended or aborted.
pub const RPC_STATE_ABORTED: u32 = 4;

fn push_u64(out: &mut String, mut val: u64) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (val % 10) as u8;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn push_usize(out: &mut String, val: usize) {
    push_u64(out, val as u64);
}

fn push_bool(out: &mut String, val: bool) {
    out.push_str(if val { "true" } else { "false" });
}

fn push_selftest_report_fields(out: &mut String, report: &AudioRouterSelftestReport) {
    out.push_str("{\"ok\":");
    push_bool(out, report.ok);
    out.push_str(",\"hotplug_failover_ok\":");
    push_bool(out, report.hotplug_failover_ok);
    out.push_str(",\"dual_mirror_ok\":");
    push_bool(out, report.dual_mirror_ok);
    out.push_str(",\"ducking_ok\":");
    push_bool(out, report.ducking_ok);
    out.push_str(",\"mic_privacy_ok\":");
    push_bool(out, report.mic_privacy_ok);
    out.push_str(",\"pacing_and_codec_ok\":");
    push_bool(out, report.pacing_and_codec_ok);
}

// ============================================================================
// 1. fat32/queue: Write Length Validation & Zero-Alloc Folder Overlay
// ============================================================================

/// Validates a FAT32 queued write byte length against both `limit` and the
/// 32-bit FAT32 file-size ceiling.
#[inline]
pub const fn validate_fat32_write_len(
    len: usize,
    limit: usize,
    err_msg: &'static str,
) -> Result<(), &'static str> {
    if len > limit || len > u32::MAX as usize {
        return Err(err_msg);
    }
    Ok(())
}

/// Extracts the direct child filename of `full_path` if its parent matches
/// `folder` ASCII case-insensitively.
#[inline]
pub fn extract_folder_child_name<'a>(full_path: &'a str, folder: &str) -> Option<&'a str> {
    full_path
        .rsplit_once('/')
        .filter(|(parent, _)| parent.eq_ignore_ascii_case(folder))
        .map(|(_, name)| name)
}

/// Applies one queued FAT32 file change onto an existing folder listing.
/// Performs zero heap allocations when the path does not belong to `folder`,
/// removes an entry, or updates an existing file's size in place.
pub fn apply_fat32_queued_change(
    folder: &str,
    path: &str,
    is_remove: bool,
    data_len: usize,
    items: &mut Vec<(String, bool, u32)>,
) {
    let Some(name) = extract_folder_child_name(path, folder) else {
        return;
    };
    if is_remove {
        items.retain(|item| !item.0.eq_ignore_ascii_case(name));
        return;
    }
    let size = data_len as u32;
    match items
        .iter_mut()
        .find(|item| item.0.eq_ignore_ascii_case(name))
    {
        Some(item) => item.2 = size,
        None => items.push((String::from(name), false, size)),
    }
}

// ============================================================================
// 2. fat32/snapshot: Path Split, Page Alignment, FAT Offset & Inline Cycle Set
// ============================================================================

/// Splits a FAT32 snapshot path into `(folder, filename)`, defaulting the
/// folder to `"/esp"` when no slash is present.
#[inline]
pub fn split_snapshot_path(path: &str) -> (&str, &str) {
    path.rsplit_once('/').unwrap_or(("/esp", path))
}

/// Page-aligned disk read window covering a byte range on a FAT32 volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotPageWindow {
    /// Page-aligned byte offset to read from disk.
    pub aligned_offset: usize,
    /// Leading bytes to skip before the requested slice.
    pub skip: usize,
    /// Total page-aligned byte count to read from disk.
    pub read_size: usize,
}

/// Plans a page-aligned read window for `(offset, count)` with checked overflow
/// handling.
#[inline]
pub fn plan_snapshot_page_window(
    offset: u64,
    count: usize,
    page_size: usize,
) -> Result<SnapshotPageWindow, &'static str> {
    if page_size == 0 {
        return Err("invalid FAT page size");
    }
    let off = usize::try_from(offset).map_err(|_| "FAT offset overflow")?;
    if page_size.is_power_of_two() {
        let mask = page_size - 1;
        let skip = off & mask;
        let total = skip.checked_add(count).ok_or("FAT offset overflow")?;
        let read_size = total
            .checked_add(mask)
            .map(|v| v & !mask)
            .ok_or("FAT offset overflow")?;
        return Ok(SnapshotPageWindow {
            aligned_offset: off & !mask,
            skip,
            read_size,
        });
    }
    let skip = off % page_size;
    let total = skip.checked_add(count).ok_or("FAT offset overflow")?;
    let read_size = total
        .checked_next_multiple_of(page_size)
        .ok_or("FAT offset overflow")?;
    Ok(SnapshotPageWindow {
        aligned_offset: off - skip,
        skip,
        read_size,
    })
}

/// Page-aligned disk location of one 32-bit FAT table entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FatEntryLocation {
    /// Page-aligned byte offset of the FAT page on disk.
    pub page: u64,
    /// Byte offset of the 4-byte entry within `page`.
    pub offset_in_page: usize,
}

/// Resolves the page address and intra-page offset of `cluster`'s FAT32 entry.
#[inline]
pub const fn locate_fat32_entry(
    fat_byte_start: u64,
    fat_bytes: u64,
    cluster: u32,
    page_size: u64,
) -> Result<FatEntryLocation, &'static str> {
    if page_size == 0 || !page_size.is_power_of_two() {
        return Err("invalid FAT page size");
    }
    let relative = (cluster as u64) * 4;
    if relative + 4 > fat_bytes {
        return Err("cluster outside FAT");
    }
    let Some(address) = fat_byte_start.checked_add(relative) else {
        return Err("cluster outside FAT");
    };
    let page = address & !(page_size - 1);
    Ok(FatEntryLocation {
        page,
        offset_in_page: (address - page) as usize,
    })
}

/// Returns `true` when contiguous cluster coalescing must end after advancing
/// from `current_cluster` to `next_cluster` with `run_bytes` accumulated.
#[inline]
pub const fn should_stop_cluster_run(
    next_cluster: u32,
    current_cluster: u32,
    run_bytes: usize,
    max_run_bytes: usize,
) -> bool {
    let adjacent =
        matches!(current_cluster.checked_add(1), Some(expected) if next_cluster == expected);
    !adjacent || run_bytes >= max_run_bytes
}

/// Inline-first FAT32 cluster cycle detector that performs zero heap
/// allocations for up to 64 distinct clusters (covering all FAT directories and
/// small/medium files) before spilling to a `BTreeSet<u32>`.
#[derive(Clone, Debug)]
pub struct ClusterSeenSet {
    inline: [u32; 64],
    inline_len: usize,
    max_inline: u32,
    spill: Option<BTreeSet<u32>>,
}

impl Default for ClusterSeenSet {
    fn default() -> Self {
        Self::new()
    }
}

impl ClusterSeenSet {
    /// Creates an empty inline cluster set with zero heap allocations.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [0; 64],
            inline_len: 0,
            max_inline: 0,
            spill: None,
        }
    }

    #[cold]
    #[inline(never)]
    fn insert_spill(&mut self, cluster: u32) -> bool {
        if let Some(set) = &mut self.spill {
            return set.insert(cluster);
        }
        let mut set = BTreeSet::new();
        for &existing in &self.inline {
            set.insert(existing);
        }
        let inserted = set.insert(cluster);
        self.spill = Some(set);
        inserted
    }

    /// Inserts `cluster`, returning `true` if it was not previously seen.
    #[inline]
    pub fn insert(&mut self, cluster: u32) -> bool {
        if self.spill.is_some() {
            return self.insert_spill(cluster);
        }
        let len = self.inline_len;
        if let Some(slot) = self.inline.get_mut(len) {
            if len == 0 || cluster > self.max_inline {
                *slot = cluster;
                self.inline_len = len + 1;
                self.max_inline = cluster;
                return true;
            }
            if self.inline[..len].contains(&cluster) {
                return false;
            }
            self.inline[len] = cluster;
            self.inline_len = len + 1;
            return true;
        }
        if self.inline.contains(&cluster) {
            return false;
        }
        self.insert_spill(cluster)
    }

    /// Returns the number of distinct clusters recorded.
    #[inline]
    pub fn len(&self) -> usize {
        match &self.spill {
            Some(set) => set.len(),
            None => self.inline_len,
        }
    }

    /// Returns `true` when no clusters have been recorded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clears all recorded clusters back to the inline zero-alloc state.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.max_inline = 0;
        if self.spill.is_some() {
            self.spill = None;
        }
    }
}

// ============================================================================
// 3. nvme/queue: CQE Decoding, CDW0 CID Packing & Ring Cursors
// ============================================================================

/// Decoded NVMe completion queue entry payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedNvmeCqe {
    /// Completed command identifier.
    pub cid: u16,
    /// Submission queue identifier reported by the controller.
    pub queue: u16,
    /// Command completion result (`Ok(dw0)` or error message).
    pub result: Result<u32, &'static str>,
}

/// Checks whether a completion queue entry's DW3 phase bit matches `expected_phase`.
#[inline]
pub const fn nvme_cqe_phase_matches(status_word: u32, expected_phase: bool) -> bool {
    (((status_word >> 16) & 1) != 0) == expected_phase
}

/// Decodes DW0, DW2, and DW3 of a phase-verified NVMe completion queue entry.
#[inline]
pub const fn decode_nvme_cqe_words(dw0: u32, dw2: u32, dw3: u32) -> DecodedNvmeCqe {
    let status_code = dw3 >> 17;
    let result = if status_code == 0 {
        Ok(dw0)
    } else if (status_code & 0x7FF) == NVME_INVALID_NAMESPACE_CODE {
        Err(NVME_NO_NAMESPACE_ERR)
    } else {
        Err("NVMe command failed")
    };
    DecodedNvmeCqe {
        cid: dw3 as u16,
        queue: (dw2 >> 16) as u16,
        result,
    }
}

/// Packs a 16-bit command identifier into the upper half of NVMe `CDW0`.
#[inline]
pub const fn pack_nvme_cdw0_cid(cdw0: u32, cid: u16) -> u32 {
    (cdw0 & 0xFFFF) | ((cid as u32) << 16)
}

/// Advances an NVMe completion queue head index and toggles phase on wrap.
#[inline]
pub const fn advance_nvme_cq_cursor(head: usize, phase: bool, depth: usize) -> (usize, bool) {
    if depth == 0 {
        return (0, phase);
    }
    let next = head + 1;
    if next >= depth {
        (0, !phase)
    } else {
        (next, phase)
    }
}

/// Advances an NVMe submission queue tail index modulo `depth`.
#[inline]
pub const fn advance_nvme_sq_tail(tail: usize, depth: usize) -> usize {
    if depth == 0 { 0 } else { (tail + 1) % depth }
}

// ============================================================================
// 4. nvme/job: Sector-Aligned Transfer Span Planner
// ============================================================================

/// Sector-aligned span for one cooperative NVMe `job` transfer step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeJobSpan {
    /// Sector-aligned starting byte offset on disk.
    pub start: u64,
    /// Whole-sector byte length of the disk command.
    pub len: usize,
    /// Leading byte offset inside the transferred sectors.
    pub skip: usize,
    /// Requested payload bytes satisfied by this span.
    pub take: usize,
}

/// Plans one bounded sector-aligned span for `(at, len)` under `(sector, max_xfer_bytes)`.
#[inline]
pub const fn plan_nvme_job_span(
    at: u64,
    len: usize,
    sector: usize,
    max_xfer_bytes: usize,
) -> Result<NvmeJobSpan, &'static str> {
    if sector == 0 {
        return Err("invalid NVMe transfer limit");
    }
    if sector.is_power_of_two() {
        let mask = sector - 1;
        let limit = max_xfer_bytes & !mask;
        if limit == 0 {
            return Err("invalid NVMe transfer limit");
        }
        let skip = (at as usize) & mask;
        let Some(sum) = skip.checked_add(len) else {
            return Err("invalid NVMe transfer limit");
        };
        let whole = match sum.checked_add(mask) {
            Some(v) => {
                let rounded = v & !mask;
                if rounded < limit { rounded } else { limit }
            }
            None => limit,
        };
        let avail = whole.saturating_sub(skip);
        let take = if len < avail { len } else { avail };
        return Ok(NvmeJobSpan {
            start: at & !(mask as u64),
            len: whole,
            skip,
            take,
        });
    }
    let limit = (max_xfer_bytes / sector) * sector;
    if limit == 0 {
        return Err("invalid NVMe transfer limit");
    }
    let skip = (at % sector as u64) as usize;
    let Some(sum) = skip.checked_add(len) else {
        return Err("invalid NVMe transfer limit");
    };
    let whole = match sum.checked_next_multiple_of(sector) {
        Some(rounded) if rounded < limit => rounded,
        _ => limit,
    };
    let avail = whole.saturating_sub(skip);
    let take = if len < avail { len } else { avail };
    Ok(NvmeJobSpan {
        start: at - skip as u64,
        len: whole,
        skip,
        take,
    })
}

// ============================================================================
// 5. nvme/io: Bounce-Buffer Chunking & PRP Page Count Planner
// ============================================================================

/// Planned bounce-buffer I/O step for synchronous NVMe byte transfers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeBounceStep {
    /// Starting logical block address.
    pub lba: u64,
    /// Byte offset inside the first logical block.
    pub in_sector: usize,
    /// Number of sectors transferred in this command.
    pub sectors: usize,
    /// Total byte span of `sectors` (`sectors * sector_size`).
    pub total_span: usize,
    /// Caller bytes consumed or produced by this step.
    pub take: usize,
    /// Whether a write step requires a preceding read-modify-write.
    pub needs_rmw: bool,
}

/// Validates synchronous NVMe bounce geometry and returns `max_bounce_sectors`.
#[inline]
pub const fn validate_nvme_bounce_geometry(
    sector_size: usize,
    max_xfer_bytes: usize,
) -> Result<usize, &'static str> {
    if !matches!(sector_size, 512 | 1024 | 2048 | 4096) || max_xfer_bytes < sector_size {
        return Err("invalid NVMe sector size or transfer limit");
    }
    Ok(max_xfer_bytes / sector_size)
}

/// Plans one synchronous bounce-buffer step for `(byte_off, remaining)`.
#[inline]
pub const fn plan_nvme_bounce_step(
    byte_off: u64,
    remaining: usize,
    sector_size: usize,
    max_bounce_sectors: usize,
) -> Option<NvmeBounceStep> {
    if remaining == 0 || sector_size == 0 || max_bounce_sectors == 0 {
        return None;
    }
    let (lba, in_sector, need) = if sector_size.is_power_of_two() {
        let shift = sector_size.trailing_zeros();
        let mask = sector_size - 1;
        let lba = byte_off >> shift;
        let in_sector = (byte_off as usize) & mask;
        let need = match in_sector.checked_add(remaining) {
            Some(s) => match s.checked_add(mask) {
                Some(span) => span >> shift,
                None => max_bounce_sectors,
            },
            None => max_bounce_sectors,
        };
        (lba, in_sector, need)
    } else {
        let ss = sector_size as u64;
        let lba = byte_off / ss;
        let in_sector = (byte_off % ss) as usize;
        let need = match in_sector.checked_add(remaining) {
            Some(span) => span.div_ceil(sector_size),
            None => max_bounce_sectors,
        };
        (lba, in_sector, need)
    };
    let sectors = if need < max_bounce_sectors {
        need
    } else {
        max_bounce_sectors
    };
    let Some(total_span) = sectors.checked_mul(sector_size) else {
        return None;
    };
    let avail = total_span.saturating_sub(in_sector);
    let take = if remaining < avail { remaining } else { avail };
    if take == 0 {
        return None;
    }
    Some(NvmeBounceStep {
        lba,
        in_sector,
        sectors,
        total_span,
        take,
        needs_rmw: in_sector != 0 || take != total_span,
    })
}

/// Validates an NVMe sector-count transfer and returns the number of 4 KiB PRP
/// pages required.
#[inline]
pub const fn nvme_transfer_prp_pages(
    count: usize,
    sector: usize,
    max_xfer_bytes: usize,
) -> Result<usize, &'static str> {
    let Some(bytes) = count.checked_mul(sector) else {
        return Err("invalid NVMe transfer");
    };
    if bytes == 0 || bytes > max_xfer_bytes {
        return Err("invalid NVMe transfer");
    }
    Ok(bytes.div_ceil(4096))
}

// ============================================================================
// 6. storage_bridge/rpc: Mailbox State Transition Predicates
// ============================================================================

/// Returns `true` when an RPC poller should keep waiting without taking the
/// mailbox frame lock.
#[inline]
pub const fn rpc_poll_should_wait(state: u32, expired: bool) -> bool {
    !expired && (state == RPC_STATE_REQUEST_READY || state == RPC_STATE_IN_FLIGHT)
}

/// Returns the next mailbox state after draining or timing out a polled RPC.
#[inline]
pub const fn rpc_next_state_after_poll(ended: bool) -> u32 {
    if ended {
        RPC_STATE_ABORTED
    } else {
        RPC_STATE_IDLE
    }
}

/// Returns `true` when a host caller may submit an RPC on `req_gen`.
#[inline]
pub const fn rpc_can_submit(frame_gen: u64, req_gen: u64, state: u32) -> bool {
    frame_gen == req_gen && state == RPC_STATE_IDLE
}

/// Returns `true` when an abort observes a ready reply that must still be
/// delivered to the waiting caller.
#[inline]
pub const fn rpc_abort_preserves_reply(state: u32) -> bool {
    state == RPC_STATE_REPLY_READY
}

// ============================================================================
// 7. storage_bridge/eject: Zero-Alloc Admission & Generation Selection
// ============================================================================

/// Selects the generation tracked by a newly started `LastEject`.
#[inline]
pub const fn select_last_eject_generation(
    live_generation: u64,
    pending_user_eject_gen: u64,
) -> u64 {
    if live_generation != 0 {
        live_generation
    } else {
        pending_user_eject_gen
    }
}

/// Checks whether a new eject RPC may be submitted with zero heap allocations.
#[inline]
pub const fn check_may_eject(
    ready: bool,
    stopping: bool,
    eject_received: bool,
    view_generation: u64,
    user_eject_gen: u64,
) -> Result<(), &'static str> {
    if stopping {
        return Err("The storage service is stopping already.");
    }
    if !ready {
        return Err("The storage service is not ready. Try again in a moment.");
    }
    if eject_received {
        return Err(EJECT_STILL_SAVES);
    }
    if user_eject_gen != 0 && user_eject_gen == view_generation {
        return Err("The storage service is ejecting already.");
    }
    Ok(())
}

// ============================================================================
// 8. read_later: Clamped Disk Range & Settlement Predicate
// ============================================================================

/// Clamped byte range for an asynchronous `read_later` disk question.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClampedDiskRead {
    /// Clamped exclusive byte end offset on disk.
    pub end: u64,
    /// Clamped byte length to allocate and read.
    pub len: usize,
}

/// Clamps `(at, req_len)` against the total byte size of a disk with saturating
/// arithmetic so hostile offsets or lengths never overflow.
#[inline]
pub const fn clamp_disk_read_range(
    at: u64,
    req_len: usize,
    total_sectors: u64,
    sector_size: u64,
) -> ClampedDiskRead {
    let disk_bytes = total_sectors.saturating_mul(sector_size);
    let raw_end = at.saturating_add(req_len as u64);
    let end = if raw_end < disk_bytes {
        raw_end
    } else {
        disk_bytes
    };
    let len = end.saturating_sub(at);
    let clamped_len = if len > usize::MAX as u64 {
        usize::MAX
    } else {
        len as usize
    };
    ClampedDiskRead {
        end,
        len: clamped_len,
    }
}

/// Returns `true` when `read_later` has exceeded its restart threshold and must
/// wait for FAT32 background writes to settle.
#[inline]
pub const fn read_later_should_settle(restarts: usize, max_restarts: usize) -> bool {
    restarts > max_restarts
}

// ============================================================================
// 9. services: Ring-3 IPC Frame Bounds, Reply Status & Audio Error Mapping
// ============================================================================

/// Validates a Ring-3 `cranos-abi` service IPC request length against protocol
/// bounds and the caller buffer length.
#[inline]
pub const fn validate_ipc_request_len(
    len: usize,
    buf_len: usize,
    min_len: usize,
    max_len: usize,
) -> bool {
    len >= min_len && len <= max_len && len <= buf_len
}

/// Encodes the Ring-3 service IPC reply status word, returning `Err(full_bits)`
/// when the serialized reply exceeds the caller buffer or length field mask.
#[inline]
pub const fn encode_ipc_reply_status(
    reply_len: usize,
    buf_len: usize,
    ok_bits: u64,
    full_bits: u64,
    length_mask: u64,
) -> Result<u64, u64> {
    if reply_len > buf_len || reply_len > length_mask as usize {
        return Err(full_bits);
    }
    Ok(ok_bits | ((reply_len as u64) & length_mask))
}

/// Portable error categories for kernel HDA audio output replies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioOutputErrKind {
    /// Malformed request or PCM slice.
    Invalid,
    /// Audio device unavailable.
    Unavailable,
    /// Audio stream busy.
    Busy,
    /// Audio DMA submission timed out.
    Timeout,
}

/// Maps an [`AudioOutputErrKind`] to the Ring-3 service status code.
#[inline]
pub const fn map_audio_output_err_code(kind: AudioOutputErrKind) -> u64 {
    match kind {
        AudioOutputErrKind::Invalid => service::INVALID,
        AudioOutputErrKind::Unavailable => service::UNAVAILABLE,
        AudioOutputErrKind::Busy => audio::BUSY,
        AudioOutputErrKind::Timeout => service::IO,
    }
}

// ============================================================================
// 10. chunk_writer: Block Fit Validation & Part Pre-Counting
// ============================================================================

/// Validates that the sum of byte lengths across `places` equals `block_len`
/// using checked addition so overflowing place lists fail closed.
#[inline]
pub fn validate_chunk_places_fit(
    places: &[(u64, usize)],
    block_len: usize,
) -> Result<(), &'static str> {
    let mut sum = 0usize;
    for &(_, len) in places {
        let Some(next) = sum.checked_add(len) else {
            return Err("a block does not fit to its places");
        };
        sum = next;
    }
    if sum != block_len {
        return Err("a block does not fit to its places");
    }
    Ok(())
}

/// Counts the exact number of `piece_size` chunks needed to schedule `places`
/// so callers can pre-reserve `VecDeque` capacity in one allocation.
#[inline]
pub fn count_chunk_parts(places: &[(u64, usize)], piece_size: usize) -> usize {
    if piece_size == 0 {
        return 0;
    }
    let mut count = 0usize;
    for &(_, len) in places {
        if len > 0 {
            count = count.saturating_add(len.div_ceil(piece_size));
        }
    }
    count
}

/// Computes the byte count of the next chunk slice bounded by `piece_size`.
#[inline]
pub const fn chunk_writer_next_take(remaining: usize, piece_size: usize) -> usize {
    if remaining < piece_size {
        remaining
    } else {
        piece_size
    }
}

// ============================================================================
// 11. last_save: VFS2 Reply Classification & Zero-Fmt Notice Formatting
// ============================================================================

/// Classifies a polled VFS2 sync RPC status for `last_save::Disks::answer`.
///
/// - `Ok(STATUS_OK)` => `Ok(true)` (confirmed flushed)
/// - `Ok(other)` where `other != STATUS_EAGAIN` => `Err(other)` (refused)
/// - `Ok(STATUS_EAGAIN)` or `Err(_)` => `Ok(false)` (retry / re-check)
#[inline]
pub const fn classify_last_save_reply(reply_status: Result<i16, i16>) -> Result<bool, i16> {
    match reply_status {
        Ok(STATUS_OK) => Ok(true),
        Ok(status) if status != STATUS_EAGAIN => Err(status),
        _ => Ok(false),
    }
}

/// Writes the refused-save notice title `"{program} could not save"` into `out`.
pub fn write_last_save_refused_title_into(out: &mut String, program: &str) {
    out.clear();
    out.reserve(program.len() + 15);
    out.push_str(program);
    out.push_str(" could not save");
}

/// Writes the refused-save notice body into `out`.
pub fn write_last_save_refused_body_into(out: &mut String, disk: &str) {
    const SUFFIX: &str = " did not take the last changes. Files can be missing.";
    out.clear();
    out.reserve(disk.len() + SUFFIX.len());
    out.push_str(disk);
    out.push_str(SUFFIX);
}

/// Writes the slow-save notice title `"{program} still saves"` into `out`.
pub fn write_last_save_late_title_into(out: &mut String, program: &str) {
    out.clear();
    out.reserve(program.len() + 12);
    out.push_str(program);
    out.push_str(" still saves");
}

/// Writes the slow-save notice body into `out`.
pub fn write_last_save_late_body_into(out: &mut String, disk: &str) {
    const SUFFIX: &str = " is slow and does not have the last changes yet. Keep the power on.";
    out.clear();
    out.reserve(disk.len() + SUFFIX.len());
    out.push_str(disk);
    out.push_str(SUFFIX);
}

// ============================================================================
// 12. audio_router_status: Zero-Alloc JSON Streaming for Status & Selftest
// ============================================================================

/// Returns the wire label for an optional [`OutputRouteMode`].
#[inline]
pub const fn audio_route_mode_label(mode: Option<OutputRouteMode>) -> &'static str {
    match mode {
        Some(OutputRouteMode::SingleActive(_)) => "single_active",
        Some(OutputRouteMode::DualMirror { .. }) => "dual_mirror",
        None => "none",
    }
}

/// Snapshot view for streaming `GET /audio/router/status` JSON directly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioRouterStatusView<'a> {
    /// Active output routing mode label.
    pub route_mode: &'a str,
    /// Active output endpoint numeric ID (`0` when none).
    pub active_output: u32,
    /// Active input endpoint numeric ID (`0` when none).
    pub active_input: u32,
    /// Number of currently routable endpoints.
    pub routable_endpoints: usize,
    /// Whether hardware microphone mute is engaged.
    pub hardware_mic_mute: bool,
    /// Active audio pacing quantum in frames.
    pub quantum_frames: u16,
    /// Active sample rate in Hz.
    pub sample_rate_hz: u32,
    /// Configured communication ducking percentage.
    pub duck_pct: u8,
    /// Most recent routing reason label.
    pub last_reason: &'a str,
    /// Cumulative kernel selftest runs since boot.
    pub selftest_runs: u64,
    /// Most recent selftest report, if any.
    pub last_selftest: Option<AudioRouterSelftestReport>,
}

/// Streams `GET /audio/router/status` JSON directly into `out` with zero
/// intermediate `String` allocations and zero `core::fmt` overhead.
pub fn write_audio_router_status_json_into(out: &mut String, view: &AudioRouterStatusView<'_>) {
    out.clear();
    out.push_str("{\"ok\":true,\"route_mode\":\"");
    out.push_str(view.route_mode);
    out.push_str("\",\"active_output\":");
    push_u64(out, u64::from(view.active_output));
    out.push_str(",\"active_input\":");
    push_u64(out, u64::from(view.active_input));
    out.push_str(",\"routable_endpoints\":");
    push_usize(out, view.routable_endpoints);
    out.push_str(",\"hardware_mic_mute\":");
    push_bool(out, view.hardware_mic_mute);
    out.push_str(",\"quantum_frames\":");
    push_u64(out, u64::from(view.quantum_frames));
    out.push_str(",\"sample_rate_hz\":");
    push_u64(out, u64::from(view.sample_rate_hz));
    out.push_str(",\"duck_pct\":");
    push_u64(out, u64::from(view.duck_pct));
    out.push_str(",\"last_reason\":\"");
    out.push_str(view.last_reason);
    out.push_str("\",\"selftest_runs\":");
    push_u64(out, view.selftest_runs);
    out.push_str(",\"last_selftest\":");
    match &view.last_selftest {
        Some(rep) => {
            push_selftest_report_fields(out, rep);
            out.push('}');
        }
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Streams `POST /audio/router/selftest` JSON (with `"runs":<runs>`) directly
/// into `out` with zero intermediate `String` allocations.
pub fn write_audio_router_selftest_json_into(
    out: &mut String,
    report: &AudioRouterSelftestReport,
    runs: u64,
) {
    out.clear();
    push_selftest_report_fields(out, report);
    out.push_str(",\"runs\":");
    push_u64(out, runs);
    out.push_str("}\n");
}
