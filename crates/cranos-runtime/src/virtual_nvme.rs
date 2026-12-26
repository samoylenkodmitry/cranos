//! Minimal NVMe 1.4 PCIe Controller (`01:08:02`) for OVMF `NvmExpressDxe` & Windows 11 `stornvme.sys`.
//!
//! Implementing standard NVMe Admin + I/O Submission/Completion Queues over guest PRP1/PRP2/PRP-List
//! DMA lets both EDK2 OVMF and Windows 11 boot straight from a CranOS disk image using inbox drivers
//! with zero slipstreamed storage drivers.

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::collections::btree_map::Entry;
use alloc::collections::{BTreeMap, VecDeque};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use sha2::{Digest, Sha256};

use crate::win_snapshot::bin::BinReader;

pub const VIRTUAL_NVME_BAR0_GPA: u64 = 0xC200_0000;
pub const VIRTUAL_NVME_BAR0_SIZE: u64 = 0x4000;
pub const NVME_SECTOR_BYTES: u64 = 512;
/// Maximum single data transfer size matching Identify Controller `MDTS = 5` (`2^5 * 4 KiB = 128 KiB`).
pub const NVME_MAX_TRANSFER_BYTES: usize = 128 << 10;

/// Stable geometry and persistent identifiers for one virtual NVMe namespace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeNamespaceSpec {
    pub sectors: u64,
    pub nguid: [u8; 16],
    pub uuid: [u8; 16],
}

impl NvmeNamespaceSpec {
    /// Derives deterministic, reorder-invariant 16-byte NGUID and RFC 9562 §5.5 version-8 UUID
    /// from a stable backing identity.
    pub fn from_identity(sectors: u64, identity: &[u8]) -> Self {
        let mut h_nguid = Sha256::new();
        h_nguid.update(b"cranos-nvme-nguid-v1\0");
        h_nguid.update(identity);
        let d_nguid = h_nguid.finalize();
        let mut nguid = [0u8; 16];
        nguid.copy_from_slice(&d_nguid[..16]);
        if nguid == [0u8; 16] {
            nguid[15] = 1;
        }

        let mut h_uuid = Sha256::new();
        h_uuid.update(b"cranos-nvme-uuid-v1\0");
        h_uuid.update(identity);
        let d_uuid = h_uuid.finalize();
        let mut uuid = [0u8; 16];
        uuid.copy_from_slice(&d_uuid[..16]);
        uuid[6] = (uuid[6] & 0x0F) | 0x80; // RFC 9562 §5.5 version 8 (SHA-256 derived)
        uuid[8] = (uuid[8] & 0x3F) | 0x80; // RFC 9562 variant
        Self {
            sectors,
            nguid,
            uuid,
        }
    }

    /// Derives a stable namespace identity from a distinct virtual disk instance ID combined with
    /// an optional LBA 1 GPT header (`"EFI PART"`). Including `backing_id` distinguishes two
    /// clones that share an identical GPT Disk GUID while staying invariant across namespace
    /// reordering and physical disk index changes.
    pub fn from_backing_and_gpt(sectors: u64, backing_id: &[u8], gpt_lba1: Option<&[u8]>) -> Self {
        let mut key = Vec::with_capacity(backing_id.len() + 32);
        key.extend_from_slice(b"inst:");
        key.extend_from_slice(backing_id);
        if let Some(sec) = gpt_lba1
            && sec.len() >= 72
            && &sec[0..8] == b"EFI PART"
            && sec[56..72] != [0u8; 16]
        {
            key.extend_from_slice(b"\0gpt:");
            key.extend_from_slice(&sec[56..72]);
        }
        Self::from_identity(sectors, &key)
    }
}

/// Backing storage interface for virtual NVMe namespaces (`NSID 1..=N`).
pub trait NvmeBackend {
    fn total_sectors(&self) -> u64;
    fn read_sectors(&mut self, lba: u64, dst: &mut [u8]) -> bool;
    fn write_sectors(&mut self, lba: u64, src: &[u8]) -> bool;
    fn flush(&mut self) -> bool {
        true
    }
    fn namespace_count(&self) -> u32 {
        1
    }
    fn namespace_sectors(&self, nsid: u32) -> u64 {
        if nsid == 1 { self.total_sectors() } else { 0 }
    }
    fn read_ns_sectors(&mut self, nsid: u32, lba: u64, dst: &mut [u8]) -> bool {
        nsid == 1 && self.read_sectors(lba, dst)
    }
    fn write_ns_sectors(&mut self, nsid: u32, lba: u64, src: &[u8]) -> bool {
        nsid == 1 && self.write_sectors(lba, src)
    }
    /// Optional advisory Dataset Management (Deallocate / TRIM) hint for namespace `nsid`.
    /// Default is a no-op returning `true` (e.g., CoW overlays do not reclaim overlay pages).
    fn deallocate_ns_sectors(&mut self, _nsid: u32, _lba: u64, _sector_count: u32) -> bool {
        true
    }
    /// The last command found no block, because somebody still has to fetch it. Then the command did nothing and
    /// stays in its queue until [`VirtualNvme::go_on`].
    fn take_missing(&mut self) -> bool {
        false
    }
}

/// Guest physical memory DMA interface for SQ/CQ/PRP reads and writes.
pub trait NvmeGuestMem {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool;
    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool;
}

/// Non-destructive 4 KiB page Copy-on-Write overlay for a single virtual NVMe namespace.
/// Page size of one CoW overlay entry (4 KiB).
pub const COW_PAGE_BYTES: usize = 4096;
/// Maximum dirty 4 KiB pages packed into one contiguous CoW slab (1 MiB).
pub const COW_SLAB_MAX_PAGES: usize = 256;
/// Conservative per-page `BTreeMap` index and metadata overhead counted against host heap budgets.
pub const COW_INDEX_BYTES_PER_PAGE: usize = 64;
/// Total accounted allocator bytes per dirty 4 KiB page (slab payload + index overhead).
pub const COW_BYTES_PER_PAGE: usize = COW_PAGE_BYTES + COW_INDEX_BYTES_PER_PAGE;
/// Default upper bound on one VM's shared CoW overlay RAM budget (4 GiB).
pub const COW_MAX_BUDGET_BYTES: usize = 4usize << 30;
/// Host heap floor preserved on machines with >= 2 GiB free heap (512 MiB).
pub const COW_HOST_RESERVE_BYTES: usize = 512usize << 20;
const COW_MAX_CHUNK_COUNT: usize = (u32::MAX as usize) >> 8;
/// The place of a page that the guest dropped. It reads as zeros and has no memory. No chunk has this
/// number, see [`COW_MAX_CHUNK_COUNT`].
const COW_DROPPED: u32 = u32::MAX;
static COW_ZEROS: [u8; COW_PAGE_BYTES] = [0; COW_PAGE_BYTES];

/// Reason a non-destructive CoW write was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CowRejectReason {
    /// Shared VM dirty-page cap was reached.
    BudgetExceeded,
    /// Live host heap free bytes would dip below the preserved host reserve.
    HostMemoryLow,
    /// Fallible slab or chunk-vector allocation failed (`BTreeMap` node insertions rely on
    /// `host_reserve_bytes` headroom).
    AllocFailed,
    /// Reading a clean partial edge page from the underlying disk failed.
    BackingReadFailed,
    /// Write byte range overflowed `u64`.
    InvalidRange,
}

impl CowRejectReason {
    /// Returns a stable machine-readable tag for logs and `/vm/uefi/status`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BudgetExceeded => "budget_exceeded",
            Self::HostMemoryLow => "host_memory_low",
            Self::AllocFailed => "alloc_failed",
            Self::BackingReadFailed => "backing_read_failed",
            Self::InvalidRange => "invalid_range",
        }
    }

    /// Returns `true` when the CoW overlay itself is out of capacity or host RAM.
    pub const fn is_capacity_exhaustion(self) -> bool {
        matches!(
            self,
            Self::BudgetExceeded | Self::HostMemoryLow | Self::AllocFailed
        )
    }
}

/// First rejected CoW write recorded for diagnostics and clean VM termination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CowReject {
    pub nsid: u32,
    pub lba: u64,
    pub sectors: u64,
    pub reason: CowRejectReason,
}

/// Shared VM-wide CoW overlay capacity budget across all virtual NVMe namespaces.
///
/// Accounts for both slab payload bytes and `BTreeMap` index overhead, and enforces a live host
/// heap floor before allocating any new slab so CoW writes cannot starve the host kernel.
#[derive(Clone, Debug)]
pub struct CowBudget {
    max_pages: usize,
    used_pages: usize,
    slab_bytes: usize,
    host_reserve_bytes: usize,
    overflows: u64,
    first_reject: Option<CowReject>,
    fatal_reject: Option<CowReject>,
}

impl CowBudget {
    /// Creates an explicit shared budget of `max_pages` dirty 4 KiB pages with a live
    /// `host_reserve_bytes` free-heap floor.
    pub const fn new(max_pages: usize, host_reserve_bytes: usize) -> Self {
        Self {
            max_pages,
            used_pages: 0,
            slab_bytes: 0,
            host_reserve_bytes,
            overflows: 0,
            first_reject: None,
            fatal_reject: None,
        }
    }

    /// Derives a safe shared CoW budget from available host heap bytes after guest RAM setup.
    ///
    /// Keeps a 512 MiB host heap floor on hosts with >= 2 GiB free heap (or 1/3 of free heap,
    /// minimum 64 MiB, on smaller hosts), and grants at most half of the remaining headroom up to
    /// 4 GiB, dividing by `COW_BYTES_PER_PAGE` to account for both slab and index memory.
    /// `max_pages` caps committed dirty 4 KiB pages across all namespaces; each namespace may
    /// additionally hold up to `COW_SLAB_MAX_PAGES - 1` unused tail slots in its active slab,
    /// bounded at allocation time by the live `host_reserve_bytes` check.
    pub fn for_host_heap(free_heap_bytes: usize) -> Self {
        let host_reserve_bytes = if free_heap_bytes >= (2usize << 30) {
            COW_HOST_RESERVE_BYTES
        } else {
            (free_heap_bytes / 3)
                .max(64usize << 20)
                .min(free_heap_bytes)
        };
        let headroom = free_heap_bytes.saturating_sub(host_reserve_bytes);
        let budget_bytes = (headroom / 2).min(COW_MAX_BUDGET_BYTES);
        let max_pages = budget_bytes / COW_BYTES_PER_PAGE;
        Self::new(max_pages, host_reserve_bytes)
    }

    /// Shared dirty-page cap across all namespaces attached to this VM.
    pub const fn max_pages(&self) -> usize {
        self.max_pages
    }

    /// Total dirty 4 KiB pages currently committed across all namespaces.
    pub const fn used_pages(&self) -> usize {
        self.used_pages
    }

    /// Total contiguous slab payload bytes currently allocated across all namespaces.
    pub const fn slab_bytes(&self) -> usize {
        self.slab_bytes
    }

    /// Total accounted memory (slab payload + conservative per-page index overhead).
    pub const fn accounted_bytes(&self) -> usize {
        self.slab_bytes
            .saturating_add(self.used_pages.saturating_mul(COW_INDEX_BYTES_PER_PAGE))
    }

    /// Minimum free host heap bytes preserved before allocating any new slab.
    pub const fn host_reserve_bytes(&self) -> usize {
        self.host_reserve_bytes
    }

    /// Count of rejected writes due to capacity exhaustion or allocation failure.
    pub const fn overflows(&self) -> u64 {
        self.overflows
    }

    /// First rejected write recorded on this VM, if any.
    pub const fn first_reject(&self) -> Option<CowReject> {
        self.first_reject
    }

    /// First capacity-exhaustion reject that should terminate the VM cleanly instead of stalling.
    pub const fn fatal_reject(&self) -> Option<CowReject> {
        self.fatal_reject
    }

    /// Records a rejected write. Returns `true` when this is the first recorded rejection or the
    /// first capacity-exhaustion rejection.
    pub fn record_reject(
        &mut self,
        nsid: u32,
        lba: u64,
        sectors: u64,
        reason: CowRejectReason,
    ) -> bool {
        let entry = CowReject {
            nsid,
            lba,
            sectors,
            reason,
        };
        let mut is_new = false;
        if self.first_reject.is_none() {
            self.first_reject = Some(entry);
            is_new = true;
        }
        if reason.is_capacity_exhaustion() {
            self.overflows = self.overflows.saturating_add(1);
            if self.fatal_reject.is_none() {
                self.fatal_reject = Some(entry);
                is_new = true;
            }
        }
        is_new
    }
}

fn try_alloc_zeroed(len: usize) -> Option<Box<[u8]>> {
    let mut buf = Vec::<u8>::new();
    buf.try_reserve_exact(len).ok()?;
    buf.resize(len, 0);
    Some(buf.into_boxed_slice())
}

fn slab_slot_slice(chunks: &[Box<[u8]>], slot: u32) -> &[u8] {
    if slot == COW_DROPPED {
        return &COW_ZEROS;
    }
    let chunk = (slot >> 8) as usize;
    let page = (slot & 0xFF) as usize;
    let start = page * COW_PAGE_BYTES;
    &chunks[chunk][start..start + COW_PAGE_BYTES]
}

fn copy_overlay_page_step<F>(
    page_start: u64,
    page: &[u8],
    off: &mut u64,
    pos: &mut usize,
    dst: &mut [u8],
    read_backing: &mut F,
) -> bool
where
    F: FnMut(u64, &mut [u8]) -> bool,
{
    if *off < page_start {
        let gap = (page_start - *off) as usize;
        if !read_backing(*off, &mut dst[*pos..*pos + gap]) {
            return false;
        }
        *off += gap as u64;
        *pos += gap;
    }
    let page_off = (*off & 4095) as usize;
    let take = (dst.len() - *pos).min(COW_PAGE_BYTES - page_off);
    dst[*pos..*pos + take].copy_from_slice(&page[page_off..page_off + take]);
    *off += take as u64;
    *pos += take;
    true
}

fn read_slab_map_range<F>(
    pages: &BTreeMap<u64, u32>,
    chunks: &[Box<[u8]>],
    byte_off: u64,
    dst: &mut [u8],
    mut read_backing: F,
) -> bool
where
    F: FnMut(u64, &mut [u8]) -> bool,
{
    if dst.is_empty() {
        return true;
    }
    if pages.is_empty() {
        return read_backing(byte_off, dst);
    }
    let first_page = byte_off >> 12;
    let Some(end_byte_inclusive) = byte_off.checked_add((dst.len() - 1) as u64) else {
        return false;
    };
    let last_page = end_byte_inclusive >> 12;
    let mut off = byte_off;
    let mut pos = 0usize;

    for (&page_idx, &slot) in pages.range(first_page..=last_page) {
        let page = slab_slot_slice(chunks, slot);
        if !copy_overlay_page_step(
            page_idx << 12,
            page,
            &mut off,
            &mut pos,
            dst,
            &mut read_backing,
        ) {
            return false;
        }
    }

    if pos < dst.len() {
        return read_backing(off, &mut dst[pos..]);
    }
    true
}

#[derive(Clone, Debug)]
struct CowSlabPool {
    dropped: usize,
    free: Vec<u32>,
    chunks: Vec<Box<[u8]>>,
    cursor: (usize, usize),
    slab_bytes: usize,
    slab_max_pages: usize,
}

enum StagedEdge {
    None,
    Zero,
    PreallocSlot { slot: u32, from_free: bool },
    OwnedBuf(Box<[u8]>),
}

impl CowSlabPool {
    const fn new(slab_max_pages: usize) -> Self {
        Self {
            dropped: 0,
            free: Vec::new(),
            chunks: Vec::new(),
            cursor: (0, 0),
            slab_bytes: 0,
            slab_max_pages,
        }
    }

    fn slot_slice_mut(&mut self, slot: u32) -> &mut [u8] {
        let chunk = (slot >> 8) as usize;
        let page = (slot & 0xFF) as usize;
        let start = page * COW_PAGE_BYTES;
        &mut self.chunks[chunk][start..start + COW_PAGE_BYTES]
    }

    fn free_slots(&self) -> usize {
        let (chunk_idx, next_page) = self.cursor;
        let tail = self.chunks.get(chunk_idx).map_or(0, |chunk| {
            (chunk.len() / COW_PAGE_BYTES).saturating_sub(next_page)
        });
        self.free.len() + tail
    }

    fn take_preallocated_slot_tracked(&mut self) -> (u32, bool) {
        if let Some(slot) = self.free.pop() {
            return (slot, true);
        }
        let (mut chunk_idx, mut next_page) = self.cursor;
        while chunk_idx < self.chunks.len()
            && next_page >= self.chunks[chunk_idx].len() / COW_PAGE_BYTES
        {
            chunk_idx += 1;
            next_page = 0;
        }
        let slot = ((chunk_idx as u32) << 8) | (next_page as u32);
        self.cursor = (chunk_idx, next_page + 1);
        (slot, false)
    }

    fn take_preallocated_slot(&mut self) -> u32 {
        self.take_preallocated_slot_tracked().0
    }

    fn init_new_page_slot(
        &mut self,
        page_idx: u64,
        first_page: u64,
        last_page: u64,
        staged_first: &mut StagedEdge,
        staged_last: &mut StagedEdge,
    ) -> u32 {
        let edge = if page_idx == first_page {
            core::mem::replace(staged_first, StagedEdge::None)
        } else if page_idx == last_page {
            core::mem::replace(staged_last, StagedEdge::None)
        } else {
            StagedEdge::None
        };
        match edge {
            StagedEdge::PreallocSlot { slot, .. } => slot,
            StagedEdge::Zero => {
                let slot = self.take_preallocated_slot();
                self.slot_slice_mut(slot).fill(0);
                slot
            }
            StagedEdge::OwnedBuf(p) => {
                let slot = self.take_preallocated_slot();
                self.slot_slice_mut(slot).copy_from_slice(&p);
                slot
            }
            StagedEdge::None => self.take_preallocated_slot(),
        }
    }
}

/// Sparse 4 KiB copy-on-write page overlay backed by contiguous variable-size slabs (up to 1 MiB)
/// so multi-hundred-MiB guest writes avoid per-page heap fragmentation and coalesce cleanly on
/// drop.
///
/// Dirty 4 KiB pages are served from RAM while maximal contiguous clean runs are coalesced
/// into single backing reads so multi-sector guest requests avoid per-page I/O overhead.
#[derive(Clone, Debug)]
pub struct CowOverlay {
    pages: BTreeMap<u64, u32>,
    slabs: CowSlabPool,
    max_pages: usize,
}

impl CowOverlay {
    /// Creates an empty overlay capped at `max_pages` dirty 4 KiB pages (when used standalone)
    /// using contiguous slabs up to 1 MiB (`COW_SLAB_MAX_PAGES`).
    pub const fn new(max_pages: usize) -> Self {
        Self {
            pages: BTreeMap::new(),
            slabs: CowSlabPool::new(COW_SLAB_MAX_PAGES),
            max_pages,
        }
    }

    /// Creates an empty overlay governed by an external shared [`CowBudget`].
    pub const fn new_shared() -> Self {
        Self::new(usize::MAX)
    }

    /// Creates an empty overlay with an explicit per-slab page ceiling (`1..=256`).
    pub fn with_slab_pages(max_pages: usize, slab_max_pages: usize) -> Self {
        Self {
            pages: BTreeMap::new(),
            slabs: CowSlabPool::new(slab_max_pages.clamp(1, COW_SLAB_MAX_PAGES)),
            max_pages,
        }
    }

    /// Number of dirty 4 KiB pages currently held in RAM.
    pub fn page_count(&self) -> usize {
        self.pages.len() - self.slabs.dropped
    }

    /// Drops the whole pages of a range. Their memory takes the next new pages. A dropped page reads as
    /// zeros, because its old bytes on the disk below are older than the last write of the guest. A page
    /// without a change stays as it is.
    pub fn drop_range(&mut self, byte_off: u64, len: u64, budget: &mut CowBudget) {
        let first = byte_off.div_ceil(COW_PAGE_BYTES as u64);
        let end = byte_off.saturating_add(len) / COW_PAGE_BYTES as u64;
        if first >= end {
            return;
        }
        for slot in self
            .pages
            .range_mut(first..end)
            .map(|(_, slot)| slot)
            .filter(|slot| **slot != COW_DROPPED)
        {
            if self.slabs.free.try_reserve(1).is_err() {
                return;
            }
            self.slabs.free.push(core::mem::replace(slot, COW_DROPPED));
            self.slabs.dropped += 1;
            budget.used_pages = budget.used_pages.saturating_sub(1);
        }
    }

    /// Number of contiguous slab allocations currently owned by this overlay.
    pub fn slab_count(&self) -> usize {
        self.slabs.chunks.len()
    }

    /// Total slab payload bytes currently allocated by this overlay.
    pub const fn slab_bytes(&self) -> usize {
        self.slabs.slab_bytes
    }

    /// Reads `dst.len()` bytes starting at `byte_off`, serving dirty 4 KiB pages from
    /// memory and coalescing contiguous clean spans into single `read_backing` calls.
    pub fn read_range<F>(&self, byte_off: u64, dst: &mut [u8], read_backing: F) -> bool
    where
        F: FnMut(u64, &mut [u8]) -> bool,
    {
        read_slab_map_range(&self.pages, &self.slabs.chunks, byte_off, dst, read_backing)
    }

    /// Atomically writes `src` into this standalone overlay starting at `byte_off`.
    ///
    /// Checks `max_pages` capacity and stages any clean partial edge pages (first/last) via
    /// `read_backing` before mutating existing pages or installing new ones, so a capacity,
    /// allocation, or backing-read failure leaves the overlay completely unchanged.
    pub fn write_range<F>(&mut self, byte_off: u64, src: &[u8], read_backing: F) -> bool
    where
        F: FnMut(u64, &mut [u8]) -> bool,
    {
        let mut local = CowBudget::new(self.max_pages, 0);
        local.used_pages = self.page_count();
        local.slab_bytes = self.slabs.slab_bytes;
        self.write_range_budgeted(byte_off, src, &mut local, || usize::MAX, read_backing)
            .is_ok()
    }

    /// Atomically writes `src` into the overlay against a shared VM [`CowBudget`] and a live
    /// `host_free_bytes` probe.
    ///
    /// Guarantees full atomicity across multi-slab writes and partial edge reads:
    /// - Overwrites of already-dirty pages succeed even at the budget cap or host RAM floor.
    /// - Clean partial edge pages are read before allocating any new slab.
    /// - All required slabs and chunk-vector slots are fallibly pre-allocated (`try_reserve_exact` /
    ///   `try_reserve`) and checked against `host_reserve_bytes` before any existing page or overlay
    ///   state is mutated; if any slab fails, newly allocated slabs are dropped and existing data
    ///   reads back unchanged. Subsequent `BTreeMap` node insertions rely on the preserved
    ///   `host_reserve_bytes` headroom.
    pub fn write_range_budgeted<H, F>(
        &mut self,
        byte_off: u64,
        src: &[u8],
        budget: &mut CowBudget,
        mut host_free_bytes: H,
        mut read_backing: F,
    ) -> Result<(), CowRejectReason>
    where
        H: FnMut() -> usize,
        F: FnMut(u64, &mut [u8]) -> bool,
    {
        if src.is_empty() {
            return Ok(());
        }
        let end_off = byte_off
            .checked_add(src.len() as u64)
            .ok_or(CowRejectReason::InvalidRange)?;
        let first_page = byte_off >> 12;
        let last_page = (end_off - 1) >> 12;

        // 1. Count genuinely new pages via a single BTreeMap range scan and validate caps up front.
        let total_pages = usize::try_from(last_page - first_page)
            .ok()
            .and_then(|d| d.checked_add(1))
            .ok_or(CowRejectReason::InvalidRange)?;
        let existing_with_mem = self
            .pages
            .range(first_page..=last_page)
            .filter(|&(_, &slot)| slot != COW_DROPPED)
            .count();
        let new_pages = total_pages.saturating_sub(existing_with_mem);
        if self.page_count().saturating_add(new_pages) > self.max_pages
            || budget.used_pages.saturating_add(new_pages) > budget.max_pages
        {
            return Err(CowRejectReason::BudgetExceeded);
        }

        // 2. Stage clean partial edge pages before allocating slabs or mutating existing pages.
        let edge_state = |pages: &BTreeMap<u64, u32>, page_idx: u64| -> Option<bool> {
            match pages.get(&page_idx) {
                Some(&slot) if slot != COW_DROPPED => None,
                Some(_) => Some(false),
                None => Some(true),
            }
        };
        let first_off = (byte_off & 4095) as usize;
        let first_take = src.len().min(COW_PAGE_BYTES - first_off);
        let first_edge = if first_off != 0 || first_take != COW_PAGE_BYTES {
            edge_state(&self.pages, first_page)
        } else {
            None
        };
        let last_len = ((end_off - 1) & 4095) as usize + 1;
        let last_edge = if last_page != first_page && last_len < COW_PAGE_BYTES {
            edge_state(&self.pages, last_page)
        } else {
            None
        };

        let saved_cursor = self.slabs.cursor;
        let can_use_prealloc_edges = self.slabs.free_slots()
            >= usize::from(first_edge == Some(true)) + usize::from(last_edge == Some(true));

        let mut stage_edge = |slabs: &mut CowSlabPool,
                              page_idx: u64,
                              kind: Option<bool>|
         -> Result<StagedEdge, CowRejectReason> {
            match kind {
                None => Ok(StagedEdge::None),
                Some(false) => Ok(StagedEdge::Zero),
                Some(true) if can_use_prealloc_edges => {
                    let (slot, from_free) = slabs.take_preallocated_slot_tracked();
                    if !read_backing(
                        page_idx.saturating_mul(COW_PAGE_BYTES as u64),
                        slabs.slot_slice_mut(slot),
                    ) {
                        slabs.slot_slice_mut(slot).fill(0);
                        if from_free {
                            slabs.free.push(slot);
                        }
                        slabs.cursor = saved_cursor;
                        return Err(CowRejectReason::BackingReadFailed);
                    }
                    Ok(StagedEdge::PreallocSlot { slot, from_free })
                }
                Some(true) => {
                    let mut page =
                        try_alloc_zeroed(COW_PAGE_BYTES).ok_or(CowRejectReason::AllocFailed)?;
                    if !read_backing(page_idx.saturating_mul(COW_PAGE_BYTES as u64), &mut page) {
                        return Err(CowRejectReason::BackingReadFailed);
                    }
                    Ok(StagedEdge::OwnedBuf(page))
                }
            }
        };

        let rollback_edges = |slabs: &mut CowSlabPool, a: StagedEdge, b: StagedEdge| {
            let mut restored_cursor = false;
            for edge in [b, a] {
                if let StagedEdge::PreallocSlot { slot, from_free } = edge {
                    slabs.slot_slice_mut(slot).fill(0);
                    if from_free {
                        slabs.free.push(slot);
                    } else {
                        restored_cursor = true;
                    }
                }
            }
            if restored_cursor {
                slabs.cursor = saved_cursor;
            }
        };

        let mut staged_first = stage_edge(&mut self.slabs, first_page, first_edge)?;
        let mut staged_last = match stage_edge(&mut self.slabs, last_page, last_edge) {
            Ok(s) => s,
            Err(e) => {
                rollback_edges(&mut self.slabs, staged_first, StagedEdge::None);
                return Err(e);
            }
        };

        // 3. Fallibly pre-allocate all slabs required for `new_pages` into a local staging vector
        //    while enforcing the live host heap reserve before every allocation.
        let mut new_slabs: Vec<Box<[u8]>> = Vec::new();
        let mut added_slab_bytes = 0usize;
        if new_pages > 0 {
            let staged_prealloc_used =
                usize::from(matches!(staged_first, StagedEdge::PreallocSlot { .. }))
                    + usize::from(matches!(staged_last, StagedEdge::PreallocSlot { .. }));
            let tail_free = self.slabs.free_slots();
            let needed_new_after_staged = new_pages.saturating_sub(staged_prealloc_used);
            let mut deficit = needed_new_after_staged.saturating_sub(tail_free);
            let shared_rem = budget.max_pages.saturating_sub(budget.used_pages);
            let local_rem = self.max_pages.saturating_sub(self.page_count());
            let mut rem_budget = shared_rem
                .min(local_rem)
                .saturating_sub(tail_free.saturating_add(staged_prealloc_used));
            let index_bytes = new_pages.saturating_mul(COW_INDEX_BYTES_PER_PAGE);

            if deficit == 0 {
                let need = budget.host_reserve_bytes.saturating_add(index_bytes);
                if host_free_bytes() < need {
                    rollback_edges(&mut self.slabs, staged_first, staged_last);
                    return Err(CowRejectReason::HostMemoryLow);
                }
            } else {
                while deficit > 0 {
                    let next_chunk_idx = self.slabs.chunks.len().saturating_add(new_slabs.len());
                    if next_chunk_idx >= COW_MAX_CHUNK_COUNT {
                        rollback_edges(&mut self.slabs, staged_first, staged_last);
                        return Err(CowRejectReason::BudgetExceeded);
                    }
                    let ramp = (16usize << next_chunk_idx.min(4)).min(self.slabs.slab_max_pages);
                    let slab_pages = ramp.min(rem_budget).max(1);
                    let slab_bytes = match slab_pages.checked_mul(COW_PAGE_BYTES) {
                        Some(b) => b,
                        None => {
                            rollback_edges(&mut self.slabs, staged_first, staged_last);
                            return Err(CowRejectReason::AllocFailed);
                        }
                    };
                    let need = budget
                        .host_reserve_bytes
                        .saturating_add(slab_bytes)
                        .saturating_add(index_bytes);
                    if host_free_bytes() < need {
                        rollback_edges(&mut self.slabs, staged_first, staged_last);
                        return Err(CowRejectReason::HostMemoryLow);
                    }
                    if new_slabs.try_reserve(1).is_err() {
                        rollback_edges(&mut self.slabs, staged_first, staged_last);
                        return Err(CowRejectReason::AllocFailed);
                    }
                    let Some(slab) = try_alloc_zeroed(slab_bytes) else {
                        rollback_edges(&mut self.slabs, staged_first, staged_last);
                        return Err(CowRejectReason::AllocFailed);
                    };
                    new_slabs.push(slab);
                    added_slab_bytes = added_slab_bytes.saturating_add(slab_bytes);
                    deficit = deficit.saturating_sub(slab_pages);
                    rem_budget = rem_budget.saturating_sub(slab_pages);
                }
                if self.slabs.chunks.try_reserve(new_slabs.len()).is_err() {
                    rollback_edges(&mut self.slabs, staged_first, staged_last);
                    return Err(CowRejectReason::AllocFailed);
                }
            }
        }

        // 4. Commit slabs and page bytes infallibly now that capacity, backing reads, and slabs
        //    are all secured, using a single BTreeMap Entry lookup per page.
        if !new_slabs.is_empty() {
            self.slabs.chunks.extend(new_slabs);
            self.slabs.slab_bytes = self.slabs.slab_bytes.saturating_add(added_slab_bytes);
            budget.slab_bytes = budget.slab_bytes.saturating_add(added_slab_bytes);
        }

        let mut off = byte_off;
        let mut pos = 0usize;
        while pos < src.len() {
            let page_idx = off >> 12;
            let page_off = (off & 4095) as usize;
            let take = (src.len() - pos).min(COW_PAGE_BYTES - page_off);
            let slot = match self.pages.entry(page_idx) {
                Entry::Occupied(occ) if *occ.get() != COW_DROPPED => *occ.get(),
                Entry::Occupied(mut occ) => {
                    let slot = self.slabs.init_new_page_slot(
                        page_idx,
                        first_page,
                        last_page,
                        &mut staged_first,
                        &mut staged_last,
                    );
                    *occ.get_mut() = slot;
                    self.slabs.dropped -= 1;
                    budget.used_pages = budget.used_pages.saturating_add(1);
                    slot
                }
                Entry::Vacant(vac) => {
                    let slot = self.slabs.init_new_page_slot(
                        page_idx,
                        first_page,
                        last_page,
                        &mut staged_first,
                        &mut staged_last,
                    );
                    vac.insert(slot);
                    budget.used_pages = budget.used_pages.saturating_add(1);
                    slot
                }
            };
            let dst_page = self.slabs.slot_slice_mut(slot);
            dst_page[page_off..page_off + take].copy_from_slice(&src[pos..pos + take]);
            off = off.saturating_add(take as u64);
            pos += take;
        }
        Ok(())
    }

    /// Inserts or overwrites one full 4 KiB page directly into slab storage without reading backing.
    pub(crate) fn push_page(&mut self, page_idx: u64, page: &[u8; COW_PAGE_BYTES]) -> bool {
        let alloc_new_slab = |slabs: &mut CowSlabPool| -> Option<u32> {
            if slabs.free_slots() == 0 {
                let next_chunk_idx = slabs.chunks.len();
                if next_chunk_idx >= COW_MAX_CHUNK_COUNT {
                    return None;
                }
                let ramp = (16usize << next_chunk_idx.min(4)).min(slabs.slab_max_pages);
                let slab_bytes = ramp * COW_PAGE_BYTES;
                let slab = try_alloc_zeroed(slab_bytes)?;
                slabs.chunks.push(slab);
                slabs.slab_bytes = slabs.slab_bytes.saturating_add(slab_bytes);
            }
            let slot = slabs.take_preallocated_slot();
            slabs.slot_slice_mut(slot).copy_from_slice(page);
            Some(slot)
        };

        let at_cap = self.page_count() >= self.max_pages;
        match self.pages.entry(page_idx) {
            Entry::Occupied(occ) if *occ.get() != COW_DROPPED => {
                self.slabs.slot_slice_mut(*occ.get()).copy_from_slice(page);
                true
            }
            Entry::Occupied(mut occ) => {
                if at_cap {
                    return false;
                }
                let Some(slot) = alloc_new_slab(&mut self.slabs) else {
                    return false;
                };
                *occ.get_mut() = slot;
                self.slabs.dropped -= 1;
                true
            }
            Entry::Vacant(vac) => {
                if at_cap {
                    return false;
                }
                let Some(slot) = alloc_new_slab(&mut self.slabs) else {
                    return false;
                };
                vac.insert(slot);
                true
            }
        }
    }

    /// Populates `out` with dirty/dropped runs in ascending page order reusing `out` capacity.
    pub fn runs_into(&self, out: &mut Vec<CowRun>) {
        collect_cow_runs_into(&self.pages, out);
    }

    /// Consumes this overlay and moves its `BTreeMap` and 1 MiB slabs directly into an immutable
    /// [`FrozenCowLayer`] in O(1) with zero page copies or heap reallocations.
    pub fn into_frozen(self) -> FrozenCowLayer {
        FrozenCowLayer {
            pages: self.pages,
            chunks: self.slabs.chunks,
            slab_bytes: self.slabs.slab_bytes,
        }
    }

    /// Clones this overlay's map and 1 MiB slabs into an immutable [`FrozenCowLayer`] suitable
    /// for sharing read-only across clones restored from the same base snapshot.
    pub fn freeze_layer(&self) -> FrozenCowLayer {
        FrozenCowLayer {
            pages: self.pages.clone(),
            chunks: self.slabs.chunks.clone(),
            slab_bytes: self.slabs.slab_bytes,
        }
    }
}

/// Immutable slab-backed set of frozen 4 KiB dirty disk pages captured at a base snapshot boundary.
///
/// Reuses the same `BTreeMap<u64, u32>` + contiguous 1 MiB slab storage as [`CowOverlay`] so real
/// multi-hundred-MiB Windows base boot layers freeze in O(1) via [`CowOverlay::into_frozen`] and
/// restore without any single giant contiguous heap allocation. Multiple clones share an
/// `Arc<FrozenCowLayer>` read-only while routing all new writes into each clone's private
/// [`CowOverlay`].
#[derive(Clone, Debug, Default)]
pub struct FrozenCowLayer {
    pages: BTreeMap<u64, u32>,
    chunks: Vec<Box<[u8]>>,
    slab_bytes: usize,
}

impl PartialEq for FrozenCowLayer {
    fn eq(&self, other: &Self) -> bool {
        self.pages.len() == other.pages.len() && self.pages().eq(other.pages())
    }
}

impl Eq for FrozenCowLayer {}

impl FrozenCowLayer {
    /// Creates an empty frozen CoW layer.
    pub const fn empty() -> Self {
        Self {
            pages: BTreeMap::new(),
            chunks: Vec::new(),
            slab_bytes: 0,
        }
    }

    /// Builds a slab-backed [`FrozenCowLayer`] from any iterator of `(page_idx, page_bytes)`
    /// entries, packing into 1 MiB slabs (keeping the last entry if duplicate `page_idx` values
    /// appear).
    pub fn from_pages<I>(pages: I) -> Self
    where
        I: IntoIterator<Item = (u64, [u8; COW_PAGE_BYTES])>,
    {
        let mut overlay = CowOverlay::new(usize::MAX);
        for (page_idx, page) in pages {
            let _ = overlay.push_page(page_idx, &page);
        }
        overlay.into_frozen()
    }

    fn slot_array(&self, slot: u32) -> &[u8; COW_PAGE_BYTES] {
        if slot == COW_DROPPED {
            return &COW_ZEROS;
        }
        let chunk = (slot >> 8) as usize;
        let page = (slot & 0xFF) as usize;
        let start = page * COW_PAGE_BYTES;
        self.chunks[chunk][start..start + COW_PAGE_BYTES]
            .try_into()
            .expect("CoW slab page slice is always 4096 bytes")
    }

    /// Number of frozen 4 KiB pages stored in this layer.
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// Number of contiguous slab allocations owned by this layer.
    pub fn slab_count(&self) -> usize {
        self.chunks.len()
    }

    /// Total slab payload bytes owned by this layer.
    pub const fn slab_bytes(&self) -> usize {
        self.slab_bytes
    }

    /// Sorted iterator over `(page_idx, page_bytes)` entries for deterministic snapshot encoding.
    pub fn pages(&self) -> impl Iterator<Item = (u64, &[u8; COW_PAGE_BYTES])> + '_ {
        self.pages
            .iter()
            .map(|(&page_idx, &slot)| (page_idx, self.slot_array(slot)))
    }

    /// Populates `out` with runs in ascending page order reusing `out` capacity with zero
    /// steady-state heap allocations.
    pub fn runs_into(&self, out: &mut Vec<CowRun>) {
        collect_cow_runs_into(&self.pages, out);
    }

    /// The pages in the order of their numbers, as ranges.
    pub fn runs(&self) -> Vec<CowRun> {
        let mut runs = Vec::new();
        self.runs_into(&mut runs);
        runs
    }

    /// Populates `out` with physical slab indices in ascending page order reusing `out` capacity.
    pub fn places_into(&self, out: &mut Vec<u32>) {
        out.clear();
        for &slot in self.pages.values() {
            if slot != COW_DROPPED {
                out.push(slot);
            }
        }
    }

    /// The places of the pages with memory, in the order of their numbers. See [`Self::page_at`].
    pub fn places(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.pages.len());
        self.places_into(&mut out);
        out
    }

    pub fn page_at(&self, place: u32) -> &[u8; COW_PAGE_BYTES] {
        self.slot_array(place)
    }

    /// Looks up a single frozen 4 KiB page by `page_idx`.
    pub fn get_page(&self, page_idx: u64) -> Option<&[u8; COW_PAGE_BYTES]> {
        self.pages.get(&page_idx).map(|&slot| self.slot_array(slot))
    }

    /// Reads `dst.len()` bytes starting at `byte_off`, serving frozen base pages from this layer
    /// and coalescing clean spans into `read_backing`.
    pub fn read_range<F>(&self, byte_off: u64, dst: &mut [u8], read_backing: F) -> bool
    where
        F: FnMut(u64, &mut [u8]) -> bool,
    {
        read_slab_map_range(&self.pages, &self.chunks, byte_off, dst, read_backing)
    }
}

fn collect_cow_runs_into(pages: &BTreeMap<u64, u32>, out: &mut Vec<CowRun>) {
    out.clear();
    for (&page, &slot) in pages {
        let dropped = slot == COW_DROPPED;
        match out.last_mut() {
            Some(run)
                if run.dropped == dropped
                    && run.first + u64::from(run.pages) == page
                    && run.pages < u32::MAX =>
            {
                run.pages += 1;
            }
            _ => out.push(CowRun {
                first: page,
                pages: 1,
                dropped,
            }),
        }
    }
}

/// Changed pages of a disk with following numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CowRun {
    pub first: u64,
    pub pages: u32,
    /// The guest dropped these pages. They read as zeros and have no memory.
    pub dropped: bool,
}

/// Makes a [`FrozenCowLayer`] again from its ranges and its pages.
pub struct LayerBuilder {
    layer: CowOverlay,
    runs: Vec<CowRun>,
    /// The next range and the next page in it.
    at: (usize, u32),
}

impl LayerBuilder {
    pub fn new(runs: Vec<CowRun>) -> Self {
        Self {
            layer: CowOverlay::new_shared(),
            runs,
            at: (0, 0),
        }
    }

    /// So many pages must come.
    pub fn pages(&self) -> usize {
        self.runs
            .iter()
            .filter(|run| !run.dropped)
            .map(|run| run.pages as usize)
            .sum()
    }

    /// Goes on to the next page with memory.
    fn skip(&mut self) -> Option<u64> {
        loop {
            let run = self.runs.get(self.at.0)?;
            if self.at.1 == run.pages {
                self.at = (self.at.0 + 1, 0);
                continue;
            }
            let page = run.first.checked_add(self.at.1.into())?;
            self.at.1 += 1;
            if !run.dropped {
                return Some(page);
            }
            self.layer.slabs.dropped +=
                usize::from(self.layer.pages.insert(page, COW_DROPPED).is_none());
        }
    }

    /// Takes the next page. Returns false when the RAM is full or no page is missing.
    pub fn add(&mut self, page: &[u8; COW_PAGE_BYTES]) -> bool {
        self.skip()
            .is_some_and(|number| self.layer.push_page(number, page))
    }

    /// `None`: a page is missing.
    pub fn finish(mut self) -> Option<FrozenCowLayer> {
        self.skip().is_none().then(|| self.layer.into_frozen())
    }
}

/// Per-clone private writable [`CowOverlay`] stacked over a shared immutable [`FrozenCowLayer`]
/// and read-only source disk backing (`private -> base -> backing`).
#[derive(Clone, Debug)]
pub struct LayeredCowOverlay {
    base: Arc<FrozenCowLayer>,
    private: CowOverlay,
}

impl LayeredCowOverlay {
    /// Creates a fresh clone overlay with a standalone `max_pages` private budget.
    pub fn new(base: Arc<FrozenCowLayer>, max_pages: usize) -> Self {
        Self {
            base,
            private: CowOverlay::new(max_pages),
        }
    }

    /// Creates a fresh clone overlay governed by an external shared [`CowBudget`].
    pub fn new_shared(base: Arc<FrozenCowLayer>) -> Self {
        Self {
            base,
            private: CowOverlay::new_shared(),
        }
    }

    /// Number of dirty 4 KiB pages written privately by this clone.
    pub fn private_page_count(&self) -> usize {
        self.private.page_count()
    }

    /// Number of frozen 4 KiB pages in the shared immutable base layer.
    pub fn base_page_count(&self) -> usize {
        self.base.page_count()
    }

    /// Borrows this clone's private writable [`CowOverlay`].
    pub const fn private_overlay(&self) -> &CowOverlay {
        &self.private
    }

    /// Consumes this layered overlay and returns its private writable [`CowOverlay`] with zero
    /// copies (e.g. `cow.into_private().into_frozen()` when freezing a base boot layer).
    pub fn into_private(self) -> CowOverlay {
        self.private
    }

    /// Reads `dst` through `private -> base -> read_backing` without mutating any layer.
    pub fn read_range<F>(&self, byte_off: u64, dst: &mut [u8], mut read_backing: F) -> bool
    where
        F: FnMut(u64, &mut [u8]) -> bool,
    {
        if dst.is_empty() {
            return true;
        }
        if self.private.pages.is_empty() {
            return self.base.read_range(byte_off, dst, read_backing);
        }
        if self.base.pages.is_empty() {
            return self.private.read_range(byte_off, dst, read_backing);
        }
        let first_page = byte_off >> 12;
        let Some(end_byte_inclusive) = byte_off.checked_add((dst.len() - 1) as u64) else {
            return false;
        };
        let last_page = end_byte_inclusive >> 12;
        let mut priv_it = self.private.pages.range(first_page..=last_page).peekable();
        let mut base_it = self.base.pages.range(first_page..=last_page).peekable();

        let mut off = byte_off;
        let mut pos = 0usize;
        while pos < dst.len() {
            let page_start;
            let from_priv;
            let slot = match (priv_it.peek(), base_it.peek()) {
                (None, None) => break,
                (Some(&(&pp, &pslot)), None) => {
                    priv_it.next();
                    page_start = pp << 12;
                    from_priv = true;
                    pslot
                }
                (None, Some(&(&bp, &bslot))) => {
                    base_it.next();
                    page_start = bp << 12;
                    from_priv = false;
                    bslot
                }
                (Some(&(&pp, &pslot)), Some(&(&bp, &bslot))) => {
                    if pp <= bp {
                        priv_it.next();
                        if pp == bp {
                            base_it.next();
                        }
                        page_start = pp << 12;
                        from_priv = true;
                        pslot
                    } else {
                        base_it.next();
                        page_start = bp << 12;
                        from_priv = false;
                        bslot
                    }
                }
            };
            let page = if from_priv {
                slab_slot_slice(&self.private.slabs.chunks, slot)
            } else {
                slab_slot_slice(&self.base.chunks, slot)
            };
            if !copy_overlay_page_step(page_start, page, &mut off, &mut pos, dst, &mut read_backing)
            {
                return false;
            }
        }
        if pos < dst.len() {
            return read_backing(off, &mut dst[pos..]);
        }
        true
    }

    /// Atomically writes `src` strictly into this clone's private overlay, staging clean partial
    /// edge pages through `base -> read_backing` so neither `base` nor `read_backing` is mutated.
    pub fn write_range<F>(&mut self, byte_off: u64, src: &[u8], mut read_backing: F) -> bool
    where
        F: FnMut(u64, &mut [u8]) -> bool,
    {
        self.private.write_range(byte_off, src, |off, buf| {
            self.base.read_range(off, buf, &mut read_backing)
        })
    }

    /// See [`CowOverlay::drop_range`]. The common layer stays as it is.
    pub fn drop_range(&mut self, byte_off: u64, len: u64, budget: &mut CowBudget) {
        self.private.drop_range(byte_off, len, budget);
    }

    /// Budgeted variant of [`Self::write_range`] governed by a shared [`CowBudget`].
    pub fn write_range_budgeted<H, F>(
        &mut self,
        byte_off: u64,
        src: &[u8],
        budget: &mut CowBudget,
        host_free_bytes: H,
        mut read_backing: F,
    ) -> Result<(), CowRejectReason>
    where
        H: FnMut() -> usize,
        F: FnMut(u64, &mut [u8]) -> bool,
    {
        self.private
            .write_range_budgeted(byte_off, src, budget, host_free_bytes, |off, buf| {
                self.base.read_range(off, buf, &mut read_backing)
            })
    }
}

#[derive(Clone, Copy)]
struct CqeEntry {
    sq_id: u16,
    sq_head: u16,
    cid: u16,
    dw0: u32,
    status: u16,
}

#[derive(Clone, Copy, Debug, Default)]
struct QueueState {
    base_gpa: u64,
    size: u16, // number of entries (1-based)
    head: u16,
    tail: u16,
    cq_idx: u16, // target CQ index (0-based into io_cq)
    phase: bool,
    ien: bool,
    enabled: bool,
}

impl QueueState {
    /// Returns true when a CQ can take one more entry. One slot always stays empty, because a
    /// ring with `head == tail` is an empty ring.
    fn has_room(&self) -> bool {
        self.enabled && self.size >= 2 && (self.tail + 1) % self.size != self.head
    }

    fn has_unread(&self) -> bool {
        self.enabled && self.head != self.tail
    }
}

const MAX_IO_QUEUES: usize = 4;
/// Maximum concurrent Asynchronous Event Requests (matches Identify Controller `AERL = 3`).
const MAX_PENDING_AERS: usize = 4;
/// Largest 0-based queue size (`CAP.MQES`). A ring needs two entries, so zero is invalid.
const MQES: u32 = 63;
/// `CSTS.CFS`: the controller hit a fatal error and waits for a reset.
const CSTS_CFS: u32 = 1 << 1;
/// Command Specific status "Invalid Queue Size".
const INVALID_QUEUE_SIZE: u16 = 0x0102;
/// Generic status "Invalid Field in Command".
const INVALID_FIELD: u16 = 0x0002;
/// Generic status "Data Transfer Error".
const DATA_TRANSFER_ERROR: u16 = 0x0004;
/// Generic status "Internal Error".
const INTERNAL_ERROR: u16 = 0x0006;
/// Generic status "Command Abort Requested" (NVMe 1.4c §5.1).
const COMMAND_ABORT_REQUESTED: u16 = 0x0007;
/// Generic status "Invalid Namespace or Format".
const INVALID_NAMESPACE: u16 = 0x000B;
/// Generic status "Command Sequence Error".
const COMMAND_SEQUENCE_ERROR: u16 = 0x000C;
/// Generic status "LBA Out of Range".
const LBA_OUT_OF_RANGE: u16 = 0x0080;
/// Command Specific status "Invalid Queue Identifier".
const INVALID_QUEUE_ID: u16 = 0x0101;
/// Command Specific status "Asynchronous Event Request Limit Exceeded".
const AER_LIMIT_EXCEEDED: u16 = 0x0105;
/// Command Specific status "Invalid Log Page".
const INVALID_LOG_PAGE: u16 = 0x0109;
/// Command Specific status "Invalid Queue Deletion".
const INVALID_QUEUE_DELETION: u16 = 0x010C;

#[derive(Clone, Copy, Debug)]
struct FeatureRegs {
    arbitration: u32,
    power_mgmt: u32,
    temp_thresh: u32,
    error_recovery: u32,
    irq_coalescing: u32,
    irq_vec_cfg: u32,
    write_atomicity: u32,
    async_event_cfg: u32,
}

impl Default for FeatureRegs {
    fn default() -> Self {
        Self {
            arbitration: 0,
            power_mgmt: 0,
            temp_thresh: 343, // 70 C warning threshold in Kelvin
            error_recovery: 0,
            irq_coalescing: 0,
            irq_vec_cfg: 0,
            write_atomicity: 0,
            async_event_cfg: 0,
        }
    }
}

/// How the guest gives its requests to the drive. A drive with one request at a time makes the others wait.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Doorbells {
    /// Signals of the guest for new requests.
    pub count: u64,
    /// The open requests at these signals, added up.
    pub requests: u64,
    /// The largest number of open requests at one signal.
    pub most: u16,
}

#[derive(Default)]
struct ScratchBuf(Vec<u8>);

impl ScratchBuf {
    fn unzeroed(&mut self, len: usize) -> &mut [u8] {
        let want = len.max(NVME_MAX_TRANSFER_BYTES);
        if self.0.capacity() < want {
            self.0.reserve_exact(want.saturating_sub(self.0.len()));
        }
        if self.0.len() < len {
            self.0.resize(len, 0);
        }
        &mut self.0[..len]
    }

    fn zeroed(&mut self, len: usize) -> &mut [u8] {
        let slice = self.unzeroed(len);
        slice.fill(0);
        slice
    }

    fn scrub(&mut self) {
        self.0.fill(0);
    }
}

impl Clone for ScratchBuf {
    fn clone(&self) -> Self {
        Self(Vec::new())
    }
}

impl core::fmt::Debug for ScratchBuf {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("ScratchBuf")
            .field(&self.0.capacity())
            .finish()
    }
}

#[derive(Clone, Debug)]
pub struct VirtualNvme {
    namespaces: Vec<NvmeNamespaceSpec>,
    cc: u32,
    csts: u32,
    intms: u32,
    aqa: u32,
    asq: u64,
    acq: u64,
    admin_sq: QueueState,
    admin_cq: QueueState,
    io_sq: [QueueState; MAX_IO_QUEUES],
    io_cq: [QueueState; MAX_IO_QUEUES],
    next_sq: [usize; MAX_IO_QUEUES], // per CQ: the SQ index that takes the next free slot
    num_queues_granted: Option<(u16, u16)>, // (nsqa_0based, ncqa_0based)
    io_queues_created: bool,
    pending_aers: Vec<u16>,
    pending_admin_cqes: VecDeque<(u16, u16, u32, u16)>, // (sq_head, cid, dw0, status)
    features: FeatureRegs,
    interrupting_cqe_posts: u64,
    doorbells: Doorbells,
    io_scratch: ScratchBuf,
    pub irq_pending: bool,
}

impl VirtualNvme {
    pub fn new(total_sectors: u64) -> Self {
        Self::new_namespaces(vec![total_sectors])
    }

    pub fn new_namespaces(ns_sectors: Vec<u64>) -> Self {
        let specs = if ns_sectors.is_empty() {
            vec![NvmeNamespaceSpec::from_identity(0, b"cranos-default-ns-1")]
        } else {
            let mut buf = [0u8; 40];
            const PREFIX: &[u8] = b"cranos-default-ns-";
            buf[..PREFIX.len()].copy_from_slice(PREFIX);
            ns_sectors
                .into_iter()
                .enumerate()
                .map(|(i, sectors)| {
                    let mut n = i + 1;
                    let mut rev = [0u8; 20];
                    let mut rpos = rev.len();
                    loop {
                        rpos -= 1;
                        rev[rpos] = b'0' + (n % 10) as u8;
                        n /= 10;
                        if n == 0 {
                            break;
                        }
                    }
                    let dlen = rev.len() - rpos;
                    buf[PREFIX.len()..PREFIX.len() + dlen].copy_from_slice(&rev[rpos..]);
                    NvmeNamespaceSpec::from_identity(sectors, &buf[..PREFIX.len() + dlen])
                })
                .collect()
        };
        Self::new_namespace_specs(specs)
    }

    /// Creates a Virtual NVMe controller with explicit per-namespace stable identities.
    pub fn new_namespace_specs(specs: Vec<NvmeNamespaceSpec>) -> Self {
        let cq_init = QueueState {
            phase: true,
            ..QueueState::default()
        };
        let namespaces = if specs.is_empty() {
            vec![NvmeNamespaceSpec::from_identity(0, b"cranos-default-ns-1")]
        } else {
            specs
        };
        Self {
            namespaces,
            cc: 0,
            csts: 0,
            intms: 0,
            aqa: 0,
            asq: 0,
            acq: 0,
            admin_sq: QueueState::default(),
            admin_cq: cq_init,
            io_sq: [QueueState::default(); MAX_IO_QUEUES],
            io_cq: [cq_init; MAX_IO_QUEUES],
            next_sq: [0; MAX_IO_QUEUES],
            num_queues_granted: None,
            io_queues_created: false,
            pending_aers: Vec::new(),
            pending_admin_cqes: VecDeque::new(),
            features: FeatureRegs::default(),
            interrupting_cqe_posts: 0,
            doorbells: Doorbells::default(),
            io_scratch: ScratchBuf::default(),
            irq_pending: false,
        }
    }

    /// Number of currently queued Asynchronous Event Requests awaiting events or reset.
    pub fn pending_aer_count(&self) -> usize {
        self.pending_aers.len()
    }

    pub fn read32(&self, off: u64) -> u32 {
        // NVMe 1.4 CAP register:
        //   MQES=63 (64 entries), CQR=1, TO=10 (5s), DSTRD=0 (4B stride),
        //   CSS=1<<37 (NVM Command Set), MPSMIN=MPSMAX=0 (`prp_transfer` walks 4 KiB pages).
        let cap: u64 = u64::from(MQES) | (1u64 << 16) | (10u64 << 24) | (1u64 << 37);
        match off {
            0x00 => cap as u32,
            0x04 => (cap >> 32) as u32,
            0x08 => 0x0001_0400, // NVMe 1.4.0
            0x0C | 0x10 => self.intms,
            0x14 => self.cc,
            0x1C => self.csts,
            0x24 => self.aqa,
            0x28 => self.asq as u32,
            0x2C => (self.asq >> 32) as u32,
            0x30 => self.acq as u32,
            0x34 => (self.acq >> 32) as u32,
            _ => 0,
        }
    }

    fn has_unread_interrupting_cq(&self) -> bool {
        (self.csts & 1) != 0
            && (self.admin_cq.has_unread() || self.io_cq.iter().any(|q| q.ien && q.has_unread()))
    }

    /// Monotonic count of completions successfully written to an interrupting CQ (`Admin CQ` or
    /// an I/O CQ created with `CDW11.IEN = 1`). Used by PCI/MSI routing to detect genuine new
    /// completion events across both SQ and CQ head doorbells.
    pub const fn interrupting_cqe_posts(&self) -> u64 {
        self.interrupting_cqe_posts
    }

    /// The signals of the I/O queues since the start of this guest.
    pub const fn doorbells(&self) -> Doorbells {
        self.doorbells
    }

    /// Returns `true` when the controller is ready (`CSTS.RDY = 1`), vector 0 is unmasked
    /// (`INTMS` bit 0 clear), and at least one interrupting CQ has unread completions.
    pub fn irq_asserted(&self) -> bool {
        (self.intms & 1) == 0 && self.has_unread_interrupting_cq()
    }

    pub fn write32<M: NvmeGuestMem, B: NvmeBackend>(
        &mut self,
        off: u64,
        val: u32,
        mem: &mut M,
        backend: &mut B,
    ) {
        match off {
            0x0C => self.intms |= val,
            0x10 => self.intms &= !val,
            0x14 => {
                let was_en = (self.cc & 1) != 0;
                self.cc = val;
                let now_en = (val & 1) != 0;
                let asqs = ((self.aqa & 0x0FFF) + 1) as u16;
                let acqs = (((self.aqa >> 16) & 0x0FFF) + 1) as u16;
                if now_en && !was_en && (asqs < 2 || acqs < 2) {
                    // A one-entry ring can never carry a command or a completion.
                    self.csts = CSTS_CFS;
                    self.irq_pending = false;
                } else if now_en && !was_en {
                    self.admin_sq = QueueState {
                        base_gpa: self.asq & !0xFFF,
                        size: asqs,
                        head: 0,
                        tail: 0,
                        cq_idx: 0,
                        phase: true,
                        ien: false,
                        enabled: true,
                    };
                    self.admin_cq = QueueState {
                        base_gpa: self.acq & !0xFFF,
                        size: acqs,
                        head: 0,
                        tail: 0,
                        cq_idx: 0,
                        phase: true,
                        ien: true,
                        enabled: true,
                    };
                    self.next_sq = [0; MAX_IO_QUEUES];
                    self.num_queues_granted = None;
                    self.io_queues_created = false;
                    self.pending_aers.clear();
                    self.pending_admin_cqes.clear();
                    self.features = FeatureRegs::default();
                    self.io_scratch.scrub();
                    self.irq_pending = false;
                    self.csts = 1; // RDY=1
                } else if !now_en {
                    self.csts = 0;
                    if was_en {
                        self.intms = 0;
                    }
                    self.irq_pending = false;
                    self.admin_sq = QueueState::default();
                    self.admin_cq = QueueState {
                        phase: true,
                        ..QueueState::default()
                    };
                    self.io_sq = [QueueState::default(); MAX_IO_QUEUES];
                    self.io_cq = [QueueState {
                        phase: true,
                        ..QueueState::default()
                    }; MAX_IO_QUEUES];
                    self.next_sq = [0; MAX_IO_QUEUES];
                    self.num_queues_granted = None;
                    self.io_queues_created = false;
                    self.pending_aers.clear();
                    self.pending_admin_cqes.clear();
                    self.features = FeatureRegs::default();
                    self.io_scratch.scrub();
                }
                if ((val >> 14) & 3) != 0 {
                    // SHN requested -> immediately report shutdown complete (SHST=2).
                    self.csts = (self.csts & !0x0C) | 0x08;
                }
            }
            0x24 => self.aqa = val,
            0x28 => self.asq = (self.asq & 0xFFFF_FFFF_0000_0000) | u64::from(val & !0xFFF),
            0x2C => self.asq = (self.asq & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32),
            0x30 => self.acq = (self.acq & 0xFFFF_FFFF_0000_0000) | u64::from(val & !0xFFF),
            0x34 => self.acq = (self.acq & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32),
            // Doorbells (DSTRD = 0 => stride = 4 bytes: QID y -> SQ tail 0x1000+8y, CQ head 0x1004+8y)
            0x1000 => {
                if self.admin_sq.enabled && self.admin_sq.size > 0 {
                    self.admin_sq.tail = (val as u16) % self.admin_sq.size;
                    self.process_admin(mem);
                }
            }
            0x1004 => {
                if self.admin_cq.enabled && self.admin_cq.size > 0 {
                    self.admin_cq.head = (val as u16) % self.admin_cq.size;
                    self.process_admin(mem);
                    if !self.has_unread_interrupting_cq() {
                        self.irq_pending = false;
                    }
                }
            }
            0x1008..=0x1027 => {
                let rel = (off - 0x1008) as usize;
                let idx = rel / 8;
                let is_cq = (rel & 4) != 0;
                if idx < MAX_IO_QUEUES {
                    if is_cq {
                        if self.io_cq[idx].enabled && self.io_cq[idx].size > 0 {
                            self.io_cq[idx].head = (val as u16) % self.io_cq[idx].size;
                            self.process_io(idx, mem, backend);
                            if !self.has_unread_interrupting_cq() {
                                self.irq_pending = false;
                            }
                        }
                    } else if self.io_sq[idx].enabled && self.io_sq[idx].size > 0 {
                        let sq = &mut self.io_sq[idx];
                        sq.tail = (val as u16) % sq.size;
                        let open = (sq.tail + sq.size - sq.head) % sq.size;
                        self.doorbells.count += 1;
                        self.doorbells.requests += u64::from(open);
                        self.doorbells.most = self.doorbells.most.max(open);
                        self.process_io(usize::from(self.io_sq[idx].cq_idx), mem, backend);
                    }
                }
            }
            _ => {}
        }
    }

    /// The missing blocks can be there now, so the commands that wait for them run again.
    pub fn go_on<M: NvmeGuestMem, B: NvmeBackend>(&mut self, mem: &mut M, backend: &mut B) {
        (0..MAX_IO_QUEUES).for_each(|cq_idx| self.process_io(cq_idx, mem, backend));
    }

    /// Writes one completion. The caller checks `has_room` before it runs the command. A failed
    /// guest write leaves the CQ and the interrupt untouched and returns false.
    fn post_cqe<M: NvmeGuestMem>(
        cq: &mut QueueState,
        entry: CqeEntry,
        mem: &mut M,
        irq_pending: &mut bool,
        interrupting_cqe_posts: &mut u64,
    ) -> bool {
        let mut cqe = [0u8; 16];
        cqe[0..4].copy_from_slice(&entry.dw0.to_le_bytes());
        cqe[8..10].copy_from_slice(&entry.sq_head.to_le_bytes());
        cqe[10..12].copy_from_slice(&entry.sq_id.to_le_bytes());
        cqe[12..14].copy_from_slice(&entry.cid.to_le_bytes());
        let sf = (entry.status << 1) | u16::from(cq.phase);
        cqe[14..16].copy_from_slice(&sf.to_le_bytes());
        let gpa = cq.base_gpa + u64::from(cq.tail) * 16;
        if !mem.write_gpa(gpa, &cqe) {
            return false;
        }
        cq.tail = (cq.tail + 1) % cq.size;
        if cq.tail == 0 {
            cq.phase = !cq.phase;
        }
        if cq.ien {
            *irq_pending = true;
            *interrupting_cqe_posts = interrupting_cqe_posts.wrapping_add(1);
        }
        true
    }

    fn process_admin<M: NvmeGuestMem>(&mut self, mem: &mut M) {
        while self.csts & CSTS_CFS == 0 && self.admin_cq.has_room() {
            if let Some((sq_head, cid, dw0, status)) = self.pending_admin_cqes.pop_front() {
                if !Self::post_cqe(
                    &mut self.admin_cq,
                    CqeEntry {
                        sq_id: 0,
                        sq_head,
                        cid,
                        dw0,
                        status,
                    },
                    mem,
                    &mut self.irq_pending,
                    &mut self.interrupting_cqe_posts,
                ) {
                    self.csts |= CSTS_CFS;
                }
                continue;
            }
            if self.admin_sq.head == self.admin_sq.tail {
                break;
            }
            let gpa = self.admin_sq.base_gpa + u64::from(self.admin_sq.head) * 64;
            let mut sqe = [0u8; 64];
            if !mem.read_gpa(gpa, &mut sqe) {
                self.csts |= CSTS_CFS;
                break;
            }
            self.admin_sq.head = (self.admin_sq.head + 1) % self.admin_sq.size;

            let opcode = sqe[0];
            let cid = u16::from_le_bytes([sqe[2], sqe[3]]);
            let nsid = u32::from_le_bytes([sqe[4], sqe[5], sqe[6], sqe[7]]);
            let prp1 = u64::from_le_bytes(sqe[24..32].try_into().unwrap());
            let prp2 = u64::from_le_bytes(sqe[32..40].try_into().unwrap());
            let cdw10 = u32::from_le_bytes(sqe[40..44].try_into().unwrap());
            let cdw11 = u32::from_le_bytes(sqe[44..48].try_into().unwrap());
            let cdw12 = u32::from_le_bytes(sqe[48..52].try_into().unwrap());
            let cdw13 = u32::from_le_bytes(sqe[52..56].try_into().unwrap());

            if opcode == 0x0C {
                // ASYNCHRONOUS EVENT REQUEST: keep queued pending without blocking subsequent
                // Admin commands; reject only when exceeding `AERL + 1`.
                if self.pending_aers.len() < MAX_PENDING_AERS {
                    self.pending_aers.push(cid);
                    continue;
                }
                let sq_head = self.admin_sq.head;
                if !Self::post_cqe(
                    &mut self.admin_cq,
                    CqeEntry {
                        sq_id: 0,
                        sq_head,
                        cid,
                        dw0: 0,
                        status: AER_LIMIT_EXCEEDED,
                    },
                    mem,
                    &mut self.irq_pending,
                    &mut self.interrupting_cqe_posts,
                ) {
                    self.csts |= CSTS_CFS;
                }
                continue;
            }

            if opcode == 0x08 {
                // ADMIN ABORT (NVMe 1.4c §5.1): if target is a pending AER on SQ 0, complete the
                // target FIRST with Command Abort Requested (0x0007), then queue the Abort CQE
                // with DW0 bit 0 = 0 (aborted) so even a 2-entry Admin CQ delivers them in order.
                let sqid = (cdw10 & 0xFFFF) as u16;
                let target_cid = (cdw10 >> 16) as u16;
                let sq_head = self.admin_sq.head;
                if sqid == 0
                    && let Some(pos) = self.pending_aers.iter().position(|&c| c == target_cid)
                {
                    self.pending_aers.remove(pos);
                    if !Self::post_cqe(
                        &mut self.admin_cq,
                        CqeEntry {
                            sq_id: 0,
                            sq_head,
                            cid: target_cid,
                            dw0: 0,
                            status: COMMAND_ABORT_REQUESTED,
                        },
                        mem,
                        &mut self.irq_pending,
                        &mut self.interrupting_cqe_posts,
                    ) {
                        self.csts |= CSTS_CFS;
                    } else {
                        self.pending_admin_cqes.push_back((sq_head, cid, 0, 0));
                    }
                } else if !Self::post_cqe(
                    &mut self.admin_cq,
                    CqeEntry {
                        sq_id: 0,
                        sq_head,
                        cid,
                        dw0: 1, // DW0 bit 0 = 1: command was not aborted
                        status: 0,
                    },
                    mem,
                    &mut self.irq_pending,
                    &mut self.interrupting_cqe_posts,
                ) {
                    self.csts |= CSTS_CFS;
                }
                continue;
            }

            let max_granted_sq = self
                .num_queues_granted
                .map_or(MAX_IO_QUEUES, |(nsqa, _)| usize::from(nsqa) + 1);
            let max_granted_cq = self
                .num_queues_granted
                .map_or(MAX_IO_QUEUES, |(_, ncqa)| usize::from(ncqa) + 1);

            let (dw0, status) = match opcode {
                0x06 => {
                    // IDENTIFY (transferred through PRP1/PRP2 with DMA error propagation)
                    let cns = cdw10 & 0xFF;
                    let buf = self.io_scratch.zeroed(4096);
                    let prep_status = match cns {
                        0x00 => {
                            if nsid >= 1 && (nsid as usize) <= self.namespaces.len() {
                                let ns = self.namespaces[(nsid - 1) as usize];
                                buf[0..8].copy_from_slice(&ns.sectors.to_le_bytes()); // NSZE
                                buf[8..16].copy_from_slice(&ns.sectors.to_le_bytes()); // NCAP
                                buf[16..24].copy_from_slice(&ns.sectors.to_le_bytes()); // NUSE
                                buf[26] = 0; // FLBAS = LBA Format 0 (512 bytes)
                                buf[104..120].copy_from_slice(&ns.nguid); // NGUID (matches CNS 0x03)
                                buf[128..132].copy_from_slice(&(9u32 << 16).to_le_bytes()); // LBAF0 512B
                                0
                            } else {
                                INVALID_NAMESPACE
                            }
                        }
                        0x01 => {
                            // Identify Controller (NVMe 1.4c Figure 251)
                            buf[0..2].copy_from_slice(&0x1B36u16.to_le_bytes()); // VID
                            buf[2..4].copy_from_slice(&0x1AF4u16.to_le_bytes()); // SSVID (matches PCI 0x2C)
                            buf[4..24].copy_from_slice(b"CRANOS-NVME-00000001"); // SN
                            buf[24..64]
                                .copy_from_slice(b"CranOS Virtual NVMe Disk                ");
                            buf[64..72].copy_from_slice(b"1.0.0   "); // FR
                            buf[77] = 5; // MDTS = 2^5 * 4 KiB = 128 KiB
                            buf[78..80].copy_from_slice(&1u16.to_le_bytes()); // CNTLID = 1
                            buf[80..84].copy_from_slice(&0x0001_0400u32.to_le_bytes()); // VER 1.4
                            buf[258] = 3; // ACL: 4 concurrent Abort commands
                            buf[259] = (MAX_PENDING_AERS - 1) as u8; // AERL = 3 (4 concurrent AERs)
                            buf[260] = 0x03; // FRMW: bit 0 = slot 1 RO, bits [3:1] = 1 slot
                            buf[261] = 0x06; // LPA: bit 1 = LID 05 CSE + bit 2 = Extended Log Page
                            buf[262] = 63; // ELPE: 64 error log entries
                            buf[512] = 0x66; // SQES (min 64B, max 64B)
                            buf[513] = 0x44; // CQES (min 16B, max 16B)
                            let nn = self.namespaces.len().max(1) as u32;
                            buf[516..520].copy_from_slice(&nn.to_le_bytes()); // NN = namespace count
                            // ONCS: bit 2 = Dataset Management only; leave Write Zeroes & others clear.
                            buf[520..522].copy_from_slice(&0x0004u16.to_le_bytes());
                            buf[525] = 0; // VWC = 0
                            let subnqn = b"nqn.2026-12.org.cranos:nvme-00000001\0";
                            buf[768..768 + subnqn.len()].copy_from_slice(subnqn);
                            buf[2048..2050].copy_from_slice(&2500u16.to_le_bytes()); // PSD0 MP=25W
                            0
                        }
                        0x02 => {
                            if nsid >= 0xFFFF_FFFE {
                                INVALID_NAMESPACE
                            } else {
                                // Active Namespace ID List (NSIDs > nsid in ascending order)
                                let mut off = 0usize;
                                for idx in 0..self.namespaces.len() {
                                    let id = (idx + 1) as u32;
                                    if id > nsid && off + 4 <= buf.len() {
                                        buf[off..off + 4].copy_from_slice(&id.to_le_bytes());
                                        off += 4;
                                    }
                                }
                                0
                            }
                        }
                        0x03 => {
                            // Namespace Identification Descriptor List (NGUID + UUID)
                            if nsid >= 1 && (nsid as usize) <= self.namespaces.len() {
                                let ns = self.namespaces[(nsid - 1) as usize];
                                // Descriptor 1: NIDT = 0x02 (NGUID), NIDL = 16
                                buf[0] = 0x02;
                                buf[1] = 16;
                                buf[4..20].copy_from_slice(&ns.nguid);
                                // Descriptor 2: NIDT = 0x03 (UUID), NIDL = 16
                                buf[20] = 0x03;
                                buf[21] = 16;
                                buf[24..40].copy_from_slice(&ns.uuid);
                                0
                            } else {
                                INVALID_NAMESPACE
                            }
                        }
                        _ => INVALID_FIELD,
                    };
                    if prep_status != 0 {
                        (0, prep_status)
                    } else if Self::prp_transfer(prp1, prp2, buf, true, mem) {
                        (0, 0)
                    } else {
                        (0, DATA_TRANSFER_ERROR)
                    }
                }
                // CREATE I/O CQ or SQ with a 0-based size outside the advertised range
                0x05 | 0x01 if !(1..=MQES).contains(&(cdw10 >> 16)) => (0, INVALID_QUEUE_SIZE),
                0x05 => {
                    // CREATE I/O CQ (QID 1..=max_granted_cq): CAP.CQR=1 requires PC (bit 0) = 1.
                    let qid = (cdw10 & 0xFFFF) as u16;
                    let qsize = (cdw10 >> 16) as u16 + 1;
                    let pc = (cdw11 & 1) != 0;
                    let ien = (cdw11 & 2) != 0;
                    if !pc {
                        (0, INVALID_FIELD)
                    } else if qid >= 1
                        && usize::from(qid) <= max_granted_cq
                        && !self.io_cq[usize::from(qid - 1)].enabled
                    {
                        self.io_cq[usize::from(qid - 1)] = QueueState {
                            base_gpa: prp1 & !0xFFF,
                            size: qsize,
                            head: 0,
                            tail: 0,
                            cq_idx: 0,
                            phase: true,
                            ien,
                            enabled: true,
                        };
                        self.io_queues_created = true;
                        (0, 0)
                    } else {
                        (0, INVALID_QUEUE_ID)
                    }
                }
                0x01 => {
                    // CREATE I/O SQ (QID 1..=max_granted_sq, bound to matching CQID): PC = 1 required.
                    let qid = (cdw10 & 0xFFFF) as u16;
                    let qsize = (cdw10 >> 16) as u16 + 1;
                    let pc = (cdw11 & 1) != 0;
                    let cqid = (cdw11 >> 16) as u16;
                    if !pc {
                        (0, INVALID_FIELD)
                    } else if qid >= 1
                        && usize::from(qid) <= max_granted_sq
                        && !self.io_sq[usize::from(qid - 1)].enabled
                        && cqid >= 1
                        && usize::from(cqid) <= MAX_IO_QUEUES
                        && self.io_cq[usize::from(cqid - 1)].enabled
                    {
                        self.io_sq[usize::from(qid - 1)] = QueueState {
                            base_gpa: prp1 & !0xFFF,
                            size: qsize,
                            head: 0,
                            tail: 0,
                            cq_idx: cqid - 1,
                            phase: true,
                            ien: false,
                            enabled: true,
                        };
                        self.io_queues_created = true;
                        (0, 0)
                    } else {
                        (0, INVALID_QUEUE_ID)
                    }
                }
                0x00 => {
                    // DELETE I/O SQ
                    let qid = (cdw10 & 0xFFFF) as u16;
                    if qid >= 1
                        && usize::from(qid) <= MAX_IO_QUEUES
                        && self.io_sq[usize::from(qid - 1)].enabled
                    {
                        self.io_sq[usize::from(qid - 1)].enabled = false;
                        (0, 0)
                    } else {
                        (0, INVALID_QUEUE_ID)
                    }
                }
                0x04 => {
                    // DELETE I/O CQ (reject if any enabled I/O SQ still points at this CQ)
                    let qid = (cdw10 & 0xFFFF) as u16;
                    if qid >= 1
                        && usize::from(qid) <= MAX_IO_QUEUES
                        && self.io_cq[usize::from(qid - 1)].enabled
                    {
                        let cq_idx = qid - 1;
                        if self
                            .io_sq
                            .iter()
                            .any(|sq| sq.enabled && sq.cq_idx == cq_idx)
                        {
                            (0, INVALID_QUEUE_DELETION)
                        } else {
                            self.io_cq[usize::from(cq_idx)].enabled = false;
                            (0, 0)
                        }
                    } else {
                        (0, INVALID_QUEUE_ID)
                    }
                }
                0x09 => {
                    // SET FEATURES
                    let fid = (cdw10 & 0xFF) as u8;
                    match fid {
                        0x07 => {
                            // Number of Queues: reject late Set after any I/O queue creation;
                            // clamp on first Set and keep grant stable until reset.
                            if self.io_queues_created {
                                (0, COMMAND_SEQUENCE_ERROR)
                            } else {
                                let nsqr = (cdw11 & 0xFFFF) as u16;
                                let ncqr = ((cdw11 >> 16) & 0xFFFF) as u16;
                                if nsqr == 0xFFFF || ncqr == 0xFFFF {
                                    (0, INVALID_FIELD)
                                } else {
                                    let (nsqa, ncqa) =
                                        *self.num_queues_granted.get_or_insert_with(|| {
                                            let max_q = (MAX_IO_QUEUES - 1) as u16;
                                            (nsqr.min(max_q), ncqr.min(max_q))
                                        });
                                    ((u32::from(ncqa) << 16) | u32::from(nsqa), 0)
                                }
                            }
                        }
                        0x01 => {
                            self.features.arbitration = cdw11;
                            (0, 0)
                        }
                        0x02 => {
                            self.features.power_mgmt = cdw11;
                            (0, 0)
                        }
                        0x04 => {
                            self.features.temp_thresh = cdw11;
                            (0, 0)
                        }
                        0x05 => {
                            self.features.error_recovery = cdw11;
                            (0, 0)
                        }
                        0x08 => {
                            self.features.irq_coalescing = cdw11;
                            (0, 0)
                        }
                        0x09 => {
                            self.features.irq_vec_cfg = cdw11;
                            (0, 0)
                        }
                        0x0A => {
                            self.features.write_atomicity = cdw11;
                            (0, 0)
                        }
                        0x0B => {
                            self.features.async_event_cfg = cdw11;
                            (0, 0)
                        }
                        _ => (0, INVALID_FIELD),
                    }
                }
                0x0A => {
                    // GET FEATURES
                    let fid = (cdw10 & 0xFF) as u8;
                    match fid {
                        0x07 => {
                            let max_q = (MAX_IO_QUEUES - 1) as u16;
                            let (nsqa, ncqa) = self.num_queues_granted.unwrap_or((max_q, max_q));
                            ((u32::from(ncqa) << 16) | u32::from(nsqa), 0)
                        }
                        0x01 => (self.features.arbitration, 0),
                        0x02 => (self.features.power_mgmt, 0),
                        0x04 => (self.features.temp_thresh, 0),
                        0x05 => (self.features.error_recovery, 0),
                        0x08 => (self.features.irq_coalescing, 0),
                        0x09 => (self.features.irq_vec_cfg, 0),
                        0x0A => (self.features.write_atomicity, 0),
                        0x0B => (self.features.async_event_cfg, 0),
                        _ => (0, INVALID_FIELD),
                    }
                }
                0x02 => {
                    // GET LOG PAGE: bounded zero-based NUMDL/NUMDU + dword-aligned LPOL/LPOU via PRP
                    let lid = (cdw10 & 0xFF) as u8;
                    let numdl = (cdw10 >> 16) & 0xFFFF;
                    let numdu = cdw11 & 0xFFFF;
                    let numd = (u64::from(numdu) << 16) | u64::from(numdl);
                    let byte_len = numd.saturating_add(1).saturating_mul(4);
                    let log_off = (u64::from(cdw13) << 32) | u64::from(cdw12);
                    if nsid != 0 && nsid != 0xFFFF_FFFF && (nsid as usize) > self.namespaces.len() {
                        (0, INVALID_NAMESPACE)
                    } else if (log_off & 3) != 0
                        || byte_len == 0
                        || byte_len > NVME_MAX_TRANSFER_BYTES as u64
                    {
                        (0, INVALID_FIELD)
                    } else if Self::is_supported_log_page(lid) {
                        let out = self.io_scratch.zeroed(byte_len as usize);
                        Self::fill_log_page(lid, log_off, out);
                        if Self::prp_transfer(prp1, prp2, out, true, mem) {
                            (0, 0)
                        } else {
                            (0, DATA_TRANSFER_ERROR)
                        }
                    } else {
                        (0, INVALID_LOG_PAGE)
                    }
                }
                _ => (0, 0x0001), // Invalid Opcode
            };

            let sq_head = self.admin_sq.head;
            if !Self::post_cqe(
                &mut self.admin_cq,
                CqeEntry {
                    sq_id: 0,
                    sq_head,
                    cid,
                    dw0,
                    status,
                },
                mem,
                &mut self.irq_pending,
                &mut self.interrupting_cqe_posts,
            ) {
                self.csts |= CSTS_CFS;
            }
        }
    }

    const fn is_supported_log_page(lid: u8) -> bool {
        matches!(lid, 0x01..=0x05)
    }

    fn fill_log_page(lid: u8, log_off: u64, dst: &mut [u8]) {
        let write_span = |page_off: u64, src: &[u8], dst: &mut [u8]| {
            let src_end = page_off.saturating_add(src.len() as u64);
            let dst_end = log_off.saturating_add(dst.len() as u64);
            let overlap_start = page_off.max(log_off);
            let overlap_end = src_end.min(dst_end);
            if overlap_start < overlap_end {
                let s_off = (overlap_start - page_off) as usize;
                let d_off = (overlap_start - log_off) as usize;
                let len = (overlap_end - overlap_start) as usize;
                dst[d_off..d_off + len].copy_from_slice(&src[s_off..s_off + len]);
            }
        };
        match lid {
            0x01 | 0x04 => {}
            0x02 => {
                // SMART / Health Information: temperature 308 K, spare 100%, threshold 10%
                let fields = [308u16.to_le_bytes()[0], 308u16.to_le_bytes()[1], 100, 10];
                write_span(1, &fields, dst);
            }
            0x03 => {
                // Firmware Slot Information: active slot 1, FRS1 matching Identify FR
                write_span(0, &[0x01], dst);
                write_span(8, b"1.0.0   ", dst);
            }
            0x05 => {
                // Commands Supported and Effects
                for op in [
                    0x00u64, 0x01, 0x02, 0x04, 0x05, 0x06, 0x08, 0x09, 0x0A, 0x0C,
                ] {
                    write_span(op * 4, &[0x01], dst);
                }
                for op in [0x00u64, 0x01, 0x02, 0x09] {
                    write_span(1024 + op * 4, &[0x01], dst);
                }
            }
            _ => {}
        }
    }

    /// Walks NVMe PRP1 + PRP2 (single page or PRP list) transferring `data` to/from guest RAM.
    fn prp_transfer<M: NvmeGuestMem>(
        prp1: u64,
        prp2: u64,
        data: &mut [u8],
        to_guest: bool,
        mem: &mut M,
    ) -> bool {
        let mut remaining = data.len();
        if remaining == 0 {
            return true;
        }
        let mut off = 0usize;
        // First page: starts at prp1 (may be unaligned within 4 KiB page).
        let first_len = (4096 - (prp1 as usize & 0xFFF)).min(remaining);
        let ok = if to_guest {
            mem.write_gpa(prp1, &data[off..off + first_len])
        } else {
            mem.read_gpa(prp1, &mut data[off..off + first_len])
        };
        if !ok {
            return false;
        }
        off += first_len;
        remaining -= first_len;
        if remaining == 0 {
            return true;
        }
        if remaining <= 4096 {
            if (prp2 & 0xFFF) != 0 {
                return false;
            }
            return if to_guest {
                mem.write_gpa(prp2, &data[off..off + remaining])
            } else {
                mem.read_gpa(prp2, &mut data[off..off + remaining])
            };
        }
        if (prp2 & 7) != 0 {
            return false;
        }
        // PRP2 points to a PRP List of 64-bit page addresses (chained at the last entry of a page).
        let mut list_gpa = prp2;
        let mut chain_hops = 0usize;
        let mut list_batch = [0u8; 256];
        while remaining > 0 {
            let entry_in_page = ((list_gpa & 0xFFF) / 8) as usize;
            if entry_in_page == 511 && remaining > 4096 {
                let mut raw = [0u8; 8];
                if !mem.read_gpa(list_gpa, &mut raw) {
                    return false;
                }
                let next_addr = u64::from_le_bytes(raw);
                chain_hops += 1;
                if chain_hops > 64 || (next_addr & 7) != 0 {
                    return false;
                }
                list_gpa = next_addr;
                continue;
            }
            let pages_left = remaining.div_ceil(4096);
            let max_in_page = if entry_in_page < 511 {
                511 - entry_in_page
            } else {
                1
            };
            let batch_entries = pages_left.min(max_in_page).min(32);
            let batch_bytes = batch_entries * 8;
            if !mem.read_gpa(list_gpa, &mut list_batch[..batch_bytes]) {
                return false;
            }
            for e_bytes in list_batch[..batch_bytes].as_chunks::<8>().0 {
                let next_addr = u64::from_le_bytes(*e_bytes);
                if (next_addr & 0xFFF) != 0 {
                    return false;
                }
                let chunk = remaining.min(4096);
                let ok = if to_guest {
                    mem.write_gpa(next_addr, &data[off..off + chunk])
                } else {
                    mem.read_gpa(next_addr, &mut data[off..off + chunk])
                };
                if !ok {
                    return false;
                }
                off += chunk;
                remaining -= chunk;
                list_gpa += 8;
            }
        }
        true
    }

    /// Runs the SQs bound to CQ `cq_idx` in turn, one command each, while the CQ has room.
    /// A command that finds no free slot stays in its SQ until the host moves the CQ head.
    fn process_io<M: NvmeGuestMem, B: NvmeBackend>(
        &mut self,
        cq_idx: usize,
        mem: &mut M,
        backend: &mut B,
    ) {
        let mut idle = 0;
        while idle < MAX_IO_QUEUES && self.csts & CSTS_CFS == 0 && self.io_cq[cq_idx].has_room() {
            let qidx = self.next_sq[cq_idx];
            self.next_sq[cq_idx] = (qidx + 1) % MAX_IO_QUEUES;
            idle += 1;
            let sq = self.io_sq[qidx];
            if !sq.enabled || usize::from(sq.cq_idx) != cq_idx || sq.head == sq.tail {
                continue;
            }
            let gpa = sq.base_gpa + u64::from(sq.head) * 64;
            let mut sqe = [0u8; 64];
            if !mem.read_gpa(gpa, &mut sqe) {
                self.csts |= CSTS_CFS;
                break;
            }
            idle = 0;
            let sq_head = (sq.head + 1) % sq.size;
            self.io_sq[qidx].head = sq_head;

            let opcode = sqe[0];
            let cid = u16::from_le_bytes([sqe[2], sqe[3]]);
            let nsid = u32::from_le_bytes([sqe[4], sqe[5], sqe[6], sqe[7]]);
            let prp1 = u64::from_le_bytes(sqe[24..32].try_into().unwrap());
            let prp2 = u64::from_le_bytes(sqe[32..40].try_into().unwrap());
            let cdw10 = u32::from_le_bytes(sqe[40..44].try_into().unwrap());
            let cdw11 = u32::from_le_bytes(sqe[44..48].try_into().unwrap());
            let slba = u64::from_le_bytes(sqe[40..48].try_into().unwrap());
            let nlb = u32::from_le_bytes([sqe[48], sqe[49], 0, 0]) + 1;
            let byte_len = (nlb as usize).saturating_mul(NVME_SECTOR_BYTES as usize);
            let ns_total = backend.namespace_sectors(nsid);

            let status = match opcode {
                0x00 => {
                    // FLUSH
                    if nsid == 0 || nsid > backend.namespace_count() {
                        INVALID_NAMESPACE
                    } else if backend.flush() {
                        0
                    } else {
                        INTERNAL_ERROR
                    }
                }
                0x02 => {
                    // READ
                    if nsid == 0 || nsid > backend.namespace_count() {
                        INVALID_NAMESPACE
                    } else if byte_len > NVME_MAX_TRANSFER_BYTES {
                        INVALID_FIELD
                    } else if slba.saturating_add(u64::from(nlb)) > ns_total {
                        LBA_OUT_OF_RANGE
                    } else {
                        let buf = self.io_scratch.unzeroed(byte_len);
                        if backend.read_ns_sectors(nsid, slba, buf)
                            && Self::prp_transfer(prp1, prp2, buf, true, mem)
                        {
                            0
                        } else {
                            DATA_TRANSFER_ERROR
                        }
                    }
                }
                0x01 => {
                    // WRITE
                    if nsid == 0 || nsid > backend.namespace_count() {
                        INVALID_NAMESPACE
                    } else if byte_len > NVME_MAX_TRANSFER_BYTES {
                        INVALID_FIELD
                    } else if slba.saturating_add(u64::from(nlb)) > ns_total {
                        LBA_OUT_OF_RANGE
                    } else {
                        let buf = self.io_scratch.unzeroed(byte_len);
                        if Self::prp_transfer(prp1, prp2, buf, false, mem)
                            && backend.write_ns_sectors(nsid, slba, buf)
                        {
                            0
                        } else {
                            DATA_TRANSFER_ERROR
                        }
                    }
                }
                0x09 => {
                    // DATASET MANAGEMENT (Deallocate / TRIM)
                    if nsid == 0 || nsid > backend.namespace_count() {
                        INVALID_NAMESPACE
                    } else {
                        let nr = (cdw10 & 0xFF) as usize + 1;
                        let ad = (cdw11 & (1 << 2)) != 0;
                        let ranges = self.io_scratch.unzeroed(nr * 16);
                        if !Self::prp_transfer(prp1, prp2, ranges, false, mem) {
                            DATA_TRANSFER_ERROR
                        } else {
                            let (chunks, _) = ranges.as_chunks::<16>();
                            let mut range_err = 0u16;
                            for chunk in chunks {
                                let r_nlb = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
                                let r_slba = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
                                if r_slba.saturating_add(u64::from(r_nlb)) > ns_total {
                                    range_err = LBA_OUT_OF_RANGE;
                                    break;
                                }
                            }
                            if range_err != 0 {
                                range_err
                            } else if !ad {
                                0
                            } else {
                                let mut ok = true;
                                for chunk in chunks {
                                    let r_nlb = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
                                    let r_slba =
                                        u64::from_le_bytes(chunk[8..16].try_into().unwrap());
                                    if r_nlb > 0
                                        && !backend.deallocate_ns_sectors(nsid, r_slba, r_nlb)
                                    {
                                        ok = false;
                                        break;
                                    }
                                }
                                if ok { 0 } else { INTERNAL_ERROR }
                            }
                        }
                    }
                }
                _ => 0x0001,
            };
            if backend.take_missing() {
                self.io_sq[qidx].head = sq.head;
                self.next_sq[cq_idx] = qidx;
                return;
            }

            if !Self::post_cqe(
                &mut self.io_cq[cq_idx],
                CqeEntry {
                    sq_id: (qidx + 1) as u16,
                    sq_head,
                    cid,
                    dw0: 0,
                    status,
                },
                mem,
                &mut self.irq_pending,
                &mut self.interrupting_cqe_posts,
            ) {
                self.csts |= CSTS_CFS;
            }
        }
    }

    /// Serializes controller state into caller-owned `out` with zero steady-state allocations
    /// once `out` has capacity.
    pub fn encode_snapshot_into(&self, out: &mut Vec<u8>) {
        out.clear();
        let needed = 512
            + self.namespaces.len() * 40
            + self.pending_aers.len() * 2
            + self.pending_admin_cqes.len() * 10;
        if out.capacity() < needed {
            out.reserve(needed);
        }
        let put_q = |out: &mut Vec<u8>, q: &QueueState| {
            out.extend_from_slice(&q.base_gpa.to_le_bytes());
            out.extend_from_slice(&q.size.to_le_bytes());
            out.extend_from_slice(&q.head.to_le_bytes());
            out.extend_from_slice(&q.tail.to_le_bytes());
            out.extend_from_slice(&q.cq_idx.to_le_bytes());
            out.push(u8::from(q.phase));
            out.push(u8::from(q.ien));
            out.push(u8::from(q.enabled));
        };
        out.extend_from_slice(&(self.namespaces.len() as u32).to_le_bytes());
        for ns in &self.namespaces {
            out.extend_from_slice(&ns.sectors.to_le_bytes());
            out.extend_from_slice(&ns.nguid);
            out.extend_from_slice(&ns.uuid);
        }
        out.extend_from_slice(&self.cc.to_le_bytes());
        out.extend_from_slice(&self.csts.to_le_bytes());
        out.extend_from_slice(&self.intms.to_le_bytes());
        out.extend_from_slice(&self.aqa.to_le_bytes());
        out.extend_from_slice(&self.asq.to_le_bytes());
        out.extend_from_slice(&self.acq.to_le_bytes());
        put_q(out, &self.admin_sq);
        put_q(out, &self.admin_cq);
        for q in &self.io_sq {
            put_q(out, q);
        }
        for q in &self.io_cq {
            put_q(out, q);
        }
        for &n in &self.next_sq {
            out.extend_from_slice(&(n as u32).to_le_bytes());
        }
        match self.num_queues_granted {
            None => out.push(0),
            Some((a, b)) => {
                out.push(1);
                out.extend_from_slice(&a.to_le_bytes());
                out.extend_from_slice(&b.to_le_bytes());
            }
        }
        out.push(u8::from(self.io_queues_created));
        out.extend_from_slice(&(self.pending_aers.len() as u32).to_le_bytes());
        for &cid in &self.pending_aers {
            out.extend_from_slice(&cid.to_le_bytes());
        }
        out.extend_from_slice(&(self.pending_admin_cqes.len() as u32).to_le_bytes());
        for &(sq_head, cid, dw0, status) in &self.pending_admin_cqes {
            out.extend_from_slice(&sq_head.to_le_bytes());
            out.extend_from_slice(&cid.to_le_bytes());
            out.extend_from_slice(&dw0.to_le_bytes());
            out.extend_from_slice(&status.to_le_bytes());
        }
        out.extend_from_slice(&self.features.arbitration.to_le_bytes());
        out.extend_from_slice(&self.features.power_mgmt.to_le_bytes());
        out.extend_from_slice(&self.features.temp_thresh.to_le_bytes());
        out.extend_from_slice(&self.features.error_recovery.to_le_bytes());
        out.extend_from_slice(&self.features.irq_coalescing.to_le_bytes());
        out.extend_from_slice(&self.features.irq_vec_cfg.to_le_bytes());
        out.extend_from_slice(&self.features.write_atomicity.to_le_bytes());
        out.extend_from_slice(&self.features.async_event_cfg.to_le_bytes());
        out.extend_from_slice(&self.interrupting_cqe_posts.to_le_bytes());
        out.push(u8::from(self.irq_pending));
    }

    /// Serializes controller registers, queue pointers, pending AERs/CQEs, and namespace specs.
    pub fn encode_snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(512);
        self.encode_snapshot_into(&mut out);
        out
    }

    /// Restores a [`VirtualNvme`] controller from bytes produced by [`Self::encode_snapshot`].
    pub fn decode_snapshot(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinReader::new(bytes);
        let take_q = |r: &mut BinReader<'_>| -> Result<QueueState, &'static str> {
            Ok(QueueState {
                base_gpa: r.take_u64()?,
                size: r.take_u16()?,
                head: r.take_u16()?,
                tail: r.take_u16()?,
                cq_idx: r.take_u16()?,
                phase: r.take_bool()?,
                ien: r.take_bool()?,
                enabled: r.take_bool()?,
            })
        };
        let ns_len = r.take_u32()? as usize;
        if ns_len == 0 || ns_len > 64 {
            return Err("invalid NVMe namespace count in snapshot");
        }
        let mut namespaces = Vec::with_capacity(ns_len);
        for _ in 0..ns_len {
            namespaces.push(NvmeNamespaceSpec {
                sectors: r.take_u64()?,
                nguid: r.take_array::<16>()?,
                uuid: r.take_array::<16>()?,
            });
        }
        let cc = r.take_u32()?;
        let csts = r.take_u32()?;
        let intms = r.take_u32()?;
        let aqa = r.take_u32()?;
        let asq = r.take_u64()?;
        let acq = r.take_u64()?;
        let admin_sq = take_q(&mut r)?;
        let admin_cq = take_q(&mut r)?;
        let mut io_sq = [QueueState::default(); MAX_IO_QUEUES];
        for q in &mut io_sq {
            *q = take_q(&mut r)?;
        }
        let mut io_cq = [QueueState::default(); MAX_IO_QUEUES];
        for q in &mut io_cq {
            *q = take_q(&mut r)?;
        }
        let mut next_sq = [0usize; MAX_IO_QUEUES];
        for n in &mut next_sq {
            let v = r.take_u32()? as usize;
            if v >= MAX_IO_QUEUES {
                return Err("invalid NVMe next_sq index in snapshot");
            }
            *n = v;
        }
        let num_queues_granted = match r.take_u8()? {
            0 => None,
            1 => Some((r.take_u16()?, r.take_u16()?)),
            _ => return Err("invalid NVMe num_queues_granted tag"),
        };
        let io_queues_created = r.take_bool()?;
        let aer_len = r.take_u32()? as usize;
        if aer_len > MAX_PENDING_AERS {
            return Err("invalid NVMe pending_aers count");
        }
        let mut pending_aers = Vec::with_capacity(aer_len);
        for _ in 0..aer_len {
            pending_aers.push(r.take_u16()?);
        }
        let cqe_len = r.take_u32()? as usize;
        if cqe_len > 64 {
            return Err("invalid NVMe pending_admin_cqes count");
        }
        let mut pending_admin_cqes = VecDeque::with_capacity(cqe_len);
        for _ in 0..cqe_len {
            pending_admin_cqes.push_back((
                r.take_u16()?,
                r.take_u16()?,
                r.take_u32()?,
                r.take_u16()?,
            ));
        }
        let features = FeatureRegs {
            arbitration: r.take_u32()?,
            power_mgmt: r.take_u32()?,
            temp_thresh: r.take_u32()?,
            error_recovery: r.take_u32()?,
            irq_coalescing: r.take_u32()?,
            irq_vec_cfg: r.take_u32()?,
            write_atomicity: r.take_u32()?,
            async_event_cfg: r.take_u32()?,
        };
        let interrupting_cqe_posts = r.take_u64()?;
        let irq_pending = r.take_bool()?;
        r.finish()?;
        Ok(Self {
            namespaces,
            cc,
            csts,
            intms,
            aqa,
            asq,
            acq,
            admin_sq,
            admin_cq,
            io_sq,
            io_cq,
            next_sq,
            num_queues_granted,
            io_queues_created,
            pending_aers,
            pending_admin_cqes,
            features,
            interrupting_cqe_posts,
            doorbells: Doorbells::default(),
            io_scratch: ScratchBuf::default(),
            irq_pending,
        })
    }
}

#[cfg(test)]
#[path = "tests/virtual_nvme.rs"]
mod tests;
