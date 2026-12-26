#![forbid(unsafe_code)]

//! VirtIO 1.2 `virtio-balloon` (device ID `5`) free-page reporting and reclaim tracker.
//!
//! Translates Linux guest balloon requests into complete 2 MiB huge-page GPA ranges so the
//! hypervisor can unmap unused guest RAM from AMD NPT and immediately return the backing 2 MiB
//! physical frames to [`crate::frame_pool::FramePool`].
//!
//! Supports two mechanisms:
//! 1. **Automatic Free Page Reporting (`VIRTIO_BALLOON_F_REPORTING`, queue 4)**: Linux's buddy
//!    allocator automatically reports freed order-9 (2 MiB) pageblocks whenever tabs close or
//!    games exit—zero host polling, zero guest OOM risk.
//! 2. **Explicit Inflate / Deflate (`inflateq` queue 0, `deflateq` queue 1)**: tracks 4 KiB PFN
//!    bitmaps per 2 MiB chunk and emits a 2 MiB reclaim GPA once all 512 4 KiB pages in a chunk
//!    are inflated.

use alloc::vec::Vec;

use crate::guest_memory::{DEMAND_INIT_MAPPED_BYTES, GuestRamLayout};
use crate::npt_plan::{PAGE_2M, PAGE_4K};

/// VirtIO device ID for the traditional memory balloon device.
pub const VIRTIO_DEV_BALLOON: u32 = 5;

/// Guest may deflate the balloon under OOM pressure without waiting for host target decrease.
pub const VIRTIO_BALLOON_F_DEFLATE_ON_OOM: u32 = 1 << 2;
/// Guest automatically reports freed pageblocks (e.g. 2 MiB order-9) on `reporting_vq`.
pub const VIRTIO_BALLOON_F_REPORTING: u32 = 1 << 5;
/// Feature bits advertised by CranOS's `virtio-balloon` device (low 32 bits).
pub const VIRTIO_BALLOON_FEATURES_LO: u32 =
    VIRTIO_BALLOON_F_DEFLATE_ON_OOM | VIRTIO_BALLOON_F_REPORTING;

/// Virtqueue indices per VirtIO 1.2 section 5.5.2 (when `F_STATS_VQ`, `F_FREE_PAGE_HINT` are
/// absent and `F_REPORTING` is negotiated, queue 2 is `reporting_vq`).
pub const BALLOON_VQ_INFLATE: usize = 0;
pub const BALLOON_VQ_DEFLATE: usize = 1;
pub const BALLOON_VQ_REPORTING: usize = 2;
pub const BALLOON_NUM_QUEUES: usize = 3;

const PAGES_PER_2M: usize = (PAGE_2M / PAGE_4K) as usize; // 512
const NO_SLOT: u32 = u32::MAX;

#[derive(Clone, Copy, Default)]
struct ChunkBitmap {
    bits: [u64; 8], // 512 bits -> 1 bit per 4 KiB page in a 2 MiB chunk
    count: u16,
    reclaimed: bool,
}

/// Stateful per-VM balloon tracker converting 4 KiB PFN inflation and 2 MiB free-page reports
/// into safe, validated 2 MiB GPA chunks ready for NPT unmap + physical frame return.
pub struct BalloonTracker {
    ram: GuestRamLayout,
    protected_low_bytes: u64,
    target_pages: u32,
    actual_pages: u32,
    chunk_slots: Vec<u32>,
    slots: Vec<ChunkBitmap>,
    free_slots: Vec<u32>,
    reclaimed_2m_total: u64,
    reported_2m_total: u64,
}

impl BalloonTracker {
    /// Creates a tracker for `ram_bytes` of guest RAM, protecting `[0, protected_low_bytes)`
    /// (at least the low boot window) from reclamation so early kernel structures stay pinned.
    pub fn new(ram_bytes: usize, protected_low_bytes: usize) -> Self {
        let ram = GuestRamLayout::new(ram_bytes);
        let floor = (protected_low_bytes as u64)
            .max(DEMAND_INIT_MAPPED_BYTES as u64)
            .min(ram.low_bytes());
        Self {
            ram,
            protected_low_bytes: floor,
            target_pages: 0,
            actual_pages: 0,
            chunk_slots: Vec::new(),
            slots: Vec::new(),
            free_slots: Vec::new(),
            reclaimed_2m_total: 0,
            reported_2m_total: 0,
        }
    }

    #[inline]
    pub fn target_pages(&self) -> u32 {
        self.target_pages
    }

    #[inline]
    pub fn set_target_pages(&mut self, pages: u32) {
        let max_pages = (self
            .ram
            .total_bytes()
            .saturating_sub(self.protected_low_bytes)
            / PAGE_4K) as u32;
        self.target_pages = pages.min(max_pages);
    }

    #[inline]
    pub fn actual_pages(&self) -> u32 {
        self.actual_pages
    }

    #[inline]
    pub fn set_actual_pages(&mut self, pages: u32) {
        self.actual_pages = pages;
    }

    #[inline]
    pub fn reclaimed_2m_chunks(&self) -> u64 {
        self.reclaimed_2m_total
    }

    #[inline]
    pub fn reported_2m_chunks(&self) -> u64 {
        self.reported_2m_total
    }

    /// Number of 2 MiB chunks currently tracking at least one inflated 4 KiB page.
    #[inline]
    pub fn active_chunk_count(&self) -> usize {
        self.slots.len() - self.free_slots.len()
    }

    /// Reads 32-bit VirtIO balloon device-specific config space (`offset` relative to `0x100`):
    /// - `0x00`: `num_pages` (host target balloon size in 4 KiB pages)
    /// - `0x04`: `actual` (guest current balloon size in 4 KiB pages)
    #[inline]
    pub fn read_config32(&self, offset: u64) -> u32 {
        match offset {
            0x00 => self.target_pages,
            0x04 => self.actual_pages,
            _ => 0,
        }
    }

    /// Writes 32-bit VirtIO balloon device-specific config space (`offset` relative to `0x100`).
    #[inline]
    pub fn write_config32(&mut self, offset: u64, val: u32) {
        if offset == 0x04 {
            self.actual_pages = val;
        }
    }

    #[inline]
    fn ensure_chunk_slot(&mut self, chunk_idx: usize) -> usize {
        if chunk_idx >= self.chunk_slots.len() {
            let cap = (self.ram.total_bytes() / PAGE_2M) as usize;
            let new_len = (chunk_idx + 1).next_power_of_two().min(cap);
            self.chunk_slots.resize(new_len, NO_SLOT);
        }
        let existing = self.chunk_slots[chunk_idx];
        if existing != NO_SLOT {
            return existing as usize;
        }
        let slot_idx = if let Some(recycled) = self.free_slots.pop() {
            let idx = recycled as usize;
            self.slots[idx] = ChunkBitmap::default();
            idx
        } else {
            let idx = self.slots.len();
            self.slots.push(ChunkBitmap::default());
            idx
        };
        self.chunk_slots[chunk_idx] = slot_idx as u32;
        slot_idx
    }

    /// Processes a batch of 4 KiB PFNs from `inflateq`, invoking `on_reclaim` for each
    /// newly-complete 2 MiB chunk GPA without allocating an output vector.
    pub fn visit_inflate_pfns(&mut self, pfns: &[u32], mut on_reclaim: impl FnMut(u64)) {
        let mut cached_chunk = usize::MAX;
        let mut cached_slot = 0usize;

        for &pfn in pfns {
            let gpa = u64::from(pfn) * PAGE_4K;
            if gpa < self.protected_low_bytes {
                continue;
            }
            let Some(off) = self.ram.gpa_to_offset(gpa, PAGE_4K as usize) else {
                continue;
            };
            let chunk_idx = off >> 21;
            let page_in_chunk = (off >> 12) & (PAGES_PER_2M - 1);
            let slot_idx = if chunk_idx == cached_chunk {
                cached_slot
            } else {
                let idx = self.ensure_chunk_slot(chunk_idx);
                cached_chunk = chunk_idx;
                cached_slot = idx;
                idx
            };
            let entry = &mut self.slots[slot_idx];
            let word = page_in_chunk >> 6;
            let mask = 1u64 << (page_in_chunk & 63);
            if (entry.bits[word] & mask) == 0 {
                entry.bits[word] |= mask;
                entry.count += 1;
                if usize::from(entry.count) == PAGES_PER_2M && !entry.reclaimed {
                    entry.reclaimed = true;
                    let chunk_gpa = gpa & !(PAGE_2M - 1);
                    on_reclaim(chunk_gpa);
                    self.reclaimed_2m_total += 1;
                }
            }
        }
    }

    /// Processes a batch of 4 KiB PFNs from `inflateq`, appending any newly-complete 2 MiB
    /// chunk GPAs (all 512 4 KiB pages inflated and above the protected boot floor) to
    /// `out_reclaim_gpas`.
    pub fn inflate_pfns(&mut self, pfns: &[u32], out_reclaim_gpas: &mut Vec<u64>) {
        self.visit_inflate_pfns(pfns, |chunk_gpa| out_reclaim_gpas.push(chunk_gpa));
    }

    /// Processes a batch of 4 KiB PFNs from `deflateq`, clearing tracked inflate bits so a
    /// chunk can be reclaimed again in a future inflate cycle.
    pub fn deflate_pfns(&mut self, pfns: &[u32]) {
        let mut cached_chunk = usize::MAX;
        let mut cached_slot = 0usize;

        for &pfn in pfns {
            let gpa = u64::from(pfn) * PAGE_4K;
            let Some(off) = self.ram.gpa_to_offset(gpa, PAGE_4K as usize) else {
                continue;
            };
            let chunk_idx = off >> 21;
            let slot_idx = if chunk_idx == cached_chunk {
                cached_slot
            } else {
                let Some(&raw) = self.chunk_slots.get(chunk_idx) else {
                    continue;
                };
                if raw == NO_SLOT {
                    continue;
                }
                let idx = raw as usize;
                cached_chunk = chunk_idx;
                cached_slot = idx;
                idx
            };
            let page_in_chunk = (off >> 12) & (PAGES_PER_2M - 1);
            let entry = &mut self.slots[slot_idx];
            let word = page_in_chunk >> 6;
            let mask = 1u64 << (page_in_chunk & 63);
            if (entry.bits[word] & mask) != 0 {
                entry.bits[word] &= !mask;
                entry.count = entry.count.saturating_sub(1);
                entry.reclaimed = false;
            }
            if entry.count == 0 {
                self.chunk_slots[chunk_idx] = NO_SLOT;
                self.free_slots.push(slot_idx as u32);
                cached_chunk = usize::MAX;
            }
        }
    }

    /// Processes one scatter-gather buffer `[gpa, gpa + len)` from `reporting_vq`
    /// (`VIRTIO_BALLOON_F_REPORTING`), invoking `on_reclaim` for every complete 2 MiB-aligned
    /// guest RAM chunk strictly above the protected boot floor.
    pub fn visit_free_range(&mut self, gpa: u64, len: u64, mut on_reclaim: impl FnMut(u64)) {
        if len < PAGE_2M {
            return;
        }
        let Some(end) = gpa.checked_add(len) else {
            return;
        };
        let Some(aligned_start) = gpa.checked_next_multiple_of(PAGE_2M) else {
            return;
        };
        let aligned_end = end & !(PAGE_2M - 1);
        let floor_aligned = self.protected_low_bytes.next_multiple_of(PAGE_2M);
        let mut cur = aligned_start.max(floor_aligned);
        while cur < aligned_end {
            if self.ram.gpa_to_offset(cur, PAGE_2M as usize).is_some() {
                on_reclaim(cur);
                self.reported_2m_total += 1;
                self.reclaimed_2m_total += 1;
            }
            cur += PAGE_2M;
        }
    }

    /// Processes one scatter-gather buffer `[gpa, gpa + len)` from `reporting_vq`
    /// (`VIRTIO_BALLOON_F_REPORTING`), emitting every complete 2 MiB-aligned guest RAM chunk
    /// strictly above the protected boot floor to `out_reclaim_gpas`.
    pub fn report_free_range(&mut self, gpa: u64, len: u64, out_reclaim_gpas: &mut Vec<u64>) {
        self.visit_free_range(gpa, len, |chunk_gpa| out_reclaim_gpas.push(chunk_gpa));
    }
}
