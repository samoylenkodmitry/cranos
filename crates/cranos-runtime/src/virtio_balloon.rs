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

use alloc::collections::BTreeMap;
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

#[derive(Clone, Copy)]
struct ChunkBitmap {
    bits: [u64; 8], // 512 bits -> 1 bit per 4 KiB page in a 2 MiB chunk
    count: u16,
    reclaimed: bool,
}

impl Default for ChunkBitmap {
    fn default() -> Self {
        Self {
            bits: [0; 8],
            count: 0,
            reclaimed: false,
        }
    }
}

/// Stateful per-VM balloon tracker converting 4 KiB PFN inflation and 2 MiB free-page reports
/// into safe, validated 2 MiB GPA chunks ready for NPT unmap + physical frame return.
pub struct BalloonTracker {
    ram: GuestRamLayout,
    protected_low_bytes: u64,
    target_pages: u32,
    actual_pages: u32,
    inflated_chunks: BTreeMap<usize, ChunkBitmap>,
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
            inflated_chunks: BTreeMap::new(),
            reclaimed_2m_total: 0,
            reported_2m_total: 0,
        }
    }

    pub fn target_pages(&self) -> u32 {
        self.target_pages
    }

    pub fn set_target_pages(&mut self, pages: u32) {
        let max_pages = (self
            .ram
            .total_bytes()
            .saturating_sub(self.protected_low_bytes)
            / PAGE_4K) as u32;
        self.target_pages = pages.min(max_pages);
    }

    pub fn actual_pages(&self) -> u32 {
        self.actual_pages
    }

    pub fn set_actual_pages(&mut self, pages: u32) {
        self.actual_pages = pages;
    }

    pub fn reclaimed_2m_chunks(&self) -> u64 {
        self.reclaimed_2m_total
    }

    pub fn reported_2m_chunks(&self) -> u64 {
        self.reported_2m_total
    }

    /// Reads 32-bit VirtIO balloon device-specific config space (`offset` relative to `0x100`):
    /// - `0x00`: `num_pages` (host target balloon size in 4 KiB pages)
    /// - `0x04`: `actual` (guest current balloon size in 4 KiB pages)
    pub fn read_config32(&self, offset: u64) -> u32 {
        match offset {
            0x00 => self.target_pages,
            0x04 => self.actual_pages,
            _ => 0,
        }
    }

    /// Writes 32-bit VirtIO balloon device-specific config space (`offset` relative to `0x100`).
    pub fn write_config32(&mut self, offset: u64, val: u32) {
        if offset == 0x04 {
            self.actual_pages = val;
        }
    }

    /// Processes a batch of 4 KiB PFNs from `inflateq`, appending any newly-complete 2 MiB
    /// chunk GPAs (all 512 4 KiB pages inflated and above the protected boot floor) to
    /// `out_reclaim_gpas`.
    pub fn inflate_pfns(&mut self, pfns: &[u32], out_reclaim_gpas: &mut Vec<u64>) {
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
            let entry = self.inflated_chunks.entry(chunk_idx).or_default();
            let word = page_in_chunk >> 6;
            let mask = 1u64 << (page_in_chunk & 63);
            if (entry.bits[word] & mask) == 0 {
                entry.bits[word] |= mask;
                entry.count += 1;
                if usize::from(entry.count) == PAGES_PER_2M && !entry.reclaimed {
                    entry.reclaimed = true;
                    let chunk_gpa = gpa & !(PAGE_2M - 1);
                    out_reclaim_gpas.push(chunk_gpa);
                    self.reclaimed_2m_total += 1;
                }
            }
        }
    }

    /// Processes a batch of 4 KiB PFNs from `deflateq`, clearing tracked inflate bits so a
    /// chunk can be reclaimed again in a future inflate cycle.
    pub fn deflate_pfns(&mut self, pfns: &[u32]) {
        for &pfn in pfns {
            let gpa = u64::from(pfn) * PAGE_4K;
            let Some(off) = self.ram.gpa_to_offset(gpa, PAGE_4K as usize) else {
                continue;
            };
            let chunk_idx = off >> 21;
            let page_in_chunk = (off >> 12) & (PAGES_PER_2M - 1);
            let mut remove = false;
            if let Some(entry) = self.inflated_chunks.get_mut(&chunk_idx) {
                let word = page_in_chunk >> 6;
                let mask = 1u64 << (page_in_chunk & 63);
                if (entry.bits[word] & mask) != 0 {
                    entry.bits[word] &= !mask;
                    entry.count = entry.count.saturating_sub(1);
                    entry.reclaimed = false;
                }
                remove = entry.count == 0;
            }
            if remove {
                self.inflated_chunks.remove(&chunk_idx);
            }
        }
    }

    /// Processes one scatter-gather buffer `[gpa, gpa + len)` from `reporting_vq`
    /// (`VIRTIO_BALLOON_F_REPORTING`), emitting every complete 2 MiB-aligned guest RAM chunk
    /// strictly above the protected boot floor to `out_reclaim_gpas`.
    pub fn report_free_range(&mut self, gpa: u64, len: u64, out_reclaim_gpas: &mut Vec<u64>) {
        if len < PAGE_2M {
            return;
        }
        let Some(end) = gpa.checked_add(len) else {
            return;
        };
        let aligned_start = (gpa + PAGE_2M - 1) & !(PAGE_2M - 1);
        let aligned_end = end & !(PAGE_2M - 1);
        if aligned_start >= aligned_end {
            return;
        }
        let mut cur = aligned_start;
        while cur < aligned_end {
            if cur >= self.protected_low_bytes
                && self.ram.gpa_to_offset(cur, PAGE_2M as usize).is_some()
            {
                out_reclaim_gpas.push(cur);
                self.reported_2m_total += 1;
                self.reclaimed_2m_total += 1;
            }
            cur += PAGE_2M;
        }
    }
}
