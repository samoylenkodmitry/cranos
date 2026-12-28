use alloc::boxed::Box;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::kernel_lib_npt_pass2_hotpath::bitmap_word_mask;
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::npt_range_word_masks;
use cranos_runtime::npt_plan::PAGE_2M;

/// Lock-free 1-bit-per-2MiB-chunk tracker for demand-zeroed guest RAM so host DMA paths can
/// verify a target GPA range is already zeroed & NPT-mapped in ~2 ns without locking `NptTable`.
pub struct DemandRamBitmap {
    ram: GuestRamLayout,
    pub(super) chunk_count: usize,
    pub(super) bits: Box<[AtomicU64]>,
}

impl DemandRamBitmap {
    pub(super) fn new(ram: GuestRamLayout, pre_mapped_chunks: usize) -> Self {
        let chunk_count = (ram.total_bytes() / PAGE_2M) as usize;
        let words = chunk_count.div_ceil(64);
        let mut vec = Vec::with_capacity(words);
        for w in 0..words {
            let base = w * 64;
            let val = if base + 64 <= pre_mapped_chunks {
                u64::MAX
            } else if base < pre_mapped_chunks {
                (1u64 << (pre_mapped_chunks - base)) - 1
            } else {
                0
            };
            vec.push(AtomicU64::new(val));
        }
        Self {
            ram,
            chunk_count,
            bits: vec.into_boxed_slice(),
        }
    }

    #[inline]
    pub fn is_chunk_mapped(&self, chunk_idx: usize) -> bool {
        if chunk_idx >= self.chunk_count {
            return true;
        }
        let word = self.bits[chunk_idx >> 6].load(Ordering::Acquire);
        (word & (1u64 << (chunk_idx & 63))) != 0
    }

    #[inline]
    pub(super) fn mark_chunk_mapped(&self, chunk_idx: usize) {
        if chunk_idx < self.chunk_count {
            self.bits[chunk_idx >> 6].fetch_or(1u64 << (chunk_idx & 63), Ordering::Release);
        }
    }

    #[inline]
    pub(super) fn clear_chunk_mapped(&self, chunk_idx: usize) {
        if chunk_idx < self.chunk_count {
            self.bits[chunk_idx >> 6].fetch_and(!(1u64 << (chunk_idx & 63)), Ordering::Release);
        }
    }

    /// Returns `true` when at least one valid 2 MiB chunk `< chunk_count` is currently unmapped.
    #[inline]
    pub fn has_any_unmapped(&self) -> bool {
        for (idx, word) in self.bits.iter().enumerate() {
            let mask = bitmap_word_mask(idx, self.chunk_count);
            if mask != 0 && (word.load(Ordering::Acquire) & mask) != mask {
                return true;
            }
        }
        false
    }

    /// Returns `true` when at least one valid 2 MiB chunk `< chunk_count` is currently mapped.
    #[inline]
    pub fn has_any_mapped(&self) -> bool {
        for (idx, word) in self.bits.iter().enumerate() {
            let mask = bitmap_word_mask(idx, self.chunk_count);
            if mask != 0 && (word.load(Ordering::Acquire) & mask) != 0 {
                return true;
            }
        }
        false
    }

    /// Counts how many valid 2 MiB chunks currently have their bit set.
    #[inline]
    pub fn count_mapped(&self) -> usize {
        let mut total = 0usize;
        for (idx, word) in self.bits.iter().enumerate() {
            let mask = bitmap_word_mask(idx, self.chunk_count);
            if mask != 0 {
                total += (word.load(Ordering::Acquire) & mask).count_ones() as usize;
            }
        }
        total
    }

    /// Returns `true` when every 2 MiB guest RAM chunk overlapping `[gpa, gpa + len)` is already
    /// zeroed and mapped in NPT. Out-of-RAM GPAs return `true` (not demand-paged RAM).
    #[inline]
    pub fn is_range_mapped(&self, gpa: u64, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        let Some(start_off) = self.ram.gpa_to_offset(gpa, len) else {
            return true;
        };
        let first = start_off >> 21;
        if first >= self.chunk_count {
            return true;
        }
        let last = ((start_off + len - 1) >> 21).min(self.chunk_count - 1);
        let (w_first, w_last, head_mask, tail_mask) = npt_range_word_masks(first, last);
        if w_first == w_last {
            return (self.bits[w_first].load(Ordering::Acquire) & head_mask) == head_mask;
        }
        if (self.bits[w_first].load(Ordering::Acquire) & head_mask) != head_mask {
            return false;
        }
        for w in (w_first + 1)..w_last {
            if self.bits[w].load(Ordering::Acquire) != u64::MAX {
                return false;
            }
        }
        (self.bits[w_last].load(Ordering::Acquire) & tail_mask) == tail_mask
    }

    /// Returns `true` when any 2 MiB guest RAM chunk overlapping `[gpa, gpa + len)` has its bit set.
    /// Out-of-RAM GPAs return `false`.
    #[inline]
    pub fn any_in_range_mapped(&self, gpa: u64, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        let Some(start_off) = self.ram.gpa_to_offset(gpa, len) else {
            return false;
        };
        let first = start_off >> 21;
        if first >= self.chunk_count {
            return false;
        }
        let last = ((start_off + len - 1) >> 21).min(self.chunk_count - 1);
        let (w_first, w_last, head_mask, tail_mask) = npt_range_word_masks(first, last);
        if w_first == w_last {
            return (self.bits[w_first].load(Ordering::Acquire) & head_mask) != 0;
        }
        if (self.bits[w_first].load(Ordering::Acquire) & head_mask) != 0 {
            return true;
        }
        for w in (w_first + 1)..w_last {
            if self.bits[w].load(Ordering::Acquire) != 0 {
                return true;
            }
        }
        (self.bits[w_last].load(Ordering::Acquire) & tail_mask) != 0
    }
}
