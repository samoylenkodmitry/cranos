//! Unified 2 MiB physical frame pool and dynamic guest resource sizing.
//!
//! Coexists safely on CranOS's physical `MODEL_ARENA`:
//! - GGUF models and dense KV caches grow upward from offset `0`.
//! - IOMMU passthrough VMs reserve contiguous top-down [`ContiguousLease`] ranges.
//! - Demand-paged VMs allocate individual 2 MiB physical frames top-down on `VMEXIT_NPF`
//!   and immediately return reclaimed frames via `virtio-balloon` free-page reporting or teardown.
//! - Failed DMA teardown permanently quarantines the affected frames so neither models nor
//!   future guests can ever touch them.
//! - A frame with a faulty page is [`FrameState::Bad`]. Nobody gets it. Models then use the larger
//!   side of it, and guests use both sides.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use crate::guest_memory::{MAX_DYNAMIC_SLOTS, MAX_GUEST_RAM_MIB, SLOT_CHUNK_SIZE};

/// Physical frame granule managed by [`FramePool`] (matches AMD NPT 2 MiB huge pages).
pub const FRAME_2M: usize = 2 << 20;

/// Unique owner token for a demand-paged VM's sparse 2 MiB frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SparseVmId(pub u64);

/// Contiguous reservation lease for IOMMU passthrough or legacy linear-backing VMs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContiguousLease {
    slot: usize,
    generation: u64,
    first_frame: usize,
    frame_count: usize,
}

impl ContiguousLease {
    pub const fn slot(self) -> usize {
        self.slot
    }

    pub const fn offset(self) -> usize {
        self.first_frame * FRAME_2M
    }

    pub const fn bytes(self) -> usize {
        self.frame_count * FRAME_2M
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrameState {
    Free,
    // Temporarily claimed by an idle AP core for off-lock zeroing before returning to Free+clean.
    Zeroing,
    Contiguous(u64),
    Sparse(SparseVmId),
    // Memory of this many snapshots. Nobody writes into it.
    Kept(u32),
    Quarantined,
    // The memory module loses bits here.
    Bad,
}

/// The frames of one demand-paged guest. The shared frames of its snapshot do not count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuestFrames {
    pub now: usize,
    /// The largest number at one time.
    pub most: usize,
    /// The number at the first picture of the guest.
    pub at_picture: Option<usize>,
    // The largest number since the first picture.
    most_after_picture: usize,
}

impl GuestFrames {
    /// How much the guest grew after its first picture. A guest without a picture has no such number.
    pub fn growth_bytes(self) -> Option<usize> {
        self.at_picture
            .map(|frames| (self.most_after_picture - frames) * FRAME_2M)
    }

    /// The part of this growth that the guest still has.
    pub fn grown_now_bytes(self) -> usize {
        self.at_picture
            .map_or(0, |frames| self.now.saturating_sub(frames) * FRAME_2M)
    }
}

/// Unified physical 2 MiB frame allocator sharing one contiguous arena with upward-growing models.
pub struct FramePool {
    base_hpa: u64,
    frames: Vec<FrameState>,
    free_words: Vec<u64>,
    // Bit `idx` is set iff `frames[idx] == FrameState::Free` and every byte in that 2 MiB frame
    // was zeroed and not touched by any guest, model, or memory check since.
    clean_words: Vec<u64>,
    contiguous_slots: Vec<Option<ContiguousLease>>,
    // The guests with frames of their own (sorted by SparseVmId for O(log V) lookup).
    guests: Vec<(SparseVmId, GuestFrames)>,
    generation: u64,
    contiguous_count: usize,
    sparse_count: usize,
    // Part of sparse_count. Two snapshots may hold the same physical frame.
    kept_count: usize,
    quarantined_count: usize,
    bad_count: usize,
    clean_count: usize,
    zeroing_count: usize,
    // The first frame of a model. See [`Self::model_offset`].
    model_first: usize,
}

impl FramePool {
    /// Creates an empty pool over `[base_hpa, base_hpa + capacity_bytes)` aligned down to 2 MiB.
    pub fn new(base_hpa: u64, capacity_bytes: usize) -> Self {
        let count = capacity_bytes / FRAME_2M;
        let words = count.div_ceil(64);
        let mut free_words = vec![u64::MAX; words];
        if !count.is_multiple_of(64) {
            free_words[words - 1] = (1u64 << (count & 63)) - 1;
        }
        Self {
            base_hpa,
            frames: vec![FrameState::Free; count],
            free_words,
            clean_words: vec![0u64; words],
            contiguous_slots: vec![None; SLOT_CHUNK_SIZE],
            guests: Vec::new(),
            generation: 0,
            contiguous_count: 0,
            sparse_count: 0,
            kept_count: 0,
            quarantined_count: 0,
            bad_count: 0,
            clean_count: 0,
            zeroing_count: 0,
            model_first: 0,
        }
    }

    #[inline]
    fn set_clean(&mut self, idx: usize, clean: bool) {
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        let was_clean = (self.clean_words[word] & bit) != 0;
        if clean && !was_clean {
            self.clean_words[word] |= bit;
            self.clean_count += 1;
        } else if !clean && was_clean {
            self.clean_words[word] &= !bit;
            self.clean_count -= 1;
        }
    }

    #[inline]
    fn set_frame(&mut self, idx: usize, state: FrameState) {
        self.frames[idx] = state;
        self.set_clean(idx, false);
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        if state == FrameState::Free {
            self.free_words[word] |= bit;
        } else {
            self.free_words[word] &= !bit;
        }
    }

    #[inline]
    fn model_end(&self, used: usize) -> usize {
        (self.model_first + used.div_ceil(FRAME_2M)).min(self.frames.len())
    }

    // Highest frame index inside `[lo, hi)` whose word mask from `bits_for_word` has a set bit.
    fn highest_matching_in_range(
        &self,
        lo: usize,
        hi: usize,
        mut bits_for_word: impl FnMut(usize) -> u64,
    ) -> Option<usize> {
        if lo >= hi || hi > self.frames.len() {
            return None;
        }
        let lo_w = lo >> 6;
        let hi_w = (hi - 1) >> 6;
        let lo_mask = !0u64 << (lo & 63);
        let hi_mask = !0u64 >> (63 - ((hi - 1) & 63));
        let mut w = hi_w;
        loop {
            let mut bits = bits_for_word(w);
            if w == hi_w {
                bits &= hi_mask;
            }
            if w == lo_w {
                bits &= lo_mask;
            }
            if bits != 0 {
                let bit_in_word = 63 - (bits.leading_zeros() as usize);
                return Some((w << 6) | bit_in_word);
            }
            if w == lo_w {
                return None;
            }
            w -= 1;
        }
    }

    // Highest free frame index inside `[lo, hi)` (64 frames per instruction via leading_zeros).
    fn highest_free_in_range(&self, lo: usize, hi: usize) -> Option<usize> {
        self.highest_matching_in_range(lo, hi, |w| self.free_words[w])
    }

    fn highest_clean_free_in_range(&self, lo: usize, hi: usize) -> Option<usize> {
        self.highest_matching_in_range(lo, hi, |w| self.free_words[w] & self.clean_words[w])
    }

    fn highest_dirty_free_in_range(&self, lo: usize, hi: usize) -> Option<usize> {
        self.highest_matching_in_range(lo, hi, |w| self.free_words[w] & !self.clean_words[w])
    }

    // First frame index of the highest contiguous Free run of `need` frames in `[lo, hi)`.
    fn highest_free_run_in_range(&self, lo: usize, hi: usize, need: usize) -> Option<usize> {
        if need == 0 || lo >= hi || hi - lo < need || hi > self.frames.len() {
            return None;
        }
        let lo_w = lo >> 6;
        let hi_w = (hi - 1) >> 6;
        let mut run_len = 0usize;
        let mut w = hi_w;
        loop {
            let w_lo = if w == lo_w { lo & 63 } else { 0 };
            let w_hi_excl = if w == hi_w { ((hi - 1) & 63) + 1 } else { 64 };
            let width = w_hi_excl - w_lo;
            let raw = self.free_words[w] >> w_lo;
            let masked = if width == 64 {
                raw
            } else {
                raw & ((1u64 << width) - 1)
            };
            let w_start = (w << 6) + w_lo;
            if masked == 0 {
                run_len = 0;
            } else if width == 64 && masked == u64::MAX {
                run_len += 64;
                if run_len >= need {
                    return Some(w_start + run_len - need);
                }
            } else {
                // Align the top of `[w_lo..w_hi_excl)` cleanly at bit 63 for top-down scans.
                let mut shifted = masked << (64 - width);
                let mut rem = width;
                while rem > 0 {
                    if (shifted >> 63) != 0 {
                        let ones = ((!shifted).leading_zeros() as usize).min(rem);
                        let run_top = w_start + rem + run_len;
                        run_len += ones;
                        if run_len >= need {
                            return Some(run_top - need);
                        }
                        if ones == rem {
                            break;
                        }
                        shifted <<= ones;
                        rem -= ones;
                    } else {
                        run_len = 0;
                        let zeros = (shifted.leading_zeros() as usize).min(rem);
                        if zeros == rem {
                            break;
                        }
                        shifted <<= zeros;
                        rem -= zeros;
                    }
                }
            }
            if w == lo_w {
                return None;
            }
            w -= 1;
        }
    }

    // First non-Free frame index at or above `start` (64 frames per instruction).
    fn first_used_at_or_above(&self, start: usize) -> Option<usize> {
        if start >= self.frames.len() {
            return None;
        }
        let end = self.frames.len();
        let lo_w = start >> 6;
        let hi_w = (end - 1) >> 6;
        let first_shift = start & 63;
        for (off, free_word) in self.free_words[lo_w..=hi_w].iter().copied().enumerate() {
            let w = lo_w + off;
            let valid_hi = if w == hi_w { ((end - 1) & 63) + 1 } else { 64 };
            let raw_used = !free_word;
            if w == lo_w {
                let rem_bits = valid_hi - first_shift;
                let shifted = raw_used >> first_shift;
                let masked = if rem_bits == 64 {
                    shifted
                } else {
                    shifted & ((1u64 << rem_bits) - 1)
                };
                if masked != 0 {
                    return Some(start + (masked.trailing_zeros() as usize));
                }
            } else {
                let end_mask = if valid_hi == 64 {
                    u64::MAX
                } else {
                    (1u64 << valid_hi) - 1
                };
                let m = raw_used & end_mask;
                if m != 0 {
                    return Some((w << 6) | (m.trailing_zeros() as usize));
                }
            }
        }
        None
    }

    // The frames of a model with `used` bytes.
    fn model_frames(&self, used: usize) -> core::ops::Range<usize> {
        self.model_first..self.model_end(used)
    }

    /// Bytes from the base of the pool to the memory of a model.
    pub fn model_offset(&self) -> usize {
        self.model_first * FRAME_2M
    }

    /// Puts the next model on the largest run of usable frames, avoiding both faulty (`Bad`)
    /// and permanently DMA-quarantined (`Quarantined`) frames. No model may be in memory.
    pub fn place_models(&mut self) {
        let mut first = 0;
        let mut best = 0..0;
        for run in self
            .frames
            .split(|&frame| matches!(frame, FrameState::Bad | FrameState::Quarantined))
        {
            if run.len() > best.len() {
                best = first..first + run.len();
            }
            first += run.len() + 1;
        }
        self.model_first = best.start;
    }

    fn is_free(&self, hpa: u64, model_used_bytes: usize) -> Option<usize> {
        let offset = usize::try_from(hpa.checked_sub(self.base_hpa)?).ok()?;
        let index = offset / FRAME_2M;
        let free = self.frames.get(index) == Some(&FrameState::Free);
        (free && !self.model_frames(model_used_bytes).contains(&index)).then_some(index)
    }

    /// Nobody uses the frame of this address.
    pub fn has_free_frame(&self, hpa: u64, model_used_bytes: usize) -> bool {
        self.is_free(hpa, model_used_bytes).is_some()
    }

    /// Marks the free frame at `hpa` dirty before a background memory check writes test patterns
    /// into it, returning `false` when the frame is currently in use.
    pub fn claim_free_for_check(&mut self, hpa: u64, model_used_bytes: usize) -> bool {
        let Some(idx) = self.is_free(hpa, model_used_bytes) else {
            return false;
        };
        self.set_clean(idx, false);
        true
    }

    /// Clears the pre-zeroed bit on every frame overlapping `[hpa, hpa + bytes)` (used whenever
    /// an upward-growing model or dense KV cache expands into free frames).
    pub fn mark_dirty_range(&mut self, hpa: u64, bytes: usize) {
        if bytes == 0 || self.clean_count == 0 {
            return;
        }
        let pool_end = self.base_hpa + (self.frames.len() as u64) * (FRAME_2M as u64);
        let start = hpa.max(self.base_hpa);
        let end = hpa.saturating_add(bytes as u64).min(pool_end);
        if start >= end {
            return;
        }
        let first = ((start - self.base_hpa) as usize) / FRAME_2M;
        let last = (((end - 1) - self.base_hpa) as usize) / FRAME_2M;
        for idx in first..=last.min(self.frames.len().saturating_sub(1)) {
            self.set_clean(idx, false);
        }
    }

    /// Number of free 2 MiB frames already pre-zeroed and ready for zero-cost demand faults.
    pub fn clean_frames(&self) -> usize {
        self.clean_count
    }

    /// Claims one top-down dirty free frame for off-lock background zeroing when fewer than
    /// `target_clean` frames are pre-zeroed and sufficient headroom remains above models.
    pub fn claim_frame_for_zeroing(
        &mut self,
        model_used_bytes: usize,
        target_clean: usize,
    ) -> Option<u64> {
        const MIN_FREE_HEADROOM: usize = 8;
        if self.clean_count >= target_clean
            || self.zeroing_count >= 2
            || self.free_frames(model_used_bytes) <= MIN_FREE_HEADROOM
        {
            return None;
        }
        let model_end = self.model_end(model_used_bytes);
        let idx = self
            .highest_dirty_free_in_range(model_end, self.frames.len())
            .or_else(|| self.highest_dirty_free_in_range(0, self.model_first))?;
        self.set_frame(idx, FrameState::Zeroing);
        self.zeroing_count += 1;
        Some(self.base_hpa + (idx as u64) * (FRAME_2M as u64))
    }

    /// Returns a frame claimed by [`Self::claim_frame_for_zeroing`] back to `Free` with its
    /// pre-zeroed bit set.
    pub fn finish_zeroing(&mut self, hpa: u64) -> bool {
        let Some(idx) = self.frame_index(hpa) else {
            return false;
        };
        if self.frames[idx] != FrameState::Zeroing {
            return false;
        }
        self.set_frame(idx, FrameState::Free);
        self.set_clean(idx, true);
        self.zeroing_count -= 1;
        true
    }

    /// Takes the frame of a faulty page out of use. Returns `false` when somebody uses the frame.
    pub fn retire_frame(&mut self, hpa: u64, model_used_bytes: usize) -> bool {
        let index = self.is_free(hpa, model_used_bytes);
        if let Some(index) = index {
            self.set_frame(index, FrameState::Bad);
            self.bad_count += 1;
        }
        index.is_some()
    }

    pub fn base_hpa(&self) -> u64 {
        self.base_hpa
    }

    pub fn capacity_bytes(&self) -> usize {
        self.frames.len() * FRAME_2M
    }

    pub fn total_frames(&self) -> usize {
        self.frames.len()
    }

    pub fn used_bytes(&self) -> usize {
        (self.contiguous_count + self.sparse_count + self.quarantined_count) * FRAME_2M
    }

    pub fn sparse_bytes(&self) -> usize {
        self.sparse_count * FRAME_2M
    }

    /// Physical memory held by one or more snapshots.
    pub fn snapshot_bytes(&self) -> usize {
        self.kept_count * FRAME_2M
    }

    pub fn contiguous_bytes(&self) -> usize {
        self.contiguous_count * FRAME_2M
    }

    pub fn quarantined_bytes(&self) -> usize {
        self.quarantined_count * FRAME_2M
    }

    /// Highest number of bytes a model growing upward from [`Self::model_offset`] may safely occupy
    /// without colliding with any active contiguous lease, sparse VM frame, quarantined DMA frame,
    /// or bad frame.
    pub fn model_limit_bytes(&self) -> usize {
        let limit_idx = self
            .first_used_at_or_above(self.model_first)
            .unwrap_or(self.frames.len());
        (limit_idx - self.model_first) * FRAME_2M
    }

    /// Number of 2 MiB frames currently available beside a model of `model_used_bytes`.
    pub fn free_frames_above(&self, model_used_bytes: usize) -> usize {
        let model = self.model_frames(model_used_bytes);
        let free =
            |frames: &[FrameState]| frames.iter().filter(|&&s| s == FrameState::Free).count();
        free(&self.frames[..model.start]) + free(&self.frames[model.end..])
    }

    /// The same number as [`Self::free_frames_above`] without a look at each frame. No used and no bad
    /// frame lies between the frames of a model, so no frame counts twice.
    pub fn free_frames(&self, model_used_bytes: usize) -> usize {
        let used = self.contiguous_count
            + self.sparse_count
            + self.quarantined_count
            + self.bad_count
            + self.zeroing_count;
        self.frames
            .len()
            .saturating_sub(model_used_bytes.div_ceil(FRAME_2M) + used)
    }

    /// Reserves a contiguous top-down run of 2 MiB frames above `model_used_bytes`.
    pub fn reserve_contiguous(
        &mut self,
        model_used_bytes: usize,
        bytes: usize,
    ) -> Result<ContiguousLease, &'static str> {
        let existing_free = self.contiguous_slots.iter().position(Option::is_none);
        if existing_free.is_none() && self.contiguous_slots.len() >= MAX_DYNAMIC_SLOTS {
            return Err("no free guest slot");
        }
        let short = "insufficient contiguous arena RAM for micro-VM";
        let need = bytes.max(1).div_ceil(FRAME_2M);

        let model_end = self.model_end(model_used_bytes);
        let first_frame = self
            .highest_free_run_in_range(0, self.model_first, need)
            .or_else(|| self.highest_free_run_in_range(model_end, self.frames.len(), need))
            .ok_or(short)?;
        let slot = match existing_free {
            Some(idx) => idx,
            None => {
                let idx = self.contiguous_slots.len();
                let new_len = (idx + SLOT_CHUNK_SIZE).min(MAX_DYNAMIC_SLOTS);
                self.contiguous_slots.resize(new_len, None);
                idx
            }
        };
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or("guest generation exhausted")?;
        let lease = ContiguousLease {
            slot,
            generation: self.generation,
            first_frame,
            frame_count: need,
        };
        for idx in first_frame..first_frame + need {
            self.set_frame(idx, FrameState::Contiguous(lease.generation));
        }
        self.contiguous_count += need;
        self.contiguous_slots[slot] = Some(lease);
        Ok(lease)
    }

    pub fn contains_contiguous(&self, lease: ContiguousLease) -> bool {
        self.contiguous_slots
            .get(lease.slot)
            .is_some_and(|slot| *slot == Some(lease))
    }

    pub fn accessible_contiguous(&self, lease: ContiguousLease) -> bool {
        if !self.contains_contiguous(lease) {
            return false;
        }
        self.frames[lease.first_frame..lease.first_frame + lease.frame_count]
            .iter()
            .all(|&s| s == FrameState::Contiguous(lease.generation))
    }

    /// Permanently quarantines a contiguous lease's physical frames and control slot after a
    /// failed DMA detach so no model or future VM can touch those pages.
    pub fn quarantine_contiguous(&mut self, lease: ContiguousLease) -> bool {
        if !self.accessible_contiguous(lease) {
            return false;
        }
        for idx in lease.first_frame..lease.first_frame + lease.frame_count {
            self.set_frame(idx, FrameState::Quarantined);
        }
        self.contiguous_count -= lease.frame_count;
        self.quarantined_count += lease.frame_count;
        true
    }

    /// Permanently quarantines a 2 MiB-aligned physical range (such as a model weights
    /// [`crate::iommu_domain::ReadWindow`] whose IOMMU close failed) so neither future models,
    /// dense KV caches, nor guest VMs can ever reuse those pages until reboot.
    pub fn quarantine_range(&mut self, hpa: u64, bytes: usize) -> bool {
        let Some(offset) = hpa
            .checked_sub(self.base_hpa)
            .and_then(|d| usize::try_from(d).ok())
        else {
            return false;
        };
        if bytes == 0 || !offset.is_multiple_of(FRAME_2M) || !bytes.is_multiple_of(FRAME_2M) {
            return false;
        }
        let first = offset / FRAME_2M;
        let count = bytes / FRAME_2M;
        let Some(end) = first.checked_add(count).filter(|&e| e <= self.frames.len()) else {
            return false;
        };
        if !self.frames[first..end].iter().all(|s| {
            matches!(
                s,
                FrameState::Free | FrameState::Quarantined | FrameState::Bad
            )
        }) {
            return false;
        }
        for idx in first..end {
            if self.frames[idx] == FrameState::Free {
                self.set_frame(idx, FrameState::Quarantined);
                self.quarantined_count += 1;
            }
        }
        true
    }

    /// Releases a non-quarantined contiguous lease back to the unified frame pool.
    pub fn release_contiguous(&mut self, lease: ContiguousLease) -> bool {
        if !self.accessible_contiguous(lease) {
            return false;
        }
        for idx in lease.first_frame..lease.first_frame + lease.frame_count {
            self.set_frame(idx, FrameState::Free);
        }
        self.contiguous_count -= lease.frame_count;
        self.contiguous_slots[lease.slot] = None;
        true
    }

    fn finish_sparse_alloc(&mut self, idx: usize, vm_id: SparseVmId) -> u64 {
        self.set_frame(idx, FrameState::Sparse(vm_id));
        self.sparse_count += 1;
        let guest = self.guest_mut(vm_id);
        guest.now += 1;
        guest.most = guest.most.max(guest.now);
        guest.most_after_picture = guest.most_after_picture.max(guest.now);
        self.base_hpa + (idx as u64) * (FRAME_2M as u64)
    }

    /// Allocates one 2 MiB physical frame top-down above `model_used_bytes` for `vm_id`,
    /// preferring dirty free frames so full-frame overwrite paths (CoW / snapshot copy) preserve
    /// pre-zeroed frames for demand-zero faults.
    pub fn alloc_sparse_frame(
        &mut self,
        vm_id: SparseVmId,
        model_used_bytes: usize,
    ) -> Option<u64> {
        let model_end = self.model_end(model_used_bytes);
        let idx = self
            .highest_dirty_free_in_range(0, self.model_first)
            .or_else(|| self.highest_dirty_free_in_range(model_end, self.frames.len()))
            .or_else(|| self.highest_free_in_range(0, self.model_first))
            .or_else(|| self.highest_free_in_range(model_end, self.frames.len()))?;
        Some(self.finish_sparse_alloc(idx, vm_id))
    }

    /// Allocates one 2 MiB physical frame top-down above `model_used_bytes` for `vm_id`,
    /// preferring pre-zeroed free frames and returning `(hpa, already_zeroed)`.
    pub fn alloc_sparse_frame_zeroed(
        &mut self,
        vm_id: SparseVmId,
        model_used_bytes: usize,
    ) -> Option<(u64, bool)> {
        let model_end = self.model_end(model_used_bytes);
        if let Some(idx) = self
            .highest_clean_free_in_range(0, self.model_first)
            .or_else(|| self.highest_clean_free_in_range(model_end, self.frames.len()))
        {
            return Some((self.finish_sparse_alloc(idx, vm_id), true));
        }
        let idx = self
            .highest_free_in_range(0, self.model_first)
            .or_else(|| self.highest_free_in_range(model_end, self.frames.len()))?;
        Some((self.finish_sparse_alloc(idx, vm_id), false))
    }

    fn guest_mut(&mut self, vm_id: SparseVmId) -> &mut GuestFrames {
        let index = match self.guests.binary_search_by_key(&vm_id, |&(id, _)| id) {
            Ok(i) => i,
            Err(ins) => {
                self.guests.insert(ins, (vm_id, GuestFrames::default()));
                ins
            }
        };
        &mut self.guests[index].1
    }

    /// The frames of a guest that runs. They are zero for a guest without an own frame.
    pub fn guest_frames(&self, vm_id: SparseVmId) -> GuestFrames {
        self.guests
            .binary_search_by_key(&vm_id, |&(id, _)| id)
            .map(|i| self.guests[i].1)
            .unwrap_or_default()
    }

    /// The person sees the first picture of the guest now. A later call changes nothing.
    pub fn guest_shows_picture(&mut self, vm_id: SparseVmId) {
        let guest = self.guest_mut(vm_id);
        if guest.at_picture.is_none() {
            guest.at_picture = Some(guest.now);
            guest.most_after_picture = guest.now;
        }
    }

    #[inline]
    fn frame_index(&self, hpa: u64) -> Option<usize> {
        let offset = usize::try_from(hpa.checked_sub(self.base_hpa)?).ok()?;
        if !offset.is_multiple_of(FRAME_2M) {
            return None;
        }
        let idx = offset / FRAME_2M;
        (idx < self.frames.len()).then_some(idx)
    }

    /// Frees a single sparse 2 MiB physical frame back to the pool (e.g. from `virtio-balloon`).
    pub fn free_sparse_frame(&mut self, vm_id: SparseVmId, hpa: u64) -> bool {
        self.free_sparse_frame_inner(vm_id, hpa, false)
    }

    /// Frees a single sparse 2 MiB frame known to still contain all zeroes (never exposed to the
    /// guest, e.g. after a lost concurrent demand-fault race) and keeps its pre-zeroed bit set.
    pub fn free_sparse_frame_clean(&mut self, vm_id: SparseVmId, hpa: u64) -> bool {
        self.free_sparse_frame_inner(vm_id, hpa, true)
    }

    fn free_sparse_frame_inner(&mut self, vm_id: SparseVmId, hpa: u64, clean: bool) -> bool {
        let Some(idx) = self.frame_index(hpa) else {
            return false;
        };
        if self.frames[idx] != FrameState::Sparse(vm_id) {
            return false;
        }
        self.set_frame(idx, FrameState::Free);
        if clean {
            self.set_clean(idx, true);
        }
        self.sparse_count -= 1;
        self.guest_mut(vm_id).now -= 1;
        true
    }

    /// Gives the frames to a new snapshot. A frame of `vm_id` changes its owner. A frame of an older
    /// snapshot gets one more user. With a frame of anybody else nothing changes.
    pub fn keep_frames(
        &mut self,
        vm_id: SparseVmId,
        hpas: impl Iterator<Item = u64> + Clone,
    ) -> bool {
        let known = hpas.clone().all(|hpa| {
            self.frame_index(hpa).is_some_and(|idx| {
                matches!(self.frames[idx], FrameState::Sparse(owner) if owner == vm_id)
                    || matches!(self.frames[idx], FrameState::Kept(_))
            })
        });
        if known {
            let mut newly_kept = 0usize;
            for hpa in hpas {
                let Some(idx) = self.frame_index(hpa) else {
                    continue;
                };
                match &mut self.frames[idx] {
                    FrameState::Kept(users) => *users += 1,
                    slot => {
                        *slot = FrameState::Kept(1);
                        self.kept_count += 1;
                        newly_kept += 1;
                    }
                }
            }
            if newly_kept > 0 {
                self.guest_mut(vm_id).now -= newly_kept;
            }
        }
        known
    }

    /// The bytes that [`Self::release_kept`] frees for these frames now. The frames of another snapshot stay.
    pub fn kept_alone_bytes(&mut self, hpas: impl Iterator<Item = u64>) -> usize {
        hpas.filter(|&hpa| {
            self.frame_index(hpa)
                .is_some_and(|idx| self.frames[idx] == FrameState::Kept(1))
        })
        .count()
            * FRAME_2M
    }

    /// Takes one user from each frame of a snapshot. Returns the number of the frames that are free now.
    pub fn release_kept(&mut self, hpas: impl Iterator<Item = u64>) -> usize {
        let mut freed = 0;
        for hpa in hpas {
            let Some(idx) = self.frame_index(hpa) else {
                continue;
            };
            match self.frames[idx] {
                FrameState::Kept(1) => {
                    self.set_frame(idx, FrameState::Free);
                    freed += 1;
                }
                FrameState::Kept(users) => {
                    self.frames[idx] = FrameState::Kept(users - 1);
                }
                _ => {}
            }
        }
        self.kept_count -= freed;
        self.sparse_count -= freed;
        freed
    }

    /// Releases all sparse 2 MiB frames owned by `vm_id` on VM exit or cancellation.
    pub fn release_all_sparse(&mut self, vm_id: SparseVmId) -> usize {
        let Ok(guest_pos) = self.guests.binary_search_by_key(&vm_id, |&(id, _)| id) else {
            return 0;
        };
        let remaining = self.guests[guest_pos].1.now;
        self.guests.remove(guest_pos);
        if remaining == 0 {
            return 0;
        }
        let mut freed = 0usize;
        let target = FrameState::Sparse(vm_id);
        for idx in 0..self.frames.len() {
            if self.frames[idx] == target {
                self.set_frame(idx, FrameState::Free);
                freed += 1;
                if freed == remaining {
                    break;
                }
            }
        }
        self.sparse_count -= freed;
        freed
    }
}

/// Automatically resolved guest virtual RAM ceiling and vCPU concurrency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutoGuestResources {
    /// Virtual RAM ceiling exposed in E820 (2 MiB aligned, demand-paged physically).
    pub virtual_ram_mib: usize,
    /// Number of guest vCPUs to spawn (`1` = BSP sliced, `2..=8` = AP SMP).
    pub vcpus: u8,
}

/// Computes dynamic guest virtual RAM and vCPU sizing when a container omits manual `ram=`/`vcpus=`
/// (passing `0`) or requests more vCPUs than currently free AP cores.
pub fn auto_guest_resources(
    arena_cap_bytes: usize,
    available_aps: usize,
    _gpu_heavy: bool,
    configured_ram_mib: usize,
    configured_vcpus: u8,
) -> AutoGuestResources {
    let arena_mib = arena_cap_bytes >> 20;
    let virtual_ram_mib = if configured_ram_mib > 0 {
        configured_ram_mib.clamp(64, MAX_GUEST_RAM_MIB)
    } else {
        // Every non-IOMMU guest uses 2 MiB sparse demand-paged RAM + virtio-balloon
        // free-page reporting: untouched virtual memory costs 0 physical bytes, so
        // every container gets the same host-scaled dynamic ceiling with no per-app cap.
        let target = (arena_mib / 2).clamp(1024, MAX_GUEST_RAM_MIB);
        target & !1 // 2 MiB aligned
    };

    // Every container dynamically shares the physical AP pool (`vcpu_pool`); idle vCPUs
    // park in HLT and consume zero physical cores. Size each automatic container to at most
    // half the host AP pool (clamped 2..=4) so 2-3 concurrent Linux containers never
    // oversubscribe physical cores and trigger 2 ms preemption/ASID thrash, while keeping
    // the per-container vCPU count deterministic for instant snapshot restore. Explicit
    // `vcpus=N` (e.g. heavy VR game containers) may request up to `MAX_VM_VCPUS`.
    let desired_vcpus = if configured_vcpus > 0 {
        configured_vcpus as usize
    } else if available_aps >= 4 {
        (available_aps / 2).clamp(2, 4)
    } else {
        available_aps
    };
    let vcpus = if available_aps < 2 || desired_vcpus <= 1 {
        1
    } else {
        desired_vcpus
            .min(available_aps)
            .min(crate::mp_table::MAX_VM_VCPUS) as u8
    };

    AutoGuestResources {
        virtual_ram_mib,
        vcpus,
    }
}
