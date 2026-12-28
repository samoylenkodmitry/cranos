#![forbid(unsafe_code)]

//! Pure slab/slot directory for the Qwen4-35B-A3B dynamic shared-VRAM expert cache (`#617`).
//!
//! Manages multi-bucket 256 MiB VRAM slabs, flat `(layer, expert) -> slot` lookup tables,
//! aging LFU frequencies, and dynamic shrink/reclaim/regrowth transitions without unsafe code
//! so host integration tests verify the exact production eviction and slab-addressing logic.

use alloc::vec::Vec;

use crate::vram_layout::{
    CacheLimit, PartClass, SlabRange, divide_parts_into, resolve_slab_slot_va,
};

/// Maximum transformer layers tracked by the expert cache directory.
pub const MAX_CACHE_LAYERS: usize = 40;
/// Maximum routed experts per layer tracked by the expert cache directory.
pub const MAX_CACHE_EXPERTS: usize = 256;
/// Sentinel indicating an expert is not currently mapped to any VRAM cache slot.
pub const INVALID_CACHE_SLOT: i16 = -1;
/// Chunk size for shared-card expert cache slabs (`256 MiB`) so VRAM pressure returns slabs cleanly.
pub const SHARED_CACHE_SLAB_BYTES: u64 = 256 << 20;

/// Handle pairing a shared-card allocation ID with its starting slot index inside a bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheSlabHandle {
    /// Shared-card allocation ID (`0` on bare-metal native contiguous slab).
    pub card_id: u32,
    /// First slot index stored inside this slab.
    pub slot_start: usize,
}

/// Metadata for one resident or in-flight expert slot inside a [`CacheBucketState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheSlotEntry {
    /// Owning layer index, or `u8::MAX` when the slot is empty.
    pub layer: u8,
    /// Owning expert index within `layer`.
    pub eid: u16,
    /// `0` when DMA finished and weights are safe to read; non-zero for an in-flight Copy Engine fence.
    pub ready_sem: u32,
    /// Cache step number of the most recent hit or promotion (prevents same-step eviction).
    pub last_step: u32,
}

impl CacheSlotEntry {
    /// Empty, idle slot entry.
    pub const EMPTY: Self = Self {
        layer: u8::MAX,
        eid: 0,
        ready_sem: 0,
        last_step: 0,
    };
}

/// Per-quantization-signature bucket storing homogeneous expert slots across one or more slabs.
#[derive(Clone, Debug)]
pub struct CacheBucketState {
    /// Byte stride between adjacent expert slots inside a slab.
    pub stride: usize,
    /// First slab GPU VA (`0` when empty).
    pub base_va: u64,
    /// Maximum slots that fit in one `256 MiB` shared slab.
    pub slots_per_slab: usize,
    /// Maximum solo-budget slots this bucket may expand to when Venus apps close.
    pub max_slots: usize,
    /// Allocated backing slabs in monotonic `slot_start` order.
    pub slabs: Vec<CacheSlabHandle>,
    /// Variable-sized VA ranges matching `slabs` 1-to-1.
    pub slab_ranges: Vec<SlabRange>,
    /// Slot metadata covering `0..total_allocated_slots`.
    pub slots: Vec<CacheSlotEntry>,
    /// Active slot limit (`<= slots.len()`); slots at `in_use..slots.len()` stay evicted.
    pub in_use: usize,
    /// Clock eviction pointer in `0..in_use` (or `0` when `in_use == 0`).
    pub clock_hand: usize,
    /// Transformer layer indices sharing this bucket.
    pub layers: Vec<usize>,
}

impl CacheBucketState {
    /// Creates an empty bucket with `stride` bytes per expert slot and `layers`.
    pub fn new(stride: usize, layers: Vec<usize>) -> Self {
        Self {
            stride,
            base_va: 0,
            slots_per_slab: 0,
            max_slots: 0,
            slabs: Vec::new(),
            slab_ranges: Vec::new(),
            slots: Vec::new(),
            in_use: 0,
            clock_hand: 0,
            layers,
        }
    }

    /// Appends one backing slab covering `slot_start..slot_start + slot_count` at GPU `va`.
    pub fn push_slab(&mut self, va: u64, card_id: u32, slot_start: usize, slot_count: usize) {
        if self.slabs.is_empty() {
            self.base_va = va;
        }
        self.slabs.push(CacheSlabHandle {
            card_id,
            slot_start,
        });
        self.slab_ranges.push(SlabRange {
            va,
            slot_start,
            slot_count,
        });
    }

    /// Removes the trailing slab after `CardGive` succeeds.
    pub fn pop_slab(&mut self) -> Option<CacheSlabHandle> {
        self.slab_ranges.pop();
        let popped = self.slabs.pop();
        if self.slabs.is_empty() {
            self.base_va = 0;
        }
        popped
    }

    /// Resolves the GPU virtual address of slot `si`, returning `None` if out of slab bounds.
    #[inline]
    pub fn try_slot_va(&self, si: usize) -> Option<u64> {
        let ranges = self.slab_ranges.as_slice();
        if let [only] = ranges {
            return (si >= only.slot_start && si < only.slot_start.saturating_add(only.slot_count))
                .then(|| only.va + ((si - only.slot_start) as u64) * (self.stride as u64));
        }
        if self.slots_per_slab > 0
            && let Some(r) = ranges.get(si / self.slots_per_slab)
            && si >= r.slot_start
            && si < r.slot_start.saturating_add(r.slot_count)
        {
            return Some(r.va + ((si - r.slot_start) as u64) * (self.stride as u64));
        }
        let pos = ranges.partition_point(|r| r.slot_start <= si);
        if pos > 0 {
            let r = ranges[pos - 1];
            if si >= r.slot_start && si < r.slot_start.saturating_add(r.slot_count) {
                return Some(r.va + ((si - r.slot_start) as u64) * (self.stride as u64));
            }
        }
        resolve_slab_slot_va(ranges, self.stride, si)
    }

    /// Resolves the GPU virtual address of an active slot `si`.
    #[inline]
    pub fn slot_va(&self, si: usize) -> u64 {
        self.try_slot_va(si)
            .expect("expert cache slot index out of slab range")
    }
}

/// Outcome of probing [`ExpertCacheDirectory::lookup_va`] for `(layer, eid)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheLookup {
    /// Expert is resident in `bucket` at `base_va` and ready for compute reads.
    Hit { bucket: usize, base_va: u64 },
    /// Expert is not cached in VRAM.
    Miss,
    /// Expert is currently transferring asynchronously over the Copy Engine.
    InFlightMiss,
}

/// Hardware or test slab backend driven by [`ExpertCacheDirectory::set_limit_reclaim`].
pub trait ExpertSlabBackend {
    /// Drains any in-flight Copy Engine and compute fences before slabs are returned.
    /// Returns `true` only once the GPU is idle and trailing slabs are safe to unmap.
    fn flush_and_drain(&mut self, dir: &mut ExpertCacheDirectory) -> bool;
    /// Returns one unused shared-card VRAM slab identified by `card_id`.
    fn give_slab(&mut self, card_id: u32) -> bool;
    /// Allocates one 2 MiB-aligned VRAM slab of `slab_bytes`, returning `(gpu_va, card_id)`.
    fn alloc_slab(&mut self, slab_bytes: u64) -> Option<(u64, u32)>;
}

/// Phase of a non-blocking, stepped shared-VRAM expert cache resize.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertResizePhase {
    /// Waiting non-blockingly for copy/compute fences to drain before returning slabs.
    DrainGpu,
    /// Returning unused trailing shared-card VRAM slabs one `CardGive` at a time.
    ReclaimSlabs { bucket: usize },
    /// Acquiring additional shared-card VRAM slabs one `CardTake` at a time.
    GrowSlabs { bucket: usize },
    /// Resize finished cleanly (or stopped safely after a backend error).
    Done,
}

/// Single atomic non-blocking step emitted by [`ExpertCacheDirectory::next_resize_action`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertResizeAction {
    /// Poll copy/compute idle state non-blockingly and report via [`ExpertCacheDirectory::finish_resize_drain`].
    DrainGpu,
    /// Return one shared-card slab via async `CardGive` and report via [`ExpertCacheDirectory::finish_resize_give`].
    GiveSlab { bucket: usize, card_id: u32 },
    /// Acquire one shared-card slab via async `CardTake` and report via [`ExpertCacheDirectory::finish_resize_alloc`].
    AllocSlab {
        bucket: usize,
        slab_bytes: u64,
        chunk_slots: usize,
    },
    /// No further hardware work needed.
    Done,
}

/// Pure, stack-sized state machine for non-blocking shared-VRAM expert cache resizing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertCacheResizePlan {
    target_counts: [usize; MAX_CACHE_LAYERS],
    bucket_count: usize,
    phase: ExpertResizePhase,
    reclaim_failed: bool,
}

impl ExpertCacheResizePlan {
    /// Returns the current resize phase.
    pub const fn phase(&self) -> ExpertResizePhase {
        self.phase
    }

    /// Returns `true` once all slab returns/allocations have finished.
    pub const fn is_done(&self) -> bool {
        matches!(self.phase, ExpertResizePhase::Done)
    }
}

/// Pure multi-bucket directory coordinating slot assignment, eviction, shrink, and regrowth.
#[derive(Clone, Debug)]
pub struct ExpertCacheDirectory {
    /// Buckets grouped by quantization signature.
    pub buckets: Vec<CacheBucketState>,
    /// Mapping `layer -> bucket index` (or `u8::MAX` if CPU-only).
    pub layer_bucket: [u8; MAX_CACHE_LAYERS],
    /// Flat L1-resident table: `slot_of[layer][eid]` in `0..bucket.in_use` or [`INVALID_CACHE_SLOT`].
    pub slot_of: [[i16; MAX_CACHE_EXPERTS]; MAX_CACHE_LAYERS],
    /// Aging LFU hit frequency per `(layer, eid)`.
    pub freq: [[u16; MAX_CACHE_EXPERTS]; MAX_CACHE_LAYERS],
    /// Monotonic step counter (wraps skipping `0`).
    pub step: u32,
}

impl ExpertCacheDirectory {
    /// Constructs a new empty directory over `buckets` and `layer_bucket`.
    pub fn new(buckets: Vec<CacheBucketState>, layer_bucket: [u8; MAX_CACHE_LAYERS]) -> Self {
        Self {
            buckets,
            layer_bucket,
            slot_of: [[INVALID_CACHE_SLOT; MAX_CACHE_EXPERTS]; MAX_CACHE_LAYERS],
            freq: [[0u16; MAX_CACHE_EXPERTS]; MAX_CACHE_LAYERS],
            step: 1,
        }
    }

    /// Advances the step counter and halves LFU frequencies every 256 steps.
    #[inline]
    pub fn begin_step(&mut self) {
        self.step = self.step.wrapping_add(1).max(1);
        if (self.step & 0xFF) == 0 {
            for row in &mut self.freq {
                for f in row.iter_mut() {
                    *f >>= 1;
                }
            }
        }
    }

    /// Records a prewarmed `(layer, eid)` resident in `buckets[bi].slots[si]`.
    pub fn bind_prewarmed(&mut self, bi: usize, si: usize, layer: usize, eid: usize) {
        let b = &mut self.buckets[bi];
        let old = b.slots[si];
        if old.layer != u8::MAX {
            self.slot_of[old.layer as usize][old.eid as usize] = INVALID_CACHE_SLOT;
        }
        b.slots[si] = CacheSlotEntry {
            layer: layer as u8,
            eid: eid as u16,
            ready_sem: 0,
            last_step: 0,
        };
        self.slot_of[layer][eid] = si as i16;
    }

    /// Resolves `(layer, eid)` if resident, inside `0..bucket.in_use`, matching `(layer, eid)`,
    /// and finished transferring (`ready_sem == 0` or `poll_ready(ready_sem)`).
    pub fn lookup_va(
        &mut self,
        layer: usize,
        eid: usize,
        hit_weight: u16,
        mut poll_ready: impl FnMut(u32) -> bool,
    ) -> CacheLookup {
        let f = &mut self.freq[layer][eid];
        *f = f.saturating_add(hit_weight.max(1));
        let bi = self.layer_bucket[layer];
        if bi == u8::MAX {
            return CacheLookup::Miss;
        }
        let si = self.slot_of[layer][eid];
        if si < 0 {
            return CacheLookup::Miss;
        }
        let si_u = si as usize;
        let b = &mut self.buckets[bi as usize];
        if si_u >= b.in_use || si_u >= b.slots.len() {
            self.slot_of[layer][eid] = INVALID_CACHE_SLOT;
            return CacheLookup::Miss;
        }
        let ent = &mut b.slots[si_u];
        if ent.layer as usize != layer || ent.eid as usize != eid {
            self.slot_of[layer][eid] = INVALID_CACHE_SLOT;
            return CacheLookup::Miss;
        }
        if ent.ready_sem != 0 {
            if poll_ready(ent.ready_sem) {
                ent.ready_sem = 0;
            } else {
                return CacheLookup::InFlightMiss;
            }
        }
        ent.last_step = self.step;
        let Some(base_va) = b.try_slot_va(si_u) else {
            self.slot_of[layer][eid] = INVALID_CACHE_SLOT;
            b.slots[si_u] = CacheSlotEntry::EMPTY;
            return CacheLookup::Miss;
        };
        CacheLookup::Hit {
            bucket: bi as usize,
            base_va,
        }
    }

    /// Computes active `(total_slots, total_mib)` across all buckets.
    pub fn active_totals(&self) -> (usize, u64) {
        let slots = self.buckets.iter().map(|b| b.in_use).sum();
        let bytes: u64 = self
            .buckets
            .iter()
            .map(|b| (b.in_use as u64) * (b.stride as u64))
            .sum();
        (slots, bytes >> 20)
    }

    fn compute_limit_counts(
        buckets: &[CacheBucketState],
        limit: CacheLimit,
        use_max_slots: bool,
        stack_out: &mut [usize; MAX_CACHE_LAYERS],
        heap_out: &mut Vec<usize>,
    ) -> bool {
        if buckets.len() <= MAX_CACHE_LAYERS {
            let n = buckets.len();
            let mut classes = [PartClass {
                parts: 0,
                part_bytes: 0,
            }; MAX_CACHE_LAYERS];
            for (dst, b) in classes[..n].iter_mut().zip(buckets) {
                dst.parts = if use_max_slots {
                    b.max_slots
                } else {
                    b.slots.len()
                };
                dst.part_bytes = b.stride;
            }
            match limit {
                CacheLimit::All => {
                    for (dst, c) in stack_out[..n].iter_mut().zip(&classes[..n]) {
                        *dst = c.parts;
                    }
                }
                CacheLimit::MaxMib(0) => stack_out[..n].fill(0),
                CacheLimit::MaxMib(mib) => {
                    divide_parts_slice(
                        mib.saturating_mul(1 << 20),
                        &classes[..n],
                        &mut stack_out[..n],
                    );
                }
            }
            return true;
        }
        let mut classes = Vec::with_capacity(buckets.len());
        for b in buckets {
            classes.push(PartClass {
                parts: if use_max_slots {
                    b.max_slots
                } else {
                    b.slots.len()
                },
                part_bytes: b.stride,
            });
        }
        match limit {
            CacheLimit::All => {
                heap_out.clear();
                heap_out.extend(classes.iter().map(|c| c.parts));
            }
            CacheLimit::MaxMib(0) => {
                heap_out.clear();
                heap_out.resize(classes.len(), 0);
            }
            CacheLimit::MaxMib(mib) => {
                divide_parts_into(mib.saturating_mul(1 << 20), &classes, heap_out);
            }
        }
        false
    }

    /// Applies an in-place limit without releasing backing slabs (native GSP mode).
    pub fn set_limit_in_place(&mut self, limit: CacheLimit) -> (usize, u64) {
        let mut stack_counts = [0usize; MAX_CACHE_LAYERS];
        let mut heap_counts = Vec::new();
        let use_stack = Self::compute_limit_counts(
            &self.buckets,
            limit,
            false,
            &mut stack_counts,
            &mut heap_counts,
        );
        let counts = if use_stack {
            &stack_counts[..self.buckets.len()]
        } else {
            &heap_counts[..]
        };
        for (b, &count) in self.buckets.iter_mut().zip(counts) {
            let keep = count.min(b.slots.len());
            for ent in &mut b.slots[keep..] {
                if ent.layer != u8::MAX {
                    self.slot_of[ent.layer as usize][ent.eid as usize] = INVALID_CACHE_SLOT;
                    ent.layer = u8::MAX;
                }
            }
            b.in_use = keep;
            if b.in_use == 0 || b.clock_hand >= b.in_use {
                b.clock_hand = 0;
            }
        }
        self.active_totals()
    }

    /// Adjusts bucket limits and, on shared-card mode, evicts out-of-range slots first, drains
    /// copy/compute fences before returning trailing 256 MiB slabs, and allocates new 256 MiB
    /// slabs when the budget grows back.
    pub fn set_limit_reclaim(
        &mut self,
        limit: CacheLimit,
        backend: &mut impl ExpertSlabBackend,
    ) -> (usize, u64) {
        let mut stack_counts = [0usize; MAX_CACHE_LAYERS];
        let mut heap_counts = Vec::new();
        let use_stack = Self::compute_limit_counts(
            &self.buckets,
            limit,
            true,
            &mut stack_counts,
            &mut heap_counts,
        );
        let target_counts = if use_stack {
            &stack_counts[..self.buckets.len()]
        } else {
            &heap_counts[..]
        };

        let mut need_reclaim = false;
        for (b, &want) in self.buckets.iter_mut().zip(target_counts) {
            let keep = want.min(b.slots.len());
            for ent in &mut b.slots[keep..] {
                if ent.layer != u8::MAX {
                    self.slot_of[ent.layer as usize][ent.eid as usize] = INVALID_CACHE_SLOT;
                    ent.layer = u8::MAX;
                }
            }
            b.in_use = keep;
            if b.in_use == 0 || b.clock_hand >= b.in_use {
                b.clock_hand = 0;
            }
            if b.slabs.last().is_some_and(|s| s.slot_start >= keep) {
                need_reclaim = true;
            }
        }

        let mut reclaim_failed = false;
        if need_reclaim {
            if !backend.flush_and_drain(self) {
                return self.active_totals();
            }
            'reclaim: for b in &mut self.buckets {
                while let Some(last) = b.slabs.last().copied() {
                    if last.slot_start < b.in_use {
                        break;
                    }
                    if !backend.give_slab(last.card_id) {
                        reclaim_failed = true;
                        break 'reclaim;
                    }
                    let _ = b.pop_slab();
                    b.slots.truncate(last.slot_start);
                }
                if b.in_use == 0 || b.clock_hand >= b.in_use {
                    b.clock_hand = 0;
                }
            }
        }

        if !reclaim_failed {
            for (b, &want) in self.buckets.iter_mut().zip(target_counts) {
                let per_slab = b.slots_per_slab.max(1);
                while b.slots.len() < want {
                    let start = b.slots.len();
                    let chunk_slots = (want - start).min(per_slab);
                    let raw_bytes = (chunk_slots as u64) * (b.stride as u64);
                    let slab_bytes = (raw_bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                    let Some((va, card_id)) = backend.alloc_slab(slab_bytes) else {
                        break;
                    };
                    b.push_slab(va, card_id, start, chunk_slots);
                    b.slots.resize(start + chunk_slots, CacheSlotEntry::EMPTY);
                }
                b.in_use = want.min(b.slots.len());
                if b.in_use == 0 || b.clock_hand >= b.in_use {
                    b.clock_hand = 0;
                }
            }
        }

        self.active_totals()
    }

    /// Begins a non-blocking, stepped shared-VRAM resize toward `limit`.
    ///
    /// Evicts slots beyond the new target immediately in RAM with zero RPCs, then returns an
    /// [`ExpertCacheResizePlan`] that the caller drives one non-blocking GPU idle / `CardGive` /
    /// `CardTake` step at a time via [`Self::next_resize_action`], [`Self::finish_resize_drain`],
    /// [`Self::finish_resize_give`], and [`Self::finish_resize_alloc`].
    pub fn begin_resize(&mut self, limit: CacheLimit) -> ExpertCacheResizePlan {
        let mut target_counts = [0usize; MAX_CACHE_LAYERS];
        let mut heap_counts = Vec::new();
        let use_stack = Self::compute_limit_counts(
            &self.buckets,
            limit,
            true,
            &mut target_counts,
            &mut heap_counts,
        );
        let bucket_count = self.buckets.len().min(MAX_CACHE_LAYERS);
        if !use_stack {
            for (dst, &src) in target_counts
                .iter_mut()
                .zip(heap_counts.iter())
                .take(bucket_count)
            {
                *dst = src;
            }
        }

        let mut need_reclaim = false;
        let mut need_grow = false;
        for (bi, b) in self.buckets.iter_mut().enumerate().take(bucket_count) {
            let want = target_counts[bi];
            let keep = want.min(b.slots.len());
            for ent in &mut b.slots[keep..] {
                if ent.layer != u8::MAX {
                    self.slot_of[ent.layer as usize][ent.eid as usize] = INVALID_CACHE_SLOT;
                    ent.layer = u8::MAX;
                }
            }
            b.in_use = keep;
            if b.in_use == 0 || b.clock_hand >= b.in_use {
                b.clock_hand = 0;
            }
            if b.slabs.last().is_some_and(|s| s.slot_start >= keep) {
                need_reclaim = true;
            }
            if b.slots.len() < want {
                need_grow = true;
            }
        }

        let phase = if need_reclaim {
            ExpertResizePhase::DrainGpu
        } else if need_grow {
            ExpertResizePhase::GrowSlabs { bucket: 0 }
        } else {
            ExpertResizePhase::Done
        };
        ExpertCacheResizePlan {
            target_counts,
            bucket_count,
            phase,
            reclaim_failed: false,
        }
    }

    /// Returns the next single non-blocking GPU/RPC action needed to advance `plan`.
    pub fn next_resize_action(&self, plan: &mut ExpertCacheResizePlan) -> ExpertResizeAction {
        loop {
            match plan.phase {
                ExpertResizePhase::DrainGpu => return ExpertResizeAction::DrainGpu,
                ExpertResizePhase::ReclaimSlabs { bucket } => {
                    if bucket >= plan.bucket_count {
                        plan.phase = if plan.reclaim_failed {
                            ExpertResizePhase::Done
                        } else {
                            ExpertResizePhase::GrowSlabs { bucket: 0 }
                        };
                        continue;
                    }
                    let b = &self.buckets[bucket];
                    if let Some(last) = b.slabs.last().copied()
                        && last.slot_start >= b.in_use
                    {
                        return ExpertResizeAction::GiveSlab {
                            bucket,
                            card_id: last.card_id,
                        };
                    }
                    plan.phase = ExpertResizePhase::ReclaimSlabs { bucket: bucket + 1 };
                }
                ExpertResizePhase::GrowSlabs { bucket } => {
                    if bucket >= plan.bucket_count || plan.reclaim_failed {
                        plan.phase = ExpertResizePhase::Done;
                        continue;
                    }
                    let b = &self.buckets[bucket];
                    let want = plan.target_counts[bucket];
                    if b.slots.len() < want {
                        let per_slab = b.slots_per_slab.max(1);
                        let chunk_slots = (want - b.slots.len()).min(per_slab);
                        let raw_bytes = (chunk_slots as u64) * (b.stride as u64);
                        let slab_bytes = (raw_bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                        return ExpertResizeAction::AllocSlab {
                            bucket,
                            slab_bytes,
                            chunk_slots,
                        };
                    }
                    plan.phase = ExpertResizePhase::GrowSlabs { bucket: bucket + 1 };
                }
                ExpertResizePhase::Done => return ExpertResizeAction::Done,
            }
        }
    }

    /// Records completion of the non-blocking GPU drain step before slab reclamation.
    pub fn finish_resize_drain(&mut self, plan: &mut ExpertCacheResizePlan, ok: bool) {
        if matches!(plan.phase, ExpertResizePhase::DrainGpu) {
            if ok {
                for b in &mut self.buckets {
                    for ent in &mut b.slots {
                        ent.ready_sem = 0;
                    }
                }
                plan.phase = ExpertResizePhase::ReclaimSlabs { bucket: 0 };
            } else {
                plan.reclaim_failed = true;
                plan.phase = ExpertResizePhase::Done;
            }
        }
    }

    /// Records completion of one asynchronous `CardGive` slab reclaim step.
    pub fn finish_resize_give(
        &mut self,
        plan: &mut ExpertCacheResizePlan,
        bucket: usize,
        ok: bool,
    ) {
        if !ok {
            plan.reclaim_failed = true;
            plan.phase = ExpertResizePhase::Done;
            return;
        }
        if let Some(b) = self.buckets.get_mut(bucket)
            && let Some(last) = b.slabs.last().copied()
            && last.slot_start >= b.in_use
        {
            let _ = b.pop_slab();
            b.slots.truncate(last.slot_start);
            if b.in_use == 0 || b.clock_hand >= b.in_use {
                b.clock_hand = 0;
            }
        }
    }

    /// Records completion of one asynchronous `CardTake` slab growth step.
    pub fn finish_resize_alloc(
        &mut self,
        plan: &mut ExpertCacheResizePlan,
        bucket: usize,
        chunk_slots: usize,
        alloc: Option<(u64, u32)>,
    ) {
        if let Some(b) = self.buckets.get_mut(bucket) {
            let want = plan.target_counts[bucket];
            if let Some((va, card_id)) = alloc {
                let start = b.slots.len();
                b.push_slab(va, card_id, start, chunk_slots);
                b.slots.resize(start + chunk_slots, CacheSlotEntry::EMPTY);
                b.in_use = want.min(b.slots.len());
                if b.in_use == 0 || b.clock_hand >= b.in_use {
                    b.clock_hand = 0;
                }
            } else {
                b.in_use = want.min(b.slots.len());
                if b.in_use == 0 || b.clock_hand >= b.in_use {
                    b.clock_hand = 0;
                }
                plan.phase = ExpertResizePhase::GrowSlabs { bucket: bucket + 1 };
            }
        }
    }

    /// Exhaustively validates all directory invariants:
    /// - `slabs.len() == slab_ranges.len()`, contiguous `0..slots.len()` coverage, `in_use <= slots.len()`,
    /// - `clock_hand < in_use` (or `0` when `in_use == 0`),
    /// - slots at `in_use..slots.len()` are empty (`layer == u8::MAX`),
    /// - exact bijection between active non-empty `slots[si]` and `slot_of[layer][eid]`,
    /// - every resident slot resolves to a valid GPU VA inside its backing slab.
    pub fn verify_invariants(&self) -> Result<(), &'static str> {
        let mut seen = [[false; MAX_CACHE_EXPERTS]; MAX_CACHE_LAYERS];
        for (bi, b) in self.buckets.iter().enumerate() {
            if b.slabs.len() != b.slab_ranges.len() {
                return Err("slab handle and range count mismatch");
            }
            if b.in_use > b.slots.len() {
                return Err("bucket in_use exceeds allocated slots");
            }
            if (b.in_use == 0 && b.clock_hand != 0) || (b.in_use > 0 && b.clock_hand >= b.in_use) {
                return Err("bucket clock_hand out of bounds");
            }
            let mut cursor = 0usize;
            for (h, r) in b.slabs.iter().zip(&b.slab_ranges) {
                if h.slot_start != r.slot_start || r.slot_start != cursor || r.slot_count == 0 {
                    return Err("slab ranges not contiguous from 0");
                }
                if r.va == 0 {
                    return Err("slab has zero VA");
                }
                cursor += r.slot_count;
            }
            if cursor != b.slots.len() {
                return Err("slab coverage does not match slots.len()");
            }
            for (si, ent) in b.slots.iter().enumerate() {
                if si >= b.in_use {
                    if ent.layer != u8::MAX {
                        return Err("evicted tail slot still marks an owning layer");
                    }
                    continue;
                }
                if ent.layer == u8::MAX {
                    continue;
                }
                let il = ent.layer as usize;
                let eid = ent.eid as usize;
                if il >= MAX_CACHE_LAYERS || eid >= MAX_CACHE_EXPERTS {
                    return Err("slot entry layer/eid out of range");
                }
                if self.layer_bucket[il] as usize != bi {
                    return Err("slot entry layer belongs to a different bucket");
                }
                if self.slot_of[il][eid] != si as i16 {
                    return Err("slot_of table disagrees with slot entry");
                }
                if seen[il][eid] {
                    return Err("duplicate slot entry for same (layer, eid)");
                }
                seen[il][eid] = true;
                let Some(va) = b.try_slot_va(si) else {
                    return Err("resident slot failed VA resolution");
                };
                if va == 0 {
                    return Err("resident slot resolved to zero VA");
                }
            }
        }
        for il in 0..MAX_CACHE_LAYERS {
            for eid in 0..MAX_CACHE_EXPERTS {
                let si = self.slot_of[il][eid];
                if si == INVALID_CACHE_SLOT {
                    if seen[il][eid] {
                        return Err("active slot missing from slot_of");
                    }
                    continue;
                }
                if !seen[il][eid] {
                    return Err("dangling slot_of pointer to evicted or freed slot");
                }
                let bi = self.layer_bucket[il];
                if bi == u8::MAX {
                    return Err("slot_of populated for CPU-only layer");
                }
                let b = &self.buckets[bi as usize];
                if (si as usize) >= b.in_use {
                    return Err("slot_of points past bucket.in_use");
                }
            }
        }
        Ok(())
    }
}

fn divide_parts_slice(budget: u64, classes: &[PartClass], out: &mut [usize]) {
    let all = |class: &PartClass| class.parts as u128 * class.part_bytes as u128;
    let total = classes.iter().map(all).sum::<u128>().max(1);
    let mut rest = budget;
    for (dst, class) in out.iter_mut().zip(classes) {
        let share = u128::from(budget) * all(class) / total;
        let count = (share / class.part_bytes.max(1) as u128).min(class.parts as u128) as usize;
        rest -= count as u64 * class.part_bytes as u64;
        *dst = count;
    }
    for (count, class) in out.iter_mut().zip(classes) {
        let more = (rest / class.part_bytes.max(1) as u64).min((class.parts - *count) as u64);
        *count += more as usize;
        rest -= more * class.part_bytes as u64;
    }
}
