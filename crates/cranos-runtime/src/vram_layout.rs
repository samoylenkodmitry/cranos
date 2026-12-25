//! Resolution-sized non-overlapping GPU VRAM layout and free-list persistent UI surface pool.
//!
//! Computes one single non-overlapping physical VRAM map from live scanout geometry BEFORE
//! GPU page tables (`PT_VRAM_BASE`) or the main GDDR6 compute/LLM arena are placed:
//!
//! ```text
//!   [0 .. gop_end)                UEFI GOP scanout (fb_off + pitch * rows, aligned up)
//!   [gop_scratch_base .. end)     Transient per-frame UI scratch (safe for reset_gop_scratch)
//!   [ui_pool_base .. end)         Persistent free-list UI textures & swapchain slots
//!   [pt_vram_base .. end)         GPU MMU page tables (32 MiB)
//!   [vram_alloc_base .. limit)    Main GDDR6 compute / LLM arena
//! ```
//!
//! Persistent window textures live strictly inside `ui_pool`, never inside `gop_scratch`,
//! and allocations are retired only after both the last GPU submission fence completes and
//! every capture reader pin on that slot is released.

use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

static NEXT_POOL_GEN: AtomicU64 = AtomicU64::new(1);

/// Default alignment granularity for top-level VRAM regions (2 MiB huge-page boundary).
pub const VRAM_REGION_ALIGN: u64 = 2 << 20;
/// Minimum GPU page-table pool size (32 MiB = 8,192 4 KiB PT pages).
pub const DEFAULT_PT_VRAM_BYTES: u64 = 32 << 20;
/// Turing pitch-linear surface row alignment (256 bytes).
pub const TURING_PITCH_ALIGN: u64 = 256;
/// Turing block-linear (`kind=0x06`, `ZF32` / `GENERIC_MEMORY`) GOB row stride alignment (64 bytes).
pub const TURING_BL_ROW_ALIGN: u64 = 64;
/// Turing block-linear GOB height alignment (8 scanlines).
pub const TURING_BL_HEIGHT_ALIGN: u32 = 8;
/// Minimum 4 KiB page alignment for block-linear / mapped VRAM slices.
pub const VRAM_PAGE_ALIGN: u64 = 4096;
/// Fallback GPU VRAM total used when a shared card's BAR0 VRAM range cannot be queried.
pub const SHARED_LLM_FALLBACK_TOTAL_MIB: u64 = 8192;
/// Minimum shared-card LLM budget floor (clamped to total card VRAM on smaller GPUs).
pub const SHARED_LLM_MIN_BUDGET_MIB: u64 = 1024;
/// VRAM reserved for `nvidia.ko`, GOP scanout, and the GPU service when zero Venus apps run.
pub const SHARED_LLM_SOLO_RESERVE_MIB: u64 = 1280;
/// VRAM reserved for `nvidia.ko` + one active Venus graphics app.
pub const SHARED_LLM_ONE_CLIENT_RESERVE_MIB: u64 = 2560;
/// VRAM reserved for `nvidia.ko` + two or more simultaneous Venus graphics apps.
pub const SHARED_LLM_MULTI_CLIENT_RESERVE_MIB: u64 = 3072;
/// Safety headroom kept free inside the shared LLM budget below the expert cache ceiling.
pub const SHARED_CACHE_HEADROOM_MIB: u64 = 256;

/// Explicit expert-cache VRAM limit (`MaxMib(0)` evicts all slots rather than meaning unlimited).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheLimit {
    /// Use all allocated expert-cache slots up to `max_slots`.
    All,
    /// Cap active expert-cache memory at most `mib` MiB (`0` evicts every cached slot).
    MaxMib(u64),
}

impl CacheLimit {
    /// Converts a config value where `0` means no manual cap (`All`) and `n > 0` means `MaxMib(n)`.
    #[inline]
    pub const fn from_config_mib(mib: u64) -> Self {
        if mib == 0 {
            Self::All
        } else {
            Self::MaxMib(mib)
        }
    }
}

/// Computes the dynamic LLM VRAM budget in MiB for the shared GPU-service compute worker.
/// Expands when zero Venus clients are open so solo 35B keeps ~1.8 GiB more expert cache, and
/// scales down smoothly as Venus clients open so apps keep dedicated GDDR6 headroom.
#[inline]
pub const fn shared_llm_budget_mib(total_vram_mib: u64, active_venus_clients: usize) -> u64 {
    let total = if total_vram_mib == 0 {
        SHARED_LLM_FALLBACK_TOTAL_MIB
    } else {
        total_vram_mib
    };
    let reserve = match active_venus_clients {
        0 => SHARED_LLM_SOLO_RESERVE_MIB,
        1 => SHARED_LLM_ONE_CLIENT_RESERVE_MIB,
        _ => SHARED_LLM_MULTI_CLIENT_RESERVE_MIB,
    };
    let floor = if total < SHARED_LLM_MIN_BUDGET_MIB {
        total
    } else {
        SHARED_LLM_MIN_BUDGET_MIB
    };
    let avail = total.saturating_sub(reserve);
    if avail < floor { floor } else { avail }
}

/// Computes the shared-card expert-cache cap in MiB from the live GPU VRAM total, active Venus
/// client count, fixed model VRAM (`base_vram_mib`), headroom, and optional stricter manual cap.
#[inline]
pub const fn shared_cache_limit_mib(
    total_vram_mib: u64,
    active_venus_clients: usize,
    base_vram_mib: u64,
    headroom_mib: u64,
    manual_cap_mib: Option<u64>,
) -> u64 {
    let budget = shared_llm_budget_mib(total_vram_mib, active_venus_clients);
    let dynamic_mib = budget.saturating_sub(base_vram_mib.saturating_add(headroom_mib));
    match manual_cap_mib {
        Some(cap) if cap < dynamic_mib => cap,
        _ => dynamic_mib,
    }
}

/// Contiguous VRAM slab backing `slot_start..slot_start + slot_count` of an expert cache bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabRange {
    pub va: u64,
    pub slot_start: usize,
    pub slot_count: usize,
}

/// Resolves the GPU virtual address of `slot_index` across variable-sized slabs so growing or
/// shrinking partial 256 MiB slabs can never address past the end of an earlier slab.
#[inline]
pub fn resolve_slab_slot_va(slabs: &[SlabRange], stride: usize, slot_index: usize) -> Option<u64> {
    if let [only] = slabs {
        return (slot_index >= only.slot_start
            && slot_index < only.slot_start.saturating_add(only.slot_count))
        .then(|| only.va + ((slot_index - only.slot_start) as u64) * (stride as u64));
    }
    for slab in slabs {
        let end = slab.slot_start.saturating_add(slab.slot_count);
        if slot_index >= slab.slot_start && slot_index < end {
            return Some(slab.va + ((slot_index - slab.slot_start) as u64) * (stride as u64));
        }
    }
    None
}

/// Overflow-safe power-of-two upward alignment.
#[inline]
pub const fn align_up_checked(value: u64, align: u64) -> Option<u64> {
    if align == 0 || (align & (align - 1)) != 0 {
        return None;
    }
    let mask = align - 1;
    let bumped = match value.checked_add(mask) {
        Some(v) => v,
        None => return None,
    };
    Some(bumped & !mask)
}

/// Exact byte budget of one 2D GPU texture including Turing pitch alignment and optional
/// secondary block-linear (`kind = 0x06`) backing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureFootprint {
    pub width: u32,
    pub height: u32,
    pub bpp: u32,
    pub pitch_bytes: u64,
    pub pitch_size: u64,
    pub bl_row_stride: u64,
    pub bl_padded_height: u32,
    pub bl_size: u64,
    pub total_bytes: u64,
}

impl TextureFootprint {
    /// Computes the exact aligned VRAM footprint for a 2D texture.
    /// Returns `None` on zero dimensions or integer overflow.
    pub const fn compute(
        width: u32,
        height: u32,
        bpp: u32,
        include_block_linear: bool,
    ) -> Option<Self> {
        if width == 0 || height == 0 || bpp == 0 {
            return None;
        }
        let raw_row = match (width as u64).checked_mul(bpp as u64) {
            Some(v) => v,
            None => return None,
        };
        let pitch_bytes = match align_up_checked(raw_row, TURING_PITCH_ALIGN) {
            Some(v) => v,
            None => return None,
        };
        let pitch_raw = match pitch_bytes.checked_mul(height as u64) {
            Some(v) => v,
            None => return None,
        };
        let pitch_size = match align_up_checked(pitch_raw, VRAM_PAGE_ALIGN) {
            Some(v) => v,
            None => return None,
        };
        let (bl_row_stride, bl_padded_height, bl_size) = if include_block_linear {
            let bl_row = match align_up_checked(raw_row, TURING_BL_ROW_ALIGN) {
                Some(v) => v,
                None => return None,
            };
            let padded_h = match height.checked_add(TURING_BL_HEIGHT_ALIGN - 1) {
                Some(v) => v & !(TURING_BL_HEIGHT_ALIGN - 1),
                None => return None,
            };
            let bl_raw = match bl_row.checked_mul(padded_h as u64) {
                Some(v) => v,
                None => return None,
            };
            let bl_aligned = match align_up_checked(bl_raw, VRAM_PAGE_ALIGN) {
                Some(v) => v,
                None => return None,
            };
            (bl_row, padded_h, bl_aligned)
        } else {
            (0, 0, 0)
        };
        let total_bytes = match pitch_size.checked_add(bl_size) {
            Some(v) => v,
            None => return None,
        };
        Some(Self {
            width,
            height,
            bpp,
            pitch_bytes,
            pitch_size,
            bl_row_stride,
            bl_padded_height,
            bl_size,
            total_bytes,
        })
    }
}

/// Parts of one size that share the memory of the card, for example the experts of some layers of a model.
#[derive(Clone, Copy, Debug)]
pub struct PartClass {
    pub parts: usize,
    pub part_bytes: usize,
}

/// Divides `budget` bytes between the classes and returns the number of parts for each one. A class gets the
/// share that it has in the memory for all parts. The first classes get the rest.
pub fn divide_parts(budget: u64, classes: &[PartClass]) -> Vec<usize> {
    let all = |class: &PartClass| class.parts as u128 * class.part_bytes as u128;
    let total = classes.iter().map(all).sum::<u128>().max(1);
    let mut rest = budget;
    let mut counts: Vec<usize> = classes
        .iter()
        .map(|class| {
            let share = u128::from(budget) * all(class) / total;
            let count = (share / class.part_bytes.max(1) as u128).min(class.parts as u128) as usize;
            rest -= count as u64 * class.part_bytes as u64;
            count
        })
        .collect();
    for (count, class) in counts.iter_mut().zip(classes) {
        let more = (rest / class.part_bytes.max(1) as u64).min((class.parts - *count) as u64);
        *count += more as usize;
        rest -= more * class.part_bytes as u64;
    }
    counts
}

/// Errors returned when computing a [`VramLayout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramLayoutError {
    InvalidGeometry,
    Overflow,
    InsufficientVram,
}

/// Live display geometry and policy inputs used to compute one non-overlapping [`VramLayout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramLayoutRequest {
    /// Physical offset of UEFI GOP scanout inside BAR1 VRAM (may be non-zero, e.g. 4 KiB).
    pub fb_off: u64,
    /// Scanout pitch in bytes (`stride_px * bpp`).
    pub pitch_bytes: u64,
    /// Scanout height in rows.
    pub scanout_rows: u64,
    /// Total usable GPU VRAM ceiling (e.g. `8,000 MiB` on RTX 2070 Mobile).
    pub total_vram_bytes: u64,
    /// Page-table reservation size (`DEFAULT_PT_VRAM_BYTES` = 32 MiB).
    pub pt_bytes: u64,
    /// Minimum persistent UI surface + swapchain pool size (auto-expanded to fit swapchain).
    pub min_ui_pool_bytes: u64,
    /// Number of full-frame swapchain buffers budgeted in `ui_pool` (3 supports capture pinning).
    pub swap_slots: u32,
    /// Whether each swapchain buffer also budgets a Turing block-linear (`kind=0x06`) backing.
    pub swap_include_block_linear: bool,
}

/// Non-overlapping physical VRAM partition computed once at GPU attach / mode validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramLayout {
    pub fb_off: u64,
    pub fb_bytes: u64,
    pub gop_end: u64,
    pub gop_scratch_base: u64,
    pub gop_scratch_end: u64,
    pub ui_pool_base: u64,
    pub ui_pool_end: u64,
    pub pt_vram_base: u64,
    pub pt_vram_limit: u64,
    pub vram_alloc_base: u64,
    pub vram_alloc_limit: u64,
}

impl VramLayout {
    /// Computes a strictly ordered, aligned, non-overlapping VRAM layout.
    /// Guarantees every region boundary is aligned to [`VRAM_REGION_ALIGN`] even when
    /// `fb_off` is page-aligned (e.g. `4 KiB`).
    pub fn compute(req: VramLayoutRequest) -> Result<Self, VramLayoutError> {
        if req.pitch_bytes == 0
            || req.scanout_rows == 0
            || req.pt_bytes == 0
            || req.swap_slots == 0
            || (req.fb_off & (VRAM_PAGE_ALIGN - 1)) != 0
        {
            return Err(VramLayoutError::InvalidGeometry);
        }
        let fb_bytes = req
            .pitch_bytes
            .checked_mul(req.scanout_rows)
            .ok_or(VramLayoutError::Overflow)?;
        let fb_raw_end = req
            .fb_off
            .checked_add(fb_bytes)
            .ok_or(VramLayoutError::Overflow)?;
        let gop_end =
            align_up_checked(fb_raw_end, VRAM_REGION_ALIGN).ok_or(VramLayoutError::Overflow)?;

        // Transient per-frame scratch (blur/staging) sized to at least one full scanout frame
        // and aligned to 2 MiB, strictly disjoint from persistent UI window textures.
        let scratch_need = align_up_checked(fb_bytes.max(8 << 20), VRAM_REGION_ALIGN)
            .ok_or(VramLayoutError::Overflow)?;
        let gop_scratch_base = gop_end;
        let gop_scratch_end = gop_scratch_base
            .checked_add(scratch_need)
            .ok_or(VramLayoutError::Overflow)?;

        // Persistent UI surface pool: must at minimum fit `swap_slots` full-screen swap targets
        // (including optional block-linear backing) plus room for retained window textures.
        let scanout_w_est = (req.pitch_bytes / 4).max(1);
        let scanout_w_u32 = u32::try_from(scanout_w_est).map_err(|_| VramLayoutError::Overflow)?;
        let scanout_h_u32 =
            u32::try_from(req.scanout_rows).map_err(|_| VramLayoutError::Overflow)?;
        let one_swap = TextureFootprint::compute(
            scanout_w_u32,
            scanout_h_u32,
            4,
            req.swap_include_block_linear,
        )
        .ok_or(VramLayoutError::Overflow)?;
        let swap_total = one_swap
            .total_bytes
            .checked_mul(req.swap_slots as u64)
            .ok_or(VramLayoutError::Overflow)?;
        // Reserve at least 2x full-screen extra headroom for retained native/guest window textures.
        let win_headroom = one_swap
            .total_bytes
            .checked_mul(2)
            .ok_or(VramLayoutError::Overflow)?;
        let ui_min_required = swap_total
            .checked_add(win_headroom)
            .ok_or(VramLayoutError::Overflow)?;
        let ui_pool_bytes = align_up_checked(
            req.min_ui_pool_bytes.max(ui_min_required),
            VRAM_REGION_ALIGN,
        )
        .ok_or(VramLayoutError::Overflow)?;
        let ui_pool_base = gop_scratch_end;
        let ui_pool_end = ui_pool_base
            .checked_add(ui_pool_bytes)
            .ok_or(VramLayoutError::Overflow)?;

        let pt_bytes =
            align_up_checked(req.pt_bytes, VRAM_REGION_ALIGN).ok_or(VramLayoutError::Overflow)?;
        let pt_vram_base = ui_pool_end;
        let pt_vram_limit = pt_vram_base
            .checked_add(pt_bytes)
            .ok_or(VramLayoutError::Overflow)?;

        let vram_alloc_base = pt_vram_limit;
        let vram_alloc_limit = req.total_vram_bytes;
        if vram_alloc_base >= vram_alloc_limit {
            return Err(VramLayoutError::InsufficientVram);
        }

        Ok(Self {
            fb_off: req.fb_off,
            fb_bytes,
            gop_end,
            gop_scratch_base,
            gop_scratch_end,
            ui_pool_base,
            ui_pool_end,
            pt_vram_base,
            pt_vram_limit,
            vram_alloc_base,
            vram_alloc_limit,
        })
    }

    /// Returns `true` if physical range `[phys .. phys + size)` is page-aligned and lies
    /// strictly inside the fixed GOP + transient scratch + UI pool reservation below page tables.
    pub fn covers_fixed_ui_range(&self, phys: u64, size: u64) -> bool {
        if size == 0 || (phys & (VRAM_PAGE_ALIGN - 1)) != 0 {
            return false;
        }
        let Some(end) = phys.checked_add(size) else {
            return false;
        };
        end <= self.pt_vram_base
    }

    /// Size of the transient per-frame GOP scratch region in bytes.
    pub const fn gop_scratch_bytes(&self) -> u64 {
        self.gop_scratch_end - self.gop_scratch_base
    }

    /// Size of the persistent UI surface & swapchain pool in bytes.
    pub const fn ui_pool_bytes(&self) -> u64 {
        self.ui_pool_end - self.ui_pool_base
    }

    /// Size of the main compute/LLM VRAM arena in bytes.
    pub const fn arena_bytes(&self) -> u64 {
        self.vram_alloc_limit - self.vram_alloc_base
    }
}

/// Generation-tagged handle uniquely identifying one [`UiVramPool`] allocation across GPU
/// detach/reattach cycles (so a late `Drop` from an older pool generation can never free or
/// retire an allocation belonging to a freshly created pool).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramAllocHandle {
    pub pool_gen: u64,
    pub id: u64,
}

/// Opaque handle to one persistent UI VRAM allocation inside [`UiVramPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramAllocation {
    pub id: u64,
    pub pool_gen: u64,
    pub phys_offset: u64,
    pub size: u64,
    pub backing_gen: u64,
}

impl VramAllocation {
    pub const fn handle(self) -> VramAllocHandle {
        VramAllocHandle {
            pool_gen: self.pool_gen,
            id: self.id,
        }
    }
}

/// Allocation errors returned by [`UiVramPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramAllocError {
    InvalidRequest,
    OutOfSpace,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FreeSpan {
    start: u64,
    size: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RetiredSpan {
    alloc: VramAllocation,
    retire_after_gpu_fence: u64,
    pinned_slot: Option<usize>,
}

/// Coalescing free-list VRAM allocator for persistent UI swapchain targets and window textures.
///
/// Guarantees:
/// - Atomic failure: failed allocations leave all active allocations and prior mode intact.
/// - Deferred release: retired allocations stay reserved until BOTH `gpu_completed_fence >=
///   retire_after_gpu_fence` AND any pinned capture slot has `pin_count == 0`.
/// - Zero leak across repeated resize/close cycles: adjacent free spans coalesce immediately.
pub struct UiVramPool {
    generation: u64,
    base: u64,
    capacity: u64,
    next_id: u64,
    free: Vec<FreeSpan>,
    live: Vec<VramAllocation>,
    retired: Vec<RetiredSpan>,
}

impl UiVramPool {
    pub fn new(base: u64, capacity: u64) -> Self {
        let mut free = Vec::new();
        if capacity > 0 {
            free.push(FreeSpan {
                start: base,
                size: capacity,
            });
        }
        Self {
            generation: NEXT_POOL_GEN.fetch_add(1, Ordering::Relaxed),
            base,
            capacity,
            next_id: 1,
            free,
            live: Vec::new(),
            retired: Vec::new(),
        }
    }

    pub const fn generation(&self) -> u64 {
        self.generation
    }

    pub const fn base(&self) -> u64 {
        self.base
    }

    pub const fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Atomically reserves an aligned persistent VRAM slice.
    /// On failure, zero existing allocations or free spans are modified.
    pub fn alloc(
        &mut self,
        size: u64,
        align: u64,
        backing_gen: u64,
    ) -> Result<VramAllocation, VramAllocError> {
        let align = align.max(VRAM_PAGE_ALIGN);
        if size == 0 || (align & (align - 1)) != 0 {
            return Err(VramAllocError::InvalidRequest);
        }
        let need = align_up_checked(size, VRAM_PAGE_ALIGN).ok_or(VramAllocError::InvalidRequest)?;

        // First-fit scan over address-sorted coalesced free spans.
        for idx in 0..self.free.len() {
            let span = self.free[idx];
            let span_end = span.start.saturating_add(span.size);
            let Some(aligned_start) = align_up_checked(span.start, align) else {
                continue;
            };
            let Some(alloc_end) = aligned_start.checked_add(need) else {
                continue;
            };
            if alloc_end <= span_end {
                let prefix = aligned_start - span.start;
                let suffix = span_end - alloc_end;
                self.free.remove(idx);
                let mut insert_at = idx;
                if prefix > 0 {
                    self.free.insert(
                        insert_at,
                        FreeSpan {
                            start: span.start,
                            size: prefix,
                        },
                    );
                    insert_at += 1;
                }
                if suffix > 0 {
                    self.free.insert(
                        insert_at,
                        FreeSpan {
                            start: alloc_end,
                            size: suffix,
                        },
                    );
                }
                let alloc = VramAllocation {
                    id: self.next_id,
                    pool_gen: self.generation,
                    phys_offset: aligned_start,
                    size: need,
                    backing_gen,
                };
                self.next_id = self.next_id.wrapping_add(1).max(1);
                self.live.push(alloc);
                return Ok(alloc);
            }
        }
        Err(VramAllocError::OutOfSpace)
    }

    /// Atomically allocates a full multi-slice bundle (e.g. a new display mode's swapchain or
    /// pitch + block-linear texture pair). If any slice fails, every earlier slice in this call
    /// is rolled back immediately so the active display mode/surface stays intact.
    pub fn alloc_bundle(
        &mut self,
        requests: &[(u64, u64)],
        backing_gen: u64,
    ) -> Result<Vec<VramAllocation>, VramAllocError> {
        let mut acquired = Vec::with_capacity(requests.len());
        for &(size, align) in requests {
            match self.alloc(size, align, backing_gen) {
                Ok(a) => acquired.push(a),
                Err(e) => {
                    for rollback in acquired.drain(..) {
                        self.free_immediate(rollback.id);
                    }
                    return Err(e);
                }
            }
        }
        Ok(acquired)
    }

    /// Moves a live allocation into the deferred retirement queue.
    /// It will not be returned to the free list until `reclaim` observes both
    /// `gpu_completed_fence >= retire_after_gpu_fence` and zero capture pins on `pinned_slot`.
    pub fn retire(
        &mut self,
        alloc_id: u64,
        retire_after_gpu_fence: u64,
        pinned_slot: Option<usize>,
    ) -> bool {
        let Some(pos) = self.live.iter().position(|a| a.id == alloc_id) else {
            return false;
        };
        let alloc = self.live.swap_remove(pos);
        self.retired.push(RetiredSpan {
            alloc,
            retire_after_gpu_fence,
            pinned_slot,
        });
        true
    }

    /// Moves a live allocation into the deferred retirement queue after verifying its pool
    /// generation (protecting against late drops from an older pool after detach/reattach).
    pub fn retire_handle(
        &mut self,
        handle: VramAllocHandle,
        retire_after_gpu_fence: u64,
        pinned_slot: Option<usize>,
    ) -> bool {
        if handle.pool_gen != self.generation || handle.id == 0 {
            return false;
        }
        self.retire(handle.id, retire_after_gpu_fence, pinned_slot)
    }

    /// Immediately rolls back a single unsubmitted live allocation (e.g. after a GPU page-table
    /// mapping failure) WITHOUT touching or reclaiming any unrelated retired spans waiting on
    /// in-flight GPU fences or capture pins.
    pub fn cancel_unsubmitted(&mut self, alloc_id: u64) -> bool {
        let Some(pos) = self.live.iter().position(|a| a.id == alloc_id) else {
            return false;
        };
        let alloc = self.live.swap_remove(pos);
        self.return_span(alloc.phys_offset, alloc.size);
        true
    }

    /// Immediately frees ONE completed live allocation identified by its generation-tagged
    /// [`VramAllocHandle`] (e.g. a synchronously-idle `wgpu` buffer/texture destructor) WITHOUT
    /// touching or reclaiming any unrelated retired spans in the shared pool, and rejecting
    /// stale handles from older pool generations after GPU detach/reattach.
    pub fn free_live_handle(&mut self, handle: VramAllocHandle) -> bool {
        if handle.pool_gen != self.generation || handle.id == 0 {
            return false;
        }
        self.cancel_unsubmitted(handle.id)
    }

    /// Reclaims every retired allocation whose GPU fence has completed and whose optional
    /// capture slot has zero active readers, coalescing adjacent free spans.
    ///
    /// Fail-closed: if `pinned_slot` is out of bounds for `slot_capture_pins`, the span
    /// remains retired rather than treating a missing slot entry as unpinned.
    pub fn reclaim(&mut self, gpu_completed_fence: u64, slot_capture_pins: &[u32]) -> usize {
        let mut reclaimed = 0usize;
        let mut i = 0;
        while i < self.retired.len() {
            let r = self.retired[i];
            let fence_done = gpu_completed_fence >= r.retire_after_gpu_fence;
            let unpinned = match r.pinned_slot {
                Some(slot) => slot_capture_pins.get(slot).is_some_and(|&pins| pins == 0),
                None => true,
            };
            if fence_done && unpinned {
                let removed = self.retired.swap_remove(i);
                self.return_span(removed.alloc.phys_offset, removed.alloc.size);
                reclaimed += 1;
            } else {
                i += 1;
            }
        }
        reclaimed
    }

    /// Clamps any retired spans waiting on an aborted (never-queued) GPU fence down to
    /// `fallback_fence` so cancelled frames never wedge VRAM reclamation.
    pub fn clamp_aborted_fence(&mut self, aborted_fence: u64, fallback_fence: u64) {
        for r in &mut self.retired {
            if r.retire_after_gpu_fence == aborted_fence {
                r.retire_after_gpu_fence = fallback_fence;
            }
        }
    }

    fn free_immediate(&mut self, alloc_id: u64) {
        if let Some(pos) = self.live.iter().position(|a| a.id == alloc_id) {
            let alloc = self.live.swap_remove(pos);
            self.return_span(alloc.phys_offset, alloc.size);
        }
    }

    fn return_span(&mut self, start: u64, size: u64) {
        if size == 0 {
            return;
        }
        let pos = self.free.partition_point(|s| s.start < start);
        self.free.insert(pos, FreeSpan { start, size });
        // Coalesce with next neighbor if contiguous.
        if pos + 1 < self.free.len()
            && self.free[pos].start + self.free[pos].size == self.free[pos + 1].start
        {
            self.free[pos].size += self.free[pos + 1].size;
            self.free.remove(pos + 1);
        }
        // Coalesce with previous neighbor if contiguous.
        if pos > 0 && self.free[pos - 1].start + self.free[pos - 1].size == self.free[pos].start {
            self.free[pos - 1].size += self.free[pos].size;
            self.free.remove(pos);
        }
    }

    pub fn live_bytes(&self) -> u64 {
        self.live.iter().map(|a| a.size).sum()
    }

    pub fn pending_retire_bytes(&self) -> u64 {
        self.retired.iter().map(|r| r.alloc.size).sum()
    }

    pub fn free_bytes(&self) -> u64 {
        self.free.iter().map(|s| s.size).sum()
    }

    pub fn live_count(&self) -> usize {
        self.live.len()
    }

    pub fn pending_retire_count(&self) -> usize {
        self.retired.len()
    }

    pub fn free_fragment_count(&self) -> usize {
        self.free.len()
    }
}
