use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    write_vram_bundle_alloc_err_into, write_vram_persistent_alloc_err_into,
};
use cranos_runtime::vram_layout::{UiVramPool, VramAllocHandle, VramAllocation};

use crate::nvgpu_exec;

use super::state::{GOP_BUMP_OFF, PERSISTENT_POOL, PersistentPoolState, UiVramSlice};

/// Initializes the persistent coalescing free-list [`UiVramPool`] over `[base_phys .. base_phys + capacity)`.
pub fn init_persistent_ui_pool(base_phys: u64, base_va: u64, capacity: u64) {
    let mut g = PERSISTENT_POOL.lock();
    if base_va != 0 && capacity > 0 {
        *g = Some(PersistentPoolState {
            base_phys,
            base_va,
            pool: UiVramPool::new(base_phys, capacity),
        });
    } else {
        *g = None;
    }
}

/// Tears down the persistent UI surface pool on GPU detach.
pub fn reset_persistent_ui_pool() {
    *PERSISTENT_POOL.lock() = None;
}

/// Resets ONLY the transient GOP scratch bump allocator (`[gop_scratch_base .. gop_scratch_end)`).
/// Persistent window textures & swapchain buffers in [`PERSISTENT_POOL`] are never touched.
#[allow(dead_code)]
pub fn reset_gop_scratch() {
    GOP_BUMP_OFF.store(0, Ordering::Release);
}

fn map_persistent_alloc(
    base_phys: u64,
    base_va: u64,
    alloc: VramAllocation,
    kind: u8,
    zero: bool,
) -> Result<UiVramSlice, String> {
    let gpu_va = if kind == 0 {
        base_va + (alloc.phys_offset - base_phys)
    } else {
        nvgpu_exec::with_compute(|st| {
            let va = st.map_vram_fixed_kind(alloc.phys_offset, alloc.size, kind)?;
            st.flush_tlb();
            Ok(va)
        })?
    };
    if zero && nvgpu_exec::is_compute_ready() {
        let _ = nvgpu_exec::with_compute(|st| {
            if st.is_copy_idle() {
                st.zero_vram_range(gpu_va, alloc.size as usize)?;
            }
            Ok(())
        });
    }
    Ok(UiVramSlice {
        gpu_va,
        size: alloc.size,
        from_gop_reserve: true,
        pool_alloc_id: alloc.id,
        pool_gen: alloc.pool_gen,
    })
}

/// Allocates a persistent free-list slice inside `layout.ui_pool` (strictly disjoint from
/// transient `gop_scratch`, never cleared by `reset_gop_scratch()`).
/// Atomic on failure: leaves all live allocations intact.
pub fn alloc_persistent_ui(
    size: u64,
    align: u64,
    kind: u8,
    zero: bool,
    backing_gen: u64,
) -> Result<UiVramSlice, String> {
    let (base_phys, base_va, alloc) = {
        let mut g = PERSISTENT_POOL.lock();
        let st = g
            .as_mut()
            .ok_or_else(|| String::from("persistent UI VRAM pool not initialized"))?;
        let alloc = st.pool.alloc(size, align, backing_gen).map_err(|e| {
            let mut msg = String::with_capacity(64);
            write_vram_persistent_alloc_err_into(&mut msg, size, e);
            msg
        })?;
        (st.base_phys, st.base_va, alloc)
    };
    match map_persistent_alloc(base_phys, base_va, alloc, kind, zero) {
        Ok(slice) => Ok(slice),
        Err(e) => {
            // Roll back ONLY this unsubmitted allocation — never touch unrelated retired spans!
            let mut g = PERSISTENT_POOL.lock();
            if let Some(st) = g.as_mut() {
                let _ = st.pool.cancel_unsubmitted(alloc.id);
            }
            Err(e)
        }
    }
}

/// Atomically allocates a fixed-size multi-slice persistent bundle directly onto the stack
/// without allocating a return `Vec<UiVramSlice>`.
pub fn alloc_persistent_ui_bundle_fixed<const N: usize>(
    requests: &[(u64, u64); N],
    zero: bool,
    backing_gen: u64,
) -> Result<[UiVramSlice; N], String> {
    let (base_phys, base_va, allocs) = {
        let mut g = PERSISTENT_POOL.lock();
        let st = g
            .as_mut()
            .ok_or_else(|| String::from("persistent UI VRAM pool not initialized"))?;
        let allocs = st.pool.alloc_bundle(requests, backing_gen).map_err(|e| {
            let mut msg = String::with_capacity(48);
            write_vram_bundle_alloc_err_into(&mut msg, e);
            msg
        })?;
        (st.base_phys, st.base_va, allocs)
    };
    let mut slices = [UiVramSlice {
        gpu_va: 0,
        size: 0,
        from_gop_reserve: true,
        pool_alloc_id: 0,
        pool_gen: 0,
    }; N];
    if allocs.len() != N {
        let mut g = PERSISTENT_POOL.lock();
        if let Some(st) = g.as_mut() {
            for a in &allocs {
                let _ = st.pool.cancel_unsubmitted(a.id);
            }
        }
        return Err(String::from("persistent UI VRAM bundle length mismatch"));
    }
    for (slot, alloc) in slices.iter_mut().zip(allocs.iter().copied()) {
        match map_persistent_alloc(base_phys, base_va, alloc, 0, zero) {
            Ok(slice) => *slot = slice,
            Err(e) => {
                let mut g = PERSISTENT_POOL.lock();
                if let Some(st) = g.as_mut() {
                    for a in &allocs {
                        let _ = st.pool.cancel_unsubmitted(a.id);
                    }
                }
                return Err(e);
            }
        }
    }
    Ok(slices)
}

// Atomically allocates a dynamic-length multi-slice persistent bundle; rolls back every earlier
// slice if any allocation or mapping step fails.
#[allow(dead_code)]
pub(super) fn alloc_persistent_ui_bundle(
    requests: &[(u64, u64)],
    zero: bool,
    backing_gen: u64,
) -> Result<Vec<UiVramSlice>, String> {
    let (base_phys, base_va, allocs) = {
        let mut g = PERSISTENT_POOL.lock();
        let st = g
            .as_mut()
            .ok_or_else(|| String::from("persistent UI VRAM pool not initialized"))?;
        let allocs = st.pool.alloc_bundle(requests, backing_gen).map_err(|e| {
            let mut msg = String::with_capacity(48);
            write_vram_bundle_alloc_err_into(&mut msg, e);
            msg
        })?;
        (st.base_phys, st.base_va, allocs)
    };
    let mut slices = Vec::with_capacity(allocs.len());
    for alloc in allocs.iter().copied() {
        match map_persistent_alloc(base_phys, base_va, alloc, 0, zero) {
            Ok(slice) => slices.push(slice),
            Err(e) => {
                // Roll back ONLY this unsubmitted bundle without disturbing unrelated retirements.
                let mut g = PERSISTENT_POOL.lock();
                if let Some(st) = g.as_mut() {
                    for a in &allocs {
                        let _ = st.pool.cancel_unsubmitted(a.id);
                    }
                }
                return Err(e);
            }
        }
    }
    Ok(slices)
}

/// Defers retirement of a persistent UI VRAM slice until BOTH `gpu_completed_fence >=
/// retire_after_gpu_fence` AND any pinned capture slot has an explicit `0` pin count.
/// Silently ignores stale slices from an older pool generation after GPU detach/reattach.
pub fn retire_persistent_ui(
    slice: UiVramSlice,
    retire_after_gpu_fence: u64,
    pinned_slot: Option<usize>,
) -> bool {
    if slice.pool_alloc_id == 0 || slice.pool_gen == 0 {
        return false;
    }
    let handle = VramAllocHandle {
        pool_gen: slice.pool_gen,
        id: slice.pool_alloc_id,
    };
    let mut g = PERSISTENT_POOL.lock();
    g.as_mut().is_some_and(|st| {
        st.pool
            .retire_handle(handle, retire_after_gpu_fence, pinned_slot)
    })
}

/// Immediately frees ONE completed or unsubmitted persistent UI VRAM slice (e.g. a dropped
/// `wgpu` buffer/texture or rolled-back pre-allocation) WITHOUT touching or reclaiming any
/// unrelated retired spans in the shared pool, and ignoring stale handles from older pools.
pub fn free_persistent_ui_slice(slice: UiVramSlice) -> bool {
    if slice.pool_alloc_id == 0 || slice.pool_gen == 0 {
        return false;
    }
    let handle = VramAllocHandle {
        pool_gen: slice.pool_gen,
        id: slice.pool_alloc_id,
    };
    let mut g = PERSISTENT_POOL.lock();
    g.as_mut()
        .is_some_and(|st| st.pool.free_live_handle(handle))
}

/// Reclaims all retired persistent UI VRAM slices whose GPU fence completed and whose capture
/// slot is unpinned, coalescing adjacent free spans.
pub fn reclaim_persistent_ui(gpu_completed_fence: u64, slot_capture_pins: &[u32]) -> usize {
    let mut g = PERSISTENT_POOL.lock();
    g.as_mut().map_or(0, |st| {
        st.pool.reclaim(gpu_completed_fence, slot_capture_pins)
    })
}

/// Clamps retired persistent spans waiting on an aborted (never-queued) GPU fence down to
/// `fallback_fence`.
#[allow(dead_code)]
pub fn clamp_aborted_ui_fence(aborted_fence: u64, fallback_fence: u64) {
    let mut g = PERSISTENT_POOL.lock();
    if let Some(st) = g.as_mut() {
        st.pool.clamp_aborted_fence(aborted_fence, fallback_fence);
    }
}

/// Returns `(capacity_bytes, live_bytes, pending_retire_bytes, free_bytes, fragments)` for the
/// persistent UI VRAM pool.
pub fn persistent_pool_stats() -> (u64, u64, u64, u64, usize) {
    let g = PERSISTENT_POOL.lock();
    g.as_ref().map_or((0, 0, 0, 0, 0), |st| {
        (
            st.pool.capacity(),
            st.pool.live_bytes(),
            st.pool.pending_retire_bytes(),
            st.pool.free_bytes(),
            st.pool.free_fragment_count(),
        )
    })
}
