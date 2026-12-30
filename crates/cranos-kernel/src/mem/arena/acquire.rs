use core::sync::atomic::Ordering;

use cranos_runtime::frame_pool::{FRAME_2M, FramePool};

use super::super::guests::guest_ram;
use super::state::{
    MODEL_ARENA_BASE, MODEL_ARENA_CAP, MODEL_ARENA_HELD_UNQUARANTINED, MODEL_ARENA_RELEASE_PENDING,
    MODEL_ARENA_USED, MODEL_WEIGHTS_BASE, MODEL_WEIGHTS_BYTES,
};
use super::window::model_arena_cap_range;
use crate::memory_check;

/// Reserves the reclaimable 2 MiB-aligned physical Model Arena for loading a `.gguf` file.
///
/// Rounds the reservation up to a 2 MiB boundary and zeroes the trailing padding so an IOMMU
/// [`cranos_runtime::iommu_domain::ReadWindow`] over weights covers strictly this model and
/// never shares a 2 MiB page with dense KV or stale bytes from earlier sessions.
pub fn acquire_model_arena(size_bytes: usize) -> Result<u64, &'static str> {
    if MODEL_ARENA_HELD_UNQUARANTINED.load(Ordering::Acquire) {
        return Err("model arena held after failed ReadWindow quarantine; reboot required");
    }
    if MODEL_ARENA_RELEASE_PENDING.load(Ordering::Acquire) {
        return Err("previous model arena release still draining on GPU");
    }
    let base = MODEL_ARENA_BASE.load(Ordering::Acquire);
    let cap = MODEL_ARENA_CAP.load(Ordering::Acquire);
    if base == 0 || cap == 0 {
        return Err("no model arena reserved (insufficient RAM)");
    }
    let aligned_bytes = size_bytes
        .max(1)
        .checked_next_multiple_of(FRAME_2M)
        .ok_or("model size exceeds address space")?;
    let mut guests = guest_ram();
    if let Some(pool) = guests.as_mut()
        && MODEL_ARENA_USED.load(Ordering::Acquire) == 0
    {
        pool.place_models();
    }
    let limit = guests.as_ref().map_or(cap, FramePool::model_limit_bytes);
    if aligned_bytes > limit {
        return Err("model exceeds available physical RAM arena");
    }
    let start = base + guests.as_ref().map_or(0, FramePool::model_offset) as u64;
    if let Some(pool) = guests.as_mut() {
        pool.mark_dirty_range(start, aligned_bytes);
    }
    memory_check::take_back(start, start + aligned_bytes as u64);
    if aligned_bytes > size_bytes {
        // SAFETY: `[start + size_bytes, start + aligned_bytes)` is identity-mapped physical RAM
        // exclusively owned by the model reservation just validated against `FramePool`.
        unsafe {
            core::ptr::write_bytes(
                (start as usize + size_bytes) as *mut u8,
                0,
                aligned_bytes - size_bytes,
            );
        }
    }
    MODEL_WEIGHTS_BASE.store(start, Ordering::Release);
    MODEL_WEIGHTS_BYTES.store(aligned_bytes, Ordering::Release);
    MODEL_ARENA_USED.store(aligned_bytes, Ordering::Release);
    Ok(start)
}

/// Reserves dense KV storage inside the model arena without zeroing it so callers can zero
/// large KV buffers incrementally off Core 0.
///
/// # Safety
/// The BSP must serialize this reservation with model and VM creation. The caller must zero the
/// returned slice before reading it and drop all references before releasing the model arena.
pub unsafe fn reserve_dense_kv_unzeroed(
    elements: usize,
) -> Result<&'static mut [u16], &'static str> {
    let mut guests = guest_ram();
    let (base, capacity) = model_arena_cap_range();
    let offset = guests.as_ref().map_or(0, FramePool::model_offset);
    let (base, capacity) = (base + offset as u64, capacity - offset);
    let used = MODEL_ARENA_USED.load(Ordering::Acquire);
    let limit = guests
        .as_ref()
        .map_or(capacity, FramePool::model_limit_bytes);
    let vm = capacity.saturating_sub(limit);
    let range = cranos_runtime::dense_kv_range(used, elements, capacity, vm)
        .ok_or("insufficient model arena for dense KV cache")?;
    if let Some(pool) = guests.as_mut() {
        pool.mark_dirty_range(base + range.start as u64, range.end - range.start);
    }
    memory_check::take_back(base + range.start as u64, base + range.end as u64);
    MODEL_ARENA_USED.store(range.end, Ordering::Release);
    drop(guests);
    let ptr = (base as usize + range.start) as *mut u16;
    unsafe { Ok(core::slice::from_raw_parts_mut(ptr, elements)) }
}

/// Append dense KV storage to the session's reservation. Firmware-preloaded
/// weights live outside this arena, so they start with zero bytes reserved.
///
/// # Safety
/// The BSP must serialize this reservation with model and VM creation. Drop
/// the session and all references before releasing or reusing the model arena.
pub unsafe fn reserve_dense_kv(elements: usize) -> Result<&'static mut [u16], &'static str> {
    let slice = unsafe { reserve_dense_kv_unzeroed(elements)? };
    unsafe {
        core::ptr::write_bytes(slice.as_mut_ptr(), 0, elements);
    }
    Ok(slice)
}
