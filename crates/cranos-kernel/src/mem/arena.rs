use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use cranos_runtime::frame_pool::{FRAME_2M, FramePool};
use cranos_runtime::model_arena_reclaim::{
    AsyncReclaimTiming, ModelArenaReclaimCoordinator, UnloadTimingBreakdown,
};

use crate::memory_check;
use crate::sync::SpinMutex;

use super::guests::{guest_ram, vm_arena_used_bytes};

pub(super) static MODEL_ARENA_BASE: AtomicU64 = AtomicU64::new(0);
pub(super) static MODEL_ARENA_CAP: AtomicUsize = AtomicUsize::new(0);
pub(super) static MODEL_ARENA_USED: AtomicUsize = AtomicUsize::new(0);
static MODEL_WEIGHTS_BASE: AtomicU64 = AtomicU64::new(0);
static MODEL_WEIGHTS_BYTES: AtomicUsize = AtomicUsize::new(0);
static MODEL_ARENA_HELD_UNQUARANTINED: AtomicBool = AtomicBool::new(false);
static MODEL_ARENA_RELEASE_PENDING: AtomicBool = AtomicBool::new(false);

struct PendingArenaReclaim {
    coord: ModelArenaReclaimCoordinator,
    leave_job: crate::nvgpu_card::SharedCardLeaveJob,
    started_ns: u64,
}

static PENDING_ARENA_RECLAIM: SpinMutex<Option<PendingArenaReclaim>> = SpinMutex::new(None);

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

fn finalize_model_arena_release_now() {
    MODEL_WEIGHTS_BASE.store(0, Ordering::Release);
    MODEL_WEIGHTS_BYTES.store(0, Ordering::Release);
    if MODEL_ARENA_HELD_UNQUARANTINED.load(Ordering::Acquire) {
        let cap = MODEL_ARENA_CAP.load(Ordering::Acquire);
        MODEL_ARENA_USED.store(cap.max(1), Ordering::Release);
        MODEL_ARENA_RELEASE_PENDING.store(false, Ordering::Release);
        crate::kprintln!(
            "[iommu] keeping model arena permanently in use after failed ReadWindow quarantine"
        );
        return;
    }
    MODEL_ARENA_USED.store(0, Ordering::Release);
    if let Some(pool) = guest_ram().as_mut() {
        pool.place_models();
    }
    MODEL_ARENA_RELEASE_PENDING.store(false, Ordering::Release);
}

/// Returns `true` while an asynchronous GPU-service weights-window teardown is still draining
/// and keeping the physical Model Arena pinned against guest VM or model reuse.
pub fn is_model_arena_release_pending() -> bool {
    MODEL_ARENA_RELEASE_PENDING.load(Ordering::Acquire)
}

/// Adopts an already-started non-blocking [`crate::nvgpu_card::SharedCardLeaveJob`] so the
/// physical Model Arena remains pinned until GPU teardown completes off Core 0.
pub fn adopt_pending_leave_job(mut leave_job: crate::nvgpu_card::SharedCardLeaveJob) {
    let mut slot = PENDING_ARENA_RECLAIM.lock();
    if let Some(existing) = slot.as_mut() {
        existing.leave_job.merge_from(&mut leave_job);
        leave_job.disarm();
        return;
    }
    let weights_window_open = crate::iommu::active_gpu_read_window().is_some();
    let arena_used = MODEL_ARENA_USED.load(Ordering::Acquire);
    let mut coord = ModelArenaReclaimCoordinator::new();
    coord.begin_release(arena_used, weights_window_open, true, false);
    *slot = Some(PendingArenaReclaim {
        coord,
        leave_job,
        started_ns: crate::cpu::now_nanos(),
    });
    MODEL_ARENA_RELEASE_PENDING.store(true, Ordering::Release);
}

/// Begins releasing the active Model Arena without stalling Core 0 on shared-GPU unmap RPCs.
///
/// When shared compute or `CardLink` is active, detaches the compute worker via asynchronous
/// `CardClose` and keeps `MODEL_ARENA_USED` and `MODEL_WEIGHTS_*` pinned until
/// [`poll_pending_model_arena_release`] confirms both GPU unmap and hardware IOMMU window close.
pub fn begin_release_model_arena() -> UnloadTimingBreakdown {
    if MODEL_ARENA_RELEASE_PENDING.load(Ordering::Acquire) {
        return UnloadTimingBreakdown {
            gpu_drop_us: 0,
            win_close_us: 0,
            arena_us: 0,
            deferred: true,
        };
    }

    let t0 = crate::cpu::now_nanos();
    let weights_window_open = crate::iommu::active_gpu_read_window().is_some();
    let shared_active = crate::nvgpu_exec::is_shared_compute_ready()
        || crate::nvgpu_exec::is_shared_compute_lost()
        || !crate::gpu_bridge::is_card_link_closed();

    if shared_active && let Some(leave_job) = crate::nvgpu_exec::begin_teardown_shared() {
        let t1 = crate::cpu::now_nanos();
        let arena_used = MODEL_ARENA_USED.load(Ordering::Acquire);
        let mut coord = ModelArenaReclaimCoordinator::new();
        coord.begin_release(arena_used, weights_window_open, true, false);
        *PENDING_ARENA_RECLAIM.lock() = Some(PendingArenaReclaim {
            coord,
            leave_job,
            started_ns: t0,
        });
        MODEL_ARENA_RELEASE_PENDING.store(true, Ordering::Release);
        let t2 = crate::cpu::now_nanos();
        return UnloadTimingBreakdown {
            gpu_drop_us: 0,
            win_close_us: t1.saturating_sub(t0) / 1_000,
            arena_us: t2.saturating_sub(t1) / 1_000,
            deferred: true,
        };
    }

    if weights_window_open {
        crate::nvgpu_exec::release_shared_weights_window();
        if let Some(w) = crate::iommu::active_gpu_read_window()
            && !crate::iommu::close_gpu_read_window()
        {
            quarantine_model_weights(w);
        }
    }
    let t1 = crate::cpu::now_nanos();
    finalize_model_arena_release_now();
    let t2 = crate::cpu::now_nanos();
    UnloadTimingBreakdown {
        gpu_drop_us: 0,
        win_close_us: t1.saturating_sub(t0) / 1_000,
        arena_us: t2.saturating_sub(t1) / 1_000,
        deferred: false,
    }
}

/// Polls any in-flight asynchronous shared-GPU teardown and returns the physical Model Arena
/// back to the unified frame pool once both GPU unmap and IOMMU close have completed.
/// Returns `true` on the tick that completes a pending release.
pub fn poll_pending_model_arena_release() -> bool {
    if !MODEL_ARENA_RELEASE_PENDING.load(Ordering::Acquire) {
        return false;
    }
    let Some(mut pending) = PENDING_ARENA_RECLAIM.lock().take() else {
        return false;
    };
    if !pending.leave_job.poll() {
        *PENDING_ARENA_RECLAIM.lock() = Some(pending);
        return false;
    }
    let t_unmap_done = crate::cpu::now_nanos();
    let leave_outcome = pending.leave_job.leave_outcome();
    let mut quarantined = pending.leave_job.quarantined();
    if !quarantined
        && let Some(w) = crate::iommu::active_gpu_read_window()
        && !crate::iommu::close_gpu_read_window()
    {
        quarantine_model_weights(w);
        quarantined = true;
    }
    let _ = pending
        .coord
        .finish_gpu_teardown(leave_outcome, !quarantined);
    let t_arena0 = crate::cpu::now_nanos();
    finalize_model_arena_release_now();
    let t_done = crate::cpu::now_nanos();
    let timing = AsyncReclaimTiming {
        gpu_unmap_us: t_unmap_done.saturating_sub(pending.started_ns) / 1_000,
        arena_release_us: t_done.saturating_sub(t_arena0) / 1_000,
        total_us: t_done.saturating_sub(pending.started_ns) / 1_000,
        service_confirmed: pending.coord.service_confirmed(),
        timed_out: pending.coord.timed_out(),
        quarantined,
    };
    let status = if timing.timed_out {
        "deadline expired"
    } else {
        "complete"
    };
    crate::kprintln!(
        "[llm] async model arena reclaim {}: gpu_unmap_us={} arena_release_us={} total_us={} service_confirmed={} timed_out={} quarantined={}",
        status,
        timing.gpu_unmap_us,
        timing.arena_release_us,
        timing.total_us,
        timing.service_confirmed,
        timing.timed_out,
        timing.quarantined,
    );
    true
}

/// Releases the active model arena reservation after dropping `LlmSession`, cooperatively
/// draining any asynchronous GPU teardown before returning (used by reboot/warm-handoff paths).
/// Never frees physical frames while an IOMMU [`cranos_runtime::iommu_domain::ReadWindow`]
/// still exposes them: unmaps/tears down the shared compute window first, and permanently
/// quarantines those frames if the IOMMU fails to confirm close.
pub fn release_model_arena() {
    let _ = begin_release_model_arena();
    if !is_model_arena_release_pending() {
        return;
    }
    let mut last_pump = crate::cpu::now_nanos();
    while is_model_arena_release_pending() {
        if poll_pending_model_arena_release() {
            break;
        }
        let now = crate::cpu::now_nanos();
        if now.saturating_sub(last_pump) >= 4_000_000 {
            crate::fb::pump_live_without_net();
            crate::input::poll_serial();
            last_pump = now;
        }
        crate::tools::tick_gpu_service_once();
        core::hint::spin_loop();
    }
}

/// Returns the weights-only 2 MiB-aligned [`cranos_runtime::iommu_domain::ReadWindow`] for the
/// currently loaded GGUF weights, strictly disjoint from dense KV and guest RAM.
pub fn model_weights_window() -> Option<cranos_runtime::iommu_domain::ReadWindow> {
    let base = MODEL_WEIGHTS_BASE.load(Ordering::Acquire);
    let bytes = MODEL_WEIGHTS_BYTES.load(Ordering::Acquire);
    if base == 0 || bytes == 0 {
        return None;
    }
    cranos_runtime::iommu_domain::ReadWindow::new(base, bytes as u64)
}

/// Permanently quarantines physical weight frames after an IOMMU `close_read_window()` failure so
/// neither future models, dense KV caches, nor guest VMs may ever receive those pages.
/// If `quarantine_range` returns `false`, holds the entire model arena permanently in use until reboot.
pub fn quarantine_model_weights(window: cranos_runtime::iommu_domain::ReadWindow) {
    crate::kprintln!(
        "[iommu] quarantining model weights window {:#x} ({} MiB) after unconfirmed IOMMU close",
        window.hpa(),
        window.bytes() >> 20
    );
    let quarantined = guest_ram()
        .as_mut()
        .is_some_and(|pool| pool.quarantine_range(window.hpa(), window.bytes() as usize));
    if !quarantined {
        MODEL_ARENA_HELD_UNQUARANTINED.store(true, Ordering::Release);
        let cap = MODEL_ARENA_CAP.load(Ordering::Acquire);
        MODEL_ARENA_USED.store(cap.max(1), Ordering::Release);
        crate::kprintln!(
            "[iommu] ERROR: quarantine_range refused weights window {:#x} ({} MiB); holding model arena in use until reboot",
            window.hpa(),
            window.bytes() >> 20
        );
        return;
    }
    if MODEL_ARENA_USED.load(Ordering::Acquire) == 0
        && !MODEL_ARENA_HELD_UNQUARANTINED.load(Ordering::Acquire)
        && let Some(pool) = guest_ram().as_mut()
    {
        pool.place_models();
    }
}

/// Returns `(phys_base, capacity_bytes)` of the 2 MiB-aligned Model Arena (`(0, 0)` if unreserved).
pub fn model_arena_cap_range() -> (u64, usize) {
    (
        MODEL_ARENA_BASE.load(Ordering::Acquire),
        MODEL_ARENA_CAP.load(Ordering::Acquire),
    )
}

/// Returns `(phys_base, capacity_bytes)` when the Model Arena is currently unused
/// (safe for non-destructive full-RAM multi-core torture tests).
pub fn free_arena_range() -> Option<(u64, usize)> {
    let base = MODEL_ARENA_BASE.load(Ordering::Acquire);
    let cap = MODEL_ARENA_CAP.load(Ordering::Acquire);
    let used = MODEL_ARENA_USED.load(Ordering::Acquire);
    let vm_used = vm_arena_used_bytes();
    if base != 0 && cap >= (16 << 20) && used == 0 && vm_used == 0 {
        memory_check::take_back(base, base + cap as u64);
        Some((base, cap))
    } else {
        None
    }
}

pub(super) fn in_arena(address: u64) -> bool {
    let (base, cap) = model_arena_cap_range();
    (base..base + cap as u64).contains(&address)
}
