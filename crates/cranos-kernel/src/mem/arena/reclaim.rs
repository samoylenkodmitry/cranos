use core::sync::atomic::Ordering;

use cranos_runtime::model_arena_reclaim::{
    AsyncReclaimTiming, ModelArenaReclaimCoordinator, UnloadTimingBreakdown,
};

use super::super::guests::guest_ram;
use super::state::{
    MODEL_ARENA_CAP, MODEL_ARENA_HELD_UNQUARANTINED, MODEL_ARENA_RELEASE_PENDING, MODEL_ARENA_USED,
    MODEL_WEIGHTS_BASE, MODEL_WEIGHTS_BYTES, PENDING_ARENA_RECLAIM, PendingArenaReclaim,
};
use super::window::quarantine_model_weights;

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
