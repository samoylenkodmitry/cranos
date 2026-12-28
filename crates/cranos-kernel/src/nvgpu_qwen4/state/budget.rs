use crate::kprintln;
use crate::nvgpu_exec::{self, ComputeState};
use alloc::string::String;
use core::sync::atomic::Ordering;
use cranos_runtime::vram_layout::{CacheLimit, SHARED_CACHE_HEADROOM_MIB, shared_cache_limit_mib};

use super::super::config::CFG_CACHE_MIB;
use super::engine::{ACTIVE_FLAG, ACTIVE_Q4, LAST_RECONCILED_VENUS_CLIENTS, NvGpuQwen4};

pub(in crate::nvgpu_qwen4) fn step_shared_vram_budget(
    g: &mut NvGpuQwen4,
    st: &mut ComputeState,
) -> Result<bool, String> {
    if !st.is_shared_card() {
        return Ok(true);
    }
    let vc = crate::gpu_bridge::active_venus_client_count();
    if let Some((target_vc, mut job)) = g.pending_vram_resize.take() {
        let done = g.cache.step_resize_reclaim(st, &mut job)?;
        if !done {
            g.pending_vram_resize = Some((target_vc, job));
            return Ok(false);
        }
        g.last_venus_clients = target_vc;
        g.vram_used_mib = st.vram_used_mib();
        LAST_RECONCILED_VENUS_CLIENTS.store(target_vc, Ordering::Release);
        kprintln!(
            "[nvgpu-qwen4] dynamic shared VRAM budget: venus_clients={} budget={}MiB cache={} slots ({}MiB) used={}MiB free={}MiB",
            target_vc,
            st.vram_budget_mib(),
            g.cache.stats.total_slots,
            g.cache.stats.total_mib,
            g.vram_used_mib,
            st.vram_free_mib()
        );
        if vc == target_vc {
            return Ok(true);
        }
    }
    if vc == g.last_venus_clients {
        LAST_RECONCILED_VENUS_CLIENTS.store(vc, Ordering::Release);
        return Ok(true);
    }
    let manual_mib = CFG_CACHE_MIB.load(Ordering::Relaxed) as u64;
    let cap = shared_cache_limit_mib(
        st.vram_total_mib(),
        vc,
        g.base_vram_mib,
        SHARED_CACHE_HEADROOM_MIB,
        (manual_mib > 0).then_some(manual_mib),
    );
    match g.cache.begin_resize_reclaim(st, CacheLimit::MaxMib(cap)) {
        None => {
            g.last_venus_clients = vc;
            g.vram_used_mib = st.vram_used_mib();
            LAST_RECONCILED_VENUS_CLIENTS.store(vc, Ordering::Release);
            kprintln!(
                "[nvgpu-qwen4] dynamic shared VRAM budget: venus_clients={} budget={}MiB cache={} slots ({}MiB) used={}MiB free={}MiB",
                vc,
                st.vram_budget_mib(),
                g.cache.stats.total_slots,
                g.cache.stats.total_mib,
                g.vram_used_mib,
                st.vram_free_mib()
            );
            Ok(true)
        }
        Some(mut job) => {
            let done = g.cache.step_resize_reclaim(st, &mut job)?;
            if done {
                g.last_venus_clients = vc;
                g.vram_used_mib = st.vram_used_mib();
                LAST_RECONCILED_VENUS_CLIENTS.store(vc, Ordering::Release);
                kprintln!(
                    "[nvgpu-qwen4] dynamic shared VRAM budget: venus_clients={} budget={}MiB cache={} slots ({}MiB) used={}MiB free={}MiB",
                    vc,
                    st.vram_budget_mib(),
                    g.cache.stats.total_slots,
                    g.cache.stats.total_mib,
                    g.vram_used_mib,
                    st.vram_free_mib()
                );
                Ok(true)
            } else {
                g.pending_vram_resize = Some((vc, job));
                Ok(false)
            }
        }
    }
}

/// Adjusts shared-card expert cache slabs non-blockingly whenever the number of open Venus clients
/// changes, freeing 256 MiB slabs via async `CardGive` when apps open and reclaiming solo VRAM
/// via async `CardTake` when apps close without stalling Core 0.
pub fn reconcile_shared_vram_budget() {
    if !ACTIVE_FLAG.load(Ordering::Acquire) {
        return;
    }
    if !nvgpu_exec::is_shared_compute_ready() {
        return;
    }
    let Some(g) = (unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }) else {
        return;
    };
    let vc = crate::gpu_bridge::active_venus_client_count();
    if g.pending_vram_resize.is_none()
        && vc == LAST_RECONCILED_VENUS_CLIENTS.load(Ordering::Relaxed)
    {
        return;
    }
    if g.active_batch
        .as_ref()
        .is_some_and(|job| !job.progress.can_reconcile_vram())
        || g.active_draft.is_some()
        || g.active_commit.is_some()
        || g.pending_reset.is_some()
    {
        return;
    }
    let _ = nvgpu_exec::with_compute(|st| {
        let _ = step_shared_vram_budget(g, st)?;
        Ok(())
    });
}
