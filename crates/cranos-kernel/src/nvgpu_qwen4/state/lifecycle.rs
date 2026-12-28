use crate::nvgpu_exec::{self, ComputeState};
use crate::{cpu, kprintln};
use alloc::string::String;
use core::sync::atomic::Ordering;
use cranos_runtime::vram_layout::{
    FencePollDecision, GPU_STATE_RESET_CHUNK_BYTES, GpuStateResetPhase, GpuStateResetState,
    decide_fence_poll,
};

use super::engine::{ACTIVE_FLAG, ACTIVE_Q4, LAST_RECONCILED_VENUS_CLIENTS, NvGpuQwen4};
use super::jobs::BatchSubStage;

pub fn unload_active() {
    ACTIVE_FLAG.store(false, Ordering::Release);
    LAST_RECONCILED_VENUS_CLIENTS.store(usize::MAX, Ordering::Release);
    crate::vram_arbiter::set_active_kv_plan(None);
    let mut old = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).take() };
    if let Some(mut g) = old.take() {
        let _ = nvgpu_exec::with_compute(|st| {
            g.cache.flush_pending(st);
            Ok(())
        });
        // Drop every `GpuSysBuf` (`Arc<SharedMemory>`) BEFORE resetting/returning the shared arena.
        drop(g);
        let _ = nvgpu_exec::with_compute(|st| {
            st.reset_model_arena();
            Ok(())
        });
        kprintln!("[nvgpu-qwen4] unloaded hybrid GPU weights and reclaimed VRAM");
    }
}

/// Detaches any active hybrid Qwen4 handle without issuing blocking shared-card `CardGive` RPCs.
/// Native GSP rewinds its VRAM watermark immediately; shared-card teardown is performed
/// asynchronously by `mem::begin_release_model_arena` (`CardClose`).
pub fn detach_active_for_async_unload() {
    ACTIVE_FLAG.store(false, Ordering::Release);
    LAST_RECONCILED_VENUS_CLIENTS.store(usize::MAX, Ordering::Release);
    crate::vram_arbiter::set_active_kv_plan(None);
    let old = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).take() };
    if let Some(mut g) = old {
        if nvgpu_exec::is_compute_ready() {
            let _ = nvgpu_exec::with_compute(|st| {
                if st.is_native() {
                    g.cache.flush_pending(st);
                }
                Ok(())
            });
            drop(g);
            let _ = nvgpu_exec::with_compute(|st| {
                if st.is_native() {
                    st.reset_model_arena();
                }
                Ok(())
            });
            kprintln!("[nvgpu-qwen4] unloaded native hybrid GPU weights and reclaimed VRAM");
        } else {
            drop(g);
            kprintln!("[nvgpu-qwen4] detached shared hybrid GPU weights for async teardown");
        }
    }
}

pub(crate) fn clear_active_for_reupload() {
    ACTIVE_FLAG.store(false, Ordering::Release);
    LAST_RECONCILED_VENUS_CLIENTS.store(usize::MAX, Ordering::Release);
    unsafe {
        let _ = (*core::ptr::addr_of_mut!(ACTIVE_Q4)).take();
    }
}

pub(in crate::nvgpu_qwen4) fn step_reset_state_inner(
    m: &mut NvGpuQwen4,
    st: &mut ComputeState,
    reset: &mut GpuStateResetState,
    tick_t0: u64,
    budget_ns: u64,
) -> Result<bool, String> {
    if !m.poll_draining_fences(st, tick_t0, budget_ns)? {
        return Ok(false);
    }
    if matches!(reset.phase(), GpuStateResetPhase::FlushPending) {
        if m.cache.last_ce_sem != 0 && !st.poll_copy_sem(m.cache.last_ce_sem) {
            if st.is_lost() {
                return Err(String::from("compute worker lost during q4_cache_flush"));
            }
            if decide_fence_poll(cpu::now_nanos().saturating_sub(tick_t0), budget_ns)
                == FencePollDecision::YieldPending
            {
                return Ok(false);
            }
            m.cache.flush_pending(st);
        } else {
            m.cache.flush_pending(st);
        }
        reset.finish_flush();
        if reset.should_yield_after_chunk(cpu::now_nanos().saturating_sub(tick_t0), budget_ns) {
            return Ok(false);
        }
    }
    let primary_va = m.state_slab_va;
    let drafter_va = m.dflash.as_ref().map_or(0, |df| df.kv_slab_range().0);
    while let Some(slice) = reset.next_zero_slice() {
        let base_va = if slice.is_drafter {
            drafter_va
        } else {
            primary_va
        };
        if base_va != 0 {
            st.zero_vram_range(base_va + slice.offset as u64, slice.len)?;
        }
        reset.advance_zero(slice.len);
        if reset.should_yield_after_chunk(cpu::now_nanos().saturating_sub(tick_t0), budget_ns) {
            return Ok(false);
        }
    }
    if reset.is_done() {
        m.state_dirty = false;
    }
    Ok(reset.is_done())
}

/// Arms an asynchronous, frame-budgeted GPU state reset in O(1) without stalling Core 0.
/// Skips redundant VRAM zeroing when GPU state is already freshly zeroed after model upload or a
/// prior reset; otherwise drains incrementally via [`step_reset_state`].
pub fn request_reset_state() {
    if let Some(m) = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() } {
        if let Some(mut job) = m.active_batch.take() {
            if let BatchSubStage::BuildingGraph(gb) =
                core::mem::replace(&mut job.sub, BatchSubStage::Idle)
            {
                let copy = m.cancel_graph_build(*gb);
                m.record_draining_fences(None, copy);
            } else {
                let (comp, copy) = job.sub.draining_fences();
                m.record_draining_fences(comp, copy);
            }
        }
        if let Some(draft) = m.active_draft.take() {
            let (comp, copy) = draft.draining_fences();
            m.record_draining_fences(comp, copy);
        }
        if let Some(commit) = m.active_commit.take() {
            let (comp, copy) = commit.draining_fences();
            m.record_draining_fences(comp, copy);
        }
        if !m.state_dirty
            && m.pending_reset.is_none()
            && m.token_history.is_empty()
            && m.ple_hist_pos == 0
            && m.pending_btok == 0
        {
            return;
        }
        m.token_history.clear();
        m.ple_hist_pos = 0;
        m.pending_btok = 0;
        if let Some(mtp) = m.mtp.as_mut() {
            mtp.reset();
        }
        let drafter_bytes = if let Some(df) = m.dflash.as_mut() {
            df.reset_host_cursors();
            df.kv_slab_range().1
        } else {
            0
        };
        m.pending_reset = Some(GpuStateResetState::new(
            m.state_slab_bytes,
            drafter_bytes,
            GPU_STATE_RESET_CHUNK_BYTES,
        ));
    }
}

/// Returns `true` while cancelled Qwen4 GPU fences are still draining asynchronously.
pub fn has_draining_fences() -> bool {
    unsafe {
        (*core::ptr::addr_of!(ACTIVE_Q4))
            .as_ref()
            .is_some_and(|m| m.draining_compute_sem.is_some() || m.draining_copy_sem.is_some())
    }
}

/// Advances any draining cancelled Qwen4 GPU fences without blocking Core 0 beyond `budget_ns`.
pub fn poll_draining_fences(budget_ns: u64) -> Result<bool, String> {
    let Some(m) = (unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }) else {
        return Ok(true);
    };
    if m.draining_compute_sem.is_none() && m.draining_copy_sem.is_none() {
        return Ok(true);
    }
    let tick_t0 = cpu::now_nanos();
    nvgpu_exec::with_compute(|st| m.poll_draining_fences(st, tick_t0, budget_ns))
}

/// Returns `true` while a chunked GPU state reset is waiting to finish zeroing VRAM slabs.
pub fn has_pending_reset() -> bool {
    unsafe {
        (*core::ptr::addr_of!(ACTIVE_Q4))
            .as_ref()
            .is_some_and(|m| m.pending_reset.is_some())
    }
}

/// Advances any pending GPU state reset for up to `budget_ns` nanoseconds, releasing
/// `nvgpu_exec::with_compute` cleanly on yield. Returns `Ok(true)` once reset is complete.
pub fn step_reset_state(budget_ns: u64) -> Result<bool, String> {
    let Some(m) = (unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }) else {
        return Ok(true);
    };
    let Some(mut reset) = m.pending_reset.take() else {
        return Ok(true);
    };
    let tick_t0 = cpu::now_nanos();
    let res = nvgpu_exec::with_compute(|st| {
        step_reset_state_inner(m, st, &mut reset, tick_t0, budget_ns)
    });
    match res {
        Ok(true) => Ok(true),
        Ok(false) => {
            m.pending_reset = Some(reset);
            Ok(false)
        }
        Err(e) => {
            if !nvgpu_exec::is_shared_compute_lost() {
                m.pending_reset = Some(reset);
            }
            Err(e)
        }
    }
}

/// Aborts any in-flight resumable GPU forward batch, draft, or commit without blocking Core 0.
/// Records any still-running hardware fences for non-blocking draining and returns `true` if a
/// committing batch had already mutated GPU recurrent/KV state and a chunked state reset was armed.
pub fn abort_active_batch() -> bool {
    let Some(g) = (unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }) else {
        return false;
    };
    if let Some(draft) = g.active_draft.take() {
        let (comp, copy) = draft.draining_fences();
        g.record_draining_fences(comp, copy);
    }
    let mut needs_reset = false;
    if let Some(commit) = g.active_commit.take() {
        let (comp, copy) = commit.draining_fences();
        g.record_draining_fences(comp, copy);
        needs_reset = true;
    }
    if let Some(mut job) = g.active_batch.take() {
        if let BatchSubStage::BuildingGraph(gb) =
            core::mem::replace(&mut job.sub, BatchSubStage::Idle)
        {
            let copy = g.cancel_graph_build(*gb);
            g.record_draining_fences(None, copy);
        } else {
            let (comp, copy) = job.sub.draining_fences();
            g.record_draining_fences(comp, copy);
        }
        let outcome = job.progress.abort();
        if outcome.requires_gpu_state_reset {
            needs_reset = true;
        } else {
            g.token_history.truncate(job.pos0);
            if !job.commit {
                g.pending_btok = 0;
            }
        }
    }
    if needs_reset {
        g.state_dirty = true;
        request_reset_state();
        true
    } else {
        false
    }
}
