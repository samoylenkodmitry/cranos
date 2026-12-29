use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use crate::cpu;
use crate::sync::{SpinMutex, SpinMutexGuard};
use cranos_runtime::compositor::CompositorBackendKind;

use super::scene::GpuCompositorState;
use super::textures::CaptureScratch;

pub(in super::super) static STATE: SpinMutex<GpuCompositorState> =
    SpinMutex::new(GpuCompositorState::new());
pub(in super::super) static CAPTURE_SCRATCH: SpinMutex<CaptureScratch> =
    SpinMutex::new(CaptureScratch::new());
pub(in super::super) static GPU_VISIBLE_SEQ: AtomicU64 = AtomicU64::new(0);
pub(in super::super) static SHADOW_SYNCED_SEQ: AtomicU64 = AtomicU64::new(0);
pub(in super::super) static CAPTURE_READS: AtomicU64 = AtomicU64::new(0);
pub(in super::super) static CAPTURE_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
pub(in super::super) static CAPTURE_IN_FLIGHT: AtomicU32 = AtomicU32::new(0);
pub(in super::super) static INJECT_ALLOC_FAIL: AtomicBool = AtomicBool::new(false);
static GPU_ACTIVE_HINT: AtomicBool = AtomicBool::new(false);
static PENDING_RETRY_HINT: AtomicBool = AtomicBool::new(false);
static PREFERS_GPU_HINT: AtomicBool = AtomicBool::new(true);
static CPU_FULL_REDRAW_HINT: AtomicBool = AtomicBool::new(false);

#[inline]
fn sync_state_hints(st: &GpuCompositorState) {
    GPU_ACTIVE_HINT.store(
        st.active_backend == CompositorBackendKind::GpuTexturedQuad,
        Ordering::Release,
    );
    PENDING_RETRY_HINT.store(st.has_pending_retry, Ordering::Release);
    PREFERS_GPU_HINT.store(
        st.preferred_backend == CompositorBackendKind::GpuTexturedQuad,
        Ordering::Release,
    );
    CPU_FULL_REDRAW_HINT.store(st.cpu_needs_full_redraw, Ordering::Release);
}

pub(in super::super) struct StateGuard<'a>(SpinMutexGuard<'a, GpuCompositorState>);

impl core::ops::Deref for StateGuard<'_> {
    type Target = GpuCompositorState;

    #[inline]
    fn deref(&self) -> &GpuCompositorState {
        &self.0
    }
}

impl core::ops::DerefMut for StateGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut GpuCompositorState {
        &mut self.0
    }
}

impl Drop for StateGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        sync_state_hints(&self.0);
    }
}

#[inline]
pub(in super::super) fn lock_state() -> StateGuard<'static> {
    StateGuard(STATE.lock())
}

/// Tears down GPU compositor VRAM allocations cleanly on GPU detach/unload, waiting briefly
/// for any in-flight capture DMA readback to finish before GSP/VRAM teardown.
pub fn on_gpu_detach() {
    let deadline = cpu::now_nanos().saturating_add(500_000_000);
    while CAPTURE_IN_FLIGHT.load(Ordering::Acquire) > 0 && cpu::now_nanos() < deadline {
        core::hint::spin_loop();
    }
    {
        let mut st = lock_state();
        st.force_detach_all();
        st.logged_gpu_active = false;
    }
    CAPTURE_SCRATCH.lock().release();
}

#[inline]
pub fn is_gpu_active() -> bool {
    GPU_ACTIVE_HINT.load(Ordering::Acquire)
}

/// Returns `true` if a previous GPU frame deferred (`skipped_busy`) or was blocked by capture
/// back-pressure and needs an immediate retry.
#[inline]
pub fn has_pending_retry() -> bool {
    PENDING_RETRY_HINT.load(Ordering::Acquire)
}

/// Returns `true` if the user/policy currently prefers the GPU textured-quad backend.
#[inline]
pub fn prefers_gpu() -> bool {
    PREFERS_GPU_HINT.load(Ordering::Acquire)
}

/// Returns `true` if a pending CPU takeover full-screen redraw has not yet run.
#[inline]
pub fn needs_cpu_full_redraw() -> bool {
    CPU_FULL_REDRAW_HINT.load(Ordering::Acquire)
}

/// Returns `true` once when the CPU reference path takes over after GPU frames (so the CPU
/// path paints a full-screen frame into `fb.shadow` instead of leaving stale corners).
pub fn take_cpu_full_redraw_needed() -> bool {
    if !CPU_FULL_REDRAW_HINT.load(Ordering::Acquire) {
        return false;
    }
    let mut st = lock_state();
    let needed = st.cpu_needs_full_redraw;
    st.cpu_needs_full_redraw = false;
    needed
}

/// Selects the preferred compositor backend (`cpu_reference` or `gpu_textured_quad`).
pub fn set_preferred_backend(kind: CompositorBackendKind) {
    let mut st = lock_state();
    st.preferred_backend = kind;
    if kind == CompositorBackendKind::CpuReference {
        if st.active_backend == CompositorBackendKind::GpuTexturedQuad {
            st.cpu_needs_full_redraw = true;
        }
        st.active_backend = CompositorBackendKind::CpuReference;
        st.has_pending_retry = false;
        st.needs_full_gop_sync = true;
    } else {
        st.needs_full_gop_sync = true;
        st.has_pending_retry = true;
    }
}

/// Arms a one-shot transactional allocation failure for live recovery verification.
pub fn inject_next_alloc_failure() {
    INJECT_ALLOC_FAIL.store(true, Ordering::Release);
}
