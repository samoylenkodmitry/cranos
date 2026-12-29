use alloc::boxed::Box;
use alloc::string::String;

use cranos_runtime::gpu_vas::GpuVasManager;

use crate::kprintln;
use crate::nvgpu_card::{SharedCardLeaveJob, SharedCardState};
use crate::sync::SpinMutex;

use super::types::{ComputeBackend, ComputeState};

pub(in crate::nvgpu_exec) static mut COMPUTE: Option<ComputeState> = None;
static GPU_VAS: SpinMutex<Option<GpuVasManager>> = SpinMutex::new(None);

pub(in crate::nvgpu_exec) fn with_vas_manager<R>(f: impl FnOnce(&mut GpuVasManager) -> R) -> R {
    let mut guard = GPU_VAS.lock();
    let mgr = guard.get_or_insert_with(GpuVasManager::default);
    f(mgr)
}

/// Returns a read-only JSON snapshot of isolated per-client GPU Virtual Address Spaces,
/// distinct hardware PDBs, physical confinement counters, and pending TLB invalidations.
pub fn vas_status_json() -> String {
    with_vas_manager(|mgr| mgr.status_json(is_compute_ready(), is_shared_compute_ready()))
}

/// Returns a read-only JSON snapshot of the per-client 5-level Turing GMMU VAS domain.
pub fn vas_clients_json() -> String {
    crate::gpu_vas_host::clients_status_json(is_compute_ready(), is_shared_compute_ready())
}

/// Runs the isolated bare-metal per-client GPU VAS & 5-level Turing GMMU verification suite.
pub fn vas_selftest_json() -> String {
    crate::gpu_vas_host::run_selftest_json()
}

pub fn with_compute<R>(
    f: impl FnOnce(&mut ComputeState) -> Result<R, String>,
) -> Result<R, String> {
    let st = unsafe { (*core::ptr::addr_of_mut!(COMPUTE)).as_mut() }
        .ok_or_else(|| String::from("GPU compute engine not initialized (POST /gpu/init first)"))?;
    f(st)
}

/// Returns `true` ONLY when the bare-metal native GSP compute/3D engine owns the GPU.
/// UI/3D/Vulkan/PRAMIN consumers MUST gate on this so they never touch bare-metal registers
/// while `gpu_service` owns the card.
pub fn is_compute_ready() -> bool {
    unsafe {
        (*core::ptr::addr_of!(COMPUTE))
            .as_ref()
            .is_some_and(ComputeState::is_native)
    }
}

/// Sets or clears dynamic P0 compute boost on the native GSP driver (`#415` point 128).
/// Uses a bounded 10 s duration (refreshed every 3 s while computing) and clears explicitly to
/// idle P8 once the last step finishes. No-op when native compute is inactive or on shared card.
pub fn set_compute_boost(active: bool) {
    let Some(st) = (unsafe { (*core::ptr::addr_of_mut!(COMPUTE)).as_mut() }) else {
        return;
    };
    st.set_perf_boost(active);
}

/// Returns `true` while dynamic P0 compute boost is asserted on native GSP.
pub fn is_compute_boost_active() -> bool {
    unsafe {
        (*core::ptr::addr_of!(COMPUTE))
            .as_ref()
            .is_some_and(|st| matches!(&st.backend, ComputeBackend::Native(n) if n.boost_active))
    }
}

/// Queries the live P-state of the native GSP driver (`None` when native compute is inactive).
pub fn native_pstate() -> Option<u32> {
    let st = unsafe { (*core::ptr::addr_of!(COMPUTE)).as_ref()? };
    st.is_native().then(|| st.query_pstate())
}

/// Returns `true` when the shared GPU-service compute worker is open and healthy.
pub fn is_shared_compute_ready() -> bool {
    unsafe {
        (*core::ptr::addr_of!(COMPUTE))
            .as_ref()
            .is_some_and(|st| st.is_shared_card() && !st.is_lost())
    }
}

pub(crate) fn shared_bar0() -> Option<u64> {
    match unsafe { (*core::ptr::addr_of!(COMPUTE)).as_ref() } {
        Some(ComputeState {
            backend: ComputeBackend::Shared(card),
            ..
        }) if !card.is_lost() => Some(card.bar0()),
        _ => None,
    }
}

/// Returns `true` when a shared compute backend is installed but its worker or service died.
pub fn is_shared_compute_lost() -> bool {
    unsafe {
        (*core::ptr::addr_of!(COMPUTE))
            .as_ref()
            .is_some_and(|st| st.is_shared_card() && st.is_lost())
    }
}

/// Returns `true` when either native bare-metal compute OR a healthy shared compute worker is
/// ready for LLM inference.
pub fn is_llm_compute_ready() -> bool {
    is_compute_ready() || is_shared_compute_ready()
}

pub fn is_compute_paused() -> bool {
    crate::nvgpu_card::is_compute_paused()
}

/// Pauses new LLM GPU submissions at a batch boundary and waits for active GPU work to drain,
/// preserving the channel, weights, KV cache, and expert cache (zero replay on resume).
pub fn pause_compute() -> Result<(), String> {
    crate::nvgpu_card::set_compute_paused(true);
    if is_llm_compute_ready()
        && let Err(err) = with_compute(|st| st.drain_idle(2_000))
    {
        crate::nvgpu_card::set_compute_paused(false);
        return Err(err);
    }
    Ok(())
}

/// Resumes LLM GPU submissions immediately on the preserved channel and KV state.
pub fn resume_compute() {
    crate::nvgpu_card::set_compute_paused(false);
}

/// Installs an already opened [`SharedCardState`] into the global compute slot (unless native
/// bare-metal compute took ownership in the meantime).
pub fn install_shared_compute(shared: SharedCardState) -> bool {
    if is_compute_ready() {
        shared.teardown();
        return false;
    }
    if is_shared_compute_ready() || is_shared_compute_lost() {
        teardown_shared();
    }
    let kernels = shared.kernels;
    let stage_bytes = shared.stage_bytes();
    unsafe {
        COMPUTE = Some(ComputeState {
            backend: ComputeBackend::Shared(Box::new(shared)),
            kernels,
            stage_bytes,
            guest_target_va: 0,
        });
    }
    true
}

/// Opens a hardware shared compute worker on the running `gpu_service` if native compute is not
/// active and the service is ready. Rejects `software=true` workers cleanly.
pub fn try_attach_shared_compute() -> bool {
    if is_compute_ready() || is_shared_compute_ready() {
        return true;
    }
    if is_shared_compute_lost() {
        teardown_shared();
    }
    if !crate::gpu_bridge::is_card_service_ready()
        || crate::nvgpu_card::is_shared_card_unsupported()
    {
        return false;
    }
    match SharedCardState::open_hardware() {
        Ok(shared) => install_shared_compute(shared),
        Err(err) => {
            kprintln!("[nvgpu-card] shared compute attach skipped: {}", err);
            false
        }
    }
}

/// Ensures any active shared-card weights `ReadWindow` is unmapped before releasing the model arena.
/// If normal `CardGive` cannot run (e.g. lost worker), tears down the shared compute link first so
/// the worker is reaped before closing the IOMMU window.
pub fn release_shared_weights_window() {
    let need_teardown = unsafe {
        match (*core::ptr::addr_of_mut!(COMPUTE)).as_mut() {
            Some(st) => match &mut st.backend {
                ComputeBackend::Shared(s) => s.ensure_weights_window_closed().is_err(),
                ComputeBackend::Native(_) => false,
            },
            None => false,
        }
    };
    if need_teardown {
        teardown_shared();
    }
}

/// Detaches any installed shared compute backend for non-blocking `CardClose` teardown
/// (leaving native bare-metal compute untouched). Returns `Some(job)` whenever either a shared
/// backend was detached or the underlying `CardLink` is not yet closed.
pub fn begin_teardown_shared() -> Option<SharedCardLeaveJob> {
    crate::nvgpu_card::set_compute_paused(false);
    let is_shared = unsafe {
        (*core::ptr::addr_of!(COMPUTE))
            .as_ref()
            .is_some_and(ComputeState::is_shared_card)
    };
    if is_shared
        && let Some(ComputeState {
            backend: ComputeBackend::Shared(shared),
            ..
        }) = unsafe { (*core::ptr::addr_of_mut!(COMPUTE)).take() }
    {
        return Some(shared.into_leave_job());
    }
    if !crate::gpu_bridge::is_card_link_closed() {
        return Some(SharedCardLeaveJob::start_link_only());
    }
    None
}

/// Tears down only the shared compute backend (leaving native bare-metal compute untouched).
pub fn teardown_shared() {
    crate::nvgpu_card::set_compute_paused(false);
    let is_shared = unsafe {
        (*core::ptr::addr_of!(COMPUTE))
            .as_ref()
            .is_some_and(ComputeState::is_shared_card)
    };
    if is_shared
        && let Some(ComputeState {
            backend: ComputeBackend::Shared(shared),
            ..
        }) = unsafe { (*core::ptr::addr_of_mut!(COMPUTE)).take() }
    {
        shared.teardown();
    }
}
