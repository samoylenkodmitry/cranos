use alloc::boxed::Box;
use alloc::string::String;
use core::ops::Range;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::surface::Binding;

use crate::sync::SpinMutex;

use super::super::leases::notify_service_vm_exited_for;
use super::hints::{SERVICE_STOPPING_HINT, lock_state, lock_state_ro};
use super::service::{ActiveService, ServiceState};

type DirectBar1Range = Option<(Range<u64>, u64)>;

pub(in crate::gpu_bridge) static DIRECT_GPU_OWNER: SpinMutex<Option<Binding>> =
    SpinMutex::new(None);
static PENDING_DIRECT_BAR1: SpinMutex<Option<DirectBar1Range>> = SpinMutex::new(None);
static PENDING_DIRECT_BAR1_HINT: AtomicBool = AtomicBool::new(false);

/// RAII lease granting one app VM exclusive bare-metal ownership of the physical RTX GPU.
/// Mutually exclusive with the shared Venus `gpu_service` micro-VM.
pub struct DirectGpuLease {
    binding: Binding,
}

impl Drop for DirectGpuLease {
    fn drop(&mut self) {
        let mut owner = DIRECT_GPU_OWNER.lock();
        if *owner == Some(self.binding) {
            *owner = None;
        }
        let mut pending = PENDING_DIRECT_BAR1.lock();
        *pending = None;
        PENDING_DIRECT_BAR1_HINT.store(false, Ordering::Release);
    }
}

/// Ends the prepared programs that hold the service, and waits for the end of a service without a client.
pub async fn leave_direct_gpu() {
    crate::kept_cards::end_prepared();
    let end = crate::cpu::now_nanos() + 5_000_000_000;
    while SERVICE_STOPPING_HINT.load(Ordering::SeqCst) && crate::cpu::now_nanos() < end {
        cranos_runtime::checkpoint().await;
    }
}

/// Acquires exclusive ownership of the physical GPU for a `render=direct` guest app.
pub fn acquire_direct_gpu(binding: Binding) -> Result<DirectGpuLease, String> {
    let svc_guard = lock_state_ro();
    if matches!(&*svc_guard, ServiceState::Active(svc) if svc.service_vm_alive)
        || crate::tools::is_gpu_service_slot_busy()
    {
        drop(svc_guard);
        return Err(crate::kept_cards::text().unwrap_or_else(|| {
            String::from("physical GPU is in use by shared Venus apps; close them first")
        }));
    }
    if crate::fb::is_bar1_teardown_suspended() {
        return Err(String::from(
            "display BAR1 remains suspended after prior GPU teardown",
        ));
    }
    let mut owner = DIRECT_GPU_OWNER.lock();
    if owner.is_some() {
        return Err(String::from(
            "physical GPU is already owned exclusively by another direct-GPU app",
        ));
    }
    *owner = Some(binding);
    Ok(DirectGpuLease { binding })
}

/// Returns `true` if `instance_id` is no longer the active, live, non-stopping service instance.
pub fn is_service_stopping_for(instance_id: u64) -> bool {
    !matches!(
        &*lock_state_ro(),
        ServiceState::Active(svc)
            if svc.instance_id == instance_id && svc.service_vm_alive && !svc.stopping
    )
}

/// Associates a newly acquired display BAR1 probe `generation` with the active non-stopping
/// GPU-service instance. Returns `false` if the service was already cancelled/stopping so the
/// caller immediately cancels the BAR1 probe without touching IOMMU or PCIe FLR.
pub fn record_active_service_bar1_generation(generation: u64) -> bool {
    let mut guard = lock_state();
    match &mut *guard {
        ServiceState::Active(svc) if svc.service_vm_alive && !svc.stopping => {
            svc.bar1_generation = Some(generation);
            true
        }
        _ => false,
    }
}

/// Pre-warms the on-demand GPU-service micro-VM when idle (e.g. while Ethernet DHCP finishes for
/// a `Boot on start` Venus container), overlapping NVIDIA + virglrenderer boot with DHCP.
pub fn prewarm_service_if_idle() -> bool {
    if crate::iommu::is_quarantined()
        || !crate::smp::lapic_timer_ready()
        || crate::iommu::probe_ivrs().is_err()
        || crate::ext4::OpenFile::open(crate::svm::GRAPHICS_IMAGE).is_err()
        || crate::tools::is_gpu_service_slot_busy()
        || crate::fb::is_bar1_teardown_suspended()
    {
        return false;
    }
    let instance_id = {
        let mut guard = lock_state();
        if DIRECT_GPU_OWNER.lock().is_some()
            || crate::tools::is_gpu_service_slot_busy()
            || crate::fb::is_bar1_teardown_suspended()
        {
            return false;
        }
        if !matches!(&*guard, ServiceState::Idle) {
            return false;
        }
        let mut svc = ActiveService::new();
        let id = svc.instance_id;
        svc.refcount = 0;
        *guard = ServiceState::Active(Box::new(svc));
        id
    };
    if let Err(err) = crate::tools::start_gpu_service_vm(instance_id) {
        notify_service_vm_exited_for(instance_id, Some(err));
        return false;
    }
    crate::kprintln!(
        "[gpu-service] Pre-warming GPU-service micro-VM at {}ms",
        crate::cpu::now_nanos() / 1_000_000
    );
    true
}

/// Returns `true` while an app VM owns the physical GPU in exclusive `render=direct` mode.
pub fn is_direct_gpu_active() -> bool {
    DIRECT_GPU_OWNER.lock().is_some()
}

/// Records a BAR1 remap from an exclusive `render=direct` guest; executes on BSP or defers.
pub fn update_direct_gpu_bar1(raw_bar1: Option<(Range<u64>, u64)>, on_bsp: bool) {
    if on_bsp {
        crate::fb::on_service_bar1_changed(raw_bar1.clone());
        crate::fb::try_verify_service_bar1_console(raw_bar1);
    } else {
        let mut pending = PENDING_DIRECT_BAR1.lock();
        *pending = Some(raw_bar1);
        PENDING_DIRECT_BAR1_HINT.store(true, Ordering::Release);
        drop(pending);
        crate::smp::wake_bsp();
    }
}

/// Drains deferred host BAR1/console updates produced by the GPU-service or direct-GPU VM on BSP.
pub fn drain_pending_fb_updates() {
    let (changed, verify) = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => (
                svc.pending_bar1_changed.take(),
                svc.pending_bar1_verify.take(),
            ),
            ServiceState::Idle => (None, None),
        }
    };
    if let Some(raw_bar1) = changed {
        crate::fb::on_service_bar1_changed(raw_bar1);
    }
    if let Some(raw_bar1) = verify {
        crate::fb::try_verify_service_bar1_console(raw_bar1);
    }
    if PENDING_DIRECT_BAR1_HINT.load(Ordering::Acquire) {
        let taken = {
            let mut pending = PENDING_DIRECT_BAR1.lock();
            PENDING_DIRECT_BAR1_HINT.store(false, Ordering::Release);
            pending.take()
        };
        if let Some(raw_bar1) = taken {
            crate::fb::on_service_bar1_changed(raw_bar1.clone());
            crate::fb::try_verify_service_bar1_console(raw_bar1);
        }
    }
}
