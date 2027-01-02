use alloc::string::String;
use cranos_runtime::sticks::End;

use crate::cpu;
use crate::svm::StorageGuest;

use super::slots::{gpu_service_slot, storage_service_slot};

/// Returns `true` while the isolated `storage-service` VM job slot is active.
pub fn is_storage_service_running() -> bool {
    storage_service_slot(0).busy()
}

/// Spawns the single isolated multi-FS `storage-service` micro-VM on the shared AP pool.
pub fn start_storage_service_vm() -> Result<(), String> {
    if storage_service_slot(0).busy() {
        return Ok(());
    }
    start_storage_guest(0, async {
        if let Err(err) = crate::svm::run_storage_service_vm(StorageGuest::Computer).await {
            crate::kprintln!("[storage-service] failed: {err}");
        }
    })
}

/// Starts the service at this place for the USB disk with this number. `crate::sticks::ended` gets
/// the end of the service.
pub fn start_stick_service(place: usize, number: usize) -> Result<(), String> {
    start_storage_guest(1 + place, async move {
        let result =
            crate::svm::run_storage_service_vm(StorageGuest::Stick { place, number }).await;
        if let Err(why) = &result {
            crate::kprintln!("[storage-service] no service for usb disk {number}: {why}");
        }
        let not_started = |why: String| {
            End::NotStarted(cranos_runtime::user_message::stick_not_opened(&why).into())
        };
        crate::sticks::ended(place, result.map_or_else(not_started, |()| End::Ran));
    })
}

fn start_storage_guest(
    index: usize,
    work: impl Future<Output = ()> + Send + 'static,
) -> Result<(), String> {
    crate::session_end::may_use_disks()?;
    let mut slot = storage_service_slot(index);
    let id = cranos_runtime::lifecycle::allocate_id();
    slot.start(|| (id, work)).map(|_| ()).map_err(String::from)
}

/// Advances the GPU-service micro-VM by one scheduler step when a host RPC waits on BSP.
pub fn tick_gpu_service_once() {
    if !crate::gpu_bridge::is_service_dedicated_ap() || crate::svm::gpu_service_ap_needs_bsp_tick()
    {
        let mut gpu = gpu_service_slot();
        if gpu.busy() {
            gpu.tick(cpu::now_nanos);
        }
    }
}

static GPU_SERVICE_SLOT_BUSY: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Returns `true` while the GPU-service VM task slot is still running or finishing FLR teardown.
#[inline]
pub fn is_gpu_service_slot_busy() -> bool {
    GPU_SERVICE_SLOT_BUSY.load(core::sync::atomic::Ordering::Acquire)
}

/// Spawns the single on-demand Linux GPU-service micro-VM in the reserved 4th arena slot.
pub fn start_gpu_service_vm(instance_id: u64) -> Result<(), String> {
    struct SlotBusyGuard;
    impl Drop for SlotBusyGuard {
        fn drop(&mut self) {
            GPU_SERVICE_SLOT_BUSY.store(false, core::sync::atomic::Ordering::Release);
        }
    }

    let mut slot = gpu_service_slot();
    if slot.busy() || GPU_SERVICE_SLOT_BUSY.load(core::sync::atomic::Ordering::Acquire) {
        return Err(String::from(
            "GPU-service VM slot is still finishing teardown",
        ));
    }
    GPU_SERVICE_SLOT_BUSY.store(true, core::sync::atomic::Ordering::Release);
    let id = cranos_runtime::lifecycle::allocate_id();
    let res = slot
        .start(|| {
            (id, async move {
                let _busy_guard = SlotBusyGuard;
                let res = crate::svm::run_gpu_service_vm(instance_id).await;
                crate::gpu_bridge::notify_service_vm_exited_for(instance_id, res.err());
            })
        })
        .map(|_| ())
        .map_err(String::from);
    if res.is_err() {
        GPU_SERVICE_SLOT_BUSY.store(false, core::sync::atomic::Ordering::Release);
    }
    res
}
