use alloc::string::String;
use core::sync::atomic::Ordering;

use crate::svm::hw::{AP_GPU_BLK_CHANNEL, AP_GPU_STOP};
use crate::svm::vm_exec::{DedicatedApGuard, VmExecState, ap_svm_entry};

pub(super) async fn run_dedicated_ap(
    state: &mut VmExecState<'_>,
    mut bsp_blk_file: crate::svm_mmio::GuestDiskFile,
) -> Result<(), String> {
    AP_GPU_STOP.store(false, Ordering::Release);
    crate::gpu_bridge::set_service_dedicated_ap(true);
    let state_ptr = (state as *mut VmExecState<'_>) as *mut ();
    if unsafe { crate::smp::spawn_dedicated_ap(ap_svm_entry, state_ptr) }.is_none() {
        crate::gpu_bridge::set_service_dedicated_ap(false);
        return Err(String::from(
            "failed to spawn dedicated AP for GPU-service VM",
        ));
    }
    // `ap_guard` is declared inside this future (which borrows `state`) so even if
    // the future is cancelled at `.await`, `DedicatedApGuard::drop` stops and joins
    // the AP before `state`, `pci_rt`, `dynamic_npt`, `iommu_guard`, or `ram` can drop.
    let ap_guard = DedicatedApGuard;
    while !crate::smp::is_dedicated_ap_done() {
        let batch_deadline = crate::cpu::now_nanos().saturating_add(2_000_000);
        while AP_GPU_BLK_CHANNEL.service_once(&mut bsp_blk_file) {
            if crate::cpu::now_nanos() >= batch_deadline {
                break;
            }
            // Catch immediate sequential block reads during boot without sleeping.
            let wait_until = crate::cpu::now_nanos().saturating_add(150_000);
            while !AP_GPU_BLK_CHANNEL.has_pending()
                && !crate::smp::is_dedicated_ap_done()
                && crate::cpu::now_nanos() < wait_until
            {
                core::hint::spin_loop();
            }
        }
        crate::gpu_bridge::drain_pending_fb_updates();
        if crate::gpu_bridge::is_service_stopping() {
            crate::smp::wake_dedicated_ap();
        }
        cranos_runtime::checkpoint().await;
    }
    drop(ap_guard);
    crate::gpu_bridge::drain_pending_fb_updates();
    Ok(())
}
