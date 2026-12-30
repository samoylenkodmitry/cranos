use core::sync::atomic::Ordering;

use cranos_runtime::storage_rpc::FreezeVfsAction;

use super::super::channels::{BspPendingVfs, poll_pooled_vfs};
use super::super::pool;
use super::super::shared::SmpShared;
use super::super::slots::{SMP_APP_BLK_CHANNELS, SMP_APP_VOL_CHANNELS};

pub(in crate::svm_smp) async fn freeze_and_drain_pooled_vfs(
    slot_idx: usize,
    shared: &SmpShared<'_>,
    copy: bool,
    bsp_blk_file: &mut Option<crate::svm_mmio::GuestDiskFile>,
    bsp_vol: &mut Option<crate::guest_volume::Volume>,
    bsp_vfs: &mut Option<BspPendingVfs>,
) -> (FreezeVfsAction, Option<u64>) {
    pool::freeze_pooled_vm(slot_idx, || {
        if let Some(file) = bsp_blk_file.as_mut() {
            let _ = SMP_APP_BLK_CHANNELS[slot_idx].service_once(file);
        }
        if let Some(vol) = bsp_vol.as_mut() {
            let _ = SMP_APP_VOL_CHANNELS[slot_idx].service_volume_once(vol);
        }
        crate::storage_bridge::serve_disks();
        let _ = shared.proxy.service_once();
        let _ = poll_pooled_vfs(slot_idx, shared, bsp_vfs);
    });

    let drain_deadline = crate::cpu::now_nanos().saturating_add(16_000_000_000);
    let ended = || crate::cpu::now_nanos() >= drain_deadline || shared.stop.load(Ordering::Acquire);
    // A snapshot cannot hold a request that the disk works on. The other requests stay in the
    // queue of the guest. vCPU 0 starts them after the snapshot. The guest is frozen, so it wakes then.
    shared.vcpu0_dev_irq_hint.store(true, Ordering::SeqCst);
    shared.wake_vcpu0_from_host();
    while !shared.pump_blk(&mut shared.devices.lock(), false) {
        if ended() {
            return (FreezeVfsAction::DeclineSnapshot, None);
        }
        if let Some(file) = bsp_blk_file.as_mut() {
            let _ = SMP_APP_BLK_CHANNELS[slot_idx].service_once(file);
        }
        if let Some(vol) = bsp_vol.as_mut() {
            let _ = SMP_APP_VOL_CHANNELS[slot_idx].service_volume_once(vol);
        }
        crate::storage_bridge::serve_disks();
        cranos_runtime::checkpoint().await;
    }
    let saved_home = match bsp_vol {
        Some(vol) if copy => {
            let Some(fingerprint) = vol.save_for_snapshot(ended).await else {
                return (FreezeVfsAction::DeclineSnapshot, None);
            };
            Some(fingerprint)
        }
        _ => None,
    };
    loop {
        let action = shared.pooled_vfs.lock().finish_for_freeze(ended());
        match action {
            FreezeVfsAction::NeedDrain => {
                crate::storage_bridge::serve_disks();
                let _ = poll_pooled_vfs(slot_idx, shared, bsp_vfs);
                cranos_runtime::checkpoint().await;
            }
            other => return (other, saved_home),
        }
    }
}
