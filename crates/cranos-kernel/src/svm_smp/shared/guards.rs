use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use super::super::channels::wake_vcpu_mask;
use super::super::pool;
use super::super::slots::{
    SMP_APP_BLK_CHANNELS, SMP_APP_VOL_CHANNELS, SMP_VFS_PENDING, SmpSlot, VcpuDmaPages,
    release_smp_slot_for,
};
use super::state::SmpShared;
use crate::smp::ApHandle;

pub(in crate::svm_smp) struct VcpuRunner {
    pub(in crate::svm_smp) shared: *const SmpShared<'static>,
    pub(in crate::svm_smp) vcpu_id: u8,
    pub(in crate::svm_smp) host_apic_id: u32,
    pub(in crate::svm_smp) pages: VcpuDmaPages,
    pub(in crate::svm_smp) entry_gpa: u64,
    pub(in crate::svm_smp) initial_rsi: u64,
    pub(in crate::svm_smp) initial_rsp: u64,
}

unsafe impl Send for VcpuRunner {}

pub(in crate::svm_smp) struct DedicatedApGroupGuard<'s, 'a> {
    pub(in crate::svm_smp) handles: Vec<ApHandle>,
    pub(in crate::svm_smp) shared: &'s SmpShared<'a>,
}

impl Drop for DedicatedApGroupGuard<'_, '_> {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.memory_wait.store(false, Ordering::SeqCst);
        match self.shared.slot {
            SmpSlot::App(i) => {
                SMP_APP_BLK_CHANNELS[i].abort();
                SMP_APP_VOL_CHANNELS[i].abort();
                self.shared.proxy.abort();
            }
            SmpSlot::GpuService => {
                crate::svm::AP_GPU_BLK_CHANNEL.abort();
            }
        }
        self.shared.wake_all_aps();
        let mut spins = 0u32;
        while !self.handles.iter().all(|&h| crate::smp::is_ap_done(h)) {
            spins = spins.wrapping_add(1);
            if (spins & 0x3FFF) == 0 {
                self.shared.wake_all_aps();
            }
            core::hint::spin_loop();
        }
        for &h in &self.handles {
            crate::smp::release_dedicated_ap_handle(h);
        }
        match self.shared.slot {
            SmpSlot::App(i) => {
                crate::gpu_bridge::set_smp_client_wake_apic(i, None);
            }
            SmpSlot::GpuService => {
                crate::gpu_bridge::set_service_wake_apic(None);
                crate::gpu_bridge::set_service_dedicated_ap(false);
            }
        }
        if let Some(service) = self.shared.storage_service {
            service.goes_on(&self.shared.memory_wait);
        }
        release_smp_slot_for(self.shared.slot);
    }
}

pub(in crate::svm_smp) struct PooledVmGuard<'s, 'a> {
    pub(in crate::svm_smp) slot_idx: usize,
    pub(in crate::svm_smp) shared: &'s SmpShared<'a>,
}

impl Drop for PooledVmGuard<'_, '_> {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.memory_wait.store(false, Ordering::SeqCst);
        SMP_APP_BLK_CHANNELS[self.slot_idx].abort();
        SMP_APP_VOL_CHANNELS[self.slot_idx].abort();
        if let Some(service) = self.shared.storage_service {
            service.disks.abort();
        }
        self.shared.proxy.abort();
        let vfs_wakes = self.shared.pooled_vfs.lock().abort();
        SMP_VFS_PENDING[self.slot_idx].store(false, Ordering::Release);
        wake_vcpu_mask(self.slot_idx, vfs_wakes);
        pool::stop_and_detach_pooled_vm(self.slot_idx);
        // No processor of the guest runs any more. A request that nobody took ends here.
        if let Some(service) = self.shared.storage_service {
            service.goes_on(&self.shared.memory_wait);
        }
        drop(self.shared.handed_vfs.lock().take());
        crate::gpu_bridge::set_smp_client_wake_apic(self.slot_idx, None);
        release_smp_slot_for(self.shared.slot);
    }
}
