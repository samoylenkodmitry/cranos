use core::sync::atomic::Ordering;

use cranos_runtime::vlapic::{IcrAction, IpiDest, VirtualLapic};

use super::super::pool;
use super::super::slots::{
    ExitStat, LocalExitCounts, SMP_APP_BLK_CHANNELS, SMP_APP_VOL_CHANNELS, SmpSlot,
};
use super::state::{SmpDevices, SmpShared};
use crate::svm::pending_device_irq;
use crate::svm_mmio::ApBlkChannel;

impl SmpShared<'_> {
    pub(in crate::svm_smp) fn wake_all_aps(&self) {
        if let Some(slot_idx) = self.pooled_slot {
            pool::wake_running_vm_vcpus(slot_idx, None);
            crate::smp::wake_bsp();
        } else {
            for i in 0..self.vcpu_count {
                crate::smp::wake_ap(self.notify[i as usize].host_apic_id.load(Ordering::Acquire));
            }
        }
    }

    pub(in crate::svm_smp) fn wake_vcpu0(
        &self,
        sender_vcpu: u8,
        local_exits: &mut LocalExitCounts,
    ) {
        if sender_vcpu != 0 && !self.wake_vcpu0_from_host() {
            local_exits.inc(ExitStat::IpiSkipped);
        }
    }

    pub(in crate::svm_smp) fn note_pit(
        &self,
        dev: &SmpDevices<'_>,
        sender_vcpu: u8,
        local_exits: &mut LocalExitCounts,
    ) {
        let runs = dev.pit_runs();
        if !self.vcpu0_pit_runs.swap(runs, Ordering::SeqCst) && runs {
            self.wake_vcpu0(sender_vcpu, local_exits);
        }
    }

    pub(in crate::svm_smp) fn wake_vcpu0_from_host(&self) -> bool {
        if self.notify[0].polling.load(Ordering::SeqCst) {
            return false;
        }
        if let Some(slot_idx) = self.pooled_slot {
            let _ = pool::wake_vm_vcpu(slot_idx, 0);
        } else {
            crate::smp::wake_ap(self.notify[0].host_apic_id.load(Ordering::Acquire));
        }
        true
    }

    pub(in crate::svm_smp) fn has_blk_reply(&self) -> bool {
        (match self.slot {
            SmpSlot::App(i) => {
                SMP_APP_BLK_CHANNELS[i].has_reply() || SMP_APP_VOL_CHANNELS[i].has_reply()
            }
            SmpSlot::GpuService => crate::svm::AP_GPU_BLK_CHANNEL.has_reply(),
        }) || self
            .storage_service
            .is_some_and(|service| service.disks.has_reply())
    }

    pub(in crate::svm_smp) fn has_free_blk_reply(&self) -> bool {
        self.blk_wait.is_free(self.has_blk_reply())
    }

    pub(in crate::svm_smp) fn wait_for_disk(&self, gpa: u64, channel: &ApBlkChannel) {
        channel.wait(
            &self.blk_wait,
            || {
                self.stop.load(Ordering::Acquire)
                    || self.snapshot_freeze.load(Ordering::Acquire)
                    || self.memory_wait.load(Ordering::Acquire)
            },
            || self.has_blk_reply(),
            || {
                let mut dev = self.devices.lock();
                self.pump_blk(&mut dev, true);
                dev.mmio_bus.fast_reply(gpa).is_some()
            },
        );
    }

    pub(in crate::svm_smp) fn pump_blk(&self, dev: &mut SmpDevices<'_>, start: bool) -> bool {
        let mut ensure_ram = |gpa: u64, len: usize| self.ensure_ram_mapped(gpa, len);
        unsafe { dev.mmio_bus.pump_blk(start, &self.mem, &mut ensure_ram) }
    }

    pub(in crate::svm_smp) fn complete_blk(&self) {
        if let Some(mut dev) = self.devices.try_lock() {
            self.pump_blk(&mut dev, true);
            let mut peek = dev.next_device_irq;
            if pending_device_irq(&dev.mmio_bus, dev.pic_imr, &mut peek).is_none() {
                return;
            }
        }
        self.vcpu0_dev_irq_hint.store(true, Ordering::SeqCst);
        self.wake_vcpu0_from_host();
    }

    pub(in crate::svm_smp) fn dispatch_icr(
        &self,
        sender: u8,
        action: IcrAction,
        local_exits: &mut LocalExitCounts,
    ) {
        match action {
            IcrAction::None | IcrAction::Init { .. } => {}
            IcrAction::Sipi { dest, vector } => {
                for target in 1..self.vcpu_count {
                    if self.matches_dest(target, dest, sender) {
                        let slot = &self.notify[target as usize];
                        if slot
                            .sipi_vector
                            .compare_exchange(
                                u32::MAX,
                                vector as u32,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            )
                            .is_ok()
                        {
                            if let Some(slot_idx) = self.pooled_slot {
                                pool::deliver_vm_sipi(slot_idx, target as usize);
                            } else {
                                crate::smp::wake_ap(slot.host_apic_id.load(Ordering::Acquire));
                            }
                        }
                    }
                }
            }
            IcrAction::Fixed { dest, vector } => {
                for target in 0..self.vcpu_count {
                    if self.matches_dest(target, dest, sender) {
                        if target == sender {
                            self.notify[target as usize].raise_vector_local(vector);
                        } else if let Some(slot_idx) = self.pooled_slot {
                            if self.notify[target as usize].raise_vector_pooled(vector) {
                                local_exits.inc(ExitStat::IpiSkipped);
                            } else {
                                let _ = pool::wake_vm_vcpu(slot_idx, target as usize);
                            }
                        } else if self.notify[target as usize].raise_vector_remote(vector) {
                            local_exits.inc(ExitStat::IpiSkipped);
                        }
                    }
                }
            }
            IcrAction::Nmi { dest } => {
                for target in 0..self.vcpu_count {
                    if target != sender && self.matches_dest(target, dest, sender) {
                        if let Some(slot_idx) = self.pooled_slot {
                            let _ = pool::wake_vm_vcpu(slot_idx, target as usize);
                        } else {
                            crate::smp::wake_ap(
                                self.notify[target as usize]
                                    .host_apic_id
                                    .load(Ordering::Acquire),
                            );
                        }
                    }
                }
            }
        }
    }

    pub(in crate::svm_smp) fn matches_dest(&self, target: u8, dest: IpiDest, sender: u8) -> bool {
        match dest {
            IpiDest::Physical(id) => id == 0xFF || id == target,
            IpiDest::Logical(mask) => {
                ((self.notify[target as usize].ldr.load(Ordering::Acquire) >> 24) as u8 & mask) != 0
            }
            IpiDest::LogicalX2(mask) => VirtualLapic::matches_x2apic_logical(target, mask),
            IpiDest::SelfOnly => target == sender,
            IpiDest::AllIncludingSelf => true,
            IpiDest::AllExcludingSelf => target != sender,
        }
    }
}
