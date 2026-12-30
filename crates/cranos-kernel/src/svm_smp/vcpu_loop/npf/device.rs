use core::sync::atomic::Ordering;

use cranos_runtime::kernel_svm_smp_uefi_hotpath::InlineHpaBuf;

use super::super::super::slots::ExitStat;
use super::super::super::vcpu::VcpuSliceResult;
use super::super::slice::{LoopAction, SliceCtx};
use crate::svm::{SAVE_RAX, SAVE_RIP, pending_device_irq, wr_u64};
use crate::svm_mmio::{MmioOp, NpfInsnSite};

#[derive(Clone, Copy)]
pub(super) struct NpfExitInfo {
    pub(super) exit_code: u64,
    pub(super) exit_info1: u64,
    pub(super) exit_info2: u64,
}

impl SliceCtx<'_, '_> {
    pub(super) unsafe fn handle_device_npf(
        &mut self,
        exit: NpfExitInfo,
        site: NpfInsnSite,
        mut rax: u64,
    ) -> LoopAction {
        let v = self.v;
        let vcpu_id = self.vcpu_id;
        let shared = self.shared;
        let rip = site.rip;
        let exit_info2 = exit.exit_info2;

        unsafe {
            let mut dev = shared.devices.lock();
            let mut pci_err = false;
            let pci_handled = if let Some(pci) = dev.pci_rt.as_mut()
                && pci.handles_mmio(exit_info2)
            {
                let prev_syncs = pci.npt_sync_count();
                let mut npt_guard = shared.npt.lock();
                let ilen = if let Some(npt) = npt_guard.as_mut() {
                    crate::svm_mmio::emulate_npf_access(
                        &shared.mem,
                        site,
                        &mut rax,
                        self.regs,
                        |op| match op {
                            MmioOp::Read(addr, width) => {
                                pci.handles_mmio(addr).then(|| pci.mmio_read(addr, width))
                            }
                            MmioOp::Write(addr, width, val) => {
                                if !pci.handles_mmio(addr) {
                                    return None;
                                }
                                if pci
                                    .mmio_write(addr, width, val, npt, || {
                                        shared.leave_old_pages_from(
                                            vcpu_id,
                                            v,
                                            1,
                                            &mut self.vmcb_clean,
                                            &mut self.local_npt_gen,
                                        );
                                    })
                                    .is_err()
                                {
                                    pci_err = true;
                                    return None;
                                }
                                Some(0)
                            }
                        },
                    )
                } else {
                    None
                };
                if pci.npt_sync_count() != prev_syncs {
                    if shared.gpu_service_ctrl {
                        crate::gpu_bridge::update_service_bar1(pci.primary_bar1_mapping());
                    } else if shared.direct_gpu {
                        crate::gpu_bridge::update_direct_gpu_bar1(
                            pci.primary_bar1_mapping(),
                            false,
                        );
                    }
                }
                ilen
            } else {
                None
            };
            if pci_err {
                shared.stop.store(true, Ordering::Release);
                shared.wake_all_aps();
                return LoopAction::Break(VcpuSliceResult::Exited);
            }
            let mut no_memory = false;
            if let Some(ilen) = pci_handled {
                self.local_exits.inc(ExitStat::NpfPci);
                dev.mmio_exits = dev.mmio_exits.saturating_add(1);
                wr_u64(v, SAVE_RAX, rax);
                wr_u64(v, SAVE_RIP, rip.wrapping_add(ilen));
            } else if let Some(ilen) = {
                let mut ensure_ram = |gpa: u64, len: usize| {
                    let has_place = shared.ensure_ram_mapped(gpa, len);
                    no_memory |= !has_place;
                    has_place
                };
                crate::svm_mmio::emulate_npf_with_ram(
                    &mut dev.mmio_bus,
                    &shared.mem,
                    site,
                    &mut rax,
                    self.regs,
                    &mut ensure_ram,
                )
            } {
                self.local_exits.inc(ExitStat::NpfMmio);
                dev.mmio_exits = dev.mmio_exits.saturating_add(1);
                if no_memory {
                    // A request stayed in its queue. After the pause the guest tells the device about it again.
                    return LoopAction::Continue;
                }
                wr_u64(v, SAVE_RAX, rax);
                wr_u64(v, SAVE_RIP, rip.wrapping_add(ilen));
                if dev.mmio_bus.venus_grant().is_some() {
                    let mut npt_guard = shared.npt.lock();
                    if let Some(npt) = npt_guard.as_mut() {
                        let _ = dev.mmio_bus.pump_venus_completions(
                            npt,
                            || {
                                shared.leave_old_pages_from(
                                    vcpu_id,
                                    v,
                                    1,
                                    &mut self.vmcb_clean,
                                    &mut self.local_npt_gen,
                                );
                            },
                            || shared.frame_for_device(),
                            &shared.mem,
                        );
                    }
                }
                let mut deferred_reclaim: Option<(u64, InlineHpaBuf)> = None;
                if dev.mmio_bus.has_balloon_reclaims() {
                    let mut npt_guard = shared.npt.lock();
                    if let Some(npt) = npt_guard.as_mut() {
                        let mut flushed = false;
                        let mut reclaimed_hpas = InlineHpaBuf::new();
                        for chunk_gpa in dev.mmio_bus.drain_balloon_reclaims() {
                            if let Some(hpa) =
                                npt.reclaim_demand_chunk(chunk_gpa, || flushed = true)
                            {
                                reclaimed_hpas.push(hpa);
                            }
                        }
                        // One wait serves all pieces. Until then `npt` keeps each new use out.
                        if flushed {
                            shared.leave_old_pages_from(
                                vcpu_id,
                                v,
                                1,
                                &mut self.vmcb_clean,
                                &mut self.local_npt_gen,
                            );
                            if !reclaimed_hpas.is_empty() {
                                deferred_reclaim = Some((self.local_npt_gen, reclaimed_hpas));
                            }
                        }
                    }
                }
                if dev.mmio_bus.has_gpu_ctrl() {
                    let mut ensure_ram = |gpa: u64, len: usize| shared.ensure_ram_mapped(gpa, len);
                    let _ = dev
                        .mmio_bus
                        .pump_gpu_ctrl_with_ram(&shared.mem, &mut ensure_ram);
                }
                if let Some(channel) = dev.mmio_bus.fast_reply(exit_info2) {
                    drop(dev);
                    shared.wait_for_disk(exit_info2, channel);
                    dev = shared.devices.lock();
                }
                let mut peek = dev.next_device_irq;
                let dev_irq_pending =
                    pending_device_irq(&dev.mmio_bus, dev.pic_imr, &mut peek).is_some();
                drop(dev);
                if let Some((req_gen, hpas)) = deferred_reclaim {
                    shared.defer_sparse_frees(req_gen, hpas.as_slice());
                }
                if dev_irq_pending {
                    shared.vcpu0_dev_irq_hint.store(true, Ordering::SeqCst);
                    shared.wake_vcpu0(vcpu_id, self.local_exits);
                }
            } else {
                dev.exit_code = exit.exit_code;
                dev.exit_info1 = exit.exit_info1;
                dev.exit_info2 = exit_info2;
                shared.stop.store(true, Ordering::Release);
                shared.wake_all_aps();
                return LoopAction::Break(VcpuSliceResult::Exited);
            }
        }
        LoopAction::Continue
    }
}
