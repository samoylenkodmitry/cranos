use crate::mem;

use super::super::hw::*;
use super::super::hypercalls::*;
use super::state::{StepOutcome, VmExecState, YieldReason};

impl VmExecState<'_> {
    pub(super) fn handle_exit_npf(&mut self, dedicated_ap: bool) -> StepOutcome {
        let v = self.pages.vmcb_pa;
        let sparse_vm_id = self.sparse_vm_id;
        if let Some(npt) = self.dynamic_npt.as_mut()
            && self
                .mem
                .layout()
                .gpa_to_offset(self.exit_info2, 1)
                .is_some()
        {
            if (self.exit_info1 & 0x03) == 0x03
                && npt.is_cow_gpa(self.exit_info2)
                && matches!(
                    npt.fault_cow_write_with(
                        self.exit_info2,
                        || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                        || {
                            unsafe { wr_u8(v, VMCB_TLB_CONTROL, 1) };
                            self.vmcb_clean &= !VMCB_CLEAN_NP;
                        },
                    ),
                    Ok(true)
                )
            {
                return StepOutcome::Continue;
            }
            if matches!(
                npt.fault_demand_ram_with(self.exit_info2, || {
                    sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
                }),
                Ok(true)
            ) {
                return StepOutcome::Continue;
            }
        }
        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
        let rip = unsafe { rd_u64(v, SAVE_RIP) };
        let mut rax = unsafe { rd_u64(v, SAVE_RAX) };
        let site = crate::svm_mmio::NpfInsnSite {
            vmcb: v,
            cr3,
            rip,
            gpa: self.exit_info2,
        };
        let pci_handled = if let (Some(pci), Some(npt)) =
            (self.pci_rt.as_mut(), self.dynamic_npt.as_mut())
            && pci.handles_mmio(self.exit_info2)
        {
            let vmcb_clean = &mut self.vmcb_clean;
            let mut pci_err = false;
            let prev_syncs = pci.npt_sync_count();
            let ilen = unsafe {
                crate::svm_mmio::emulate_npf_access(
                    &self.mem,
                    site,
                    &mut rax,
                    &mut self.regs,
                    |op| match op {
                        crate::svm_mmio::MmioOp::Read(addr, width) => {
                            pci.handles_mmio(addr).then(|| pci.mmio_read(addr, width))
                        }
                        crate::svm_mmio::MmioOp::Write(addr, width, val) => {
                            if !pci.handles_mmio(addr) {
                                return None;
                            }
                            if pci
                                .mmio_write(addr, width, val, npt, || {
                                    wr_u8(v, VMCB_TLB_CONTROL, 1);
                                    *vmcb_clean &= !VMCB_CLEAN_NP;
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
            };
            if self.gpu_service_ctrl && pci.npt_sync_count() != prev_syncs {
                crate::gpu_bridge::update_service_bar1(pci.primary_bar1_mapping());
            } else if self.direct_gpu && pci.npt_sync_count() != prev_syncs {
                crate::gpu_bridge::update_direct_gpu_bar1(
                    pci.primary_bar1_mapping(),
                    !dedicated_ap,
                );
            }
            if pci_err {
                return StepOutcome::Exit;
            }
            ilen
        } else {
            None
        };
        if let Some(ilen) = pci_handled {
            self.mmio_exits = self.mmio_exits.saturating_add(1);
            self.record_service_exit(dedicated_ap, ServiceExitStat::NpfPci);
            unsafe {
                wr_u64(v, SAVE_RAX, rax);
                wr_u64(v, SAVE_RIP, rip.wrapping_add(ilen));
            }
            if !unsafe { self.deliver_due_pit() } {
                let _ = unsafe { self.inject_gpu_msi() };
            }
        } else {
            let track_gpu_rpc = !dedicated_ap
                && self.cooperative
                && !crate::gpu_bridge::is_service_dedicated_ap()
                && (self.gpu_service_ctrl || self.venus_grant.is_some())
                && crate::svm_mmio::MmioBus::is_gpu_ctrl_mmio(self.exit_info2);
            let prev_service_tx_epoch = if track_gpu_rpc && !self.gpu_service_ctrl {
                crate::gpu_bridge::service_tx_epoch()
            } else {
                0
            };
            let prev_guest_reply_epoch = if track_gpu_rpc && self.gpu_service_ctrl {
                crate::gpu_bridge::guest_reply_epoch()
            } else {
                0
            };
            if let Some(ilen) = {
                let dyn_npt = &mut self.dynamic_npt;
                let vmcb_clean = &mut self.vmcb_clean;
                let mut ensure_ram = |gpa: u64, len: usize| {
                    let _ = dyn_npt.as_mut().map(|npt| {
                        npt.ensure_ram_range_writable_with(
                            gpa,
                            len,
                            || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                            || {
                                unsafe { wr_u8(v, VMCB_TLB_CONTROL, 1) };
                                *vmcb_clean &= !VMCB_CLEAN_NP;
                            },
                        )
                    });
                    // This guest cannot wait. Without memory its request fails.
                    true
                };
                unsafe {
                    crate::svm_mmio::emulate_npf_with_ram(
                        &mut self.mmio_bus,
                        &self.mem,
                        site,
                        &mut rax,
                        &mut self.regs,
                        &mut ensure_ram,
                    )
                }
            } {
                self.mmio_exits = self.mmio_exits.saturating_add(1);
                self.record_service_exit(dedicated_ap, ServiceExitStat::NpfMmio);
                unsafe {
                    wr_u64(v, SAVE_RAX, rax);
                    wr_u64(v, SAVE_RIP, rip.wrapping_add(ilen));
                }
                if let Some(pump) = self.local_venus_pump.as_deref_mut()
                    && let Some(bridge) = self.mmio_bus.local_venus_bridge_mut()
                {
                    pump(bridge);
                }
                if let Some(npt) = self.dynamic_npt.as_mut()
                    && self.mmio_bus.venus_grant().is_some()
                {
                    let vmcb_clean = &mut self.vmcb_clean;
                    let _ = unsafe {
                        self.mmio_bus.pump_venus_completions(
                            npt,
                            || {
                                wr_u8(v, VMCB_TLB_CONTROL, 1);
                                *vmcb_clean &= !VMCB_CLEAN_NP;
                            },
                            || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                            &self.mem,
                        )
                    };
                }
                if let Some(npt) = self.dynamic_npt.as_mut()
                    && self.mmio_bus.has_balloon_reclaims()
                {
                    let vmcb_clean = &mut self.vmcb_clean;
                    for chunk_gpa in self.mmio_bus.drain_balloon_reclaims() {
                        if let Some(hpa) = npt.reclaim_demand_chunk(chunk_gpa, || unsafe {
                            wr_u8(v, VMCB_TLB_CONTROL, 1);
                            *vmcb_clean &= !VMCB_CLEAN_NP;
                        }) && let Some(vm_id) = sparse_vm_id
                        {
                            mem::free_sparse_guest_frame(vm_id, hpa);
                        }
                    }
                }
                if self.mmio_bus.has_gpu_ctrl() {
                    let dyn_npt = &mut self.dynamic_npt;
                    let mut ensure_ram = |gpa: u64, len: usize| {
                        dyn_npt.as_mut().is_none_or(|npt| {
                            npt.ensure_ram_range_mapped_with(gpa, len, || {
                                sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
                            })
                            .is_ok()
                        })
                    };
                    let _ = unsafe {
                        self.mmio_bus
                            .pump_gpu_ctrl_with_ram(&self.mem, &mut ensure_ram)
                    };
                }
                if !unsafe { self.deliver_due_pit() }
                    && unsafe { (rd_u64(v, VMCB_INT_SHADOW) & 1) == 0 }
                    && let Some(irq) =
                        pending_device_irq(&self.mmio_bus, self.pic_imr, &mut self.next_device_irq)
                {
                    let _ = unsafe { self.inject_pic_irq(irq) };
                }
                if track_gpu_rpc {
                    if !self.gpu_service_ctrl {
                        if crate::gpu_bridge::service_tx_epoch() != prev_service_tx_epoch {
                            self.yield_reason = YieldReason::RpcHandoff;
                        }
                    } else if crate::gpu_bridge::guest_reply_epoch() != prev_guest_reply_epoch
                        && !crate::gpu_bridge::has_service_tx()
                    {
                        self.yield_reason = YieldReason::RpcHandoff;
                    }
                }
            } else {
                return StepOutcome::Exit;
            }
        }
        StepOutcome::Continue
    }
}
