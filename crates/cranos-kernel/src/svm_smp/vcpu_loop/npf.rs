use core::sync::atomic::Ordering;

use cranos_runtime::kernel_svm_smp_uefi_hotpath::InlineHpaBuf;
use cranos_runtime::start_record::Part;
use cranos_runtime::vlapic::IcrAction;

use super::super::slots::{ExitStat, LAPIC_BASE, LAPIC_END};
use super::super::vcpu::VcpuSliceResult;
use super::slice::{LoopAction, SliceCtx};
use crate::svm::{
    SAVE_CR3, SAVE_RAX, SAVE_RIP, VMCB_CLEAN_NP, VMCB_TLB_CONTROL, pending_device_irq, rd_u64,
    wr_u8, wr_u64,
};
use crate::svm_mmio::MmioOp;

enum NpfRamOutcome {
    Handled { record_part: bool },
    Oom,
    Unhandled,
}

impl SliceCtx<'_, '_> {
    unsafe fn resolve_cow_fault(
        &mut self,
        exit_info2: u64,
        chunk_idx: Option<u32>,
        flush_ctrl: u8,
    ) -> NpfRamOutcome {
        enum CowStep<'a> {
            AlreadyUpgraded,
            Wait {
                owner: usize,
                chunk: u32,
            },
            Copy {
                src_hpa: u64,
                claim: Option<cranos_runtime::cow_in_flight::CowClaimGuard<'a>>,
            },
        }

        let v = self.v;
        let vcpu_id = self.vcpu_id;
        let shared = self.shared;

        loop {
            let step = {
                let guard = shared.npt.lock();
                match guard
                    .as_ref()
                    .and_then(|npt| npt.cow_source_hpa(exit_info2))
                {
                    Some(src_hpa) => {
                        if let Some(chunk) = chunk_idx {
                            match shared.cow_in_flight.try_claim(
                                vcpu_id as usize,
                                chunk,
                                shared.vcpu_count as usize,
                            ) {
                                Ok(claim) => CowStep::Copy {
                                    src_hpa,
                                    claim: Some(claim),
                                },
                                Err(owner) => CowStep::Wait { owner, chunk },
                            }
                        } else {
                            CowStep::Copy {
                                src_hpa,
                                claim: None,
                            }
                        }
                    }
                    None => CowStep::AlreadyUpgraded,
                }
            };
            match step {
                CowStep::AlreadyUpgraded => {
                    // Another vCPU already upgraded this CoW leaf to RW; flush
                    // this vCPU's stale RO NPT TLB entry and retry instruction.
                    unsafe { wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl) };
                    self.vmcb_clean &= !VMCB_CLEAN_NP;
                    return NpfRamOutcome::Handled { record_part: false };
                }
                CowStep::Wait { owner, chunk } => {
                    if !shared
                        .cow_in_flight
                        .wait_until_clear(owner, chunk, &shared.stop)
                    {
                        unsafe { wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl) };
                        self.vmcb_clean &= !VMCB_CLEAN_NP;
                        return NpfRamOutcome::Handled { record_part: false };
                    }
                }
                CowStep::Copy { src_hpa, mut claim } => {
                    if let Some(dst_hpa) = shared.alloc_sparse_frame() {
                        if !dst_hpa.is_multiple_of(cranos_runtime::npt_plan::PAGE_2M) {
                            shared.free_sparse_frame(dst_hpa);
                            return NpfRamOutcome::Unhandled;
                        }
                        unsafe { crate::npt::copy_page_2m(dst_hpa, src_hpa) };
                        let commit = {
                            let mut guard = shared.npt.lock();
                            let res = guard.as_mut().map(|npt| {
                                npt.commit_cow_frame(exit_info2, dst_hpa, || unsafe {
                                    shared.leave_old_pages_from(
                                        vcpu_id,
                                        v,
                                        flush_ctrl,
                                        &mut self.vmcb_clean,
                                        &mut self.local_npt_gen,
                                    );
                                })
                            });
                            drop(claim.take());
                            res
                        };
                        return match commit {
                            Some(Ok(true)) => NpfRamOutcome::Handled { record_part: true },
                            Some(Ok(false)) => {
                                shared.free_sparse_frame(dst_hpa);
                                unsafe { wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl) };
                                self.vmcb_clean &= !VMCB_CLEAN_NP;
                                NpfRamOutcome::Handled { record_part: false }
                            }
                            _ => {
                                shared.free_sparse_frame(dst_hpa);
                                NpfRamOutcome::Unhandled
                            }
                        };
                    }
                    let already_done = {
                        let guard = shared.npt.lock();
                        let done = guard
                            .as_ref()
                            .is_some_and(|npt| !npt.is_cow_gpa(exit_info2));
                        drop(claim.take());
                        done
                    };
                    if already_done {
                        unsafe { wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl) };
                        self.vmcb_clean &= !VMCB_CLEAN_NP;
                        return NpfRamOutcome::Handled { record_part: false };
                    }
                    return NpfRamOutcome::Oom;
                }
            }
        }
    }

    #[inline(always)]
    pub(super) fn handle_npf(
        &mut self,
        exit_code: u64,
        exit_info1: u64,
        exit_info2: u64,
    ) -> LoopAction {
        let v = self.v;
        let vcpu_id = self.vcpu_id;
        let shared = self.shared;
        let notify = self.notify;

        unsafe {
            if let Some(ref demand_bm) = shared.demand_bitmap
                && let Some(ram_off) = shared.mem.layout().gpa_to_offset(exit_info2, 1)
            {
                let flush_ctrl = if self.flush_by_asid { 3u8 } else { 1u8 };
                let began = core::arch::x86_64::_rdtsc();
                let is_copy = (exit_info1 & 0x03) == 0x03;
                let outcome = if is_copy {
                    self.resolve_cow_fault(
                        exit_info2,
                        u32::try_from(ram_off >> 21).ok(),
                        flush_ctrl,
                    )
                } else if shared.sparse_vm_id.is_some() {
                    let chunk_idx = ram_off >> 21;
                    if demand_bm.is_chunk_mapped(chunk_idx) {
                        wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl);
                        self.vmcb_clean &= !VMCB_CLEAN_NP;
                        NpfRamOutcome::Handled { record_part: true }
                    } else if let Some((dst_hpa, already_zeroed)) =
                        shared.alloc_sparse_frame_zeroed()
                    {
                        if !dst_hpa.is_multiple_of(cranos_runtime::npt_plan::PAGE_2M) {
                            shared.free_sparse_frame(dst_hpa);
                            NpfRamOutcome::Unhandled
                        } else {
                            if !already_zeroed {
                                crate::npt::zero_page_2m(dst_hpa);
                            }
                            let commit = shared
                                .npt
                                .lock()
                                .as_mut()
                                .map(|npt| npt.commit_demand_frame(exit_info2, dst_hpa));
                            match commit {
                                Some(Ok(true)) => NpfRamOutcome::Handled { record_part: true },
                                Some(Ok(false)) => {
                                    shared.free_sparse_frame_clean(dst_hpa);
                                    wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl);
                                    self.vmcb_clean &= !VMCB_CLEAN_NP;
                                    NpfRamOutcome::Handled { record_part: true }
                                }
                                _ => {
                                    shared.free_sparse_frame_clean(dst_hpa);
                                    NpfRamOutcome::Unhandled
                                }
                            }
                        }
                    } else if demand_bm.is_chunk_mapped(chunk_idx) {
                        wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl);
                        self.vmcb_clean &= !VMCB_CLEAN_NP;
                        NpfRamOutcome::Handled { record_part: true }
                    } else {
                        NpfRamOutcome::Oom
                    }
                } else {
                    let mut npt_guard = shared.npt.lock();
                    if let Some(npt) = npt_guard.as_mut() {
                        match npt.fault_demand_ram_with(exit_info2, || shared.alloc_sparse_frame())
                        {
                            Ok(true) => NpfRamOutcome::Handled { record_part: true },
                            Ok(false) => {
                                wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl);
                                self.vmcb_clean &= !VMCB_CLEAN_NP;
                                NpfRamOutcome::Handled { record_part: true }
                            }
                            Err(_) => NpfRamOutcome::Unhandled,
                        }
                    } else {
                        NpfRamOutcome::Unhandled
                    }
                };
                match outcome {
                    NpfRamOutcome::Handled { record_part } => {
                        if record_part {
                            shared
                                .start
                                .part(if is_copy { Part::Copy } else { Part::Empty }, || {
                                    shared.ns_since(began)
                                });
                        }
                        return LoopAction::Continue;
                    }
                    // The loop stops this processor. After the pause it runs the same instruction again.
                    NpfRamOutcome::Oom if shared.can_pause_for_memory() => {
                        shared.request_memory_pause();
                        return LoopAction::Continue;
                    }
                    NpfRamOutcome::Oom | NpfRamOutcome::Unhandled => {}
                }
            }
            let cr3 = rd_u64(v, SAVE_CR3);
            let rip = rd_u64(v, SAVE_RIP);
            let mut rax = rd_u64(v, SAVE_RAX);
            let site = crate::svm_mmio::NpfInsnSite {
                vmcb: v,
                cr3,
                rip,
                gpa: exit_info2,
            };
            if (LAPIC_BASE..LAPIC_END).contains(&exit_info2) {
                self.local_exits.inc(ExitStat::NpfLapic);
                // Lock-free per-vCPU virtual xAPIC register access.
                let mut icr_action = IcrAction::None;
                let now_tsc = core::arch::x86_64::_rdtsc();
                let irr_snap = notify.snapshot_irr();
                let ilen = crate::svm_mmio::emulate_npf_access(
                    &shared.mem,
                    site,
                    &mut rax,
                    self.regs,
                    |op| match op {
                        MmioOp::Read(addr, _) => {
                            (LAPIC_BASE..LAPIC_END).contains(&addr).then(|| {
                                self.vlapic
                                    .read32((addr - LAPIC_BASE) as u32, now_tsc, &irr_snap)
                            })
                        }
                        MmioOp::Write(addr, _, val) => {
                            if !(LAPIC_BASE..LAPIC_END).contains(&addr) {
                                return None;
                            }
                            let off = (addr - LAPIC_BASE) as u32;
                            if off == 0x0D0 {
                                notify.ldr.store(val & 0xFF00_0000, Ordering::Release);
                            }
                            icr_action = self.vlapic.write32(off, val, now_tsc);
                            Some(0)
                        }
                    },
                );
                if let Some(ilen) = ilen {
                    wr_u64(v, SAVE_RAX, rax);
                    wr_u64(v, SAVE_RIP, rip.wrapping_add(ilen));
                    if !matches!(icr_action, IcrAction::None) {
                        shared.dispatch_icr(vcpu_id, icr_action, self.local_exits);
                    }
                } else {
                    shared.stop.store(true, Ordering::Release);
                    shared.wake_all_aps();
                    return LoopAction::Break(VcpuSliceResult::Exited);
                }
            } else {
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
                        let mut ensure_ram =
                            |gpa: u64, len: usize| shared.ensure_ram_mapped(gpa, len);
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
                    dev.exit_code = exit_code;
                    dev.exit_info1 = exit_info1;
                    dev.exit_info2 = exit_info2;
                    shared.stop.store(true, Ordering::Release);
                    shared.wake_all_aps();
                    return LoopAction::Break(VcpuSliceResult::Exited);
                }
            }
        }
        LoopAction::Continue
    }
}
