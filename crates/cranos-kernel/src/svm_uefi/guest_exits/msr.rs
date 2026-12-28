use alloc::string::String;
use core::arch::x86_64::_rdtsc;

use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    push_capped_trace_with, write_eoi_retrigger_trace_into, write_rdmsr_trace_into,
    write_wrmsr_trace_into,
};
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::write_uefi_stop_error_into;
use cranos_runtime::vlapic::{APIC_BASE_EN, APIC_BASE_EXTD, X2APIC_MSR_BASE, X2APIC_MSR_END};
use cranos_runtime::win_platform::{
    CRASH_NOTIFY, HV_X64_MSR_CRASH_CTL, HV_X64_MSR_EOI, HV_X64_MSR_HYPERCALL, HV_X64_MSR_ICR,
    HV_X64_MSR_REFERENCE_TSC, HV_X64_MSR_TPR, HV_X64_MSR_VP_ASSIST_PAGE,
};

use super::super::api::*;
use super::super::disks::*;
use super::super::guest_run::lazy_eoi::sync_lazy_eoi;
use super::super::processors::*;
use crate::cpu;
use crate::kprintln;
use crate::svm::{
    EFER_LMA, EFER_SVME, SAVE_CR0, SAVE_EFER, SAVE_RAX, SAVE_RIP, VMCB_CLEAN_CRX,
    VMCB_CLEAN_INTERCEPTS, VMCB_CLEAN_TPR_IRQ, VMCB_INT_CTL, VMCB_TSC_OFFSET, rd_u32, rd_u64,
    wr_u32, wr_u64,
};

impl Guest<'_> {
    pub(super) fn handle_msr(
        &mut self,
        b: &mut Boot,
        p: &mut Processor,
        exit_info1: u64,
        rip: u64,
        next_rip: u64,
    ) -> Result<Option<Slice>, String> {
        let vmcb = p.vmcb;
        let me = p.id;
        let vm_id = b.vm_id;
        let exits = self.exits;
        let is_write = (exit_info1 & 1) != 0;
        let msr = p.regs.rcx as u32;
        let Boot {
            ref mut npt,
            ref guest_mem,
            ref mut exec,
            ref mut apics,
            ..
        } = *b;
        let exec = &mut **exec;

        if matches!(
            msr,
            X2APIC_MSR_BASE..=X2APIC_MSR_END | HV_X64_MSR_EOI | HV_X64_MSR_VP_ASSIST_PAGE
        ) {
            sync_lazy_eoi(
                npt,
                guest_mem,
                vm_id,
                exec.hyperv.vp_assist_page_msr,
                apics,
                p,
                true,
            );
        }

        if is_write {
            let eax = unsafe { rd_u64(vmcb, SAVE_RAX) } & 0xFFFF_FFFF;
            let val = eax | ((p.regs.rdx & 0xFFFF_FFFF) << 32);
            match msr {
                0x0010 => {
                    let now_tsc = unsafe { _rdtsc() };
                    unsafe {
                        // Virtualize guest IA32_TSC writes via VMCB_TSC_OFFSET so host physical
                        // TSC stays monotonic and cpu::now_nanos() is never corrupted.
                        let shown = crate::guest_clock::guest_tsc(vmcb, now_tsc);
                        let offset = rd_u64(vmcb, VMCB_TSC_OFFSET);
                        wr_u64(
                            vmcb,
                            VMCB_TSC_OFFSET,
                            offset.wrapping_add(val.wrapping_sub(shown)),
                        );
                    }
                    p.vmcb_clean &= !VMCB_CLEAN_INTERCEPTS;
                }
                0xC000_0103 => {
                    p.tsc_aux = val & 0xFFFF_FFFF;
                }
                0x1B => {
                    apics[me].base =
                        (val & !0xFFF) | (val & (APIC_BASE_EN | APIC_BASE_EXTD | (1 << 8)));
                    apics[me].lapic.set_x2apic((val & APIC_BASE_EXTD) != 0);
                }
                X2APIC_MSR_BASE..=X2APIC_MSR_END => {
                    let now_tsc = unsafe { _rdtsc() };
                    if msr == 0x80B
                        && let Some(vec) = apics[me].lapic.highest_isr()
                        && let Some(deliv) = exec.ioapic.eoi(vec)
                    {
                        apics.from_ioapic(deliv);
                        push_capped_trace_with(&mut self.nvme_trace, 64, |line| {
                            write_eoi_retrigger_trace_into(line, exits, "x2", deliv.vector);
                        });
                    }
                    if let Some(act) = apics[me].lapic.x2apic_write_msr(msr, val, now_tsc) {
                        apics.send(act);
                    }
                    if msr == 0x808 {
                        unsafe {
                            let cur = rd_u32(vmcb, VMCB_INT_CTL);
                            wr_u32(
                                vmcb,
                                VMCB_INT_CTL,
                                (cur & !0xFF) | (((val as u32) >> 4) & 0xF),
                            );
                        }
                        p.vmcb_clean &= !VMCB_CLEAN_TPR_IRQ;
                    }
                }
                HV_X64_MSR_EOI => {
                    let now_tsc = unsafe { _rdtsc() };
                    if let Some(vec) = apics[me].lapic.highest_isr()
                        && let Some(deliv) = exec.ioapic.eoi(vec)
                    {
                        apics.from_ioapic(deliv);
                        push_capped_trace_with(&mut self.nvme_trace, 64, |line| {
                            write_eoi_retrigger_trace_into(line, exits, "hv", deliv.vector);
                        });
                    }
                    let _ = apics[me].lapic.write32(0xB0, 0, now_tsc);
                }
                HV_X64_MSR_TPR => {
                    let now_tsc = unsafe { _rdtsc() };
                    let _ = apics[me].lapic.write32(0x80, val as u32, now_tsc);
                    unsafe {
                        let cur = rd_u32(vmcb, VMCB_INT_CTL);
                        wr_u32(
                            vmcb,
                            VMCB_INT_CTL,
                            (cur & !0xFF) | (((val as u32) >> 4) & 0xF),
                        );
                    }
                    p.vmcb_clean &= !VMCB_CLEAN_TPR_IRQ;
                }
                HV_X64_MSR_ICR => {
                    let now_tsc = unsafe { _rdtsc() };
                    let lapic = &mut apics[me].lapic;
                    let act = lapic
                        .x2apic_write_msr(X2APIC_MSR_ICR, val, now_tsc)
                        .unwrap_or_else(|| {
                            let _ = lapic.write32(0x310, (val >> 32) as u32, now_tsc);
                            lapic.write32(0x300, val as u32, now_tsc)
                        });
                    apics.send(act);
                }
                HV_X64_MSR_HYPERCALL => {
                    let _ = exec.hyperv.write_msr(msr, val);
                    if (val & 1) != 0 {
                        let hc_gpa = val & !0xFFF;
                        // AMD SVM Hyper-V hypercall thunk: `vmmcall; ret` + INT3 padding.
                        let mut page = [0xCCu8; 4096];
                        page[..4].copy_from_slice(&[0x0F, 0x01, 0xD9, 0xC3]);
                        write_guest(npt, guest_mem, vm_id, hc_gpa, &page);
                    }
                }
                HV_X64_MSR_VP_ASSIST_PAGE => {
                    // Each processor has a page of its own.
                    match me {
                        0 => _ = exec.hyperv.write_msr(msr, val),
                        _ => p.assist_page = val,
                    }
                    if (val & 1) != 0 {
                        write_guest(npt, guest_mem, vm_id, val & !0xFFF, &[0u8; 4096]);
                    }
                }
                HV_X64_MSR_REFERENCE_TSC => {
                    let _ = exec.hyperv.write_msr(msr, val);
                    if (val & 1) != 0 {
                        let now = cpu::moment();
                        let guest_tsc = unsafe { crate::guest_clock::guest_tsc(vmcb, now.tsc) };
                        let page = exec.hyperv.reference_tsc_page(now.ns, guest_tsc);
                        write_guest(npt, guest_mem, vm_id, val & !0xFFF, &page);
                    }
                }
                HV_X64_MSR_CRASH_CTL if (val & CRASH_NOTIFY) != 0 => {
                    let mut stop_error = String::with_capacity(64);
                    write_uefi_stop_error_into(&mut stop_error, exec.hyperv.stop_error());
                    kprintln!("[uefi] the guest stopped with the error {stop_error}");
                    UEFI_STATUS.lock().stop_error = stop_error;
                    // A new start of Windows brings no program back. The next click gets a new container.
                    if self.cfg.role == Role::Programs {
                        b.shutdown_reason = String::from("stop_error");
                        return Ok(Some(Slice::Ended));
                    }
                }
                0x0048 => p.spec_ctrl = val & 0x7,
                0x0049 => {}
                0xC000_0080 => {
                    unsafe {
                        let cur_cr0 = rd_u64(vmcb, SAVE_CR0);
                        let lma = if (cur_cr0 & 0x8000_0000) != 0 && (val & (1 << 8)) != 0 {
                            EFER_LMA
                        } else {
                            0
                        };
                        wr_u64(vmcb, SAVE_EFER, val | EFER_SVME | lma);
                    }
                    p.vmcb_clean &= !VMCB_CLEAN_CRX;
                }
                _ => {
                    if !exec.hyperv.write_msr(msr, val) && !p.mtrrs.write(msr, val) {
                        push_capped_trace_with(&mut self.trace_log, 32, |line| {
                            write_wrmsr_trace_into(line, msr, val, rip);
                        });
                    }
                }
            }
        } else {
            let val = match msr {
                0x0010 => unsafe { _rdtsc().wrapping_add(rd_u64(vmcb, VMCB_TSC_OFFSET)) },
                0xC000_0103 => p.tsc_aux,
                0x1B => apics[me].base,
                X2APIC_MSR_BASE..=X2APIC_MSR_END => {
                    let now_tsc = unsafe { _rdtsc() };
                    if msr == 0x808 {
                        let v_tpr = unsafe { rd_u32(vmcb, VMCB_INT_CTL) } & 0xF;
                        let _ = apics[me].lapic.write32(0x80, v_tpr << 4, now_tsc);
                    }
                    apics[me]
                        .lapic
                        .x2apic_read_msr(msr, now_tsc, &apics[me].irr)
                        .unwrap_or(0)
                }
                HV_X64_MSR_EOI => 0,
                HV_X64_MSR_TPR => {
                    let now_tsc = unsafe { _rdtsc() };
                    let v_tpr = unsafe { rd_u32(vmcb, VMCB_INT_CTL) } & 0xF;
                    let _ = apics[me].lapic.write32(0x80, v_tpr << 4, now_tsc);
                    u64::from(apics[me].lapic.read32(0x80, now_tsc, &apics[me].irr))
                }
                HV_X64_MSR_ICR => {
                    let now_tsc = unsafe { _rdtsc() };
                    let lo = u64::from(apics[me].lapic.read32(0x300, now_tsc, &apics[me].irr));
                    let hi = u64::from(apics[me].lapic.read32(0x310, now_tsc, &apics[me].irr));
                    lo | (hi << 32)
                }
                0x0048 => p.spec_ctrl,
                0x0049 => 0,
                0xC000_0080 => unsafe { rd_u64(vmcb, SAVE_EFER) & !EFER_SVME },
                0x008B => self.host_ucode_rev,
                0xC001_0114 => 0x0000_0010,
                0x01A0 => 0x0000_0001,
                HV_X64_MSR_VP_ASSIST_PAGE if me != 0 => p.assist_page,
                _ => match exec
                    .hyperv
                    .read_msr(msr, me as u32, cpu::now_nanos())
                    .or_else(|| p.mtrrs.read(msr))
                {
                    Some(v) => v,
                    None => {
                        push_capped_trace_with(&mut self.trace_log, 32, |line| {
                            write_rdmsr_trace_into(line, msr, rip);
                        });
                        0
                    }
                },
            };
            unsafe {
                wr_u64(vmcb, SAVE_RAX, val & 0xFFFF_FFFF);
            }
            p.regs.rdx = val >> 32;
        }
        unsafe {
            let adv = if next_rip != 0 && next_rip != rip {
                next_rip
            } else {
                rip.wrapping_add(2)
            };
            wr_u64(vmcb, SAVE_RIP, adv);
        }
        Ok(None)
    }
}
