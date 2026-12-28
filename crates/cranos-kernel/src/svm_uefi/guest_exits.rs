use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::npt::NptTable;
use crate::svm::EFER_LMA;
use crate::svm::EFER_SVME;
use crate::svm::SAVE_CR0;
use crate::svm::SAVE_CR3;
use crate::svm::SAVE_CR4;
use crate::svm::SAVE_CS;
use crate::svm::SAVE_DS;
use crate::svm::SAVE_EFER;
use crate::svm::SAVE_ES;
use crate::svm::SAVE_FS;
use crate::svm::SAVE_GS;
use crate::svm::SAVE_RAX;
use crate::svm::SAVE_RFLAGS;
use crate::svm::SAVE_RIP;
use crate::svm::SAVE_RSP;
use crate::svm::SAVE_SS;
use crate::svm::Uart16550;
use crate::svm::VMCB_EVENTINJ;
use crate::svm::VMCB_EXITCODE;
use crate::svm::VMCB_EXITINFO1;
use crate::svm::VMCB_EXITINFO2;
use crate::svm::VMCB_EXITINTINFO;
use crate::svm::VMCB_INT_CTL;
use crate::svm::VMCB_INT_SHADOW;
use crate::svm::VMCB_INTERCEPT_MISC1;
use crate::svm::VMCB_NEXT_RIP;
use crate::svm::VMCB_TLB_CONTROL;
use crate::svm::VMCB_TSC_OFFSET;
use crate::svm::VMEXIT_CPUID;
use crate::svm::VMEXIT_HLT;
use crate::svm::VMEXIT_INTR;
use crate::svm::VMEXIT_IOIO;
use crate::svm::VMEXIT_MSR;
use crate::svm::VMEXIT_NMI;
use crate::svm::VMEXIT_NPF;
use crate::svm::VMEXIT_PAUSE;
use crate::svm::VMEXIT_VMMCALL;
use crate::svm::VMEXIT_XSETBV;
use crate::svm::handle_guest_xsetbv;
use crate::svm::rd_u16;
use crate::svm::rd_u32;
use crate::svm::rd_u64;
use crate::svm::wr_u8;
use crate::svm::wr_u32;
use crate::svm::wr_u64;
use crate::svm_smp::Turn;
use alloc::string::String;
use alloc::vec::Vec;
use core::arch::asm;
use core::arch::x86_64::__cpuid_count;
use core::arch::x86_64::_rdtsc;
use core::sync::atomic::Ordering;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_acpi::ACPI_ECAM_BASE;
use cranos_runtime::guest_acpi::ACPI_ECAM_SIZE;
use cranos_runtime::guest_acpi::ACPI_RESET_PORT;
use cranos_runtime::guest_apics::topology;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::ioapic::IOAPIC_MMIO_BASE;
use cranos_runtime::ioapic::IOAPIC_MMIO_SIZE;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::push_capped_trace_with;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::write_eoi_retrigger_trace_into;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::write_rdmsr_trace_into;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::write_vmmcall_trace_into;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::write_wrmsr_trace_into;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::write_uefi_guest_fault_err_into;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::write_uefi_guest_mem_err_into;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::write_uefi_mmio_insn_err_into;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::write_uefi_npf_exec_err_into;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::write_uefi_npf_fetch_err_into;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::write_uefi_stop_error_into;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::write_uefi_unexpected_vmexit_err_into;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::write_uefi_vmexit_shutdown_reason_into;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::write_uefi_warm_reset_limit_err_into;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::pci_passthrough::AccessWidth;
use cranos_runtime::time_zone::Zone;
use cranos_runtime::uefi_mmio::UefiMmioContext;
use cranos_runtime::uefi_mmio::UefiMmioOp;
use cranos_runtime::uefi_mmio::emulate_uefi_mmio;
use cranos_runtime::virtual_e1000::VIRTUAL_E1000_BAR0_SIZE;
use cranos_runtime::virtual_e1000::VIRTUAL_E1000_IO_SIZE;
use cranos_runtime::virtual_nvme::VIRTUAL_NVME_BAR0_SIZE;
use cranos_runtime::virtual_pci::BOCHS_MMIO_SIZE;
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::virtual_xhci::VIRTUAL_XHCI_BAR0_SIZE;
use cranos_runtime::vlapic::APIC_BASE_EN;
use cranos_runtime::vlapic::APIC_BASE_EXTD;
use cranos_runtime::vlapic::X2APIC_MSR_BASE;
use cranos_runtime::vlapic::X2APIC_MSR_END;
use cranos_runtime::win_platform::AcpiPm;
use cranos_runtime::win_platform::BOCHS_FB_SIZE;
use cranos_runtime::win_platform::BochsVbe;
use cranos_runtime::win_platform::CLOCK_PAGE;
use cranos_runtime::win_platform::CRASH_NOTIFY;
use cranos_runtime::win_platform::FW_CFG_DATA_PORT;
use cranos_runtime::win_platform::FW_CFG_DMA_HI_PORT;
use cranos_runtime::win_platform::FW_CFG_DMA_LO_PORT;
use cranos_runtime::win_platform::FW_CFG_SEL_PORT;
use cranos_runtime::win_platform::FwCfg;
use cranos_runtime::win_platform::HPET_MMIO_BASE;
use cranos_runtime::win_platform::HPET_MMIO_SIZE;
use cranos_runtime::win_platform::HV_X64_MSR_CRASH_CTL;
use cranos_runtime::win_platform::HV_X64_MSR_EOI;
use cranos_runtime::win_platform::HV_X64_MSR_HYPERCALL;
use cranos_runtime::win_platform::HV_X64_MSR_ICR;
use cranos_runtime::win_platform::HV_X64_MSR_REFERENCE_TSC;
use cranos_runtime::win_platform::HV_X64_MSR_TPR;
use cranos_runtime::win_platform::HV_X64_MSR_VP_ASSIST_PAGE;
use cranos_runtime::win_platform::RtcUtc;
use cranos_runtime::win_platform::VBE_DISPI_DATA_PORT;
use cranos_runtime::win_platform::VBE_DISPI_INDEX_PORT;
use cranos_runtime::win_platform::VirtualCmos;
use cranos_runtime::win_platform::WarmResetOutcome;
use cranos_runtime::win_platform::clock_page;

use super::api::*;
use super::device_events::*;
use super::disks::*;
use super::platform::*;
use super::processors::*;

impl Guest<'_> {
    pub(super) fn after(
        &mut self,
        b: &mut Boot,
        p: &mut Processor,
        core: &mut Turn,
    ) -> Result<Option<Slice>, String> {
        let (s, me) = (self, p.id);
        let cfg = s.cfg;
        let (vmcb, vm_id) = (p.vmcb, b.vm_id);
        let base_int_ctl = s.base_int_ctl;
        let (host_xsave, host_ucode_rev, flash_gpa) = (s.host_xsave, s.host_ucode_rev, s.flash_gpa);
        let (net_binding, win_binding) = (s.net_binding, s.win_binding);
        let (overlay_id, deadline_ns) = (s.overlay_id, s.deadline_ns);
        let Guest {
            ref mut agent_host,
            ref mut debug_out,
            ref mut device_places,
            ref mut disk,
            ref mut last_error,
            ref mut memory_question,
            ref mut net_lease,
            ref mut net_recovery,
            ref mut nvme_trace,
            ref mut serial_out,
            ref mut trace_log,
            ref mut warm_resets,
            ref win_title,
            ..
        } = *s;
        let Boot {
            ref mut npt,
            ref guest_mem,
            ref mut exec,
            ref mut apics,
            ref flash_frames,
            ref fb_frames,
            ..
        } = *b;
        let exec = &mut **exec;
        b.draws = true;

        s.exits = s.exits.saturating_add(1);
        let exits = s.exits;
        p.slice_exits = p.slice_exits.saturating_add(1);
        let exit_code = unsafe { rd_u64(vmcb, VMCB_EXITCODE) };
        let exit_info1 = unsafe { rd_u64(vmcb, VMCB_EXITINFO1) };
        let exit_info2 = unsafe { rd_u64(vmcb, VMCB_EXITINFO2) };
        let exit_int_info = unsafe { rd_u64(vmcb, VMCB_EXITINTINFO) };
        if (exit_int_info & (1 << 31)) != 0 {
            unsafe { wr_u64(vmcb, VMCB_EVENTINJ, exit_int_info) };
        }
        let rip = unsafe { rd_u64(vmcb, SAVE_RIP) };
        let next_rip = unsafe { rd_u64(vmcb, VMCB_NEXT_RIP) };
        s.last_exit_code = exit_code;
        s.last_rip = rip;

        if matches!(exit_code, VMEXIT_NPF | VMEXIT_IOIO)
            && let Some(slice) =
                waits_for_memory(memory_question, npt, cfg.role, net_binding, win_title, p)?
        {
            return Ok(Some(slice));
        }

        match exit_code {
            VMEXIT_INTR | VMEXIT_NMI => {
                // Open a brief host interrupt window so physical LAPIC timer / IPI / NIC IRQs are
                // serviced and EOI'd instead of re-triggering VMEXIT_INTR forever.
                let host_if: u64;
                unsafe {
                    asm!("pushfq; pop {}", out(reg) host_if, options(nomem));
                    if (host_if & 0x200) == 0 {
                        asm!("sti; nop; nop; cli", options(nomem, nostack));
                    } else {
                        asm!("nop; nop", options(nomem, nostack));
                    }
                }
            }
            VMEXIT_PAUSE => {}
            VMEXIT_VINTR => unsafe {
                let v_tpr = rd_u32(vmcb, VMCB_INT_CTL) & 0xF;
                wr_u32(vmcb, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
                wr_u32(vmcb, VMCB_INT_CTL, base_int_ctl | v_tpr);
            },
            VMEXIT_HLT => {
                unsafe {
                    let adv = if next_rip != 0 && next_rip != rip {
                        next_rip
                    } else {
                        rip.wrapping_add(1)
                    };
                    // Retiring HLT ends any preceding STI/MOV-SS interrupt shadow (AMD APM §15.21.1).
                    wr_u64(vmcb, VMCB_INT_SHADOW, rd_u64(vmcb, VMCB_INT_SHADOW) & !1);
                    wr_u64(vmcb, SAVE_RIP, adv);
                }
                p.hlt.on_vmexit_hlt();
                b.halted |= 1 << p.id;
                b.halts += 1;
                b.all_rest += u64::from(b.halted.count_ones() as usize == b.apics.count());
            }
            0x48 | VMEXIT_SHUTDOWN => {
                // 0x48 = #DF intercept (vector 8), 0x7F = SHUTDOWN
                let cr0 = unsafe { rd_u64(vmcb, SAVE_CR0) };
                let efer = unsafe { rd_u64(vmcb, SAVE_EFER) };
                let cs_base = unsafe { rd_u64(vmcb, SAVE_CS + 8) };
                write_uefi_guest_fault_err_into(last_error, exit_code, rip, cs_base, cr0, efer);
                b.shutdown_reason = String::from("guest_fault");
                return Ok(Some(Slice::Ended));
            }
            VMEXIT_CPUID => {
                let leaf = unsafe { rd_u64(vmcb, SAVE_RAX) } as u32;
                let sub = p.regs.rcx as u32;
                let (eax, ebx, ecx, edx) = if let Some(hv) = exec.hyperv.cpuid(leaf) {
                    hv
                } else if leaf == CLOCK_PAGE {
                    UEFI_CLOCK_READS.fetch_add(1, Ordering::Relaxed);
                    UEFI_CLOCK_READ_NS.store(cpu::now_nanos(), Ordering::Relaxed);
                    clock_page(crate::local_time::guest_ns())
                } else {
                    let res = __cpuid_count(leaf, sub);
                    let (a, b, mut c, mut d) = (res.eax, res.ebx, res.ecx, res.edx);
                    match leaf {
                        0x0000_0001 => {
                            let g_cr4 = unsafe { rd_u64(vmcb, SAVE_CR4) };
                            // OSXSAVE synced to guest CR4,
                            // mask MONITOR/MWAIT (3), VMX (5), PDCM (15), PCID (17).
                            c = (c | (1 << 31) | (1 << 21))
                                & !((1 << 3) | (1 << 5) | (1 << 15) | (1 << 17) | (1 << 27));
                            if (g_cr4 & (1 << 18)) != 0 {
                                c |= 1 << 27;
                            }
                            d |= (1 << 9) | (1 << 12) | (1 << 16);
                        }
                        0x8000_0001 => {
                            // Clear SVM (bit 2) and TopologyExtensions (bit 22)
                            // so Windows does not hit BugCheck 0x3E (MULTIPROCESSOR_CONFIGURATION_NOT_SUPPORTED).
                            c &= !((1 << 2) | (1 << 22));
                        }
                        0x8000_0007 => {
                            d |= 1 << 8;
                        }
                        _ => {}
                    }
                    topology(leaf, sub, me, apics.count(), [a, b, c, d]).into()
                };
                unsafe {
                    wr_u64(vmcb, SAVE_RAX, u64::from(eax));
                    p.regs.rbx = u64::from(ebx);
                    p.regs.rcx = u64::from(ecx);
                    p.regs.rdx = u64::from(edx);
                    let adv = if next_rip != 0 && next_rip != rip {
                        next_rip
                    } else {
                        rip.wrapping_add(2)
                    };
                    wr_u64(vmcb, SAVE_RIP, adv);
                }
            }
            VMEXIT_XSETBV => unsafe {
                handle_guest_xsetbv(vmcb, &p.regs, host_xsave, &mut p.xcr0);
            },
            VMEXIT_VMMCALL => {
                let call = (p.regs.rcx & 0xFFFF) as u16;
                match s.hypercalls.iter().position(|(known, _)| *known == call) {
                    Some(at) => s.hypercalls[at].1 += 1,
                    None if s.hypercalls.len() < MOST_HYPERCALLS => s.hypercalls.push((call, 1)),
                    None => {}
                }
                // Another processor can hold the wanted lock and wait for a core. It gets this one.
                p.gives_way = call == HV_CALL_NOTIFY_LONG_SPIN_WAIT && apics.count() > 1;
                // CranOS offers the guest no other call. An answer "done" without the work would lose a flush
                // or an interrupt for another processor.
                let hv_status = if call == HV_CALL_NOTIFY_LONG_SPIN_WAIT {
                    0
                } else {
                    HV_STATUS_INVALID_HYPERCALL_CODE
                };
                if hv_status != 0 {
                    push_capped_trace_with(trace_log, 32, |line| {
                        write_vmmcall_trace_into(line, rip, p.regs.rcx, p.regs.rdx, p.regs.r8);
                    });
                }
                unsafe {
                    wr_u64(vmcb, SAVE_RAX, hv_status);
                    let adv = if next_rip != 0 && next_rip != rip {
                        next_rip
                    } else {
                        rip.wrapping_add(3)
                    };
                    wr_u64(vmcb, SAVE_RIP, adv);
                }
            }
            VMEXIT_MSR => {
                let is_write = (exit_info1 & 1) != 0;
                let msr = p.regs.rcx as u32;
                let now_msr = cpu::now_nanos();
                let now_tsc = unsafe { _rdtsc() };
                if is_write {
                    let eax = unsafe { rd_u64(vmcb, SAVE_RAX) } & 0xFFFF_FFFF;
                    let val = eax | ((p.regs.rdx & 0xFFFF_FFFF) << 32);
                    match msr {
                        0x0010 => unsafe {
                            // Virtualize guest IA32_TSC writes via VMCB_TSC_OFFSET so host physical
                            // TSC stays monotonic and cpu::now_nanos() is never corrupted.
                            let shown = crate::guest_clock::guest_tsc(vmcb, now_tsc);
                            let offset = rd_u64(vmcb, VMCB_TSC_OFFSET);
                            wr_u64(
                                vmcb,
                                VMCB_TSC_OFFSET,
                                offset.wrapping_add(val.wrapping_sub(shown)),
                            );
                        },
                        0xC000_0103 => {
                            p.tsc_aux = val & 0xFFFF_FFFF;
                        }
                        0x1B => {
                            apics[me].base =
                                (val & !0xFFF) | (val & (APIC_BASE_EN | APIC_BASE_EXTD | (1 << 8)));
                            apics[me].lapic.set_x2apic((val & APIC_BASE_EXTD) != 0);
                        }
                        X2APIC_MSR_BASE..=X2APIC_MSR_END => {
                            if msr == 0x80B
                                && let Some(vec) = apics[me].lapic.highest_isr()
                                && let Some(deliv) = exec.ioapic.eoi(vec)
                            {
                                apics.from_ioapic(deliv);
                                push_capped_trace_with(nvme_trace, 64, |line| {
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
                            }
                        }
                        HV_X64_MSR_EOI => {
                            if let Some(vec) = apics[me].lapic.highest_isr()
                                && let Some(deliv) = exec.ioapic.eoi(vec)
                            {
                                apics.from_ioapic(deliv);
                                push_capped_trace_with(nvme_trace, 64, |line| {
                                    write_eoi_retrigger_trace_into(line, exits, "hv", deliv.vector);
                                });
                            }
                            let _ = apics[me].lapic.write32(0xB0, 0, now_tsc);
                        }
                        HV_X64_MSR_TPR => {
                            let _ = apics[me].lapic.write32(0x80, val as u32, now_tsc);
                            unsafe {
                                let cur = rd_u32(vmcb, VMCB_INT_CTL);
                                wr_u32(
                                    vmcb,
                                    VMCB_INT_CTL,
                                    (cur & !0xFF) | (((val as u32) >> 4) & 0xF),
                                );
                            }
                        }
                        HV_X64_MSR_ICR => {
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
                                let guest_tsc =
                                    unsafe { crate::guest_clock::guest_tsc(vmcb, now.tsc) };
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
                            if cfg.role == Role::Programs {
                                b.shutdown_reason = String::from("stop_error");
                                return Ok(Some(Slice::Ended));
                            }
                        }
                        0x0048 => p.spec_ctrl = val & 0x7,
                        0x0049 => {}
                        0xC000_0080 => unsafe {
                            let cur_cr0 = rd_u64(vmcb, SAVE_CR0);
                            let lma = if (cur_cr0 & 0x8000_0000) != 0 && (val & (1 << 8)) != 0 {
                                EFER_LMA
                            } else {
                                0
                            };
                            wr_u64(vmcb, SAVE_EFER, val | EFER_SVME | lma);
                        },
                        _ => {
                            if !exec.hyperv.write_msr(msr, val) && !p.mtrrs.write(msr, val) {
                                push_capped_trace_with(trace_log, 32, |line| {
                                    write_wrmsr_trace_into(line, msr, val, rip);
                                });
                            }
                        }
                    }
                } else {
                    let val = match msr {
                        0x0010 => now_tsc.wrapping_add(unsafe { rd_u64(vmcb, VMCB_TSC_OFFSET) }),
                        0xC000_0103 => p.tsc_aux,
                        0x1B => apics[me].base,
                        X2APIC_MSR_BASE..=X2APIC_MSR_END => {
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
                            let v_tpr = unsafe { rd_u32(vmcb, VMCB_INT_CTL) } & 0xF;
                            let _ = apics[me].lapic.write32(0x80, v_tpr << 4, now_tsc);
                            u64::from(apics[me].lapic.read32(0x80, now_tsc, &apics[me].irr))
                        }
                        HV_X64_MSR_ICR => {
                            let lo =
                                u64::from(apics[me].lapic.read32(0x300, now_tsc, &apics[me].irr));
                            let hi =
                                u64::from(apics[me].lapic.read32(0x310, now_tsc, &apics[me].irr));
                            lo | (hi << 32)
                        }
                        0x0048 => p.spec_ctrl,
                        0x0049 => 0,
                        0xC000_0080 => unsafe { rd_u64(vmcb, SAVE_EFER) & !EFER_SVME },
                        0x008B => host_ucode_rev,
                        0xC001_0114 => 0x0000_0010,
                        0x01A0 => 0x0000_0001,
                        HV_X64_MSR_VP_ASSIST_PAGE if me != 0 => p.assist_page,
                        _ => match exec
                            .hyperv
                            .read_msr(msr, me as u32, now_msr)
                            .or_else(|| p.mtrrs.read(msr))
                        {
                            Some(v) => v,
                            None => {
                                push_capped_trace_with(trace_log, 32, |line| {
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
            }
            VMEXIT_IOIO => {
                let is_in = (exit_info1 & 1) != 0;
                let is_str = (exit_info1 & (1 << 2)) != 0;
                let is_rep = (exit_info1 & (1 << 3)) != 0;
                let width: u8 = if (exit_info1 & (1 << 4)) != 0 {
                    1
                } else if (exit_info1 & (1 << 5)) != 0 {
                    2
                } else {
                    4
                };
                let port = ((exit_info1 >> 16) & 0xFFFF) as u16;
                let io_now = cpu::now_nanos();

                if is_str {
                    let cr0 = unsafe { rd_u64(vmcb, SAVE_CR0) };
                    let cr3 = unsafe { rd_u64(vmcb, SAVE_CR3) };
                    let cr4 = unsafe { rd_u64(vmcb, SAVE_CR4) };
                    let efer = unsafe { rd_u64(vmcb, SAVE_EFER) };
                    let rflags = unsafe { rd_u64(vmcb, SAVE_RFLAGS) };
                    let es_base = unsafe { rd_u64(vmcb, SAVE_ES + 8) };
                    let ds_base = unsafe { rd_u64(vmcb, SAVE_DS + 8) };
                    let dir_neg = (rflags & (1 << 10)) != 0;
                    let step = u64::from(width);
                    let addr_mask: u64 = if (exit_info1 & (1 << 7)) != 0 {
                        0xFFFF
                    } else if (exit_info1 & (1 << 8)) != 0 {
                        0xFFFF_FFFF
                    } else {
                        u64::MAX
                    };
                    let mut rem = if is_rep { p.regs.rcx & addr_mask } else { 1 };
                    let count = rem.min(4096);
                    let mut fb_remapped = false;
                    for _ in 0..count {
                        let e1000_io = exec.pci.e1000_io_bar();
                        if is_in {
                            let val = if e1000_io != 0
                                && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE))
                                    .contains(&port)
                            {
                                let off = port - e1000_io;
                                let shift = ((off & 3) * 8) as u32;
                                let v = exec.e1000.io_read32(off) >> shift;
                                apply_e1000_irq(
                                    &mut exec.pci,
                                    &mut exec.e1000,
                                    &mut exec.ioapic,
                                    apics,
                                );
                                v
                            } else {
                                uefi_io_read(
                                    port,
                                    width,
                                    io_now,
                                    clock_zone(cfg.role),
                                    &mut exec.uart,
                                    &mut exec.cmos,
                                    &mut exec.fw_cfg,
                                    &mut exec.pci,
                                    &mut exec.vbe,
                                    &exec.acpi_pm,
                                    &mut exec.legacy,
                                )
                            };
                            let idx = p.regs.rdi & addr_mask;
                            let gva = if (efer & EFER_LMA) != 0 {
                                idx
                            } else {
                                es_base.wrapping_add(idx)
                            };
                            if let Some(gpa) =
                                unsafe { translate_any_mode(guest_mem, cr0, cr3, cr4, efer, gva) }
                            {
                                let bytes = &val.to_le_bytes()[..usize::from(width)];
                                write_guest(npt, guest_mem, vm_id, gpa, bytes);
                            }
                            let next_idx = if dir_neg {
                                idx.wrapping_sub(step)
                            } else {
                                idx.wrapping_add(step)
                            } & addr_mask;
                            p.regs.rdi = (p.regs.rdi & !addr_mask) | next_idx;
                        } else {
                            let idx = p.regs.rsi & addr_mask;
                            let gva = if (efer & EFER_LMA) != 0 {
                                idx
                            } else {
                                ds_base.wrapping_add(idx)
                            };
                            let mut bytes = [0u8; 4];
                            if let Some(gpa) =
                                unsafe { translate_any_mode(guest_mem, cr0, cr3, cr4, efer, gva) }
                            {
                                let _ = unsafe {
                                    guest_mem.read_bytes(gpa, &mut bytes[..usize::from(width)])
                                };
                            }
                            let val = u32::from_le_bytes(bytes);
                            if e1000_io != 0
                                && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE))
                                    .contains(&port)
                            {
                                let mut e1000_mem = SharedNvmeMem {
                                    npt,
                                    mem: guest_mem,
                                    vm_id,
                                };
                                let mut lease_lost = false;
                                exec.e1000.io_write32(
                                    port - e1000_io,
                                    val,
                                    &mut e1000_mem,
                                    |frame| {
                                        if forward_e1000_tx_frame(
                                            frame,
                                            &mut exec.eth_bridge,
                                            agent_host,
                                            win_binding,
                                            net_lease,
                                            net_recovery,
                                            io_now,
                                        ) {
                                            lease_lost = true;
                                        }
                                    },
                                );
                                if lease_lost {
                                    exec.e1000.set_link_up(false);
                                }
                                apply_e1000_irq(
                                    &mut exec.pci,
                                    &mut exec.e1000,
                                    &mut exec.ioapic,
                                    apics,
                                );
                            } else {
                                if uefi_io_write(
                                    port,
                                    width,
                                    val,
                                    &mut exec.uart,
                                    serial_out,
                                    debug_out,
                                    &mut exec.cmos,
                                    &mut exec.fw_cfg,
                                    &mut exec.pci,
                                    &mut exec.vbe,
                                    &mut exec.acpi_pm,
                                    &mut exec.legacy,
                                    npt,
                                    guest_mem,
                                    vm_id,
                                    &mut b.bochs_fb_gpa,
                                    fb_frames,
                                ) {
                                    fb_remapped = true;
                                }
                                if is_cfc_e1000_write(&exec.pci, port) {
                                    let mut e1000_mem = SharedNvmeMem {
                                        npt,
                                        mem: guest_mem,
                                        vm_id,
                                    };
                                    sync_e1000_pci_write(
                                        &mut exec.pci,
                                        &mut exec.e1000,
                                        &mut exec.eth_bridge,
                                        agent_host,
                                        win_binding,
                                        net_lease,
                                        net_recovery,
                                        io_now,
                                        &mut e1000_mem,
                                        &mut exec.ioapic,
                                        apics,
                                    );
                                } else {
                                    NvmeIrqCtx {
                                        pci: &mut exec.pci,
                                        nvme: &mut exec.nvme,
                                        xhci: &mut exec.xhci,
                                        ioapic: &mut exec.ioapic,
                                        apics,
                                        nvme_trace,
                                        exits,
                                    }
                                    .after_cfc_write(port, width, val);
                                }
                            }
                            let next_idx = if dir_neg {
                                idx.wrapping_sub(step)
                            } else {
                                idx.wrapping_add(step)
                            } & addr_mask;
                            p.regs.rsi = (p.regs.rsi & !addr_mask) | next_idx;
                        }
                        if is_rep {
                            rem = rem.saturating_sub(1);
                            p.regs.rcx = (p.regs.rcx & !addr_mask) | rem;
                        }
                        if exec.legacy.has_reset_request() || exec.acpi_pm.shutdown_requested {
                            break;
                        }
                    }
                    if fb_remapped {
                        unsafe {
                            wr_u8(vmcb, VMCB_TLB_CONTROL, 1);
                        }
                    }
                    if !is_rep || rem == 0 {
                        unsafe {
                            wr_u64(vmcb, SAVE_RIP, exit_info2);
                        }
                    }
                } else if is_in {
                    let e1000_io = exec.pci.e1000_io_bar();
                    let val = if e1000_io != 0
                        && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE))
                            .contains(&port)
                    {
                        let off = port - e1000_io;
                        let shift = ((off & 3) * 8) as u32;
                        let v = exec.e1000.io_read32(off) >> shift;
                        apply_e1000_irq(&mut exec.pci, &mut exec.e1000, &mut exec.ioapic, apics);
                        v
                    } else {
                        uefi_io_read(
                            port,
                            width,
                            io_now,
                            clock_zone(cfg.role),
                            &mut exec.uart,
                            &mut exec.cmos,
                            &mut exec.fw_cfg,
                            &mut exec.pci,
                            &mut exec.vbe,
                            &exec.acpi_pm,
                            &mut exec.legacy,
                        )
                    };
                    unsafe {
                        let cur = rd_u64(vmcb, SAVE_RAX);
                        let next = match width {
                            1 => (cur & !0xFF) | u64::from(val & 0xFF),
                            2 => (cur & !0xFFFF) | u64::from(val & 0xFFFF),
                            _ => u64::from(val),
                        };
                        wr_u64(vmcb, SAVE_RAX, next);
                        wr_u64(vmcb, SAVE_RIP, exit_info2);
                    }
                } else {
                    let val = unsafe { rd_u64(vmcb, SAVE_RAX) } as u32;
                    let e1000_io = exec.pci.e1000_io_bar();
                    let fb_remapped = if e1000_io != 0
                        && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE))
                            .contains(&port)
                    {
                        let mut e1000_mem = SharedNvmeMem {
                            npt,
                            mem: guest_mem,
                            vm_id,
                        };
                        let mut lease_lost = false;
                        exec.e1000
                            .io_write32(port - e1000_io, val, &mut e1000_mem, |frame| {
                                if forward_e1000_tx_frame(
                                    frame,
                                    &mut exec.eth_bridge,
                                    agent_host,
                                    win_binding,
                                    net_lease,
                                    net_recovery,
                                    io_now,
                                ) {
                                    lease_lost = true;
                                }
                            });
                        if lease_lost {
                            exec.e1000.set_link_up(false);
                        }
                        apply_e1000_irq(&mut exec.pci, &mut exec.e1000, &mut exec.ioapic, apics);
                        false
                    } else {
                        let remapped = uefi_io_write(
                            port,
                            width,
                            val,
                            &mut exec.uart,
                            serial_out,
                            debug_out,
                            &mut exec.cmos,
                            &mut exec.fw_cfg,
                            &mut exec.pci,
                            &mut exec.vbe,
                            &mut exec.acpi_pm,
                            &mut exec.legacy,
                            npt,
                            guest_mem,
                            vm_id,
                            &mut b.bochs_fb_gpa,
                            fb_frames,
                        );
                        if is_cfc_e1000_write(&exec.pci, port) {
                            let mut e1000_mem = SharedNvmeMem {
                                npt,
                                mem: guest_mem,
                                vm_id,
                            };
                            sync_e1000_pci_write(
                                &mut exec.pci,
                                &mut exec.e1000,
                                &mut exec.eth_bridge,
                                agent_host,
                                win_binding,
                                net_lease,
                                net_recovery,
                                io_now,
                                &mut e1000_mem,
                                &mut exec.ioapic,
                                apics,
                            );
                        } else {
                            NvmeIrqCtx {
                                pci: &mut exec.pci,
                                nvme: &mut exec.nvme,
                                xhci: &mut exec.xhci,
                                ioapic: &mut exec.ioapic,
                                apics,
                                nvme_trace,
                                exits,
                            }
                            .after_cfc_write(port, width, val);
                        }
                        remapped
                    };
                    unsafe {
                        if fb_remapped {
                            wr_u8(vmcb, VMCB_TLB_CONTROL, 1);
                        }
                        wr_u64(vmcb, SAVE_RIP, exit_info2);
                    }
                }
                if let Some(source) = exec.legacy.take_reset_request() {
                    let stop_req = UEFI_STOP_REQ.load(Ordering::Acquire);
                    let fatal_cow = disk.fatal_cow_reject();
                    let timed_out = deadline_ns.is_some_and(|dl| cpu::now_nanos() >= dl);
                    match warm_resets.decide(source, stop_req, fatal_cow.is_some(), timed_out) {
                        WarmResetOutcome::StopRequested => {
                            b.shutdown_reason = String::from("stopped by user");
                            return Ok(Some(Slice::Ended));
                        }
                        WarmResetOutcome::FatalCow => {
                            if let Some(reject) = fatal_cow {
                                let (reason, diag) =
                                    record_fatal_cow_stop(overlay_id, reject, disk);
                                b.shutdown_reason = reason;
                                *last_error = diag;
                            } else {
                                b.shutdown_reason = String::from("cow_overlay_full");
                            }
                            return Ok(Some(Slice::Ended));
                        }
                        WarmResetOutcome::TimedOut => {
                            b.shutdown_reason = String::from("timeout");
                            return Ok(Some(Slice::Ended));
                        }
                        WarmResetOutcome::ResetInPlace { .. } => {
                            b.reset_req = Some(source);
                            return Ok(Some(Slice::Ended));
                        }
                        WarmResetOutcome::LimitReached { limit, source } => {
                            write_uefi_warm_reset_limit_err_into(
                                last_error,
                                limit,
                                source.as_str(),
                            );
                            if cfg.role != Role::Programs {
                                *UEFI_PENDING_TOAST_ERR.lock() = Some(last_error.clone());
                            }
                            b.shutdown_reason = String::from("warm_reset_limit");
                            return Ok(Some(Slice::Ended));
                        }
                    }
                }
                if let Some(gsi) = exec.legacy.ps2.take_pending_irq()
                    && let Some(deliv) = exec.ioapic.pulse_irq(gsi)
                {
                    apics.from_ioapic(deliv);
                }
                if exec.acpi_pm.shutdown_requested {
                    b.shutdown_reason = String::from("ACPI S5 shutdown");
                    return Ok(Some(Slice::Ended));
                }
            }
            VMEXIT_NPF => {
                let gpa = exit_info2;
                let frame = || mem::alloc_sparse_guest_frame(vm_id);
                // Bit 0: the page is there. Bit 1: a write. The walk through the page tables of the
                // guest also writes, and then `gpa` is the place of the table.
                let handled = if (exit_info1 & 3) == 3 && npt.is_cow_gpa(gpa) {
                    npt.fault_cow_write_with(gpa, frame, || {})
                } else if (exit_info1 & 1) == 0 {
                    npt.fault_demand_ram_with(gpa, frame)
                } else {
                    // Another processor can have made the page private since the fault.
                    Ok(npt.is_private_ram(gpa))
                };
                if let Err(why) = &handled {
                    write_uefi_guest_mem_err_into(last_error, gpa, why);
                    b.shutdown_reason = String::from("guest_memory");
                    return Ok(Some(Slice::Ended));
                }
                if handled == Ok(true) {
                    unsafe {
                        wr_u8(vmcb, VMCB_TLB_CONTROL, 1);
                    }
                } else if (exit_info1 & (1 << 4)) != 0 {
                    // Instruction-fetch NPF to unmapped physical memory — fail closed cleanly!
                    let cs_base = unsafe { rd_u64(vmcb, SAVE_CS + 8) };
                    write_uefi_npf_exec_err_into(last_error, rip, cs_base, gpa, exit_info1);
                    b.shutdown_reason = String::from("npf_exec_fault");
                    return Ok(Some(Slice::Ended));
                } else {
                    device_places[s.device_uses % device_places.len()] = gpa;
                    s.device_uses += 1;
                    // Emulate MMIO trap across 16-bit Real, 32-bit PEI, and 64-bit DXE/Windows!
                    let cr0 = unsafe { rd_u64(vmcb, SAVE_CR0) };
                    let cr3 = unsafe { rd_u64(vmcb, SAVE_CR3) };
                    let cr4 = unsafe { rd_u64(vmcb, SAVE_CR4) };
                    let efer = unsafe { rd_u64(vmcb, SAVE_EFER) };
                    let cs_attrib = unsafe { rd_u16(vmcb, SAVE_CS + 2) };
                    let cs_base = unsafe { rd_u64(vmcb, SAVE_CS + 8) };
                    let rflags = unsafe { rd_u64(vmcb, SAVE_RFLAGS) };
                    let long_mode = (efer & EFER_LMA) != 0 && (cs_attrib & (1 << 9)) != 0;
                    let cs_default_32 = (cs_attrib & (1 << 10)) != 0;

                    let Some(code) = (unsafe {
                        fetch_uefi_insn(
                            guest_mem,
                            flash_gpa,
                            flash_frames,
                            cr0,
                            cr3,
                            cr4,
                            efer,
                            cs_base,
                            rip,
                        )
                    }) else {
                        write_uefi_npf_fetch_err_into(last_error, rip, cs_base, gpa, exit_info1);
                        b.shutdown_reason = String::from("npf_fetch_error");
                        return Ok(Some(Slice::Ended));
                    };

                    let mut rax = unsafe { rd_u64(vmcb, SAVE_RAX) };
                    let mut rsp = unsafe { rd_u64(vmcb, SAVE_RSP) };
                    let ds_base = unsafe { rd_u64(vmcb, SAVE_DS + 8) };
                    let es_base = unsafe { rd_u64(vmcb, SAVE_ES + 8) };
                    let ss_base = unsafe { rd_u64(vmcb, SAVE_SS + 8) };
                    let fs_base = unsafe { rd_u64(vmcb, SAVE_FS + 8) };
                    let gs_base = unsafe { rd_u64(vmcb, SAVE_GS + 8) };
                    let mmio_now = cpu::now_nanos();
                    let mmio_tsc = unsafe { _rdtsc() };
                    let nvme_bar = exec.pci.nvme_bar();
                    let xhci_bar = exec.pci.xhci_bar();
                    let e1000_bar = exec.pci.e1000_bar();
                    let bochs_mmio_bar = exec.pci.bochs_mmio_bar();
                    let (ecam_base, ecam_size) = exec
                        .pci
                        .pciexbar()
                        .unwrap_or((ACPI_ECAM_BASE, ACPI_ECAM_SIZE));
                    let mut pci_bar_changed = false;
                    let mmio_ctx = UefiMmioContext {
                        long_mode,
                        cs_default_32,
                        gpa,
                        is_write: (exit_info1 & 2) != 0,
                        rflags,
                        cs_base,
                        ds_base,
                        es_base,
                        ss_base,
                        fs_base,
                        gs_base,
                    };
                    let mut gprs = regs_to_array(rax, rsp, &p.regs);
                    let (decoded_len, ram_tlb_flush) = {
                        let mut mmio_bus = SvmUefiMmioBus {
                            npt,
                            guest_mem,
                            vm_id,
                            cr0,
                            cr3,
                            cr4,
                            efer,
                            ram_tlb_flush: false,
                            mmio_fn: |op, npt: &mut NptTable| match op {
                                UefiMmioOp::Read64(addr) => {
                                    if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE)
                                        .contains(&addr)
                                    {
                                        Some(
                                            exec.hpet
                                                .read64((addr - HPET_MMIO_BASE) & !7, mmio_now),
                                        )
                                    } else if nvme_bar != 0
                                        && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE)
                                            .contains(&addr)
                                    {
                                        let off = (addr - nvme_bar) & !3;
                                        let lo = u64::from(exec.nvme.read32(off));
                                        let hi = u64::from(exec.nvme.read32(off + 4));
                                        Some((hi << 32) | lo)
                                    } else if xhci_bar != 0
                                        && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE)
                                            .contains(&addr)
                                    {
                                        let off = (addr - xhci_bar) & !3;
                                        let lo = u64::from(exec.xhci.read32(off, mmio_now));
                                        let hi = u64::from(exec.xhci.read32(off + 4, mmio_now));
                                        Some((hi << 32) | lo)
                                    } else if e1000_bar != 0
                                        && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE)
                                            .contains(&addr)
                                    {
                                        let off = (addr - e1000_bar) & !3;
                                        let lo = u64::from(exec.e1000.read32(off));
                                        let hi = u64::from(exec.e1000.read32(off + 4));
                                        apply_e1000_irq(
                                            &mut exec.pci,
                                            &mut exec.e1000,
                                            &mut exec.ioapic,
                                            apics,
                                        );
                                        Some((hi << 32) | lo)
                                    } else if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                                        let lo = u64::from(exec.pci.read_ecam(addr - ecam_base, 4));
                                        let hi =
                                            u64::from(exec.pci.read_ecam(addr + 4 - ecam_base, 4));
                                        Some((hi << 32) | lo)
                                    } else {
                                        Some(0)
                                    }
                                }
                                UefiMmioOp::Write64(addr, val64) => {
                                    if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE)
                                        .contains(&addr)
                                    {
                                        exec.hpet.write64(
                                            (addr - HPET_MMIO_BASE) & !7,
                                            val64,
                                            mmio_now,
                                        );
                                        Some(0)
                                    } else if nvme_bar != 0
                                        && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE)
                                            .contains(&addr)
                                    {
                                        let off = (addr - nvme_bar) & !3;
                                        let mut nvme_mem = SharedNvmeMem {
                                            npt,
                                            mem: guest_mem,
                                            vm_id,
                                        };
                                        NvmeIrqCtx {
                                            pci: &mut exec.pci,
                                            nvme: &mut exec.nvme,
                                            xhci: &mut exec.xhci,
                                            ioapic: &mut exec.ioapic,
                                            apics,
                                            nvme_trace,
                                            exits,
                                        }
                                        .write_nvme_qword(
                                            off,
                                            val64,
                                            &mut nvme_mem,
                                            &mut *disk,
                                        );
                                        Some(0)
                                    } else if xhci_bar != 0
                                        && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE)
                                            .contains(&addr)
                                    {
                                        let off = (addr - xhci_bar) & !7;
                                        let mut xhci_mem = SharedNvmeMem {
                                            npt,
                                            mem: guest_mem,
                                            vm_id,
                                        };
                                        NvmeIrqCtx {
                                            pci: &mut exec.pci,
                                            nvme: &mut exec.nvme,
                                            xhci: &mut exec.xhci,
                                            ioapic: &mut exec.ioapic,
                                            apics,
                                            nvme_trace,
                                            exits,
                                        }
                                        .write_xhci_qword(
                                            off,
                                            val64,
                                            &mut xhci_mem,
                                        );
                                        Some(0)
                                    } else if e1000_bar != 0
                                        && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE)
                                            .contains(&addr)
                                    {
                                        let off = (addr - e1000_bar) & !3;
                                        let mut e1000_mem = SharedNvmeMem {
                                            npt,
                                            mem: guest_mem,
                                            vm_id,
                                        };
                                        let mut lease_lost = false;
                                        let mut on_tx = |frame: &[u8]| {
                                            if forward_e1000_tx_frame(
                                                frame,
                                                &mut exec.eth_bridge,
                                                agent_host,
                                                win_binding,
                                                net_lease,
                                                net_recovery,
                                                mmio_now,
                                            ) {
                                                lease_lost = true;
                                            }
                                        };
                                        exec.e1000.write32(
                                            off,
                                            val64 as u32,
                                            &mut e1000_mem,
                                            &mut on_tx,
                                        );
                                        exec.e1000.write32(
                                            off + 4,
                                            (val64 >> 32) as u32,
                                            &mut e1000_mem,
                                            &mut on_tx,
                                        );
                                        if lease_lost {
                                            exec.e1000.set_link_up(false);
                                        }
                                        apply_e1000_irq(
                                            &mut exec.pci,
                                            &mut exec.e1000,
                                            &mut exec.ioapic,
                                            apics,
                                        );
                                        Some(0)
                                    } else if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                                        let eoff = addr - ecam_base;
                                        exec.pci.write_ecam(eoff, 4, val64 as u32);
                                        exec.pci.write_ecam(eoff + 4, 4, (val64 >> 32) as u32);
                                        pci_bar_changed = true;
                                        let bus = (eoff >> 20) & 0xFF;
                                        let dev = (eoff >> 15) & 0x1F;
                                        let func = (eoff >> 12) & 0x07;
                                        if bus == 0 && func == 0 && dev == 5 {
                                            let mut e1000_mem = SharedNvmeMem {
                                                npt,
                                                mem: guest_mem,
                                                vm_id,
                                            };
                                            sync_e1000_pci_write(
                                                &mut exec.pci,
                                                &mut exec.e1000,
                                                &mut exec.eth_bridge,
                                                agent_host,
                                                win_binding,
                                                net_lease,
                                                net_recovery,
                                                mmio_now,
                                                &mut e1000_mem,
                                                &mut exec.ioapic,
                                                apics,
                                            );
                                        } else if bus == 0 && func == 0 && (dev == 3 || dev == 4) {
                                            let mut ctx = NvmeIrqCtx {
                                                pci: &mut exec.pci,
                                                nvme: &mut exec.nvme,
                                                xhci: &mut exec.xhci,
                                                ioapic: &mut exec.ioapic,
                                                apics,
                                                nvme_trace,
                                                exits,
                                            };
                                            if dev == 3 {
                                                ctx.after_pci_write(
                                                    "ecam64_nvme",
                                                    (eoff & 0xFFF) as u16,
                                                    8,
                                                    val64,
                                                );
                                            } else {
                                                ctx.after_xhci_pci_write();
                                            }
                                        }
                                        Some(0)
                                    } else {
                                        Some(0)
                                    }
                                }
                                UefiMmioOp::Read(addr, width) => {
                                    let w_bytes = match width {
                                        AccessWidth::Byte => 1,
                                        AccessWidth::Word => 2,
                                        AccessWidth::Dword => 4,
                                    };
                                    let v32 = if (ecam_base..ecam_base + ecam_size).contains(&addr)
                                    {
                                        exec.pci.read_ecam(addr - ecam_base, w_bytes)
                                    } else if nvme_bar != 0
                                        && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE)
                                            .contains(&addr)
                                    {
                                        let off = (addr - nvme_bar) & !3;
                                        let shift = ((addr & 3) * 8) as u32;
                                        exec.nvme.read32(off) >> shift
                                    } else if xhci_bar != 0
                                        && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE)
                                            .contains(&addr)
                                    {
                                        let off = (addr - xhci_bar) & !3;
                                        let shift = ((addr & 3) * 8) as u32;
                                        exec.xhci.read32(off, mmio_now) >> shift
                                    } else if e1000_bar != 0
                                        && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE)
                                            .contains(&addr)
                                    {
                                        let off = (addr - e1000_bar) & !3;
                                        let shift = ((addr & 3) * 8) as u32;
                                        let v = exec.e1000.read32(off) >> shift;
                                        apply_e1000_irq(
                                            &mut exec.pci,
                                            &mut exec.e1000,
                                            &mut exec.ioapic,
                                            apics,
                                        );
                                        v
                                    } else if bochs_mmio_bar != 0
                                        && (bochs_mmio_bar..bochs_mmio_bar + BOCHS_MMIO_SIZE)
                                            .contains(&addr)
                                    {
                                        let off = addr - bochs_mmio_bar;
                                        if (0x0500..0x0520).contains(&off) {
                                            let reg = ((off - 0x0500) / 2) as u16;
                                            exec.vbe.write_index(reg);
                                            u32::from(exec.vbe.read_data())
                                        } else {
                                            0
                                        }
                                    } else if (IOAPIC_MMIO_BASE
                                        ..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE)
                                        .contains(&addr)
                                    {
                                        exec.ioapic.read32(addr - IOAPIC_MMIO_BASE)
                                    } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE)
                                        .contains(&addr)
                                    {
                                        let off = addr - HPET_MMIO_BASE;
                                        let val64 = exec.hpet.read64(off & !7, mmio_now);
                                        if (off & 4) != 0 {
                                            (val64 >> 32) as u32
                                        } else {
                                            val64 as u32
                                        }
                                    } else if (LAPIC_BASE..LAPIC_END).contains(&addr) {
                                        let off = (addr - LAPIC_BASE) as u32;
                                        if off == 0x80 {
                                            let v_tpr = unsafe { rd_u32(vmcb, VMCB_INT_CTL) } & 0xF;
                                            let _ =
                                                apics[me].lapic.write32(0x80, v_tpr << 4, mmio_tsc);
                                        }
                                        apics[me].lapic.read32(off, mmio_tsc, &apics[me].irr)
                                    } else if (0x000A_0000..0x000C_0000).contains(&addr) {
                                        0
                                    } else {
                                        0xFFFF_FFFF
                                    };
                                    Some(u64::from(v32))
                                }
                                UefiMmioOp::Write(addr, width, val) => {
                                    let w_bytes = match width {
                                        AccessWidth::Byte => 1,
                                        AccessWidth::Word => 2,
                                        AccessWidth::Dword => 4,
                                    };
                                    if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                                        let eoff = addr - ecam_base;
                                        exec.pci.write_ecam(eoff, w_bytes, val);
                                        pci_bar_changed = true;
                                        let bus = (eoff >> 20) & 0xFF;
                                        let dev = (eoff >> 15) & 0x1F;
                                        let func = (eoff >> 12) & 0x07;
                                        if bus == 0 && func == 0 && dev == 5 {
                                            let mut e1000_mem = SharedNvmeMem {
                                                npt,
                                                mem: guest_mem,
                                                vm_id,
                                            };
                                            sync_e1000_pci_write(
                                                &mut exec.pci,
                                                &mut exec.e1000,
                                                &mut exec.eth_bridge,
                                                agent_host,
                                                win_binding,
                                                net_lease,
                                                net_recovery,
                                                mmio_now,
                                                &mut e1000_mem,
                                                &mut exec.ioapic,
                                                apics,
                                            );
                                        } else if bus == 0 && func == 0 && (dev == 3 || dev == 4) {
                                            let mut ctx = NvmeIrqCtx {
                                                pci: &mut exec.pci,
                                                nvme: &mut exec.nvme,
                                                xhci: &mut exec.xhci,
                                                ioapic: &mut exec.ioapic,
                                                apics,
                                                nvme_trace,
                                                exits,
                                            };
                                            if dev == 3 {
                                                ctx.after_pci_write(
                                                    "ecam_nvme",
                                                    (eoff & 0xFFF) as u16,
                                                    w_bytes,
                                                    u64::from(val),
                                                );
                                            } else {
                                                ctx.after_xhci_pci_write();
                                            }
                                        }
                                        Some(0)
                                    } else if nvme_bar != 0
                                        && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE)
                                            .contains(&addr)
                                    {
                                        let off = (addr - nvme_bar) & !3;
                                        let mut nvme_mem = SharedNvmeMem {
                                            npt,
                                            mem: guest_mem,
                                            vm_id,
                                        };
                                        NvmeIrqCtx {
                                            pci: &mut exec.pci,
                                            nvme: &mut exec.nvme,
                                            xhci: &mut exec.xhci,
                                            ioapic: &mut exec.ioapic,
                                            apics,
                                            nvme_trace,
                                            exits,
                                        }
                                        .write_nvme_dword(
                                            off,
                                            val,
                                            &mut nvme_mem,
                                            &mut *disk,
                                        );
                                        Some(0)
                                    } else if xhci_bar != 0
                                        && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE)
                                            .contains(&addr)
                                    {
                                        let off = (addr - xhci_bar) & !3;
                                        let mut xhci_mem = SharedNvmeMem {
                                            npt,
                                            mem: guest_mem,
                                            vm_id,
                                        };
                                        NvmeIrqCtx {
                                            pci: &mut exec.pci,
                                            nvme: &mut exec.nvme,
                                            xhci: &mut exec.xhci,
                                            ioapic: &mut exec.ioapic,
                                            apics,
                                            nvme_trace,
                                            exits,
                                        }
                                        .write_xhci_dword(
                                            off,
                                            val,
                                            &mut xhci_mem,
                                        );
                                        Some(0)
                                    } else if e1000_bar != 0
                                        && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE)
                                            .contains(&addr)
                                    {
                                        let off = (addr - e1000_bar) & !3;
                                        let shift = ((addr & 3) * 8) as u32;
                                        let wval = match width {
                                            AccessWidth::Dword => val,
                                            AccessWidth::Byte | AccessWidth::Word => {
                                                let mask = if width == AccessWidth::Byte {
                                                    0xFFu32 << shift
                                                } else {
                                                    0xFFFFu32 << shift
                                                };
                                                if matches!(
                                                    off,
                                                    0x0014
                                                        | 0x0020
                                                        | 0x00C0
                                                        | 0x00C8
                                                        | 0x00D0
                                                        | 0x00D8
                                                        | 0x2818
                                                        | 0x3818
                                                ) {
                                                    (val << shift) & mask
                                                } else {
                                                    (exec.e1000.read32(off) & !mask)
                                                        | ((val << shift) & mask)
                                                }
                                            }
                                        };
                                        let mut e1000_mem = SharedNvmeMem {
                                            npt,
                                            mem: guest_mem,
                                            vm_id,
                                        };
                                        let mut lease_lost = false;
                                        exec.e1000.write32(off, wval, &mut e1000_mem, |frame| {
                                            if forward_e1000_tx_frame(
                                                frame,
                                                &mut exec.eth_bridge,
                                                agent_host,
                                                win_binding,
                                                net_lease,
                                                net_recovery,
                                                mmio_now,
                                            ) {
                                                lease_lost = true;
                                            }
                                        });
                                        if lease_lost {
                                            exec.e1000.set_link_up(false);
                                        }
                                        apply_e1000_irq(
                                            &mut exec.pci,
                                            &mut exec.e1000,
                                            &mut exec.ioapic,
                                            apics,
                                        );
                                        Some(0)
                                    } else if bochs_mmio_bar != 0
                                        && (bochs_mmio_bar..bochs_mmio_bar + BOCHS_MMIO_SIZE)
                                            .contains(&addr)
                                    {
                                        let off = addr - bochs_mmio_bar;
                                        if (0x0500..0x0520).contains(&off) {
                                            let reg = ((off - 0x0500) / 2) as u16;
                                            exec.vbe.write_index(reg);
                                            exec.vbe.write_data(val as u16);
                                        }
                                        Some(0)
                                    } else if (IOAPIC_MMIO_BASE
                                        ..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE)
                                        .contains(&addr)
                                    {
                                        if let Some(deliv) =
                                            exec.ioapic.write32(addr - IOAPIC_MMIO_BASE, val)
                                        {
                                            apics.from_ioapic(deliv);
                                        }
                                        Some(0)
                                    } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE)
                                        .contains(&addr)
                                    {
                                        let off = addr - HPET_MMIO_BASE;
                                        exec.hpet.write32(off, val, mmio_now);
                                        Some(0)
                                    } else if (LAPIC_BASE..LAPIC_END).contains(&addr) {
                                        let off = (addr - LAPIC_BASE) as u32;
                                        if off == 0xB0
                                            && let Some(vec) = apics[me].lapic.highest_isr()
                                            && let Some(deliv) = exec.ioapic.eoi(vec)
                                        {
                                            apics.from_ioapic(deliv);
                                            push_capped_trace_with(nvme_trace, 64, |line| {
                                                write_eoi_retrigger_trace_into(
                                                    line,
                                                    exits,
                                                    "mmio",
                                                    deliv.vector,
                                                );
                                            });
                                        }
                                        let act = apics[me].lapic.write32(off, val, mmio_tsc);
                                        apics.send(act);
                                        if off == 0x80 {
                                            unsafe {
                                                let cur = rd_u32(vmcb, VMCB_INT_CTL);
                                                wr_u32(
                                                    vmcb,
                                                    VMCB_INT_CTL,
                                                    (cur & !0xFF) | ((val >> 4) & 0xF),
                                                );
                                            }
                                        }
                                        Some(0)
                                    } else {
                                        Some(0)
                                    }
                                }
                            },
                        };
                        let len = emulate_uefi_mmio(&code, &mmio_ctx, &mut gprs, &mut mmio_bus);
                        (len, mmio_bus.ram_tlb_flush)
                    };
                    array_to_regs(&gprs, &mut rax, &mut rsp, &mut p.regs);
                    if ram_tlb_flush {
                        unsafe {
                            wr_u8(vmcb, VMCB_TLB_CONTROL, 1);
                        }
                    }

                    if pci_bar_changed {
                        let new_fb = exec.pci.bochs_fb_bar();
                        let ecam_hit = exec.pci.pciexbar().is_some_and(|(eb, es)| {
                            new_fb < eb + es && new_fb + BOCHS_FB_SIZE > eb
                        });
                        if !ecam_hit
                            && new_fb != b.bochs_fb_gpa
                            && new_fb != 0
                            && new_fb.is_multiple_of(PAGE_2M)
                            && remap_bochs_fb(npt, b.bochs_fb_gpa, new_fb, fb_frames).is_ok()
                        {
                            kprintln!(
                                "[uefi] Bochs FB BAR0 remapped {:#x} -> {:#x}",
                                b.bochs_fb_gpa,
                                new_fb
                            );
                            b.bochs_fb_gpa = new_fb;
                            unsafe {
                                wr_u8(vmcb, VMCB_TLB_CONTROL, 1);
                            }
                        }
                    }

                    if let Some(ilen) = decoded_len {
                        unsafe {
                            wr_u64(vmcb, SAVE_RAX, rax);
                            wr_u64(vmcb, SAVE_RSP, rsp);
                            wr_u64(vmcb, SAVE_RIP, rip.wrapping_add(ilen));
                        }
                    } else {
                        write_uefi_mmio_insn_err_into(
                            last_error,
                            [code[0], code[1], code[2], code[3]],
                            rip,
                            gpa,
                            long_mode,
                            cs_default_32,
                        );
                        b.shutdown_reason = String::from("unsupported_mmio_insn");
                        return Ok(Some(Slice::Ended));
                    }
                }
            }
            other => {
                write_uefi_unexpected_vmexit_err_into(
                    last_error, other, exit_info1, exit_info2, rip,
                );
                write_uefi_vmexit_shutdown_reason_into(&mut b.shutdown_reason, other);
                return Ok(Some(Slice::Ended));
            }
        }

        if !b.logged_vbe && (exec.vbe.enable & 1) != 0 {
            b.logged_vbe = true;
            kprintln!(
                "[uefi] Bochs VBE GOP enabled: {}x{}x{} @ {:#x} (exit #{})",
                exec.vbe.xres,
                exec.vbe.yres,
                exec.vbe.bpp,
                b.bochs_fb_gpa,
                exits
            );
        }
        if !b.logged_nvme && disk.stats().0 > 0 {
            b.logged_nvme = true;
            kprintln!(
                "[uefi] Virtual NVMe active: reads={} writes={} bar0={:#x} (exit #{})",
                disk.stats().0,
                disk.stats().1,
                exec.pci.nvme_bar(),
                exits
            );
        }
        if !b.logged_tablet && exec.xhci.tablet_active() {
            b.logged_tablet = true;
            kprintln!(
                "[uefi] Virtual xHCI USB HID Absolute Tablet active: bar0={:#x} cmds={} ep0={} resets={} (exit #{})",
                exec.pci.xhci_bar(),
                exec.xhci.total_commands(),
                exec.xhci.total_ep0_transfers(),
                exec.xhci.port_reset_count(),
                exits
            );
        }
        if !b.logged_e1000 && exec.eth_bridge.stats().dhcp_acks > 0 {
            b.logged_e1000 = true;
            kprintln!(
                "[uefi] Virtual e1000 active: bar0={:#x} io={:#x} link={} tx={} rx={} dhcp_acks={} arp={} (exit #{})",
                exec.pci.e1000_bar(),
                exec.pci.e1000_io_bar(),
                exec.e1000.link_up(),
                exec.e1000.total_tx_frames(),
                exec.e1000.total_rx_frames(),
                exec.eth_bridge.stats().dhcp_acks,
                exec.eth_bridge.stats().arp_replies,
                exits
            );
        }
        // Cooperative yield every 4 ms OR 2,048 exits so CranOS UI, networking, audio, and CranVR
        // stay responsive even under tight guest spin/MMIO loops.
        let post_ns = cpu::now_nanos();
        let ran_ns = post_ns.saturating_sub(p.slice_start_ns);
        if p.slice_exits >= SLICE_MAX_EXITS
            || ran_ns >= SLICE_BUDGET_NS
            || core.must_leave(ran_ns)
            || p.gives_way
        {
            p.gives_way = false;
            if p.slice_exits > 0 {
                crate::power::note_guest_activity(false);
            }
            if me != 0 {
                p.hlt.on_yield();
                return Ok(Some(Slice::Preempted));
            }
            s.report(b, p, post_ns, false);
            p.hlt.on_yield();
            s.yielded_ns = Some(cpu::now_nanos());
            return Ok(Some(Slice::Preempted));
        }
        Ok(None)
    }
}

pub(super) fn clock_zone(role: Role) -> Zone {
    if role == Role::Desktop {
        crate::local_time::zone()
    } else {
        Zone::UTC
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn uefi_io_read(
    port: u16,
    width: u8,
    now_ns: u64,
    clock_zone: Zone,
    uart: &mut Uart16550,
    cmos: &mut VirtualCmos,
    fw_cfg: &mut FwCfg,
    pci: &mut VirtualPciBus,
    vbe: &mut BochsVbe,
    acpi_pm: &AcpiPm,
    legacy: &mut LegacyPcState,
) -> u32 {
    match port {
        0x03F8..=0x03FF => uart.read_port(port) as u32,
        0x0402 => 0xE9, // QEMU/OVMF debugcon presence probe!
        0x0071 => u32::from(cmos.answer(
            crate::local_time::unix_now().map(|unix| RtcUtc::from_local(unix, clock_zone)),
        )),
        0x0CF8 => pci.read_cf8(),
        0x0CFC..=0x0CFF => pci.read_cfc(port - 0x0CFC, width),
        p if p == VBE_DISPI_DATA_PORT => u32::from(vbe.read_data()),
        p if p == FW_CFG_DATA_PORT => u32::from(fw_cfg.read_data_byte()),
        p if p == FW_CFG_DMA_HI_PORT || p == FW_CFG_DMA_LO_PORT => fw_cfg.read_dma_sig(port),
        p if {
            let pm = pci.pmbase();
            (pm..pm.saturating_add(0x40)).contains(&p)
        } =>
        {
            acpi_pm.read_offset(port - pci.pmbase(), now_ns)
        }
        0x0020..=0x0021
        | 0x0040..=0x0043
        | 0x0060..=0x0064
        | 0x0092
        | 0x00A0..=0x00A1
        | 0x03B0..=0x03DF => u32::from(legacy.read_port(port, now_ns)),
        p if p == ACPI_RESET_PORT => u32::from(legacy.read_port(p, now_ns)),
        _ => 0xFFFF_FFFF,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn uefi_io_write(
    port: u16,
    width: u8,
    val: u32,
    uart: &mut Uart16550,
    serial_out: &mut Vec<u8>,
    debug_out: &mut Vec<u8>,
    cmos: &mut VirtualCmos,
    fw_cfg: &mut FwCfg,
    pci: &mut VirtualPciBus,
    vbe: &mut BochsVbe,
    acpi_pm: &mut AcpiPm,
    legacy: &mut LegacyPcState,
    npt: &mut NptTable,
    guest_mem: &GuestMemTable,
    vm_id: SparseVmId,
    bochs_fb_gpa: &mut u64,
    fb_frames: &[u64; BOCHS_FB_FRAMES],
) -> bool {
    let mut fb_remapped = false;
    match port {
        0x03F8..=0x03FF => uart.write_port(port, val as u8, serial_out),
        0x0402 => push_capped_log(debug_out, val as u8),
        0x0070 => cmos.write_index(val as u8),
        0x0071 => cmos.write_data(val as u8),
        0x0CF8 => pci.write_cf8(val),
        0x0CFC..=0x0CFF => {
            pci.write_cfc(port - 0x0CFC, width, val);
            let new_fb = pci.bochs_fb_bar();
            let ecam_hit = pci
                .pciexbar()
                .is_some_and(|(eb, es)| new_fb < eb + es && new_fb + BOCHS_FB_SIZE > eb);
            if !ecam_hit
                && new_fb != *bochs_fb_gpa
                && new_fb != 0
                && new_fb.is_multiple_of(PAGE_2M)
                && remap_bochs_fb(npt, *bochs_fb_gpa, new_fb, fb_frames).is_ok()
            {
                *bochs_fb_gpa = new_fb;
                fb_remapped = true;
            }
        }
        p if p == VBE_DISPI_INDEX_PORT => vbe.write_index(val as u16),
        p if p == VBE_DISPI_DATA_PORT => vbe.write_data(val as u16),
        p if p == FW_CFG_SEL_PORT => fw_cfg.write_selector(val as u16),
        p if p == FW_CFG_DMA_HI_PORT => fw_cfg.write_dma_hi(val),
        p if p == FW_CFG_DMA_LO_PORT => {
            let npt_cell = core::cell::RefCell::new(npt);
            fw_cfg.execute_dma(
                val,
                |gpa, dst| {
                    let _ =
                        npt_cell
                            .borrow_mut()
                            .ensure_ram_range_mapped_with(gpa, dst.len(), || {
                                mem::alloc_sparse_guest_frame(vm_id)
                            });
                    unsafe { guest_mem.read_bytes(gpa, dst) }
                },
                |gpa, src| write_guest(&mut npt_cell.borrow_mut(), guest_mem, vm_id, gpa, src),
            );
        }
        p if {
            let pm = pci.pmbase();
            (pm..pm.saturating_add(0x40)).contains(&p)
        } =>
        {
            acpi_pm.write_offset(port - pci.pmbase(), val);
            UEFI_ACPI_POWER_BUTTON_READY.store(acpi_pm.power_button_enabled(), Ordering::Release);
        }
        0x0020..=0x0021
        | 0x0040..=0x0043
        | 0x0060..=0x0064
        | 0x0092
        | 0x00A0..=0x00A1
        | 0x03B0..=0x03DF => legacy.write_port(port, val as u8),
        p if p == ACPI_RESET_PORT => legacy.write_port(p, val as u8),
        _ => {}
    }
    fb_remapped
}
