mod cpuid;
mod io_ports;
mod ioio;
mod mmio_ops;
mod msr;
mod npf;

use alloc::string::String;
use core::arch::asm;

use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    push_capped_trace_with, write_vmmcall_trace_into,
};
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    write_uefi_guest_fault_err_into, write_uefi_unexpected_vmexit_err_into,
    write_uefi_vmexit_shutdown_reason_into,
};

use super::api::*;
use super::processors::*;
use crate::cpu;
use crate::kprintln;
use crate::svm::{
    SAVE_CR0, SAVE_CS, SAVE_EFER, SAVE_RAX, SAVE_RIP, VMCB_CLEAN_INTERCEPTS, VMCB_CLEAN_TPR_IRQ,
    VMCB_EVENTINJ, VMCB_EXITCODE, VMCB_EXITINFO1, VMCB_EXITINFO2, VMCB_EXITINTINFO, VMCB_INT_CTL,
    VMCB_INT_SHADOW, VMCB_INTERCEPT_MISC1, VMCB_NEXT_RIP, VMEXIT_CPUID, VMEXIT_HLT, VMEXIT_INTR,
    VMEXIT_IOIO, VMEXIT_MSR, VMEXIT_NMI, VMEXIT_NPF, VMEXIT_PAUSE, VMEXIT_VMMCALL, VMEXIT_XSETBV,
    handle_guest_xsetbv, rd_u32, rd_u64, wr_u32, wr_u64,
};
use crate::svm_smp::Turn;

impl Guest<'_> {
    pub(super) fn after(
        &mut self,
        b: &mut Boot,
        p: &mut Processor,
        core: &mut Turn,
    ) -> Result<Option<Slice>, String> {
        let me = p.id;
        let vmcb = p.vmcb;
        b.draws = true;

        self.exits = self.exits.saturating_add(1);
        let exits = self.exits;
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
        self.last_exit_code = exit_code;
        self.last_rip = rip;

        if matches!(exit_code, VMEXIT_NPF | VMEXIT_IOIO)
            && let Some(slice) = waits_for_memory(
                &mut self.memory_question,
                &b.npt,
                self.cfg.role,
                self.net_binding,
                &self.win_title,
                p,
            )?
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
            VMEXIT_VINTR => {
                unsafe {
                    let v_tpr = rd_u32(vmcb, VMCB_INT_CTL) & 0xF;
                    wr_u32(vmcb, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
                    wr_u32(vmcb, VMCB_INT_CTL, self.base_int_ctl | v_tpr);
                }
                p.vmcb_clean &= !(VMCB_CLEAN_INTERCEPTS | VMCB_CLEAN_TPR_IRQ);
            }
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
                write_uefi_guest_fault_err_into(
                    &mut self.last_error,
                    exit_code,
                    rip,
                    cs_base,
                    cr0,
                    efer,
                );
                b.shutdown_reason = String::from("guest_fault");
                return Ok(Some(Slice::Ended));
            }
            VMEXIT_CPUID => {
                self.handle_cpuid(b, p, rip, next_rip);
            }
            VMEXIT_XSETBV => unsafe {
                handle_guest_xsetbv(vmcb, &p.regs, self.host_xsave, &mut p.xcr0);
            },
            VMEXIT_VMMCALL => {
                let call = (p.regs.rcx & 0xFFFF) as u16;
                match self.hypercalls.iter().position(|(known, _)| *known == call) {
                    Some(at) => self.hypercalls[at].1 += 1,
                    None if self.hypercalls.len() < MOST_HYPERCALLS => {
                        self.hypercalls.push((call, 1));
                    }
                    None => {}
                }
                // Another processor can hold the wanted lock and wait for a core. It gets this one.
                p.gives_way = call == HV_CALL_NOTIFY_LONG_SPIN_WAIT && b.apics.count() > 1;
                // CranOS offers the guest no other call. An answer "done" without the work would lose a flush
                // or an interrupt for another processor.
                let hv_status = if call == HV_CALL_NOTIFY_LONG_SPIN_WAIT {
                    0
                } else {
                    HV_STATUS_INVALID_HYPERCALL_CODE
                };
                if hv_status != 0 {
                    push_capped_trace_with(&mut self.trace_log, 32, |line| {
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
                if let Some(slice) = self.handle_msr(b, p, exit_info1, rip, next_rip)? {
                    return Ok(Some(slice));
                }
            }
            VMEXIT_IOIO => {
                b.periph_dirty = true;
                if let Some(slice) = self.handle_ioio(b, p, exit_info1, exit_info2)? {
                    return Ok(Some(slice));
                }
            }
            VMEXIT_NPF => {
                if let Some(slice) = self.handle_npf(b, p, exit_info1, exit_info2, rip)? {
                    return Ok(Some(slice));
                }
            }
            other => {
                write_uefi_unexpected_vmexit_err_into(
                    &mut self.last_error,
                    other,
                    exit_info1,
                    exit_info2,
                    rip,
                );
                write_uefi_vmexit_shutdown_reason_into(&mut b.shutdown_reason, other);
                return Ok(Some(Slice::Ended));
            }
        }

        let exec = &*b.exec;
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
        if !b.logged_nvme && self.disk.stats().0 > 0 {
            b.logged_nvme = true;
            kprintln!(
                "[uefi] Virtual NVMe active: reads={} writes={} bar0={:#x} (exit #{})",
                self.disk.stats().0,
                self.disk.stats().1,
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
            self.report(b, p, post_ns, false);
            p.hlt.on_yield();
            self.yielded_ns = Some(cpu::now_nanos());
            return Ok(Some(Slice::Preempted));
        }
        Ok(None)
    }
}
