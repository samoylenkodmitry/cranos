use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::write_uefi_warm_reset_limit_err_into;
use cranos_runtime::virtual_e1000::VIRTUAL_E1000_IO_SIZE;
use cranos_runtime::win_platform::WarmResetOutcome;

use super::super::api::*;
use super::super::device_events::*;
use super::super::disks::*;
use super::super::platform::*;
use super::super::processors::*;
use super::io_ports::{clock_zone, uefi_io_read, uefi_io_write};
use crate::cpu;
use crate::svm::{
    EFER_LMA, SAVE_CR0, SAVE_CR3, SAVE_CR4, SAVE_DS, SAVE_EFER, SAVE_ES, SAVE_RAX, SAVE_RFLAGS,
    SAVE_RIP, VMCB_CLEAN_NP, VMCB_TLB_CONTROL, rd_u64, wr_u8, wr_u64,
};

impl Guest<'_> {
    pub(super) fn handle_ioio(
        &mut self,
        b: &mut Boot,
        p: &mut Processor,
        exit_info1: u64,
        exit_info2: u64,
    ) -> Result<Option<Slice>, String> {
        let vmcb = p.vmcb;
        let vm_id = b.vm_id;
        let cfg = self.cfg;
        let exits = self.exits;
        let win_binding = self.win_binding;
        let overlay_id = self.overlay_id;
        let deadline_ns = self.deadline_ns;
        let Guest {
            ref mut agent_host,
            ref mut debug_out,
            ref mut disk,
            ref mut last_error,
            ref mut net_lease,
            ref mut net_recovery,
            ref mut nvme_trace,
            ref mut serial_out,
            ref mut warm_resets,
            ..
        } = *self;
        let Boot {
            ref mut npt,
            ref guest_mem,
            ref mut exec,
            ref mut apics,
            ref fb_frames,
            ..
        } = *b;
        let exec = &mut **exec;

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
                        let _ =
                            unsafe { guest_mem.read_bytes(gpa, &mut bytes[..usize::from(width)]) };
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
                p.vmcb_clean &= !VMCB_CLEAN_NP;
            }
            if !is_rep || rem == 0 {
                unsafe {
                    wr_u64(vmcb, SAVE_RIP, exit_info2);
                }
            }
        } else if is_in {
            let e1000_io = exec.pci.e1000_io_bar();
            let val = if e1000_io != 0
                && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE)).contains(&port)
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
                && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE)).contains(&port)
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
                    p.vmcb_clean &= !VMCB_CLEAN_NP;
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
                        let (reason, diag) = record_fatal_cow_stop(overlay_id, reject, disk);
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
                    write_uefi_warm_reset_limit_err_into(last_error, limit, source.as_str());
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
        Ok(None)
    }
}
