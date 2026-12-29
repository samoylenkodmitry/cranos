use alloc::string::String;
use core::arch::x86_64::_rdtsc;

use cranos_runtime::guest_acpi::{ACPI_ECAM_BASE, ACPI_ECAM_SIZE};
use cranos_runtime::ioapic::{IOAPIC_MMIO_BASE, IOAPIC_MMIO_SIZE};
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    write_uefi_guest_mem_err_into, write_uefi_mmio_insn_err_into, write_uefi_npf_exec_err_into,
    write_uefi_npf_fetch_err_into,
};
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::uefi_mmio::{UefiMmioContext, emulate_uefi_mmio};
use cranos_runtime::virtual_nvme::VIRTUAL_NVME_BAR0_SIZE;
use cranos_runtime::win_platform::{BOCHS_FB_SIZE, HPET_MMIO_BASE, HPET_MMIO_SIZE};

use super::super::api::*;
use super::super::platform::*;
use super::super::processors::*;
use super::mmio_ops::{MmioDispatchCtx, dispatch_mmio_op};
use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::npt::NptTable;
use crate::svm::{
    EFER_LMA, SAVE_CR0, SAVE_CR3, SAVE_CR4, SAVE_CS, SAVE_DS, SAVE_EFER, SAVE_ES, SAVE_FS, SAVE_GS,
    SAVE_RAX, SAVE_RFLAGS, SAVE_RIP, SAVE_RSP, SAVE_SS, VMCB_CLEAN_NP, VMCB_TLB_CONTROL, rd_u16,
    rd_u64, read_vmcb_decode_assist_insn, wr_u8, wr_u64,
};

impl Guest<'_> {
    pub(super) fn handle_npf(
        &mut self,
        b: &mut Boot,
        p: &mut Processor,
        exit_info1: u64,
        exit_info2: u64,
        rip: u64,
    ) -> Result<Option<Slice>, String> {
        let vmcb = p.vmcb;
        let me = p.id;
        let vm_id = b.vm_id;
        let flash_gpa = self.flash_gpa;
        let win_binding = self.win_binding;
        let exits = self.exits;
        let Guest {
            ref mut agent_host,
            ref mut device_places,
            ref mut disk,
            ref mut last_error,
            ref mut net_lease,
            ref mut net_recovery,
            ref mut nvme_trace,
            ..
        } = *self;
        let Boot {
            ref mut npt,
            ref guest_mem,
            ref mut exec,
            ref mut apics,
            ref flash_frames,
            ref fb_frames,
            ref mut periph_dirty,
            ref mut mmio_counts,
            ..
        } = *b;
        let exec = &mut **exec;

        let gpa = exit_info2;
        let frame = || mem::alloc_sparse_guest_frame(vm_id);
        let is_cow = (exit_info1 & 3) == 3 && npt.is_cow_gpa(gpa);
        let is_demand = !is_cow && (exit_info1 & 1) == 0;
        // Bit 0: the page is there. Bit 1: a write. The walk through the page tables of the
        // guest also writes, and then `gpa` is the place of the table.
        let handled = if is_cow {
            npt.fault_cow_write_with(gpa, frame, || {})
        } else if is_demand {
            npt.fault_demand_ram_with_zeroed(gpa, || mem::alloc_sparse_guest_frame_zeroed(vm_id))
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
            if !is_demand {
                unsafe {
                    wr_u8(vmcb, VMCB_TLB_CONTROL, self.flush_tlb_ctrl);
                }
                p.vmcb_clean &= !VMCB_CLEAN_NP;
                p.flushed_moves = npt.cow_fault_count();
            }
            return Ok(None);
        }
        if (exit_info1 & (1 << 4)) != 0 {
            // Instruction-fetch NPF to unmapped physical memory — fail closed cleanly!
            let cs_base = unsafe { rd_u64(vmcb, SAVE_CS + 8) };
            write_uefi_npf_exec_err_into(last_error, rip, cs_base, gpa, exit_info1);
            b.shutdown_reason = String::from("npf_exec_fault");
            return Ok(Some(Slice::Ended));
        }

        device_places[self.device_uses % device_places.len()] = gpa;
        self.device_uses += 1;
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

        let Some(code) = (unsafe { read_vmcb_decode_assist_insn(vmcb) })
            .map(|(buf, _)| buf)
            .or_else(|| unsafe {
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
            })
        else {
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
        // Only MMIO targeting window/network/USB/PCI-config devices needs an immediate peripheral
        // poll; LAPIC timer, HPET, IOAPIC, and NVMe accesses never produce display/network work
        // and must not trigger 8k+ redundant polls or disable the lock-free private-MSR fast path.
        let non_periph_mmio = (LAPIC_BASE..LAPIC_END).contains(&gpa)
            || (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&gpa)
            || (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&gpa)
            || (nvme_bar != 0 && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&gpa));
        if !non_periph_mmio {
            *periph_dirty = true;
        }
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
            let mut dispatch_ctx = MmioDispatchCtx {
                vmcb,
                vmcb_clean: &mut p.vmcb_clean,
                me,
                assist_page: p.assist_page,
                lazy_eoi_active: &mut p.lazy_eoi_active,
                vm_id,
                exits,
                mmio_now,
                mmio_tsc,
                nvme_bar,
                xhci_bar,
                e1000_bar,
                bochs_mmio_bar,
                ecam_base,
                ecam_size,
                win_binding,
                exec,
                apics,
                guest_mem,
                disk,
                agent_host,
                net_lease,
                net_recovery,
                nvme_trace,
                mmio_counts,
                pci_bar_changed: &mut pci_bar_changed,
            };
            let mut mmio_bus = SvmUefiMmioBus {
                npt,
                guest_mem,
                vm_id,
                cr0,
                cr3,
                cr4,
                efer,
                ram_tlb_flush: false,
                mmio_fn: |op, npt: &mut NptTable| dispatch_mmio_op(op, npt, &mut dispatch_ctx),
            };
            let len = emulate_uefi_mmio(&code, &mmio_ctx, &mut gprs, &mut mmio_bus);
            (len, mmio_bus.ram_tlb_flush)
        };
        array_to_regs(&gprs, &mut rax, &mut rsp, &mut p.regs);
        if ram_tlb_flush {
            unsafe {
                wr_u8(vmcb, VMCB_TLB_CONTROL, self.flush_tlb_ctrl);
            }
            p.vmcb_clean &= !VMCB_CLEAN_NP;
        }

        if pci_bar_changed {
            let new_fb = exec.pci.bochs_fb_bar();
            let ecam_hit = exec
                .pci
                .pciexbar()
                .is_some_and(|(eb, es)| new_fb < eb + es && new_fb + BOCHS_FB_SIZE > eb);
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
                    wr_u8(vmcb, VMCB_TLB_CONTROL, self.flush_tlb_ctrl);
                }
                p.vmcb_clean &= !VMCB_CLEAN_NP;
            }
        }

        if let Some(ilen) = decoded_len {
            unsafe {
                wr_u64(vmcb, SAVE_RAX, rax);
                wr_u64(vmcb, SAVE_RSP, rsp);
                wr_u64(vmcb, SAVE_RIP, rip.wrapping_add(ilen));
            }
            Ok(None)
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
            Ok(Some(Slice::Ended))
        }
    }
}
