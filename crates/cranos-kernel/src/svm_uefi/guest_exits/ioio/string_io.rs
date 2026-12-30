use crate::svm::{
    EFER_LMA, SAVE_CR0, SAVE_CR3, SAVE_CR4, SAVE_DS, SAVE_EFER, SAVE_ES, SAVE_RFLAGS, SAVE_RIP,
    VMCB_CLEAN_NP, VMCB_TLB_CONTROL, rd_u64, wr_u8, wr_u64,
};
use crate::svm_uefi::api::{Boot, Guest};
use crate::svm_uefi::disks::write_guest;
use crate::svm_uefi::platform::translate_any_mode;
use crate::svm_uefi::processors::Processor;

use super::dispatch::IoAccess;

impl Guest<'_> {
    pub(super) fn handle_string_ioio(&mut self, b: &mut Boot, p: &mut Processor, io: IoAccess) {
        let vmcb = p.vmcb;
        let vm_id = b.vm_id;
        let cr0 = unsafe { rd_u64(vmcb, SAVE_CR0) };
        let cr3 = unsafe { rd_u64(vmcb, SAVE_CR3) };
        let cr4 = unsafe { rd_u64(vmcb, SAVE_CR4) };
        let efer = unsafe { rd_u64(vmcb, SAVE_EFER) };
        let rflags = unsafe { rd_u64(vmcb, SAVE_RFLAGS) };
        let es_base = unsafe { rd_u64(vmcb, SAVE_ES + 8) };
        let ds_base = unsafe { rd_u64(vmcb, SAVE_DS + 8) };
        let dir_neg = (rflags & (1 << 10)) != 0;
        let step = u64::from(io.width);
        let addr_mask: u64 = if (io.exit_info1 & (1 << 7)) != 0 {
            0xFFFF
        } else if (io.exit_info1 & (1 << 8)) != 0 {
            0xFFFF_FFFF
        } else {
            u64::MAX
        };
        let mut rem = if io.is_rep { p.regs.rcx & addr_mask } else { 1 };
        let count = rem.min(4096);
        let mut fb_remapped = false;
        for _ in 0..count {
            if io.is_in {
                let val = self.read_io_port(b, io.port, io.width, io.now);
                let idx = p.regs.rdi & addr_mask;
                let gva = if (efer & EFER_LMA) != 0 {
                    idx
                } else {
                    es_base.wrapping_add(idx)
                };
                if let Some(gpa) =
                    unsafe { translate_any_mode(&b.guest_mem, cr0, cr3, cr4, efer, gva) }
                {
                    let bytes = &val.to_le_bytes()[..usize::from(io.width)];
                    write_guest(&mut b.npt, &b.guest_mem, vm_id, gpa, bytes);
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
                    unsafe { translate_any_mode(&b.guest_mem, cr0, cr3, cr4, efer, gva) }
                {
                    let _ = unsafe {
                        b.guest_mem
                            .read_bytes(gpa, &mut bytes[..usize::from(io.width)])
                    };
                }
                let val = u32::from_le_bytes(bytes);
                if self.write_io_port(b, io.port, io.width, val, io.now) {
                    fb_remapped = true;
                }
                let next_idx = if dir_neg {
                    idx.wrapping_sub(step)
                } else {
                    idx.wrapping_add(step)
                } & addr_mask;
                p.regs.rsi = (p.regs.rsi & !addr_mask) | next_idx;
            }
            if io.is_rep {
                rem = rem.saturating_sub(1);
                p.regs.rcx = (p.regs.rcx & !addr_mask) | rem;
            }
            if b.exec.legacy.has_reset_request() || b.exec.acpi_pm.shutdown_requested {
                break;
            }
        }
        if fb_remapped {
            unsafe {
                wr_u8(vmcb, VMCB_TLB_CONTROL, 1);
            }
            p.vmcb_clean &= !VMCB_CLEAN_NP;
        }
        if !io.is_rep || rem == 0 {
            unsafe {
                wr_u64(vmcb, SAVE_RIP, io.exit_info2);
            }
        }
    }
}
