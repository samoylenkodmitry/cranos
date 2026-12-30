use alloc::string::String;

use crate::cpu;
use crate::svm::{SAVE_RAX, SAVE_RIP, VMCB_CLEAN_NP, VMCB_TLB_CONTROL, rd_u64, wr_u8, wr_u64};
use crate::svm_uefi::api::{Boot, Guest, Slice};
use crate::svm_uefi::processors::Processor;

#[derive(Clone, Copy)]
pub(super) struct IoAccess {
    pub(super) is_in: bool,
    pub(super) is_str: bool,
    pub(super) is_rep: bool,
    pub(super) width: u8,
    pub(super) port: u16,
    pub(super) exit_info1: u64,
    pub(super) exit_info2: u64,
    pub(super) now: u64,
}

impl IoAccess {
    fn from_exit(exit_info1: u64, exit_info2: u64, now: u64) -> Self {
        let width = if (exit_info1 & (1 << 4)) != 0 {
            1
        } else if (exit_info1 & (1 << 5)) != 0 {
            2
        } else {
            4
        };
        Self {
            is_in: (exit_info1 & 1) != 0,
            is_str: (exit_info1 & (1 << 2)) != 0,
            is_rep: (exit_info1 & (1 << 3)) != 0,
            width,
            port: ((exit_info1 >> 16) & 0xFFFF) as u16,
            exit_info1,
            exit_info2,
            now,
        }
    }
}

impl Guest<'_> {
    pub(in crate::svm_uefi::guest_exits) fn handle_ioio(
        &mut self,
        b: &mut Boot,
        p: &mut Processor,
        exit_info1: u64,
        exit_info2: u64,
    ) -> Result<Option<Slice>, String> {
        let io = IoAccess::from_exit(exit_info1, exit_info2, cpu::now_nanos());
        let vmcb = p.vmcb;

        if io.is_str {
            self.handle_string_ioio(b, p, io);
        } else if io.is_in {
            let val = self.read_io_port(b, io.port, io.width, io.now);
            unsafe {
                let cur = rd_u64(vmcb, SAVE_RAX);
                let next = match io.width {
                    1 => (cur & !0xFF) | u64::from(val & 0xFF),
                    2 => (cur & !0xFFFF) | u64::from(val & 0xFFFF),
                    _ => u64::from(val),
                };
                wr_u64(vmcb, SAVE_RAX, next);
                wr_u64(vmcb, SAVE_RIP, io.exit_info2);
            }
        } else {
            let val = unsafe { rd_u64(vmcb, SAVE_RAX) } as u32;
            let fb_remapped = self.write_io_port(b, io.port, io.width, val, io.now);
            unsafe {
                if fb_remapped {
                    wr_u8(vmcb, VMCB_TLB_CONTROL, 1);
                    p.vmcb_clean &= !VMCB_CLEAN_NP;
                }
                wr_u64(vmcb, SAVE_RIP, io.exit_info2);
            }
        }

        self.finish_ioio(b)
    }
}
