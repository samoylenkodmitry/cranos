use core::mem::offset_of;

use cranos_runtime::vtx_ept::VmcsField;
use cranos_runtime::vtx_mmio::{MmioReg, VtxArchRegs};

use super::super::instr::{vmread, vmwrite};

/// Guest general-purpose register bank saved and restored across `VMLAUNCH` / `VMRESUME`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxGuestRegs {
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rbp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
}

const _: () = {
    assert!(offset_of!(VtxGuestRegs, rax) == 0x00);
    assert!(offset_of!(VtxGuestRegs, rbx) == 0x08);
    assert!(offset_of!(VtxGuestRegs, rcx) == 0x10);
    assert!(offset_of!(VtxGuestRegs, rdx) == 0x18);
    assert!(offset_of!(VtxGuestRegs, rsi) == 0x20);
    assert!(offset_of!(VtxGuestRegs, rdi) == 0x28);
    assert!(offset_of!(VtxGuestRegs, rbp) == 0x30);
    assert!(offset_of!(VtxGuestRegs, r8) == 0x38);
    assert!(offset_of!(VtxGuestRegs, r9) == 0x40);
    assert!(offset_of!(VtxGuestRegs, r10) == 0x48);
    assert!(offset_of!(VtxGuestRegs, r11) == 0x50);
    assert!(offset_of!(VtxGuestRegs, r12) == 0x58);
    assert!(offset_of!(VtxGuestRegs, r13) == 0x60);
    assert!(offset_of!(VtxGuestRegs, r14) == 0x68);
    assert!(offset_of!(VtxGuestRegs, r15) == 0x70);
};

impl VtxGuestRegs {
    pub(in crate::vtx) fn read_mmio_reg(&self, reg: MmioReg) -> u64 {
        match reg {
            MmioReg::Rax => self.rax,
            MmioReg::Rcx => self.rcx,
            MmioReg::Rdx => self.rdx,
            MmioReg::Rbx => self.rbx,
            MmioReg::Rsp => unsafe { vmread(VmcsField::GuestRsp) }.unwrap_or(0),
            MmioReg::Rbp => self.rbp,
            MmioReg::Rsi => self.rsi,
            MmioReg::Rdi => self.rdi,
            MmioReg::R8 => self.r8,
            MmioReg::R9 => self.r9,
            MmioReg::R10 => self.r10,
            MmioReg::R11 => self.r11,
            MmioReg::R12 => self.r12,
            MmioReg::R13 => self.r13,
            MmioReg::R14 => self.r14,
            MmioReg::R15 => self.r15,
        }
    }

    pub(in crate::vtx) fn write_mmio_reg(&mut self, reg: MmioReg, val: u64) {
        match reg {
            MmioReg::Rax => self.rax = val,
            MmioReg::Rcx => self.rcx = val,
            MmioReg::Rdx => self.rdx = val,
            MmioReg::Rbx => self.rbx = val,
            MmioReg::Rsp => {
                let _ = unsafe { vmwrite(VmcsField::GuestRsp, val) };
            }
            MmioReg::Rbp => self.rbp = val,
            MmioReg::Rsi => self.rsi = val,
            MmioReg::Rdi => self.rdi = val,
            MmioReg::R8 => self.r8 = val,
            MmioReg::R9 => self.r9 = val,
            MmioReg::R10 => self.r10 = val,
            MmioReg::R11 => self.r11 = val,
            MmioReg::R12 => self.r12 = val,
            MmioReg::R13 => self.r13 = val,
            MmioReg::R14 => self.r14 = val,
            MmioReg::R15 => self.r15 = val,
        }
    }

    pub(in crate::vtx) fn to_arch_regs(self) -> VtxArchRegs {
        VtxArchRegs {
            rax: self.rax,
            rbx: self.rbx,
            rcx: self.rcx,
            rdx: self.rdx,
            rsi: self.rsi,
            rdi: self.rdi,
            rbp: self.rbp,
            r8: self.r8,
            r9: self.r9,
            r10: self.r10,
            r11: self.r11,
            r12: self.r12,
            r13: self.r13,
            r14: self.r14,
            r15: self.r15,
        }
    }

    pub(in crate::vtx) fn from_arch_regs(r: VtxArchRegs) -> Self {
        Self {
            rax: r.rax,
            rbx: r.rbx,
            rcx: r.rcx,
            rdx: r.rdx,
            rsi: r.rsi,
            rdi: r.rdi,
            rbp: r.rbp,
            r8: r.r8,
            r9: r.r9,
            r10: r.r10,
            r11: r.r11,
            r12: r.r12,
            r13: r.r13,
            r14: r.r14,
            r15: r.r15,
        }
    }
}
