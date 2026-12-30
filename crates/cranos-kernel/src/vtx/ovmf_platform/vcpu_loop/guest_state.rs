use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_ept::{CR0_PG, EFER_LMA, VmcsField};

use crate::vtx::vcpu::VtxVcpu;
use crate::vtx::vmx_ops::{InveptKind, invept, vmread, vmwrite};

impl VtxVcpu {
    pub(in crate::vtx) fn invalidate_ept(&self) -> Result<(), String> {
        if self.caps.invept_single_context {
            unsafe { invept(InveptKind::SingleContext, self.ept.eptp()) }
                .map_err(|err| format!("INVEPT(single) failed: {err:?}"))?;
        } else if self.caps.invept_all_context {
            unsafe { invept(InveptKind::AllContext, 0) }
                .map_err(|err| format!("INVEPT(all) failed: {err:?}"))?;
        }
        Ok(())
    }

    pub(in crate::vtx) fn read_guest_gpa_u32(&self, gpa: u64) -> Option<u32> {
        let mut b = [0u8; 4];
        self.read_guest_gpa_slice(gpa, &mut b)
            .then(|| u32::from_le_bytes(b))
    }

    pub(in crate::vtx) fn translate_any_mode_gva(
        &self,
        cr0: u64,
        cr3: u64,
        cr4: u64,
        efer: u64,
        gva: u64,
    ) -> Option<u64> {
        if (cr0 & CR0_PG) == 0 {
            return Some(gva & 0xFFFF_FFFF);
        }
        if (efer & EFER_LMA) != 0 {
            return self.translate_guest_gva_to_gpa(cr3, gva);
        }
        let va32 = gva & 0xFFFF_FFFF;
        if (cr4 & (1 << 5)) != 0 {
            const MASK: u64 = 0x000F_FFFF_FFFF_F000;
            let pdpt = cr3 & 0xFFFF_FFE0;
            let e3 = self.read_guest_gpa_u64(pdpt + ((va32 >> 30) & 3) * 8)?;
            if (e3 & 1) == 0 {
                return None;
            }
            let e2 = self.read_guest_gpa_u64((e3 & MASK) + ((va32 >> 21) & 0x1FF) * 8)?;
            if (e2 & 1) == 0 {
                return None;
            }
            if (e2 & (1 << 7)) != 0 {
                return Some((e2 & 0x000F_FFFF_FFE0_0000) | (va32 & 0x001F_FFFF));
            }
            let e1 = self.read_guest_gpa_u64((e2 & MASK) + ((va32 >> 12) & 0x1FF) * 8)?;
            if (e1 & 1) == 0 {
                return None;
            }
            Some((e1 & MASK) | (va32 & 0xFFF))
        } else {
            let pd = cr3 & 0xFFFF_F000;
            let pde = u64::from(self.read_guest_gpa_u32(pd + ((va32 >> 22) & 0x3FF) * 4)?);
            if (pde & 1) == 0 {
                return None;
            }
            if (pde & (1 << 7)) != 0 {
                return Some((pde & 0xFFC0_0000) | (va32 & 0x003F_FFFF));
            }
            let pte = u64::from(
                self.read_guest_gpa_u32((pde & 0xFFFF_F000) + ((va32 >> 12) & 0x3FF) * 4)?,
            );
            if (pte & 1) == 0 {
                return None;
            }
            Some((pte & 0xFFFF_F000) | (va32 & 0xFFF))
        }
    }

    pub(in crate::vtx) fn fetch_any_mode_insn(
        &self,
        cr0: u64,
        cr3: u64,
        cr4: u64,
        efer: u64,
        cs_base: u64,
        rip: u64,
    ) -> Option<[u8; 15]> {
        let linear = if (efer & EFER_LMA) != 0 {
            rip
        } else {
            cs_base.wrapping_add(rip) & 0xFFFF_FFFF
        };
        let mut out = [0u8; 15];
        let mut got = 0usize;
        for (i, slot) in out.iter_mut().enumerate() {
            let cur = linear.wrapping_add(i as u64);
            let Some(gpa) = self.translate_any_mode_gva(cr0, cr3, cr4, efer, cur) else {
                break;
            };
            let mut byte = [0u8; 1];
            if !self.read_guest_gpa_slice(gpa, &mut byte) {
                break;
            }
            *slot = byte[0];
            got += 1;
        }
        (got > 0).then_some(out)
    }

    pub(in crate::vtx) fn gprs_to_array(&self) -> [u64; 16] {
        let rsp = unsafe { vmread(VmcsField::GuestRsp) }.unwrap_or(0);
        [
            self.regs.rax,
            self.regs.rcx,
            self.regs.rdx,
            self.regs.rbx,
            rsp,
            self.regs.rbp,
            self.regs.rsi,
            self.regs.rdi,
            self.regs.r8,
            self.regs.r9,
            self.regs.r10,
            self.regs.r11,
            self.regs.r12,
            self.regs.r13,
            self.regs.r14,
            self.regs.r15,
        ]
    }

    pub(in crate::vtx) fn array_to_gprs(&mut self, a: &[u64; 16]) {
        self.regs.rax = a[0];
        self.regs.rcx = a[1];
        self.regs.rdx = a[2];
        self.regs.rbx = a[3];
        let _ = unsafe { vmwrite(VmcsField::GuestRsp, a[4]) };
        self.regs.rbp = a[5];
        self.regs.rsi = a[6];
        self.regs.rdi = a[7];
        self.regs.r8 = a[8];
        self.regs.r9 = a[9];
        self.regs.r10 = a[10];
        self.regs.r11 = a[11];
        self.regs.r12 = a[12];
        self.regs.r13 = a[13];
        self.regs.r14 = a[14];
        self.regs.r15 = a[15];
    }
}
