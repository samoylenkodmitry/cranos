use super::super::shared::SmpShared;
use super::super::slots::{BASE_MISC1_INTERCEPTS, INTERCEPT_VINTR, V_IRQ_ARM};
use crate::svm::{
    EFER_LMA, EFER_LME, EFER_NXE, EFER_SVME, INTERCEPT_XSETBV, SAVE_CPL, SAVE_CR0, SAVE_CR3,
    SAVE_CR4, SAVE_CS, SAVE_DR6, SAVE_DR7, SAVE_DS, SAVE_EFER, SAVE_ES, SAVE_FS, SAVE_G_PAT,
    SAVE_GDTR, SAVE_GS, SAVE_IDTR, SAVE_LDTR, SAVE_RAX, SAVE_RFLAGS, SAVE_RIP, SAVE_RSP, SAVE_SS,
    SAVE_TR, V_INTR_MASKING, VMCB_CLEAN_INTERCEPTS, VMCB_CLEAN_TPR_IRQ, VMCB_GUEST_ASID,
    VMCB_INT_CTL, VMCB_INTERCEPT_EXCEPTIONS, VMCB_INTERCEPT_MISC1, VMCB_INTERCEPT_MISC2,
    VMCB_IOPM_BASE_PA, VMCB_MSRPM_BASE_PA, VMCB_N_CR3, VMCB_NP_ENABLE, VMCB_TLB_CONTROL, wr_u8,
    wr_u32, wr_u64, write_seg,
};

pub(super) unsafe fn init_vmcb_64_bsp(
    v: u64,
    shared: &SmpShared<'_>,
    entry_gpa: u64,
    initial_rsp: u64,
    intercept_xsetbv: bool,
    asid: u32,
) {
    unsafe {
        core::ptr::write_bytes(v as *mut u8, 0, 4096);
        wr_u32(v, VMCB_INTERCEPT_EXCEPTIONS, 1 << 8);
        wr_u32(v, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
        wr_u32(
            v,
            VMCB_INTERCEPT_MISC2,
            (1 << 0)
                | (1 << 1)
                | if intercept_xsetbv {
                    INTERCEPT_XSETBV
                } else {
                    0
                },
        );
        wr_u32(v, VMCB_INT_CTL, V_INTR_MASKING);
        wr_u64(v, VMCB_IOPM_BASE_PA, shared.iopm_pa);
        wr_u64(v, VMCB_MSRPM_BASE_PA, shared.msrpm_pa);
        wr_u32(v, VMCB_GUEST_ASID, asid.max(1));
        wr_u8(v, VMCB_TLB_CONTROL, 1);
        wr_u64(v, VMCB_NP_ENABLE, 1);
        wr_u64(v, VMCB_N_CR3, shared.npt_root_pa);

        // Linux GDT was written at GPA 0x1800 (`0x10` = 64-bit code, `0x18` = data).
        write_seg(v, SAVE_ES, 0x18, 0x0093, 0xFFFF_FFFF, 0);
        write_seg(v, SAVE_CS, 0x10, 0x029B, 0xFFFF_FFFF, 0);
        write_seg(v, SAVE_SS, 0x18, 0x0093, 0xFFFF_FFFF, 0);
        write_seg(v, SAVE_DS, 0x18, 0x0093, 0xFFFF_FFFF, 0);
        write_seg(v, SAVE_GDTR, 0, 0, 0x1F, 0x1800);
        write_seg(v, SAVE_IDTR, 0, 0, 0, 0);
        wr_u8(v, SAVE_CPL, 0);
        wr_u64(v, SAVE_EFER, EFER_SVME | EFER_NXE | EFER_LMA | EFER_LME);
        wr_u64(v, SAVE_CR4, (1 << 10) | (1 << 9) | (1 << 5) | (1 << 4));
        wr_u64(v, SAVE_CR3, 0x2000);
        wr_u64(v, SAVE_CR0, (1 << 31) | (1 << 4) | 1);
        wr_u64(v, SAVE_DR7, 0x0400);
        wr_u64(v, SAVE_DR6, 0xFFFF_0FF0);
        wr_u64(v, SAVE_RFLAGS, 0x0002);
        wr_u64(v, SAVE_RIP, entry_gpa);
        wr_u64(v, SAVE_RSP, initial_rsp);
        wr_u64(v, SAVE_RAX, 0);
        wr_u64(v, SAVE_G_PAT, 0x0007_0406_0007_0406);
    }
}

pub(super) unsafe fn init_vmcb_real_mode_sipi(
    v: u64,
    shared: &SmpShared<'_>,
    sipi_vector: u8,
    intercept_xsetbv: bool,
    asid: u32,
) {
    unsafe {
        core::ptr::write_bytes(v as *mut u8, 0, 4096);
        wr_u32(v, VMCB_INTERCEPT_EXCEPTIONS, 1 << 8);
        wr_u32(v, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
        wr_u32(
            v,
            VMCB_INTERCEPT_MISC2,
            (1 << 0)
                | (1 << 1)
                | if intercept_xsetbv {
                    INTERCEPT_XSETBV
                } else {
                    0
                },
        );
        wr_u32(v, VMCB_INT_CTL, V_INTR_MASKING);
        wr_u64(v, VMCB_IOPM_BASE_PA, shared.iopm_pa);
        wr_u64(v, VMCB_MSRPM_BASE_PA, shared.msrpm_pa);
        wr_u32(v, VMCB_GUEST_ASID, asid.max(1));
        wr_u8(v, VMCB_TLB_CONTROL, 1);
        wr_u64(v, VMCB_NP_ENABLE, 1);
        wr_u64(v, VMCB_N_CR3, shared.npt_root_pa);

        let cs_sel = (sipi_vector as u16) << 8;
        let cs_base = (sipi_vector as u64) << 12;
        write_seg(v, SAVE_CS, cs_sel, 0x009B, 0xFFFF, cs_base);
        write_seg(v, SAVE_ES, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_SS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_DS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_FS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_GS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_GDTR, 0, 0, 0xFFFF, 0);
        write_seg(v, SAVE_LDTR, 0, 0x0082, 0xFFFF, 0);
        write_seg(v, SAVE_IDTR, 0, 0, 0xFFFF, 0);
        write_seg(v, SAVE_TR, 0, 0x008B, 0xFFFF, 0);
        wr_u8(v, SAVE_CPL, 0);
        wr_u64(v, SAVE_EFER, EFER_SVME);
        wr_u64(v, SAVE_CR4, 0);
        wr_u64(v, SAVE_CR3, 0);
        wr_u64(v, SAVE_CR0, 0x0010); // ET=1, real mode (PE=0, PG=0)
        wr_u64(v, SAVE_DR7, 0x0400);
        wr_u64(v, SAVE_DR6, 0xFFFF_0FF0);
        wr_u64(v, SAVE_RFLAGS, 0x0002);
        wr_u64(v, SAVE_RIP, 0);
        wr_u64(v, SAVE_RSP, 0);
        wr_u64(v, SAVE_RAX, 0);
        wr_u64(v, SAVE_G_PAT, 0x0007_0406_0007_0406);
    }
}

#[inline]
pub(in super::super) unsafe fn arm_vintr(
    v: u64,
    vec: u8,
    vintr_armed: &mut bool,
    vmcb_clean: &mut u32,
) {
    if !*vintr_armed {
        unsafe {
            wr_u32(v, VMCB_INT_CTL, V_IRQ_ARM);
            wr_u8(v, VMCB_INT_CTL + 4, vec);
            wr_u32(
                v,
                VMCB_INTERCEPT_MISC1,
                BASE_MISC1_INTERCEPTS | INTERCEPT_VINTR,
            );
        }
        *vintr_armed = true;
        *vmcb_clean &= !(VMCB_CLEAN_INTERCEPTS | VMCB_CLEAN_TPR_IRQ);
    }
}

#[inline]
pub(in super::super) unsafe fn clear_vintr(v: u64, vintr_armed: &mut bool, vmcb_clean: &mut u32) {
    if *vintr_armed {
        unsafe {
            wr_u32(v, VMCB_INT_CTL, V_INTR_MASKING);
            wr_u32(v, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
        }
        *vintr_armed = false;
        *vmcb_clean &= !(VMCB_CLEAN_INTERCEPTS | VMCB_CLEAN_TPR_IRQ);
    }
}
