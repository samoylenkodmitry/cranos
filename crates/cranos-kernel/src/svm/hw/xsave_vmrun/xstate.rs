use core::arch::asm;

use crate::ring0;
use crate::svm::hypercalls::{
    SAVE_CPL, SAVE_CR4, SAVE_RAX, SAVE_RIP, VMCB_EVENTINJ, VMCB_NEXT_RIP,
};

use super::super::types::GuestRegs;
use super::super::vmcb_io::{rd_u8, rd_u64, wr_u64};

#[repr(C, align(64))]
pub(crate) struct XsaveState([u8; 832]);

impl XsaveState {
    pub(crate) fn reset_default() -> Self {
        let mut s = Self([0u8; 832]);
        s.0[0..2].copy_from_slice(&0x037Fu16.to_le_bytes());
        s.0[24..28].copy_from_slice(&0x1F80u32.to_le_bytes());
        // XSTATE_BV = x87 | SSE so XRSTOR64 loads FCW/MXCSR and initializes YMM_Hi128 to zero.
        s.0[512..520].copy_from_slice(&0x3u64.to_le_bytes());
        s
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    pub(crate) fn load_bytes(&mut self, src: &[u8]) {
        let take = src.len().min(self.0.len());
        self.0[..take].copy_from_slice(&src[..take]);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct HostXsaveCaps {
    pub(crate) host_xcr0: u64,
    pub(crate) host_sub1_eax: u32,
}

pub(crate) fn probe_host_xsave_avx() -> Option<HostXsaveCaps> {
    let (_, _, c1, _) = ring0::cpuid_read(1, 0);
    let required = (1u32 << 26) | (1u32 << 27) | (1u32 << 28); // XSAVE | OSXSAVE | AVX
    if (c1 & required) != required {
        return None;
    }
    let (a0, _, _, _) = ring0::cpuid_read(0xD, 0);
    if (a0 & 0x7) != 0x7 {
        return None;
    }
    let (a2, b2, _, _) = ring0::cpuid_read(0xD, 2);
    if a2 != cranos_runtime::svm_xstate::YMM_HI_SIZE
        || b2 != cranos_runtime::svm_xstate::YMM_HI_OFFSET
    {
        return None;
    }
    let (lo, hi): (u32, u32);
    unsafe {
        asm!(
            "xgetbv",
            in("ecx") 0u32,
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack)
        );
    }
    let host_xcr0 = (lo as u64) | ((hi as u64) << 32);
    if (host_xcr0 & 0x7) != 0x7 {
        return None;
    }
    let (host_sub1_eax, _, _, _) = ring0::cpuid_read(0xD, 1);
    Some(HostXsaveCaps {
        host_xcr0,
        host_sub1_eax,
    })
}

pub(crate) unsafe fn handle_guest_xsetbv(
    vmcb_pa: u64,
    regs: &GuestRegs,
    host_xsave: Option<HostXsaveCaps>,
    guest_xcr0: &mut u64,
) {
    let cpl = unsafe { rd_u8(vmcb_pa, SAVE_CPL) };
    let cr4 = unsafe { rd_u64(vmcb_pa, SAVE_CR4) };
    let eax = unsafe { rd_u64(vmcb_pa, SAVE_RAX) } as u32;
    let valid = host_xsave.and_then(|caps| {
        if cpl != 0 || (cr4 & (1 << 18)) == 0 {
            return None;
        }
        cranos_runtime::svm_xstate::validate_guest_xsetbv(
            regs.rcx as u32,
            eax,
            regs.rdx as u32,
            caps.host_xcr0,
        )
    });
    if let Some(new_xcr0) = valid {
        *guest_xcr0 = new_xcr0;
        let nrip = unsafe { rd_u64(vmcb_pa, VMCB_NEXT_RIP) };
        let next = if nrip != 0 {
            nrip
        } else {
            unsafe { rd_u64(vmcb_pa, SAVE_RIP) }.wrapping_add(3)
        };
        unsafe { wr_u64(vmcb_pa, SAVE_RIP, next) };
    } else {
        // Inject #GP(0): Valid | ErrorCodeValid | Exception (3) | Vector 13.
        unsafe {
            wr_u64(
                vmcb_pa,
                VMCB_EVENTINJ,
                (1u64 << 31) | (1u64 << 11) | (3u64 << 8) | 13,
            )
        };
    }
}
