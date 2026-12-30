use alloc::string::String;
use alloc::sync::Arc;
use core::arch::x86_64::_rdtsc;

use cranos_runtime::clock_rate::Moment;
use cranos_runtime::guest_apics::{Apics, Start};

use crate::npt::NptTable;
use crate::svm::{
    INTERCEPT_XSETBV, SAVE_G_PAT, VMCB_GUEST_ASID, VMCB_INT_CTL, VMCB_INTERCEPT_EXCEPTIONS,
    VMCB_INTERCEPT_MISC1, VMCB_INTERCEPT_MISC2, VMCB_IOPM_BASE_PA, VMCB_MSRPM_BASE_PA, VMCB_N_CR3,
    VMCB_NP_ENABLE, VMCB_TLB_CONTROL, VMCB_TSC_OFFSET, wr_u8, wr_u32, wr_u64,
};

use super::super::super::api::*;
use super::super::super::processors::*;
use super::super::super::stored;

impl Guest<'_> {
    pub(super) fn init_vmcbs(
        &self,
        all: &Processors,
        npt: &NptTable,
        copy: Option<&Arc<stored::StoredGuest>>,
        apics: &mut Apics,
        start: Moment,
    ) -> Result<(), String> {
        let pages = self.pages;
        let (host_vmcb, hsave) = (pages.host_vmcb_pa, pages.hsave_pa);

        // 5. Initialize IOPM (intercept all ports), MSRPM (intercept everything except fast syscall/FS/GS),
        //    and VMCB at x86 16-bit hardware reset vector (`VMCB_CLEAN=0`, `VMCB_TLB_CONTROL=1`).
        unsafe {
            core::ptr::write_bytes(host_vmcb as *mut u8, 0, 4096);
            core::ptr::write_bytes(hsave as *mut u8, 0, 4096);
            core::ptr::write_bytes(pages.iopm_pa as *mut u8, 0xFF, 3 * 4096);
            // Use the shared fail-closed MSRPM builder: allows read-only IA32_TSC and VMLOAD/VMSAVE
            // isolated MSRs, while strictly intercepting IA32_TSC writes and TSC_AUX so a guest can
            // NEVER overwrite the physical host Ryzen TSC!
            let msrpm = &mut *(pages.msrpm_pa as *mut [u8; cranos_runtime::svm_msrpm::MSRPM_BYTES]);
            cranos_runtime::svm_msrpm::init_guest_msrpm(msrpm);
            if self.v_spec_ctrl {
                cranos_runtime::svm_msrpm::allow_spec_ctrl(msrpm);
            }
        }
        // All processors have the same clock.
        let tsc_offset = 0u64.wrapping_sub(unsafe { _rdtsc() });
        for id in 0..all.count() {
            // SAFETY: this processor holds the lock of the guest, and no processor is inside of it.
            let p = unsafe { all.at(id) };
            let vmcb = p.vmcb;
            unsafe {
                core::ptr::write_bytes(vmcb as *mut u8, 0, 4096);
                // Control Area (match svm.rs: intercept #DF, ASID=1, 1-byte TLB_CONTROL, VMCB_CLEAN=0).
                wr_u32(vmcb, VMCB_INTERCEPT_EXCEPTIONS, 1 << 8);
                wr_u32(vmcb, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
                wr_u32(
                    vmcb,
                    VMCB_INTERCEPT_MISC2,
                    (1 << 0)
                        | (1 << 1)
                        | if self.host_xsave.is_some() {
                            INTERCEPT_XSETBV
                        } else {
                            0
                        },
                );
                wr_u64(vmcb, VMCB_IOPM_BASE_PA, pages.iopm_pa);
                wr_u64(vmcb, VMCB_MSRPM_BASE_PA, pages.msrpm_pa);
                wr_u64(vmcb, VMCB_TSC_OFFSET, tsc_offset);
                wr_u32(vmcb, VMCB_GUEST_ASID, 1);
                wr_u8(vmcb, VMCB_TLB_CONTROL, 1);
                wr_u32(vmcb, VMCB_INT_CTL, self.base_int_ctl);
                wr_u64(vmcb, VMCB_NP_ENABLE, 1);
                wr_u64(vmcb, VMCB_N_CR3, npt.root_pa());
                // x86 16-bit Hardware Reset Vector -> OVMF SEC at 0xFFFF_FFF0
                p.stand_at(0xF000, 0xFFFF_0000, 0xFFF0);
                wr_u64(vmcb, SAVE_G_PAT, 0x0007_0406_0007_0406);
            }
            if let Some(copy) = copy {
                unsafe { copy.load_processor(p, &mut apics[id], start)? };
                if apics[id].start != Start::Waits {
                    apics.wake(id);
                }
            }
        }
        Ok(())
    }
}
