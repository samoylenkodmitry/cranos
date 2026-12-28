use alloc::string::String;
use core::sync::atomic::Ordering;

use crate::ring0;
use cranos_runtime::guest_memory::SLOTS;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::{SvmProbeJsonView, write_svm_probe_json_into};
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    format_svm_missing_caps_err, format_svm_tls_corrupt_err, format_svm_unsupported_vendor_err,
};

use super::super::hypercalls::*;
use super::control_pages::{get_or_alloc_pages, map_npt_2mib};
use super::types::{GuestRegs, LAST_EXIT_CODE, LAST_GUEST_RAX, PROBE_RUNS};
use super::vmcb_io::{rd_u64, rdmsr, wr_u8, wr_u32, wr_u64, write_seg, wrmsr};
use super::xsave_vmrun::{XsaveState, execute_vmrun_regs};

#[derive(Clone, Debug)]
pub struct SvmCaps {
    pub vendor: [u8; 12],
    pub is_amd: bool,
    pub svm_supported: bool,
    pub svmdis: bool,
    pub svm_lock: bool,
    pub rev: u8,
    pub nasid: u32,
    pub npt: bool,
    pub lbr_virt: bool,
    pub nrips: bool,
    pub vmcb_clean: bool,
    pub flush_by_asid: bool,
    pub decode_assists: bool,
}

/// Probes CPUID and AMD `VM_CR` safely across AMD, Intel, and QEMU virtual CPUs.
pub fn probe() -> SvmCaps {
    let (_, ebx, ecx, edx) = ring0::cpuid_read(0, 0);
    let mut vendor = [0u8; 12];
    vendor[0..4].copy_from_slice(&ebx.to_le_bytes());
    vendor[4..8].copy_from_slice(&edx.to_le_bytes());
    vendor[8..12].copy_from_slice(&ecx.to_le_bytes());
    let is_amd = &vendor == b"AuthenticAMD";

    let (max_ext, _, _, _) = ring0::cpuid_read(0x8000_0000, 0);
    let svm_supported = if is_amd && max_ext >= 0x8000_0001 {
        let (_, _, ext_ecx, _) = ring0::cpuid_read(0x8000_0001, 0);
        (ext_ecx & (1 << 2)) != 0
    } else {
        false
    };

    let mut caps = SvmCaps {
        vendor,
        is_amd,
        svm_supported,
        svmdis: false,
        svm_lock: false,
        rev: 0,
        nasid: 0,
        npt: false,
        lbr_virt: false,
        nrips: false,
        vmcb_clean: false,
        flush_by_asid: false,
        decode_assists: false,
    };

    if svm_supported {
        if max_ext >= 0x8000_000A {
            let (eax, ebx, _, edx) = ring0::cpuid_read(0x8000_000A, 0);
            caps.rev = (eax & 0xFF) as u8;
            caps.nasid = ebx;
            caps.npt = (edx & (1 << 0)) != 0;
            caps.lbr_virt = (edx & (1 << 1)) != 0;
            caps.nrips = (edx & (1 << 3)) != 0;
            caps.vmcb_clean = (edx & (1 << 5)) != 0;
            caps.flush_by_asid = (edx & (1 << 6)) != 0;
            caps.decode_assists = (edx & (1 << 7)) != 0;
        }
        let vm_cr = unsafe { rdmsr(MSR_VM_CR) };
        caps.svm_lock = (vm_cr & (1 << 3)) != 0;
        caps.svmdis = (vm_cr & VM_CR_SVMDIS) != 0;
    }

    caps
}

/// Clears `EFER.SVME` and zeroes `MSR_VM_HSAVE_PA` on the current CPU core before warm kernel
/// handoff whenever AMD SVM is supported. Safe to call on Intel and non-SVM hypervisors.
pub fn quiesce_for_warm_handoff() {
    let max_ext = core::arch::x86_64::__cpuid(0x8000_0000).eax;
    if max_ext < 0x8000_0001 {
        return;
    }
    let ext1 = core::arch::x86_64::__cpuid(0x8000_0001);
    if (ext1.ecx & (1 << 2)) == 0 {
        return;
    }
    if let Some(efer) = crate::idt::safe_rdmsr_local(MSR_EFER)
        && (efer & EFER_SVME) != 0
    {
        let _ = ring0::safe_wrmsr(MSR_EFER, efer & !EFER_SVME);
    }
    let _ = ring0::safe_wrmsr(MSR_VM_HSAVE_PA, 0);
}

pub fn is_supported() -> bool {
    require_svm_caps().is_ok()
}

pub(crate) fn require_svm_caps() -> Result<SvmCaps, String> {
    let caps = probe();
    if !caps.svm_supported {
        let v = core::str::from_utf8(&caps.vendor).unwrap_or("unknown");
        return Err(format_svm_unsupported_vendor_err(v));
    }
    if caps.svmdis {
        return Err(String::from("AMD SVM disabled in BIOS (VM_CR.SVMDIS=1)"));
    }
    if !caps.npt || caps.nasid < 2 {
        return Err(format_svm_missing_caps_err(caps.npt, caps.nasid));
    }
    Ok(caps)
}

/// Runs a live bare-metal AMD `SVM` + `NPT` `VMRUN` proof:
/// maps one 2 MiB guest page via 4-level `NPT`, executes `mov eax, 19; add eax, 23; vmmcall`,
/// checks `exitcode == 0x81` (`VMEXIT_VMMCALL`) and `guest_rax == 42`, and disables `EFER.SVME`.
pub fn run_vmrun_probe() -> Result<String, String> {
    let caps = require_svm_caps()?;
    let pages = get_or_alloc_pages(SLOTS)?;

    unsafe {
        core::ptr::write_bytes(pages.hsave_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(pages.vmcb_pa as *mut u8, 0, 4096);
        map_npt_2mib(pages, pages.guest_pa, 2 << 20);

        // Tiny 16-bit real-mode guest at GPA 0x1000:
        //   mov eax, 19    (66 B8 13 00 00 00)
        //   add eax, 23    (66 05 17 00 00 00)
        //   vmmcall        (0F 01 D9)
        //   hlt            (F4)
        const GUEST_CODE: [u8; 16] = [
            0x66, 0xB8, 0x13, 0x00, 0x00, 0x00, 0x66, 0x05, 0x17, 0x00, 0x00, 0x00, 0x0F, 0x01,
            0xD9, 0xF4,
        ];
        core::ptr::copy_nonoverlapping(
            GUEST_CODE.as_ptr(),
            (pages.guest_pa + 0x1000) as *mut u8,
            GUEST_CODE.len(),
        );

        let v = pages.vmcb_pa;
        wr_u32(v, VMCB_INTERCEPT_EXCEPTIONS, 1 << 8); // #DF safety guard
        // INTR (0) | NMI (1) | HLT (24) | SHUTDOWN (31): keep physical host IRQs on the host.
        wr_u32(
            v,
            VMCB_INTERCEPT_MISC1,
            (1 << 0) | (1 << 1) | (1 << 24) | (1 << 31),
        );
        wr_u32(v, VMCB_INTERCEPT_MISC2, (1 << 0) | (1 << 1)); // INTERCEPT_VMRUN (mandatory) | VMMCALL
        wr_u32(v, VMCB_GUEST_ASID, 1);
        wr_u8(v, VMCB_TLB_CONTROL, 1); // Flush TLB for clean ASID entry
        wr_u64(v, VMCB_NP_ENABLE, 1);
        wr_u64(v, VMCB_N_CR3, pages.npt_pml4_pa);

        write_seg(v, SAVE_ES, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_CS, 0, 0x009B, 0xFFFF, 0);
        write_seg(v, SAVE_SS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_DS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_FS, 0x1230, 0x0093, 0xFFFF, 0x12300);
        write_seg(v, SAVE_GDTR, 0, 0, 0xFFFF, 0);
        write_seg(v, SAVE_IDTR, 0, 0, 0xFFFF, 0);
        wr_u8(v, SAVE_CPL, 0);
        wr_u64(v, SAVE_EFER, EFER_SVME); // Mandatory guest EFER.SVME=1 per AMD APM §15.5.1
        wr_u64(v, SAVE_CR4, 0);
        wr_u64(v, SAVE_CR3, 0);
        wr_u64(v, SAVE_CR0, 0x10); // ET=1, PE=0, PG=0, CD=0, NW=0
        wr_u64(v, SAVE_DR7, 0x0400);
        wr_u64(v, SAVE_DR6, 0xFFFF_0FF0);
        wr_u64(v, SAVE_RFLAGS, 0x0002);
        wr_u64(v, SAVE_RIP, 0x1000);
        wr_u64(v, SAVE_RSP, 0x8000);
        wr_u64(v, SAVE_RAX, 0);
        wr_u64(v, SAVE_G_PAT, 0x0007_0406_0007_0406);

        let mut regs = GuestRegs::default();
        let mut host_fx = XsaveState::reset_default();
        let mut guest_fx = XsaveState::reset_default();
        let orig_efer = rdmsr(MSR_EFER);
        let host_fs_before = crate::core_tls::current_fs_base();
        let tls_sentinel = crate::smp_selftest::set_bsp_tls_sentinel(0x564D_5255_4E5F_544C);
        wrmsr(MSR_EFER, orig_efer | EFER_SVME);
        wrmsr(MSR_VM_HSAVE_PA, pages.hsave_pa);
        execute_vmrun_regs(
            v,
            pages.host_vmcb_pa,
            &mut regs,
            &mut host_fx,
            &mut guest_fx,
        );
        wrmsr(MSR_VM_HSAVE_PA, 0);
        wrmsr(MSR_EFER, orig_efer);
        let host_fs_after = crate::core_tls::current_fs_base();
        let tls_after = crate::smp_selftest::read_bsp_tls_sentinel();
        if host_fs_after != host_fs_before || tls_after != tls_sentinel {
            return Err(format_svm_tls_corrupt_err(
                host_fs_before,
                host_fs_after,
                tls_sentinel,
                tls_after,
            ));
        }
    }

    let exit_code = unsafe { rd_u64(pages.vmcb_pa, VMCB_EXITCODE) };
    let exit_info1 = unsafe { rd_u64(pages.vmcb_pa, VMCB_EXITINFO1) };
    let exit_info2 = unsafe { rd_u64(pages.vmcb_pa, VMCB_EXITINFO2) };
    let guest_rax = unsafe { rd_u64(pages.vmcb_pa, SAVE_RAX) };
    let guest_rip = unsafe { rd_u64(pages.vmcb_pa, SAVE_RIP) };
    let next_rip = unsafe { rd_u64(pages.vmcb_pa, VMCB_NEXT_RIP) };

    PROBE_RUNS.fetch_add(1, Ordering::Relaxed);
    LAST_EXIT_CODE.store(exit_code, Ordering::Relaxed);
    LAST_GUEST_RAX.store(guest_rax, Ordering::Relaxed);

    let ok = exit_code == VMEXIT_VMMCALL && guest_rax == 42;
    let mut out = String::with_capacity(224);
    write_svm_probe_json_into(
        &mut out,
        &SvmProbeJsonView {
            ok,
            rev: caps.rev,
            nasid: caps.nasid,
            exit_code,
            exit_info1,
            exit_info2,
            guest_rax,
            guest_rip,
            next_rip,
        },
    );
    Ok(out)
}
