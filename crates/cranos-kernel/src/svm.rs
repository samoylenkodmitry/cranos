//! Minimal bare-metal AMD `SVM` (`VMRUN` + `NPT`) Type-1 hypervisor scaffold (Track D).
//!
//! Enables on-demand disposable legacy micro-VMs with zero always-on Linux daemon:
//! - Probes `CPUID 0x8000_0001` (`SVM`) and `0x8000_000A` (`NASID`, `NPT`, `NRIPS`).
//! - Checks `MSR_VM_CR` (`0xC001_0114` `SVMDIS`) without touching AMD-only MSRs on Intel.
//! - Builds a 4-level AMD `NPT` nested page table and 4 KiB `VMCB` (AMD APM Vol 2 App B).
//! - Executes a verified opt-in `VMRUN` guest (`mov eax, 19; add eax, 23; vmmcall`)
//!   inside `clgi; vmrun; stgi` and restores `EFER.SVME` cleanly afterward.

use alloc::format;
use alloc::string::String;
use core::arch::asm;
use core::ptr::write_volatile;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::mem;
use crate::ring0;

const MSR_EFER: u32 = 0xC000_0080;
const MSR_VM_CR: u32 = 0xC001_0114;
const MSR_VM_HSAVE_PA: u32 = 0xC001_0117;
const EFER_SVME: u64 = 1 << 12;
const VM_CR_SVMDIS: u64 = 1 << 4;

// VMCB Control Area offsets (AMD APM Vol 2, Table B-1).
const VMCB_INTERCEPT_MISC1: usize = 0x00C;
const VMCB_INTERCEPT_MISC2: usize = 0x010;
const VMCB_GUEST_ASID: usize = 0x058;
const VMCB_TLB_CONTROL: usize = 0x05C;
const VMCB_EXITCODE: usize = 0x070;
const VMCB_EXITINFO1: usize = 0x078;
const VMCB_EXITINFO2: usize = 0x080;
const VMCB_NP_ENABLE: usize = 0x090;
const VMCB_N_CR3: usize = 0x0B0;
const VMCB_NEXT_RIP: usize = 0x0C8;

// VMCB State Save Area base and offsets (AMD APM Vol 2, Table B-2).
const SAVE: usize = 0x400;
const SAVE_ES: usize = SAVE + 0x000;
const SAVE_CS: usize = SAVE + 0x010;
const SAVE_SS: usize = SAVE + 0x020;
const SAVE_DS: usize = SAVE + 0x030;
const SAVE_GDTR: usize = SAVE + 0x060;
const SAVE_IDTR: usize = SAVE + 0x080;
const SAVE_CPL: usize = SAVE + 0x0CB;
const SAVE_EFER: usize = SAVE + 0x0D0;
const SAVE_CR4: usize = SAVE + 0x148;
const SAVE_CR3: usize = SAVE + 0x150;
const SAVE_CR0: usize = SAVE + 0x158;
const SAVE_DR7: usize = SAVE + 0x160;
const SAVE_DR6: usize = SAVE + 0x168;
const SAVE_RFLAGS: usize = SAVE + 0x170;
const SAVE_RIP: usize = SAVE + 0x178;
const SAVE_RSP: usize = SAVE + 0x1D8;
const SAVE_RAX: usize = SAVE + 0x1F8;
const SAVE_G_PAT: usize = SAVE + 0x268;

const VMEXIT_VMMCALL: u64 = 0x81;

static PROBE_RUNS: AtomicU64 = AtomicU64::new(0);
static LAST_EXIT_CODE: AtomicU64 = AtomicU64::new(0);
static LAST_GUEST_RAX: AtomicU64 = AtomicU64::new(0);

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
    pub flush_by_asid: bool,
    pub decode_assists: bool,
}

#[inline]
unsafe fn rdmsr(msr: u32) -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        asm!("rdmsr", in("ecx") msr, out("eax") lo, out("edx") hi, options(nostack, preserves_flags));
    }
    ((hi as u64) << 32) | (lo as u64)
}

#[inline]
unsafe fn wrmsr(msr: u32, val: u64) {
    unsafe {
        asm!(
            "wrmsr",
            in("ecx") msr,
            in("eax") (val as u32),
            in("edx") ((val >> 32) as u32),
            options(nostack, preserves_flags)
        );
    }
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
            caps.flush_by_asid = (edx & (1 << 6)) != 0;
            caps.decode_assists = (edx & (1 << 7)) != 0;
        }
        let vm_cr = unsafe { rdmsr(MSR_VM_CR) };
        caps.svm_lock = (vm_cr & (1 << 3)) != 0;
        caps.svmdis = (vm_cr & VM_CR_SVMDIS) != 0;
    }

    caps
}

#[inline]
unsafe fn wr_u8(base: u64, off: usize, v: u8) {
    unsafe { write_volatile((base as *mut u8).add(off), v) };
}
#[inline]
unsafe fn wr_u16(base: u64, off: usize, v: u16) {
    unsafe { write_volatile((base as *mut u8).add(off) as *mut u16, v) };
}
#[inline]
unsafe fn wr_u32(base: u64, off: usize, v: u32) {
    unsafe { write_volatile((base as *mut u8).add(off) as *mut u32, v) };
}
#[inline]
unsafe fn wr_u64(base: u64, off: usize, v: u64) {
    unsafe { write_volatile((base as *mut u8).add(off) as *mut u64, v) };
}
#[inline]
unsafe fn rd_u64(base: u64, off: usize) -> u64 {
    unsafe { core::ptr::read_volatile((base as *const u8).add(off) as *const u64) }
}

unsafe fn write_seg(vmcb: u64, off: usize, selector: u16, attrib: u16, limit: u32, base: u64) {
    unsafe {
        wr_u16(vmcb, off, selector);
        wr_u16(vmcb, off + 2, attrib);
        wr_u32(vmcb, off + 4, limit);
        wr_u64(vmcb, off + 8, base);
    }
}

/// Executes one AMD `SVM` `VMRUN` entry/exit cycle, preserving host GPRs and flags.
#[inline(never)]
unsafe fn execute_vmrun(vmcb_pa: u64) {
    unsafe {
        asm!(
            "pushfq",
            "cli",
            "push rbx",
            "push rbp",
            "push rcx",
            "push rdx",
            "push rsi",
            "push rdi",
            "push r8",
            "push r9",
            "push r10",
            "push r11",
            "push r12",
            "push r13",
            "push r14",
            "push r15",
            "clgi",
            "vmrun rax",
            "stgi",
            "pop r15",
            "pop r14",
            "pop r13",
            "pop r12",
            "pop r11",
            "pop r10",
            "pop r9",
            "pop r8",
            "pop rdi",
            "pop rsi",
            "pop rdx",
            "pop rcx",
            "pop rbp",
            "pop rbx",
            "popfq",
            inout("rax") vmcb_pa => _,
            options(preserves_flags)
        );
    }
}

/// Reusable physical scratch pages for the opt-in `SVM` `VMRUN` self-test.
struct SvmProbePages {
    hsave_pa: u64,
    vmcb_pa: u64,
    npt_pml4_pa: u64,
    npt_pdpt_pa: u64,
    npt_pd_pa: u64,
    guest_pa: u64,
}

static mut PROBE_PAGES: Option<SvmProbePages> = None;

fn get_or_alloc_pages() -> Result<&'static SvmProbePages, String> {
    let slot = unsafe { &mut *core::ptr::addr_of_mut!(PROBE_PAGES) };
    if slot.is_none() {
        let hsave_pa = mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc hsave failed")?;
        let vmcb_pa = mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc vmcb failed")?;
        let npt_pml4_pa = mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc npt pml4 failed")?;
        let npt_pdpt_pa = mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc npt pdpt failed")?;
        let npt_pd_pa = mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc npt pd failed")?;
        let guest_pa = mem::alloc_dma_zeroed(2 << 20, 2 << 20).ok_or("alloc 2MiB guest failed")?;
        *slot = Some(SvmProbePages {
            hsave_pa,
            vmcb_pa,
            npt_pml4_pa,
            npt_pdpt_pa,
            npt_pd_pa,
            guest_pa,
        });
    }
    Ok(slot.as_ref().unwrap())
}

/// Runs a live bare-metal AMD `SVM` + `NPT` `VMRUN` proof:
/// maps one 2 MiB guest page via 4-level `NPT`, executes `mov eax, 19; add eax, 23; vmmcall`,
/// checks `exitcode == 0x81` (`VMEXIT_VMMCALL`) and `guest_rax == 42`, and disables `EFER.SVME`.
pub fn run_vmrun_probe() -> Result<String, String> {
    let caps = probe();
    if !caps.svm_supported {
        let v = core::str::from_utf8(&caps.vendor).unwrap_or("unknown");
        return Err(format!("AMD SVM not supported on CPU vendor '{v}'"));
    }
    if caps.svmdis {
        return Err(String::from("AMD SVM disabled in BIOS (VM_CR.SVMDIS=1)"));
    }
    if !caps.npt || caps.nasid < 2 {
        return Err(format!(
            "AMD SVM requires NPT and NASID >= 2 (npt={}, nasid={})",
            caps.npt, caps.nasid
        ));
    }

    let pages = get_or_alloc_pages()?;

    // Clear VMCB and NPT tables for a clean deterministic run.
    unsafe {
        core::ptr::write_bytes(pages.hsave_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(pages.vmcb_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(pages.npt_pml4_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(pages.npt_pdpt_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(pages.npt_pd_pa as *mut u8, 0, 4096);

        // AMD NPT treats all guest accesses as user-mode: P | RW | US (0x07), 2 MiB leaf PS (0x87).
        wr_u64(pages.npt_pml4_pa, 0, pages.npt_pdpt_pa | 0x07);
        wr_u64(pages.npt_pdpt_pa, 0, pages.npt_pd_pa | 0x07);
        wr_u64(pages.npt_pd_pa, 0, pages.guest_pa | 0x87);

        // Tiny 16-bit real-mode guest at GPA 0x1000:
        //   mov eax, 19    (66 B8 13 00 00 00)
        //   add eax, 23    (66 05 17 00 00 00)
        //   vmmcall        (0F 01 D9)
        //   hlt            (F4)
        const GUEST_CODE: [u8; 16] = [
            0x66, 0xB8, 0x13, 0x00, 0x00, 0x00,
            0x66, 0x05, 0x17, 0x00, 0x00, 0x00,
            0x0F, 0x01, 0xD9,
            0xF4,
        ];
        core::ptr::copy_nonoverlapping(
            GUEST_CODE.as_ptr(),
            (pages.guest_pa + 0x1000) as *mut u8,
            GUEST_CODE.len(),
        );

        let v = pages.vmcb_pa;
        wr_u32(v, VMCB_INTERCEPT_MISC1, 1 << 24); // INTERCEPT_HLT
        wr_u32(v, VMCB_INTERCEPT_MISC2, (1 << 0) | (1 << 1)); // INTERCEPT_VMRUN (mandatory) | VMMCALL
        wr_u32(v, VMCB_GUEST_ASID, 1);
        wr_u8(v, VMCB_TLB_CONTROL, 1); // Flush TLB for clean ASID entry
        wr_u64(v, VMCB_NP_ENABLE, 1);
        wr_u64(v, VMCB_N_CR3, pages.npt_pml4_pa);

        write_seg(v, SAVE_ES, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_CS, 0, 0x009B, 0xFFFF, 0);
        write_seg(v, SAVE_SS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_DS, 0, 0x0093, 0xFFFF, 0);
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

        let orig_efer = rdmsr(MSR_EFER);
        wrmsr(MSR_EFER, orig_efer | EFER_SVME);
        wrmsr(MSR_VM_HSAVE_PA, pages.hsave_pa);
        execute_vmrun(v);
        wrmsr(MSR_VM_HSAVE_PA, 0);
        wrmsr(MSR_EFER, orig_efer);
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
    Ok(format!(
        "{{\"ok\":{},\"arch\":\"amd_svm\",\"npt\":true,\"rev\":{},\"nasid\":{},\"exit_code\":\"{:#x}\",\"exit_info1\":\"{:#x}\",\"exit_info2\":\"{:#x}\",\"guest_rax\":{},\"guest_rip\":\"{:#x}\",\"next_rip\":\"{:#x}\"}}\n",
        ok, caps.rev, caps.nasid, exit_code, exit_info1, exit_info2, guest_rax, guest_rip, next_rip
    ))
}

pub fn status_json() -> String {
    let c = probe();
    let vendor = core::str::from_utf8(&c.vendor).unwrap_or("unknown");
    format!(
        "{{\"vendor\":\"{}\",\"is_amd\":{},\"svm_supported\":{},\"svmdis\":{},\"svm_lock\":{},\"rev\":{},\"nasid\":{},\"npt\":{},\"lbr_virt\":{},\"nrips\":{},\"flush_by_asid\":{},\"decode_assists\":{},\"ready_for_vmrun\":{},\"probe_runs\":{},\"last_exit_code\":\"{:#x}\",\"last_guest_rax\":{}}}\n",
        vendor,
        c.is_amd,
        c.svm_supported,
        c.svmdis,
        c.svm_lock,
        c.rev,
        c.nasid,
        c.npt,
        c.lbr_virt,
        c.nrips,
        c.flush_by_asid,
        c.decode_assists,
        c.svm_supported && !c.svmdis && c.npt && c.nasid >= 2,
        PROBE_RUNS.load(Ordering::Relaxed),
        LAST_EXIT_CODE.load(Ordering::Relaxed),
        LAST_GUEST_RAX.load(Ordering::Relaxed)
    )
}
