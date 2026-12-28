use crate::sync::SpinMutex;
use crate::{idt, ring0};
use alloc::format;
use alloc::string::String;
use core::arch::asm;
use cranos_runtime::vtx_ept::{
    MSR_IA32_CSTAR, MSR_IA32_FEATURE_CONTROL, MSR_IA32_FMASK, MSR_IA32_KERNEL_GS_BASE,
    MSR_IA32_LSTAR, MSR_IA32_STAR,
};
use cranos_runtime::vtx_zygote::VtxSyscallMsrState;

use super::host_state::{DescriptorTableReg, load_gdtr};

// ============================================================================
// RAII SYSCALL/SWAPGS MSR Context Switch Guard (for Ring-3 Linux Userspace)
// ============================================================================

#[inline]
pub(in crate::vtx) const fn is_canonical_addr(addr: u64) -> bool {
    let sign_ext = ((addr as i64) << 16) >> 16;
    (sign_ext as u64) == addr
}

#[inline]
unsafe fn rdmsr_raw(msr: u32) -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        asm!(
            "rdmsr",
            in("ecx") msr,
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack, preserves_flags),
        );
    }
    ((hi as u64) << 32) | (lo as u64)
}

#[inline]
unsafe fn wrmsr_raw(msr: u32, val: u64) {
    let lo = val as u32;
    let hi = (val >> 32) as u32;
    unsafe {
        asm!(
            "wrmsr",
            in("ecx") msr,
            in("eax") lo,
            in("edx") hi,
            options(nostack, preserves_flags),
        );
    }
}

pub(in crate::vtx) struct GuestSyscallMsrGuard {
    pub(in crate::vtx) host_star: u64,
    pub(in crate::vtx) host_lstar: u64,
    pub(in crate::vtx) host_cstar: u64,
    pub(in crate::vtx) host_fmask: u64,
    pub(in crate::vtx) host_kernel_gs_base: u64,
    pub(in crate::vtx) guest_star: u64,
    pub(in crate::vtx) guest_lstar: u64,
    pub(in crate::vtx) guest_cstar: u64,
    pub(in crate::vtx) guest_fmask: u64,
    pub(in crate::vtx) guest_kernel_gs_base: u64,
    pub(in crate::vtx) guest_loaded: bool,
}

impl GuestSyscallMsrGuard {
    pub(in crate::vtx) fn capture_host() -> Self {
        Self {
            host_star: idt::safe_rdmsr_local(MSR_IA32_STAR).unwrap_or(0),
            host_lstar: idt::safe_rdmsr_local(MSR_IA32_LSTAR).unwrap_or(0),
            host_cstar: idt::safe_rdmsr_local(MSR_IA32_CSTAR).unwrap_or(0),
            host_fmask: idt::safe_rdmsr_local(MSR_IA32_FMASK).unwrap_or(0),
            host_kernel_gs_base: idt::safe_rdmsr_local(MSR_IA32_KERNEL_GS_BASE).unwrap_or(0),
            guest_star: 0,
            guest_lstar: 0,
            guest_cstar: 0,
            guest_fmask: 0,
            guest_kernel_gs_base: 0,
            guest_loaded: false,
        }
    }

    pub(in crate::vtx) fn load_guest(&mut self) {
        unsafe {
            if self.guest_star != self.host_star {
                wrmsr_raw(MSR_IA32_STAR, self.guest_star);
            }
            if self.guest_lstar != self.host_lstar {
                wrmsr_raw(MSR_IA32_LSTAR, self.guest_lstar);
            }
            if self.guest_cstar != self.host_cstar {
                wrmsr_raw(MSR_IA32_CSTAR, self.guest_cstar);
            }
            if self.guest_fmask != self.host_fmask {
                wrmsr_raw(MSR_IA32_FMASK, self.guest_fmask);
            }
            if self.guest_kernel_gs_base != self.host_kernel_gs_base {
                wrmsr_raw(MSR_IA32_KERNEL_GS_BASE, self.guest_kernel_gs_base);
            }
        }
        self.guest_loaded = true;
    }

    pub(in crate::vtx) fn save_guest_and_restore_host(&mut self) {
        if !self.guest_loaded {
            return;
        }
        unsafe {
            // Guest `swapgs` mutates `MSR_IA32_KERNEL_GS_BASE` natively without a VM-exit.
            self.guest_kernel_gs_base = rdmsr_raw(MSR_IA32_KERNEL_GS_BASE);
            if self.guest_star != self.host_star {
                wrmsr_raw(MSR_IA32_STAR, self.host_star);
            }
            if self.guest_lstar != self.host_lstar {
                wrmsr_raw(MSR_IA32_LSTAR, self.host_lstar);
            }
            if self.guest_cstar != self.host_cstar {
                wrmsr_raw(MSR_IA32_CSTAR, self.host_cstar);
            }
            if self.guest_fmask != self.host_fmask {
                wrmsr_raw(MSR_IA32_FMASK, self.host_fmask);
            }
            if self.guest_kernel_gs_base != self.host_kernel_gs_base {
                wrmsr_raw(MSR_IA32_KERNEL_GS_BASE, self.host_kernel_gs_base);
            }
        }
        self.guest_loaded = false;
    }
    pub(in crate::vtx) fn export_guest(&self) -> VtxSyscallMsrState {
        VtxSyscallMsrState {
            star: self.guest_star,
            lstar: self.guest_lstar,
            cstar: self.guest_cstar,
            fmask: self.guest_fmask,
            kernel_gs_base: self.guest_kernel_gs_base,
        }
    }

    pub(in crate::vtx) fn import_guest(&mut self, state: VtxSyscallMsrState) {
        self.guest_star = state.star;
        if is_canonical_addr(state.lstar) {
            self.guest_lstar = state.lstar;
        }
        if is_canonical_addr(state.cstar) {
            self.guest_cstar = state.cstar;
        }
        self.guest_fmask = state.fmask & 0xFFFF_FFFF;
        if is_canonical_addr(state.kernel_gs_base) {
            self.guest_kernel_gs_base = state.kernel_gs_base;
        }
    }
}

impl Drop for GuestSyscallMsrGuard {
    fn drop(&mut self) {
        self.save_guest_and_restore_host();
    }
}
// ============================================================================
// Live Multi-Core AP Parallel Intel VT-x + VirtIO-Snd PCM Audio Proof
// (`POST /vm/vtx_mp_snd_probe`)
// ============================================================================

const MAX_AP_VMX_SLOTS: usize = 64;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct ApVmxGdtTss {
    gdt: [u64; 7],
    tss: [u8; 104],
}

impl ApVmxGdtTss {
    const ZERO: Self = Self {
        gdt: [0; 7],
        tss: [0; 104],
    };
}

static AP_VMX_GDT_LOCK: SpinMutex<()> = SpinMutex::new(());
static mut AP_VMX_GDT_POOL: [ApVmxGdtTss; MAX_AP_VMX_SLOTS] = [ApVmxGdtTss::ZERO; MAX_AP_VMX_SLOTS];

#[inline]
pub(in crate::vtx) fn current_lapic_id() -> u32 {
    let (_, ebx, _, _) = ring0::cpuid_read(1, 0);
    ebx >> 24
}

pub(in crate::vtx) fn ensure_current_core_tss_for_vmx() -> Result<(), String> {
    let tr: u16;
    unsafe {
        asm!("str {:x}", out(reg) tr, options(nomem, nostack, preserves_flags));
    }
    if tr != 0 {
        return Ok(());
    }
    let slot = crate::smp::current_physical_slot();
    if slot >= MAX_AP_VMX_SLOTS {
        return Err(format!("AP physical slot {slot} exceeds MAX_AP_VMX_SLOTS"));
    }
    let _guard = AP_VMX_GDT_LOCK.lock();
    unsafe {
        let entry = &mut *(&raw mut AP_VMX_GDT_POOL).cast::<ApVmxGdtTss>().add(slot);
        entry.tss.fill(0);
        // Set 64-bit TSS iomap_base = 104 (size of TSS -> no I/O permission bitmap).
        entry.tss[102..104].copy_from_slice(&104u16.to_le_bytes());

        let tss_addr = entry.tss.as_ptr() as u64;
        let tss_limit = 103u64;
        let tss_low = (tss_limit & 0xFFFF)
            | ((tss_addr & 0x00FF_FFFF) << 16)
            | (0x89u64 << 40)
            | (((tss_limit >> 16) & 0xF) << 48)
            | (((tss_addr >> 24) & 0xFF) << 56);
        let tss_high = tss_addr >> 32;

        entry.gdt = [
            0,
            0x00AF_9A00_0000_FFFF, // 0x08: 64-bit kernel code
            0x00CF_9200_0000_FFFF, // 0x10: 64-bit kernel data
            tss_low,               // 0x18: per-AP 64-bit available TSS low
            tss_high,              // 0x20: per-AP 64-bit available TSS high
            0x00CF_F200_0000_FFFF, // 0x28: 64-bit user data
            0x00AF_FA00_0000_FFFF, // 0x30: 64-bit user code
        ];

        let gdtr = DescriptorTableReg {
            limit: (7 * 8 - 1) as u16,
            base: entry.gdt.as_ptr() as u64,
        };
        load_gdtr(&gdtr);
        asm!(
            "ltr {tss:x}",
            tss = in(reg) 0x18u16,
            options(nostack, preserves_flags),
        );
    }
    Ok(())
}

pub(in crate::vtx) fn ensure_ap_vmx_feature_control() -> Result<(), String> {
    let val = idt::safe_rdmsr_local(MSR_IA32_FEATURE_CONTROL)
        .ok_or_else(|| String::from("AP IA32_FEATURE_CONTROL MSR unreadable"))?;
    if (val & 1) == 0 {
        let desired = val | 0x5;
        let lo = desired as u32;
        let hi = (desired >> 32) as u32;
        unsafe {
            asm!(
                "wrmsr",
                in("ecx") MSR_IA32_FEATURE_CONTROL,
                in("eax") lo,
                in("edx") hi,
                options(nostack, preserves_flags),
            );
        }
    } else if (val & 4) == 0 {
        return Err(String::from(
            "AP IA32_FEATURE_CONTROL locked with VMX outside SMX disabled",
        ));
    }
    Ok(())
}
