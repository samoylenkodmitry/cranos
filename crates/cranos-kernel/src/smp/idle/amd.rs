use core::arch::x86_64::__cpuid;
use core::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, Ordering};

use crate::cpu;

pub(in crate::smp) static AMD_CC6_IO_PORT: AtomicU16 = AtomicU16::new(0);
static AMD_CSTATE_BASE_MSR: AtomicU64 = AtomicU64::new(0);
pub(in crate::smp) static AMD_CSTATE_CFG_MSR: AtomicU64 = AtomicU64::new(0);
pub(super) static AMD_IDLE_MAX_PSTATE: AtomicU32 = AtomicU32::new(u32::MAX);
pub(in crate::smp) static AP_CSTATE_SYNCED: AtomicU32 = AtomicU32::new(0);

const MSR_AMD_CSTATE_BASE_ADDR: u32 = 0xC001_0073;
const MSR_AMD_CSTATE_CFG: u32 = 0xC001_0296;
pub(super) const MSR_AMD_HWCR: u32 = 0xC001_0015;
pub(super) const MSR_AMD_PSTATE_CTL: u32 = 0xC001_0062;
pub(super) const MSR_AMD_PSTATE_STS: u32 = 0xC001_0063;
const MSR_AMD_PSTATE_DEF_BASE: u32 = 0xC001_0064;
pub(super) const HWCR_CPB_DIS: u64 = 1 << 25;

pub(in crate::smp) fn sync_amd_cstate_msrs_on_ap() {
    // Exercise the lock-free per-core MSR fixup on every AP before readiness
    // (never touches BSP's `FAULT_RECOVERY_ACTIVE` slot).
    let _ = crate::idt::safe_rdmsr_local(0xC000_0080);
    let want_base = AMD_CSTATE_BASE_MSR.load(Ordering::Acquire);
    if want_base != 0
        && let Some(cur) = crate::idt::safe_rdmsr_local(MSR_AMD_CSTATE_BASE_ADDR)
        && cur != want_base
    {
        unsafe { cpu::wrmsr(MSR_AMD_CSTATE_BASE_ADDR, want_base) };
        AP_CSTATE_SYNCED.fetch_add(1, Ordering::Relaxed);
    }
    let want_cfg = AMD_CSTATE_CFG_MSR.load(Ordering::Acquire);
    if want_cfg != 0
        && let Some(cur) = crate::idt::safe_rdmsr_local(MSR_AMD_CSTATE_CFG)
        && cur != want_cfg
    {
        unsafe { cpu::wrmsr(MSR_AMD_CSTATE_CFG, want_cfg) };
    }
}

pub(in crate::smp) fn throttle_parked_ap_pstate() {
    let max_p = AMD_IDLE_MAX_PSTATE.load(Ordering::Acquire);
    if max_p != u32::MAX {
        if let Some(hwcr) = crate::idt::safe_rdmsr_local(MSR_AMD_HWCR) {
            let next = hwcr | HWCR_CPB_DIS;
            if next != hwcr {
                unsafe { cpu::wrmsr(MSR_AMD_HWCR, next) };
            }
        }
        unsafe { cpu::wrmsr(MSR_AMD_PSTATE_CTL, u64::from(max_p)) };
    }
}

pub(in crate::smp) fn probe_amd_cc6_port(is_hypervisor: bool) -> u16 {
    if is_hypervisor {
        return 0;
    }
    let leaf0 = __cpuid(0);
    let mut vendor = [0u8; 12];
    vendor[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
    vendor[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
    vendor[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
    if &vendor != b"AuthenticAMD" {
        return 0;
    }
    let leaf1 = __cpuid(1);
    let base_fam = (leaf1.eax >> 8) & 0xF;
    let ext_fam = (leaf1.eax >> 20) & 0xFF;
    let family = if base_fam == 0xF {
        base_fam + ext_fam
    } else {
        base_fam
    };
    if !matches!(family, 0x17 | 0x19 | 0x1A) {
        return 0;
    }
    let Ok(msr) = crate::ring0::safe_rdmsr(MSR_AMD_CSTATE_BASE_ADDR) else {
        return 0;
    };
    let base = (msr & 0xFFFF) as u16;
    if (0x100..=0xFFFE).contains(&base) {
        AMD_CSTATE_BASE_MSR.store(msr, Ordering::Release);
        if let Ok(cfg) = crate::ring0::safe_rdmsr(MSR_AMD_CSTATE_CFG) {
            AMD_CSTATE_CFG_MSR.store(cfg, Ordering::Release);
        }
        let mut valid_max = u32::MAX;
        for p in 0u32..8 {
            if let Ok(def) = crate::ring0::safe_rdmsr(MSR_AMD_PSTATE_DEF_BASE + p)
                && (def & (1u64 << 63)) != 0
            {
                valid_max = p;
            }
        }
        if valid_max != u32::MAX {
            AMD_IDLE_MAX_PSTATE.store(valid_max, Ordering::Release);
        }
        base + 1
    } else {
        0
    }
}
