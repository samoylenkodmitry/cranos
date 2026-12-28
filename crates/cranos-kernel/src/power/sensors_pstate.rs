use core::sync::atomic::Ordering;

use cranos_runtime::power_policy::should_reconcile_pstate;

use super::state::{
    HAS_AMD_PSTATES, HAS_AMD_SMN_TEMP, HAS_INTEL_DTS_TEMP, INTEL_TJMAX_C, INTEL_USE_PKG_DTS,
    MAX_PSTATE, POLICY_EPOCH, TARGET_BOOST, TARGET_PSTATE,
};
use crate::cpu;
use crate::pci::{pci_read32, pci_write32};
use crate::smp;

// AMD Zen hardware P-state & boost MSRs
const MSR_AMD_HWCR: u32 = 0xC001_0015;
const HWCR_CPB_DIS_BIT: u64 = 1 << 25;
pub(super) const MSR_AMD_PSTATE_CUR_LIM: u32 = 0xC001_0061;
const MSR_AMD_PSTATE_CTL: u32 = 0xC001_0062;
pub(super) const MSR_AMD_PSTATE_DEF_BASE: u32 = 0xC001_0064;

// AMD Zen 2/3 SMN thermal sensor (k10temp F17H_M01H_THM_TCON_CUR_TMP)
const AMD_SMN_THM_TCON_CUR_TMP: u32 = 0x0005_9800;

pub(super) fn read_intel_dts_temp_c() -> Option<u8> {
    if !HAS_INTEL_DTS_TEMP.load(Ordering::Acquire) {
        return None;
    }
    let msr = if INTEL_USE_PKG_DTS.load(Ordering::Acquire) {
        0x1B1u32 // IA32_PACKAGE_THERM_STATUS
    } else {
        0x19Cu32 // IA32_THERM_STATUS
    };
    let raw = crate::ring0::safe_rdmsr(msr).ok()?;
    if (raw & (1u64 << 31)) == 0 {
        return None;
    }
    let delta = ((raw >> 16) & 0x7F) as u8;
    let tj = INTEL_TJMAX_C.load(Ordering::Acquire);
    let c = tj.saturating_sub(delta);
    if (1..=120).contains(&c) {
        Some(c)
    } else {
        None
    }
}

pub(super) fn read_intel_cur_mhz() -> u32 {
    if let Ok(raw) = crate::ring0::safe_rdmsr(0x198) {
        let ratio = ((raw >> 8) & 0xFF) as u32;
        if (4..=75).contains(&ratio) {
            return ratio * 100;
        }
    }
    0
}

pub(super) fn read_cpu_temp_c() -> Option<u8> {
    if HAS_AMD_SMN_TEMP.load(Ordering::Acquire) {
        read_amd_smn_tctl_c()
    } else if HAS_INTEL_DTS_TEMP.load(Ordering::Acquire) {
        read_intel_dts_temp_c()
    } else {
        None
    }
}

pub(super) fn read_amd_smn_tctl_c() -> Option<u8> {
    if !HAS_AMD_SMN_TEMP.load(Ordering::Acquire) {
        return None;
    }
    pci_write32(0, 0, 0, 0x60, AMD_SMN_THM_TCON_CUR_TMP);
    let raw = pci_read32(0, 0, 0, 0x64);
    if raw == 0 || raw == 0xFFFF_FFFF {
        return None;
    }
    let mut tctl_mc = (((raw >> 21) & 0x7FF) as i32) * 125;
    if (raw & (1 << 19)) != 0 {
        tctl_mc -= 49_000;
    }
    let c = tctl_mc / 1000;
    if (1..=120).contains(&c) {
        Some(c as u8)
    } else {
        None
    }
}

/// Returns whether AMD Zen hardware P-state MSRs (`0xC001_0062`/`0xC001_0063`/`0xC001_0015`)
/// were detected and enabled on this CPU.
#[inline]
pub fn has_amd_pstates() -> bool {
    HAS_AMD_PSTATES.load(Ordering::Relaxed)
}

/// Applies the active P-state and Core Performance Boost setting on the calling CPU core.
pub fn apply_current_core_policy() {
    if !HAS_AMD_PSTATES.load(Ordering::Acquire) {
        return;
    }
    let pstate = TARGET_PSTATE
        .load(Ordering::Acquire)
        .min(MAX_PSTATE.load(Ordering::Relaxed));
    let boost = TARGET_BOOST.load(Ordering::Acquire);
    unsafe {
        let hwcr = cpu::rdmsr(MSR_AMD_HWCR);
        let next_hwcr = if boost {
            hwcr & !HWCR_CPB_DIS_BIT
        } else {
            hwcr | HWCR_CPB_DIS_BIT
        };
        if next_hwcr != hwcr {
            cpu::wrmsr(MSR_AMD_HWCR, next_hwcr);
        }
        cpu::wrmsr(MSR_AMD_PSTATE_CTL, pstate as u64);
    }
    smp::record_local_hw_clock_state();
}

/// Applies the active P-state and boost setting on the calling core if BSP updated the policy.
#[inline]
pub fn sync_current_core_policy(last_epoch: &mut u64) {
    let cur = POLICY_EPOCH.load(Ordering::Acquire);
    if cur != *last_epoch {
        apply_current_core_policy();
        *last_epoch = cur;
    }
}

pub(super) fn apply_policy_all_cores(pstate: u8, boost: bool, force: bool) {
    if !HAS_AMD_PSTATES.load(Ordering::Acquire) {
        return;
    }
    let _ = crate::svm_smp::reap_drained_workers_if_any();
    let max_p = MAX_PSTATE.load(Ordering::Relaxed);
    let clamped = pstate.min(max_p);
    let prev_p = TARGET_PSTATE.swap(clamped, Ordering::AcqRel);
    let prev_b = TARGET_BOOST.swap(boost, Ordering::AcqRel);
    if !should_reconcile_pstate(prev_p, prev_b, clamped, boost, force) {
        return;
    }
    POLICY_EPOCH.fetch_add(1, Ordering::Release);
    // Wake reserved dedicated APs BEFORE parallel_run so both dedicated and pooled cores
    // transition P-state domains together instead of leaving pooled cores observing a stale
    // higher-voltage domain PStateStat while dedicated APs are still at P0/P1.
    smp::wake_reserved_dedicated_aps();
    let cores = smp::physical_cores();
    smp::parallel_run(cores, &|_wid, _total| {
        apply_current_core_policy();
    });
}
