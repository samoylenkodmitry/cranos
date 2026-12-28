use core::arch::x86_64::__cpuid;
use core::sync::atomic::Ordering;

use cranos_runtime::energy::EnergyMeter;

use super::ec_fan::EC_CMD_PORT;
use super::sensors_pstate::{
    MSR_AMD_PSTATE_CUR_LIM, MSR_AMD_PSTATE_DEF_BASE, read_amd_smn_tctl_c, read_intel_cur_mhz,
    read_intel_dts_temp_c,
};
use super::state::{
    CLEVO_SUBSYS, ENERGY, FORCE_TICK, HAS_AMD_PSTATES, HAS_AMD_SMN_TEMP, HAS_CLEVO_EC,
    HAS_INTEL_DTS_TEMP, INTEL_CUR_MHZ, INTEL_TJMAX_C, INTEL_USE_PKG_DTS, IS_HYPERVISOR,
    LAST_BUSY_NS, LAST_GPU_POLL_NS, LAST_TEMP_C, LAST_TICK_NS, MAX_PSTATE, PSTATE_MHZ,
    PSTATE_RECONCILED, TARGET_BOOST, TARGET_PSTATE,
};
use crate::cpu;
use crate::kprintln;
use crate::pci::pci_read32;
use crate::serial::inb;

// The energy of the whole processor and its units, for AMD and for Intel
const AMD_ENERGY: [u32; 2] = [0xC001_0299, 0xC001_029B];
const INTEL_ENERGY: [u32; 2] = [0x606, 0x611];

pub fn init() {
    let leaf0 = __cpuid(0);
    let leaf1 = __cpuid(1);
    let hypervisor = (leaf1.ecx & (1 << 31)) != 0;
    IS_HYPERVISOR.store(hypervisor, Ordering::Release);

    let mut vendor = [0u8; 12];
    vendor[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
    vendor[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
    vendor[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
    let is_amd = &vendor == b"AuthenticAMD";
    let is_intel = &vendor == b"GenuineIntel";

    let base_fam = (leaf1.eax >> 8) & 0xF;
    let ext_fam = (leaf1.eax >> 20) & 0xFF;
    let family = if base_fam == 0xF {
        base_fam + ext_fam
    } else {
        base_fam
    };

    if hypervisor {
        kprintln!("[power] Running inside hypervisor: skipping bare-metal P-state/SMN/EC control");
        return;
    }

    let has_amd_energy = is_amd
        && __cpuid(0x8000_0000).eax >= 0x8000_0007
        && __cpuid(0x8000_0007).edx & (1 << 14) != 0;
    if has_amd_energy || is_intel {
        let [units, energy] = if is_amd { AMD_ENERGY } else { INTEL_ENERGY };
        let read = |register| crate::ring0::safe_rdmsr(register).ok();
        *ENERGY.lock() = read(energy)
            .and_then(|_| read(units))
            .and_then(EnergyMeter::new)
            .map(|meter| (meter, energy));
    }

    if is_amd && matches!(family, 0x17 | 0x19 | 0x1A) {
        let cur_lim = unsafe { cpu::rdmsr(MSR_AMD_PSTATE_CUR_LIM) };
        let max_p = ((cur_lim >> 4) & 0x7) as u8;
        let mut valid_max = 0u8;
        for p in 0..=max_p.min(7) {
            let def = unsafe { cpu::rdmsr(MSR_AMD_PSTATE_DEF_BASE + p as u32) };
            if (def & (1u64 << 63)) != 0 {
                let fid = (def & 0xFF) as u32;
                let did = ((def >> 8) & 0x3F) as u32;
                let mhz = (fid * 200).checked_div(did).unwrap_or(0);
                PSTATE_MHZ[p as usize].store(mhz, Ordering::Relaxed);
                valid_max = p;
            }
        }
        if PSTATE_MHZ[0].load(Ordering::Relaxed) > 0 {
            MAX_PSTATE.store(valid_max, Ordering::Release);
            HAS_AMD_PSTATES.store(true, Ordering::Release);
            // Keep full P0 boot speed through the first frame; the first `power::tick()`
            // immediately reconciles online primary cores to idle P-state + boost OFF.
            TARGET_PSTATE.store(0, Ordering::Release);
            TARGET_BOOST.store(true, Ordering::Release);
            PSTATE_RECONCILED.store(false, Ordering::Release);
            kprintln!(
                "[power] AMD Zen (fam={:#x}) P-states P0={}MHz..P{}={}MHz (boot P0; idle -> P{}, boost OFF after first frame)",
                family,
                PSTATE_MHZ[0].load(Ordering::Relaxed),
                valid_max,
                PSTATE_MHZ[valid_max as usize].load(Ordering::Relaxed),
                valid_max
            );
        }

        let host_id = pci_read32(0, 0, 0, 0x00);
        if (host_id & 0xFFFF) == 0x1022 {
            HAS_AMD_SMN_TEMP.store(true, Ordering::Release);
            if let Some(t) = read_amd_smn_tctl_c() {
                LAST_TEMP_C.store(t, Ordering::Release);
                kprintln!("[power] AMD SMN Tctl live sensor online ({} C)", t);
            } else {
                // Keep HAS_AMD_SMN_TEMP true so subsequent ticks retry SMN and fail closed
                // to firmware automatic fan control while no valid CPU temperature is present.
                kprintln!(
                    "[power] AMD SMN Tctl pending initial sample; keeping firmware fan fallback"
                );
            }
        }
    } else if is_intel && leaf0.eax >= 6 {
        let leaf6 = __cpuid(6);
        let has_core_dts = (leaf6.eax & 1) != 0;
        let has_pkg_dts = (leaf6.eax & (1 << 6)) != 0;
        if has_core_dts || has_pkg_dts {
            let tj = crate::ring0::safe_rdmsr(0x1A2)
                .ok()
                .map(|v| ((v >> 16) & 0xFF) as u8)
                .filter(|&t| (60..=115).contains(&t))
                .unwrap_or(100);
            INTEL_TJMAX_C.store(tj, Ordering::Release);
            INTEL_USE_PKG_DTS.store(has_pkg_dts, Ordering::Release);
            HAS_INTEL_DTS_TEMP.store(true, Ordering::Release);
            let mhz = read_intel_cur_mhz();
            INTEL_CUR_MHZ.store(mhz, Ordering::Release);
            if let Some(t) = read_intel_dts_temp_c() {
                LAST_TEMP_C.store(t, Ordering::Release);
                kprintln!(
                    "[power] Intel {} DTS live sensor online ({} C, TjMax={} C, {} MHz)",
                    if has_pkg_dts { "Package" } else { "Core" },
                    t,
                    tj,
                    mhz
                );
            } else {
                kprintln!(
                    "[power] Intel {} DTS pending initial sample; keeping firmware fan fallback",
                    if has_pkg_dts { "Package" } else { "Core" }
                );
            }
        }
    }

    // Probe Clevo NH5xAx laptop via PCI Subsystem Vendor ID 0x1558 on host/LPC bridge.
    // Leave firmware automatic fan control active during boot and defer synchronous EC
    // GPU temperature polling + initial QUIET-95 fan writes to the first `power::tick()`.
    let sub0 = pci_read32(0, 0, 0, 0x2C);
    let sub_lpc = pci_read32(0, 0x14, 3, 0x2C);
    let is_clevo = (sub0 & 0xFFFF) == 0x1558 || (sub_lpc & 0xFFFF) == 0x1558;
    if is_clevo && unsafe { inb(EC_CMD_PORT) } != 0xFF {
        CLEVO_SUBSYS.store(sub0, Ordering::Release);
        HAS_CLEVO_EC.store(true, Ordering::Release);
    }

    LAST_TICK_NS.store(0, Ordering::Relaxed);
    LAST_BUSY_NS.store(0, Ordering::Relaxed);
    LAST_GPU_POLL_NS.store(0, Ordering::Relaxed);
    FORCE_TICK.store(true, Ordering::Release);
}
