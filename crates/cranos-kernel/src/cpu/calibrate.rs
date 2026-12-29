use core::arch::x86_64::{__cpuid, _rdtsc};
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::clock_rate::First;

use crate::kprintln;
use crate::serial::{inb, outb};

use super::clock::init_calibrated_clock;

static HYPERVISOR_LAPIC_DIV16_HZ: AtomicU64 = AtomicU64::new(0);

const MSR_AMD_PSTATE_DEF_0: u32 = 0xC001_0064;

/// Returns the hypervisor-advertised LAPIC timer rate (after divide-by-16 DCR) if leaf
/// `0x4000_0010` provided a valid bus clock during [`calibrate_tsc`].
pub fn hypervisor_lapic_div16_hz() -> Option<u64> {
    let hz = HYPERVISOR_LAPIC_DIV16_HZ.load(Ordering::Relaxed);
    (hz > 0).then_some(hz)
}

fn calibrate_tsc_pit() -> Option<u64> {
    // Use PIT channel 2 one-shot for ~2 ms (2386 ticks at 1_193_182 Hz = 0.04% resolution).
    const PIT_HZ: u64 = 1_193_182;
    const TICKS: u16 = 2_386; // ~2.000 ms
    unsafe {
        let gate = inb(0x61);
        // Disable speaker + lower channel 2 gate before programming counter.
        outb(0x61, gate & !0x03);
        outb(0x43, 0xB0); // Channel 2, lobyte/hibyte, mode 0 (interrupt on terminal count)
        outb(0x42, (TICKS & 0xFF) as u8);
        outb(0x42, (TICKS >> 8) as u8);
        // Raise channel 2 gate to start countdown.
        let before = _rdtsc();
        outb(0x61, (gate & !0x02) | 0x01);
        let start = _rdtsc();
        let mut spins = 0u32;
        while (inb(0x61) & 0x20) == 0 {
            spins = spins.wrapping_add(1);
            if spins > 20_000_000 {
                return None;
            }
            core::hint::spin_loop();
        }
        let end = _rdtsc();
        outb(0x61, gate & !0x03);
        let delta = end.saturating_sub(start);
        // The timer ran during a pause here, so the result would be too low.
        if start.saturating_sub(before) > delta / 20 {
            return Some(0);
        }
        Some(((delta as u128) * (PIT_HZ as u128) / (TICKS as u128)) as u64)
    }
}

pub fn calibrate_tsc() -> (u64, &'static str) {
    let mut source = "crystal";
    let leaf0 = __cpuid(0);
    let max_leaf = leaf0.eax;
    let leaf1 = __cpuid(1);
    let is_hypervisor = (leaf1.ecx & (1 << 31)) != 0;
    let mut hz = 0u64;
    HYPERVISOR_LAPIC_DIV16_HZ.store(0, Ordering::Relaxed);

    // Leaf 0x15: exact TSC / core crystal clock ratio (Alder Lake i5-12400 provides this).
    if max_leaf >= 0x15 {
        let r = __cpuid(0x15);
        if r.eax != 0 && r.ebx != 0 && r.ecx != 0 {
            hz = (r.ecx as u64) * (r.ebx as u64) / (r.eax as u64);
        }
    }
    // Leaf 0x16: processor base frequency in MHz.
    if hz == 0 && max_leaf >= 0x16 {
        let r = __cpuid(0x16);
        let base_mhz = (r.eax & 0xFFFF) as u64;
        if (400..=10_000).contains(&base_mhz) {
            source = "base_mhz";
            hz = base_mhz * 1_000_000;
        }
    }
    // Hypervisor timing leaf 0x4000_0010 (KVM / VMware): instant TSC and APIC bus rates.
    if is_hypervisor {
        let hv0 = __cpuid(0x4000_0000);
        if cranos_boot_info::timing::supports_hypervisor_timing_leaf(
            hv0.eax, hv0.ebx, hv0.ecx, hv0.edx,
        ) {
            let hv = __cpuid(0x4000_0010);
            if let Some(lapic_hz) =
                cranos_boot_info::timing::decode_hypervisor_lapic_div16_hz(hv.ebx)
            {
                HYPERVISOR_LAPIC_DIV16_HZ.store(lapic_hz, Ordering::Relaxed);
            }
            if hz == 0
                && let Some(hv_hz) = cranos_boot_info::timing::decode_hypervisor_tsc_hz(hv.eax)
            {
                source = "hypervisor";
                hz = hv_hz;
            }
        }
    }
    // Bare-metal AMD Zen 2/3/4 with invariant TSC: exact P0 nominal rate from MSRC001_0064.
    if hz == 0 && !is_hypervisor {
        let mut vendor = [0u8; 12];
        vendor[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
        vendor[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
        vendor[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
        let max_ext = __cpuid(0x8000_0000).eax;
        let invariant_tsc = max_ext >= 0x8000_0007 && (__cpuid(0x8000_0007).edx & (1 << 8)) != 0;
        if &vendor == b"AuthenticAMD" && invariant_tsc {
            let base_fam = (leaf1.eax >> 8) & 0xF;
            let ext_fam = (leaf1.eax >> 20) & 0xFF;
            let family = if base_fam == 0xF {
                base_fam + ext_fam
            } else {
                base_fam
            };
            if let Some(p0_def) = crate::idt::safe_rdmsr_local(MSR_AMD_PSTATE_DEF_0)
                && let Some(p0_hz) = cranos_boot_info::timing::decode_amd_zen_p0_hz(family, p0_def)
            {
                source = "amd_p0";
                hz = p0_hz;
            }
        }
    }
    // Fallback: calibrate directly against PIT channel 2 (2 ms one-shot).
    let mut agree = true;
    if !(400_000_000..=10_000_000_000).contains(&hz) {
        let mut tries = 0;
        let first = First::find(|| {
            tries += 1;
            calibrate_tsc_pit()
        });
        source = if first.is_some() { "pit" } else { "fallback" };
        First { hz, agree } = first.unwrap_or(First {
            hz: 3_500_000_000,
            agree: false,
        });
        kprintln!(
            "[clock] TSC {:.3} MHz from {source}, tries={tries} agree={agree}",
            hz as f64 / 1e6
        );
    }

    init_calibrated_clock(unsafe { _rdtsc() }, hz, source, agree);
    (hz, source)
}
