use core::arch::x86_64::{__cpuid, __cpuid_count};
use core::sync::atomic::Ordering;

use super::super::dispatch::MAX_WORKERS;
use super::super::lapic::PRIMARY_L3_IDS;

pub(super) fn detect_l3_sharing_threads() -> u32 {
    let probe_leaf = |leaf: u32| -> Option<u32> {
        for sub in 0u32..16 {
            let res = __cpuid_count(leaf, sub);
            let cache_type = res.eax & 0x1F;
            if cache_type == 0 {
                break;
            }
            let level = (res.eax >> 5) & 0x7;
            if level == 3 {
                return Some(((res.eax >> 14) & 0xFFF) + 1);
            }
        }
        None
    };
    let max_ext = __cpuid(0x8000_0000).eax;
    if max_ext >= 0x8000_001D
        && (__cpuid(0x8000_0001).ecx & (1 << 22)) != 0
        && let Some(sharing) = probe_leaf(0x8000_001D)
    {
        return sharing;
    }
    if __cpuid(0).eax >= 0x04
        && let Some(sharing) = probe_leaf(0x04)
    {
        return sharing;
    }
    0
}

pub(super) fn distinct_l3_domains(phys: usize) -> usize {
    let mut seen = [0u32; MAX_WORKERS];
    let mut len = 0usize;
    for l3 in &PRIMARY_L3_IDS[..phys.min(MAX_WORKERS)] {
        let dom = l3.load(Ordering::Acquire);
        if !seen[..len].contains(&dom) {
            seen[len] = dom;
            len += 1;
        }
    }
    len.max(1)
}

pub(super) fn is_smt_secondary_thread() -> bool {
    // 1. CPUID leaf 0xB subleaf 0: SMT level width in EAX[4:0], x2APIC ID in EDX
    //    (supported on Intel Core and AMD Zen 2 / Ryzen 3950X).
    let max_leaf = __cpuid(0).eax;
    if max_leaf >= 0xB {
        let smt = __cpuid_count(0xB, 0);
        let level_type = (smt.ecx >> 8) & 0xFF;
        let shift = smt.eax & 0x1F;
        if level_type == 1 && shift > 0 {
            let smt_mask = (1u32 << shift) - 1;
            return (smt.edx & smt_mask) != 0;
        }
    }
    // 2. Fallback: AMD Topology Extensions leaf 0x8000_001E (EBX[15:8] = threads_per_core - 1).
    let max_ext = __cpuid(0x8000_0000).eax;
    if max_ext >= 0x8000_001E {
        let ext1 = __cpuid(0x8000_0001);
        if (ext1.ecx & (1 << 22)) != 0 {
            let topo = __cpuid(0x8000_001E);
            let threads_per_core = ((topo.ebx >> 8) & 0xFF) + 1;
            if threads_per_core > 1 {
                return !topo.eax.is_multiple_of(threads_per_core);
            }
        }
    }
    false
}
