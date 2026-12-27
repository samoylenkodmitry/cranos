//! Optional SysV register arguments at kernel entry. RDI and BootInfo are
//! unchanged. Older kernels ignore the extra arguments. An older loader
//! supplies no tag, so the kernel has only its own timestamps.
/// V2 uses the same timing registers. RDI points at BootInfoV2.
pub const TIMING_V2: u64 = u64::from_le_bytes(*b"CRANTSC2");
pub const TIMING_V1: u64 = u64::from_le_bytes(*b"CRANTSC1");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Handoff {
    pub loader: u64,
    pub exit: u64,
}

impl Handoff {
    #[inline]
    pub fn decode(tag: u64, loader: u64, exit: u64, kernel: u64) -> Option<Self> {
        (matches!(tag, TIMING_V1 | TIMING_V2) && loader < exit && exit <= kernel)
            .then_some(Self { loader, exit })
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub fn stamp() -> u64 {
    // Both stages sample on the bootstrap CPU. Keep the read after the
    // preceding work, including the successful ExitBootServices return.
    unsafe {
        core::arch::asm!("lfence", options(nostack, preserves_flags));
        core::arch::x86_64::_rdtsc()
    }
}

#[inline]
pub fn elapsed_us(start: u64, end: u64, hz: u64) -> Option<u64> {
    let ticks = end.checked_sub(start)?;
    let us = (ticks as u128 * 1_000_000).checked_div(hz as u128)?;
    u64::try_from(us).ok()
}

/// Decodes AMD Zen 2/3/4 (Family 0x17 / 0x19) `MSR_AMD_PSTATE_DEF_0` (`0xC001_0064`) P0
/// nominal core frequency (`CoreCOF = 200 MHz * CpuFid / CpuDfsId`), used as the nominal
/// invariant TSC clock rate on bare-metal AMD Zen processors.
#[inline]
pub fn decode_amd_zen_p0_hz(family: u32, p0_def: u64) -> Option<u64> {
    if !matches!(family, 0x17 | 0x19) {
        return None;
    }
    if (p0_def & (1u64 << 63)) == 0 {
        return None;
    }
    let fid = p0_def & 0xFF;
    let did = (p0_def >> 8) & 0x3F;
    if fid < 16 || !(8..=0x30).contains(&did) {
        return None;
    }
    let hz = fid.checked_mul(200_000_000)? / did;
    (400_000_000..=10_000_000_000).contains(&hz).then_some(hz)
}

const KVM_SIG: (u32, u32, u32) = (
    u32::from_le_bytes(*b"KVMK"),
    u32::from_le_bytes(*b"VMKV"),
    u32::from_le_bytes(*b"M\0\0\0"),
);

const VMWARE_SIG: (u32, u32, u32) = (
    u32::from_le_bytes(*b"VMwa"),
    u32::from_le_bytes(*b"reVM"),
    u32::from_le_bytes(*b"ware"),
);

/// Returns whether hypervisor CPUID leaf `0x4000_0000` advertises a vendor that defines
/// leaf `0x4000_0010` as generic timing information (`EAX` = TSC kHz, `EBX` = APIC bus kHz).
#[inline]
pub const fn supports_hypervisor_timing_leaf(max_leaf: u32, ebx: u32, ecx: u32, edx: u32) -> bool {
    max_leaf >= 0x4000_0010 && matches!((ebx, ecx, edx), KVM_SIG | VMWARE_SIG)
}

/// Decodes hypervisor timing CPUID leaf `0x4000_0010` `EAX` (TSC frequency in kHz).
#[inline]
pub fn decode_hypervisor_tsc_hz(eax_khz: u32) -> Option<u64> {
    let khz = u64::from(eax_khz);
    (400_000..=10_000_000).contains(&khz).then_some(khz * 1_000)
}

/// Decodes hypervisor timing CPUID leaf `0x4000_0010` `EBX` (APIC bus clock in kHz) into
/// LAPIC timer ticks/sec for DCR divide-by-16 (`0x3`).
#[inline]
pub fn decode_hypervisor_lapic_div16_hz(ebx_khz: u32) -> Option<u64> {
    let khz = u64::from(ebx_khz);
    (1_000..=2_000_000)
        .contains(&khz)
        .then_some((khz * 1_000) / 16)
}

#[cfg(test)]
#[path = "tests/timing_tests.rs"]
mod tests;
