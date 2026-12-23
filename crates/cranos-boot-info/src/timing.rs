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

pub fn elapsed_us(start: u64, end: u64, hz: u64) -> Option<u64> {
    let ticks = end.checked_sub(start)?;
    let us = (ticks as u128 * 1_000_000).checked_div(hz as u128)?;
    u64::try_from(us).ok()
}

/// Decodes AMD Zen 2/3/4 (Family 0x17 / 0x19) `MSR_AMD_PSTATE_DEF_0` (`0xC001_0064`) P0
/// nominal core frequency (`CoreCOF = 200 MHz * CpuFid / CpuDfsId`), used as the nominal
/// invariant TSC clock rate on bare-metal AMD Zen processors.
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

/// Returns whether hypervisor CPUID leaf `0x4000_0000` advertises a vendor that defines
/// leaf `0x4000_0010` as generic timing information (`EAX` = TSC kHz, `EBX` = APIC bus kHz).
pub fn supports_hypervisor_timing_leaf(max_leaf: u32, ebx: u32, ecx: u32, edx: u32) -> bool {
    if max_leaf < 0x4000_0010 {
        return false;
    }
    let mut sig = [0u8; 12];
    sig[0..4].copy_from_slice(&ebx.to_le_bytes());
    sig[4..8].copy_from_slice(&ecx.to_le_bytes());
    sig[8..12].copy_from_slice(&edx.to_le_bytes());
    matches!(&sig, b"KVMKVMKVM\0\0\0" | b"VMwareVMware")
}

/// Decodes hypervisor timing CPUID leaf `0x4000_0010` `EAX` (TSC frequency in kHz).
pub fn decode_hypervisor_tsc_hz(eax_khz: u32) -> Option<u64> {
    let khz = u64::from(eax_khz);
    (400_000..=10_000_000).contains(&khz).then_some(khz * 1_000)
}

/// Decodes hypervisor timing CPUID leaf `0x4000_0010` `EBX` (APIC bus clock in kHz) into
/// LAPIC timer ticks/sec for DCR divide-by-16 (`0x3`).
pub fn decode_hypervisor_lapic_div16_hz(ebx_khz: u32) -> Option<u64> {
    let khz = u64::from(ebx_khz);
    (1_000..=2_000_000)
        .contains(&khz)
        .then_some((khz * 1_000) / 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_or_inconsistent_loader_has_no_handoff_time() {
        assert_eq!(Handoff::decode(0, 1, 5, 6), None);
        assert_eq!(Handoff::decode(TIMING_V1, 7, 5, 6), None);
        assert_eq!(Handoff::decode(TIMING_V1, 1, 7, 6), None);
        let h = Handoff::decode(TIMING_V1, 1, 5, 6).unwrap();
        assert_eq!((h.loader, h.exit), (1, 5));
    }

    #[test]
    fn convert_deltas_without_overflow_or_fabricating_zeroes() {
        let s = u64::MAX - 120_000_000;
        assert_eq!(elapsed_us(s, u64::MAX, 2_400_000_000), Some(50_000));
        assert_eq!(elapsed_us(0, 1 << 50, 1_000_000), Some(1 << 50));
        assert_eq!(elapsed_us(0, 1, 0), None);
        assert_eq!(elapsed_us(2, 1, 10), None);
        assert_eq!(elapsed_us(0, u64::MAX, 1), None);
    }

    #[test]
    fn decode_amd_zen_and_hypervisor_clocks() {
        let p0 = |fid: u64, did: u64| (1u64 << 63) | ((did & 0x3F) << 8) | (fid & 0xFF);
        assert_eq!(decode_amd_zen_p0_hz(0x17, p0(140, 8)), Some(3_500_000_000));
        assert_eq!(decode_amd_zen_p0_hz(0x19, p0(180, 8)), Some(4_500_000_000));
        assert_eq!(decode_amd_zen_p0_hz(0x17, p0(140, 10)), Some(2_800_000_000));
        // Disabled P-state, invalid divisor, Zen 5 (different encoding), or out of range fail closed.
        assert_eq!(decode_amd_zen_p0_hz(0x17, p0(140, 8) & !(1u64 << 63)), None);
        assert_eq!(decode_amd_zen_p0_hz(0x17, p0(140, 0)), None);
        assert_eq!(decode_amd_zen_p0_hz(0x17, p0(140, 7)), None);
        assert_eq!(decode_amd_zen_p0_hz(0x17, p0(140, 0x31)), None);
        assert_eq!(decode_amd_zen_p0_hz(0x1A, p0(140, 8)), None);
        assert_eq!(decode_amd_zen_p0_hz(0x17, p0(10, 8)), None);

        assert_eq!(decode_hypervisor_tsc_hz(3_493_000), Some(3_493_000_000));
        assert_eq!(decode_hypervisor_tsc_hz(0), None);
        assert_eq!(decode_hypervisor_tsc_hz(100_000), None);
        assert_eq!(decode_hypervisor_lapic_div16_hz(1_000_000), Some(62_500_000));
        assert_eq!(decode_hypervisor_lapic_div16_hz(0), None);

        let pack = |s: &[u8; 12]| {
            (
                u32::from_le_bytes(s[0..4].try_into().unwrap()),
                u32::from_le_bytes(s[4..8].try_into().unwrap()),
                u32::from_le_bytes(s[8..12].try_into().unwrap()),
            )
        };
        let (kb, kc, kd) = pack(b"KVMKVMKVM\0\0\0");
        let (vb, vc, vd) = pack(b"VMwareVMware");
        let (mb, mc, md) = pack(b"Microsoft Hv");
        assert!(supports_hypervisor_timing_leaf(0x4000_0010, kb, kc, kd));
        assert!(supports_hypervisor_timing_leaf(0x4000_0010, vb, vc, vd));
        assert!(!supports_hypervisor_timing_leaf(0x4000_0001, kb, kc, kd));
        assert!(!supports_hypervisor_timing_leaf(0x4000_0010, mb, mc, md));
    }
}
