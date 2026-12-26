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
    assert_eq!(
        decode_hypervisor_lapic_div16_hz(1_000_000),
        Some(62_500_000)
    );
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
