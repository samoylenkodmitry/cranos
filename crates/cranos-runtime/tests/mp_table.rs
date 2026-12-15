use cranos_runtime::mp_table::{
    GPU_SERVICE_MAX_VCPUS, GUEST_LAPIC_BASE, MAX_VM_VCPUS, MP_CFG_GPA, build_mp_tables,
    clamp_vcpu_count, gpu_service_vcpu_count,
};

#[test]
fn mp_table_checksums_and_processor_entries_are_spec_valid() {
    let tables = build_mp_tables(4, 0x0087_0F10, 0x178B_FBFF).expect("build 4-vCPU MP table");

    assert_eq!(&tables.floating_pointer[0..4], b"_MP_");
    assert_eq!(
        u32::from_le_bytes(tables.floating_pointer[4..8].try_into().unwrap()),
        MP_CFG_GPA as u32
    );
    assert_eq!(
        tables
            .floating_pointer
            .iter()
            .fold(0u8, |a, &b| a.wrapping_add(b)),
        0
    );

    let cfg = &tables.config_table;
    assert_eq!(&cfg[0..4], b"PCMP");
    assert_eq!(
        u16::from_le_bytes(cfg[4..6].try_into().unwrap()) as usize,
        cfg.len()
    );
    assert_eq!(cfg.iter().fold(0u8, |a, &b| a.wrapping_add(b)), 0);
    assert_eq!(u16::from_le_bytes(cfg[34..36].try_into().unwrap()), 5); // 4 CPUs + 1 ISA bus
    assert_eq!(
        u32::from_le_bytes(cfg[36..40].try_into().unwrap()),
        GUEST_LAPIC_BASE
    );

    // Check vCPU 0 is BSP+EN and vCPUs 1..3 are AP+EN.
    for vcpu in 0..4usize {
        let base = 44 + vcpu * 20;
        assert_eq!(cfg[base], 0); // Processor entry
        assert_eq!(cfg[base + 1], vcpu as u8);
        assert_eq!(cfg[base + 2], 0x14);
        assert_eq!(cfg[base + 3], if vcpu == 0 { 0x03 } else { 0x01 });
    }
    let bus_off = 44 + 4 * 20;
    assert_eq!(cfg[bus_off], 1);
    assert_eq!(&cfg[bus_off + 2..bus_off + 8], b"ISA   ");
}

#[test]
fn rejects_invalid_vcpu_counts_and_clamps_to_host_aps() {
    assert!(build_mp_tables(0, 0, 0).is_err());
    assert!(build_mp_tables(MAX_VM_VCPUS + 1, 0, 0).is_err());
    assert_eq!(clamp_vcpu_count(1, 15), 1);
    assert_eq!(clamp_vcpu_count(6, 0), 1);
    assert_eq!(clamp_vcpu_count(6, 4), 4);
    assert_eq!(clamp_vcpu_count(16, 15), MAX_VM_VCPUS);
}

#[test]
fn gpu_service_vcpu_sizing_scales_with_available_aps() {
    assert_eq!(gpu_service_vcpu_count(0), 1);
    assert_eq!(gpu_service_vcpu_count(1), 1);
    assert_eq!(gpu_service_vcpu_count(3), 1);
    assert_eq!(gpu_service_vcpu_count(4), 2);
    assert_eq!(gpu_service_vcpu_count(9), 2);
    assert_eq!(gpu_service_vcpu_count(10), GPU_SERVICE_MAX_VCPUS);
    assert_eq!(gpu_service_vcpu_count(15), GPU_SERVICE_MAX_VCPUS);
}
