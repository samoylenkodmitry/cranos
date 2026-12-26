use super::*;

#[test]
fn guest_acpi_bundle_contains_valid_tables_and_loader_relocations() {
    let ram = GuestRamLayout::new(8192 << 20);
    let cfg = GuestAcpiConfig::new(8, ram);
    let bundle = build_guest_acpi(&cfg);
    assert_eq!(bundle.rsdp.len(), 36);
    assert_eq!(&bundle.rsdp[0..8], b"RSD PTR ");
    assert_ne!(
        u32::from_le_bytes(bundle.rsdp[16..20].try_into().unwrap()),
        0
    );
    assert_ne!(
        u64::from_le_bytes(bundle.rsdp[24..32].try_into().unwrap()),
        0
    );
    assert_eq!(&bundle.tables[0..4], b"FACS");
    assert!(bundle.tables.windows(4).any(|w| w == b"DSDT"));
    let fadt_pos = bundle.tables.windows(4).position(|w| w == b"FACP").unwrap();
    assert_eq!(bundle.tables[fadt_pos + 108], 0x32);
    assert!(bundle.tables.windows(4).any(|w| w == b"APIC"));
    assert!(bundle.tables.windows(4).any(|w| w == b"MCFG"));
    assert!(bundle.tables.windows(4).any(|w| w == b"HPET"));
    assert!(bundle.tables.windows(4).any(|w| w == b"RSDT"));
    assert!(bundle.tables.windows(4).any(|w| w == b"XSDT"));
    assert_eq!(bundle.table_loader.len() % 128, 0);
    assert!(bundle.table_loader.len() >= 19 * 128);

    let e820 = build_fw_cfg_e820(ram);
    assert_eq!(e820.len(), 40);
    assert_eq!(
        u64::from_le_bytes(e820[20..28].try_into().unwrap()),
        HIGH_RAM_GPA_BASE
    );
    assert_eq!(
        u64::from_le_bytes(e820[28..36].try_into().unwrap()),
        5120 << 20
    );
}
