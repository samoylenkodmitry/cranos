use cranos_boot_info::slots::{parse_device_path_gpt_guid, parse_hard_drive_gpt_guid};

const SAMPLE_GPT_GUID: [u8; 16] = [
    0x78, 0x56, 0x34, 0x12, 0xab, 0x90, 0xef, 0xcd, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
];

fn uefi_node(ty: u8, sub: u8, payload: &[u8]) -> Vec<u8> {
    let len = u16::try_from(4 + payload.len()).unwrap();
    let mut out = Vec::with_capacity(usize::from(len));
    out.push(ty);
    out.push(sub);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn hard_drive_node(
    part_num: u32,
    start_lba: u64,
    size_lba: u64,
    sig: &[u8; 16],
    format: u8,
    sig_type: u8,
) -> Vec<u8> {
    let mut node = Vec::with_capacity(42);
    node.push(0x04); // Media Device Path
    node.push(0x01); // Hard Drive
    node.extend_from_slice(&42u16.to_le_bytes());
    node.extend_from_slice(&part_num.to_le_bytes());
    node.extend_from_slice(&start_lba.to_le_bytes());
    node.extend_from_slice(&size_lba.to_le_bytes());
    node.extend_from_slice(sig);
    node.push(format);
    node.push(sig_type);
    node
}

#[test]
fn extracts_gpt_guid_from_multi_node_device_path_matching_gpt_entry_and_partition_info() {
    // Raw 128-byte GPT partition entry fixture: ESP TypeGUID @ 0..16, UniquePartitionGUID @ 16..32.
    let mut gpt_entry = [0u8; 128];
    gpt_entry[0..16].copy_from_slice(&[
        0x28, 0x73, 0x2a, 0xc1, 0x1f, 0xf8, 0xd2, 0x11, 0xba, 0x4b, 0x00, 0xa0, 0xc9, 0x3e, 0xc9,
        0x3b,
    ]);
    gpt_entry[16..32].copy_from_slice(&SAMPLE_GPT_GUID);

    // Raw EFI_PARTITION_INFO_PROTOCOL prefix (Revision | Type=GPT(2) | System=1 | Reserved | GptEntry).
    let mut part_info = [0u8; 48];
    part_info[4..8].copy_from_slice(&2u32.to_le_bytes());
    part_info[8] = 1;
    part_info[16..48].copy_from_slice(&gpt_entry[..32]);

    // Realistic UEFI PciRoot -> PCI -> NVMe Namespace -> HardDrive(GPT) -> EndEntire device path.
    let mut path = Vec::new();
    path.extend_from_slice(&uefi_node(
        0x02,
        0x01,
        &[0x0a, 0x03, 0x41, 0xd0, 0, 0, 0, 0],
    )); // ACPI PCI Root
    path.extend_from_slice(&uefi_node(0x01, 0x01, &[0x00, 0x02])); // PCI Device 02.00
    path.extend_from_slice(&uefi_node(
        0x03,
        0x17,
        &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    )); // NVMe NSID 1
    let hd = hard_drive_node(1, 2048, 524_288, &SAMPLE_GPT_GUID, 0x02, 0x02);
    path.extend_from_slice(&hd);
    path.extend_from_slice(&uefi_node(0x7f, 0xff, &[])); // End Entire Device Path

    assert_eq!(parse_hard_drive_gpt_guid(&hd), Some(SAMPLE_GPT_GUID));
    assert_eq!(parse_device_path_gpt_guid(&path), Some(SAMPLE_GPT_GUID));
    assert_eq!(&gpt_entry[16..32], &part_info[32..48]);
    assert_eq!(
        parse_device_path_gpt_guid(&path).unwrap(),
        part_info[32..48]
    );
}

#[test]
fn continues_past_end_instance_and_accepts_extended_hard_drive_node() {
    let mut path = Vec::new();
    // Instance 1: messaging node without Hard Drive, terminated by End of Instance (0x7f, 0x01).
    path.extend_from_slice(&uefi_node(0x03, 0x17, &[1, 0, 0, 0]));
    path.extend_from_slice(&uefi_node(0x7f, 0x01, &[]));
    // Instance 2: non-GPT Hard Drive node followed by extended 48-byte GPT Hard Drive node.
    path.extend_from_slice(&hard_drive_node(1, 63, 1024, &SAMPLE_GPT_GUID, 0x01, 0x01));
    let mut extended_hd = hard_drive_node(2, 2048, 102_400, &SAMPLE_GPT_GUID, 0x02, 0x02);
    extended_hd[2..4].copy_from_slice(&48u16.to_le_bytes());
    extended_hd.extend_from_slice(&[0xaa; 6]);
    path.extend_from_slice(&extended_hd);
    path.extend_from_slice(&uefi_node(0x7f, 0xff, &[]));

    assert_eq!(
        parse_hard_drive_gpt_guid(&extended_hd),
        Some(SAMPLE_GPT_GUID)
    );
    assert_eq!(parse_device_path_gpt_guid(&path), Some(SAMPLE_GPT_GUID));
}

#[test]
fn rejects_non_gpt_non_guid_zero_truncated_and_malformed_device_paths() {
    // Empty and short slices.
    assert_eq!(parse_hard_drive_gpt_guid(&[]), None);
    assert_eq!(parse_device_path_gpt_guid(&[]), None);
    assert_eq!(parse_device_path_gpt_guid(&[0x04, 0x01, 42]), None);

    // Non-GPT (MBR) partition format == 0x01 or invalid format.
    let mbr = hard_drive_node(1, 63, 1024, &SAMPLE_GPT_GUID, 0x01, 0x02);
    assert_eq!(parse_hard_drive_gpt_guid(&mbr), None);
    let unknown_fmt = hard_drive_node(1, 63, 1024, &SAMPLE_GPT_GUID, 0x03, 0x02);
    assert_eq!(parse_hard_drive_gpt_guid(&unknown_fmt), None);

    // Non-GUID signature types (None = 0x00, 32-bit MBR = 0x01, invalid = 0x03).
    for sig_ty in [0x00, 0x01, 0x03] {
        let bad_sig = hard_drive_node(1, 2048, 1024, &SAMPLE_GPT_GUID, 0x02, sig_ty);
        assert_eq!(parse_hard_drive_gpt_guid(&bad_sig), None);
    }

    // All-zero GUID rejected.
    let zero_guid = hard_drive_node(1, 2048, 1024, &[0u8; 16], 0x02, 0x02);
    assert_eq!(parse_hard_drive_gpt_guid(&zero_guid), None);

    // Declared length < 42 or exceeding slice rejected.
    let mut short_decl = hard_drive_node(1, 2048, 1024, &SAMPLE_GPT_GUID, 0x02, 0x02);
    short_decl[2..4].copy_from_slice(&41u16.to_le_bytes());
    assert_eq!(parse_hard_drive_gpt_guid(&short_decl), None);

    let mut oversize_decl = hard_drive_node(1, 2048, 1024, &SAMPLE_GPT_GUID, 0x02, 0x02);
    oversize_decl[2..4].copy_from_slice(&64u16.to_le_bytes());
    assert_eq!(parse_hard_drive_gpt_guid(&oversize_decl), None);

    // Truncated 41-byte node slice rejected.
    let valid = hard_drive_node(1, 2048, 1024, &SAMPLE_GPT_GUID, 0x02, 0x02);
    assert_eq!(parse_hard_drive_gpt_guid(&valid[..41]), None);

    // Non-Hard-Drive media subtype rejected.
    let mut cdrom = valid.clone();
    cdrom[1] = 0x02;
    assert_eq!(parse_hard_drive_gpt_guid(&cdrom), None);

    // Stops strictly at End Entire Device Path even if trailing bytes resemble a Hard Drive node.
    let mut stopped = Vec::new();
    stopped.extend_from_slice(&uefi_node(0x03, 0x17, &[1, 0, 0, 0]));
    stopped.extend_from_slice(&uefi_node(0x7f, 0xff, &[]));
    stopped.extend_from_slice(&valid);
    assert_eq!(parse_device_path_gpt_guid(&stopped), None);

    // Malformed header lengths (< 4 or past slice end) rejected.
    for bad_len in [0u16, 1, 2, 3, 200] {
        let mut malformed = vec![0x01, 0x01];
        malformed.extend_from_slice(&bad_len.to_le_bytes());
        malformed.extend_from_slice(&valid);
        assert_eq!(parse_device_path_gpt_guid(&malformed), None);
    }

    // Valid path with no Hard Drive node returns None.
    let mut no_hd = uefi_node(0x02, 0x01, &[0, 0, 0, 0]);
    no_hd.extend_from_slice(&uefi_node(0x7f, 0xff, &[]));
    assert_eq!(parse_device_path_gpt_guid(&no_hd), None);
}
