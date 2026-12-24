use cranos_runtime::acpi_sleep::*;
use cranos_runtime::guest_acpi::{
    ACPI_PM1A_CNT_PORT, ACPI_PM1A_EVT_PORT, GuestAcpiConfig, build_guest_acpi,
};

fn table(code: &[u8]) -> Vec<u8> {
    let mut table = vec![0; 36];
    table[..4].copy_from_slice(b"DSDT");
    table.extend_from_slice(code);
    table
}

fn s5(code: &[u8]) -> Result<SleepType, SleepError> {
    find_s5([&table(code)[..]])
}

const fn types(a: u8, b: u8) -> SleepType {
    SleepType { a, b }
}

#[test]
fn reads_the_forms_of_the_package() {
    // Package (0x04) { Zero, Zero, Zero, Zero }. Type 0 is a value and no error.
    assert_eq!(s5(b"\x08_S5_\x12\x06\x04\x00\x00\x00\x00"), Ok(types(0, 0)));
    // Package (0x04) { 0x05, Zero, Zero, Zero }
    assert_eq!(s5(b"\x08_S5_\x12\x07\x04\x0A\x05\x00\x00\x00"), Ok(types(5, 0)));
    // Two byte numbers and a name that starts at the root.
    assert_eq!(s5(b"\x08\\_S5_\x12\x08\x04\x0A\x07\x0A\x07\x00\x00"), Ok(types(7, 7)));
    // A word, the number one and a length of two bytes.
    assert_eq!(s5(b"\x08_S5_\x12\x48\x00\x04\x0B\x06\x00\x01\x00"), Ok(types(6, 1)));
    // The old form with both types in one number.
    assert_eq!(s5(b"\x08_S5_\x12\x05\x01\x0B\x05\x02"), Ok(types(5, 2)));
}

#[test]
fn finds_the_package_between_other_code_and_in_a_later_table() {
    let mut code = b"\x5B\x82\x10_S5_\x08_S3_\x12\x06\x04\x01\x01\x00\x00".to_vec();
    code.extend_from_slice(b"\x08_S5_\x12\x07\x04\x0A\x05\x00\x00\x00\x70\x00");
    assert_eq!(s5(&code), Ok(types(5, 0)));
    assert_eq!(find_s5([&table(b"\x70")[..], &table(&code)[..]]), Ok(types(5, 0)));
}

#[test]
fn refuses_what_it_cannot_know() {
    assert_eq!(s5(b""), Err(SleepError::Missing));
    assert_eq!(find_s5([&b"DSDT"[..]]), Err(SleepError::Missing));
    // A method that returns the package needs byte code.
    assert_eq!(s5(b"\x14\x10_S5_\x00\xA4\x12\x06\x04\x00\x00\x00\x00"), Err(SleepError::Missing));
    // An element is a name.
    assert_eq!(s5(b"\x08_S5_\x12\x09\x04SS5_\x00\x00\x00"), Err(SleepError::Missing));
    // The register has three bits.
    assert_eq!(s5(b"\x08_S5_\x12\x07\x04\x0A\x08\x00\x00\x00"), Err(SleepError::Missing));
    assert_eq!(s5(b"\x08_S5_\x12\x02\x00"), Err(SleepError::Missing));
    // The byte code selects one of two packages.
    let two = b"\x08_S5_\x12\x06\x04\x00\x00\x00\x00\x08_S5_\x12\x07\x04\x0A\x05\x00\x00\x00";
    assert_eq!(s5(two), Err(SleepError::Ambiguous));
    let same = b"\x08_S5_\x12\x06\x04\x00\x00\x00\x00\x08_S5_\x12\x06\x04\x00\x00\x00\x00";
    assert_eq!(s5(same), Ok(types(0, 0)));
}

#[test]
fn a_cut_table_never_reads_past_its_end() {
    let whole = b"\x08_S5_\x12\x08\x04\x0B\x06\x00\x0A\x05\x00";
    assert_eq!(s5(whole), Ok(types(6, 5)));
    for len in 0..whole.len() {
        assert_eq!(s5(&whole[..len]), Err(SleepError::Missing), "{len} bytes");
    }
    for first in 0..=255 {
        let _ = s5(&[0x08, b'_', b'S', b'5', b'_', 0x12, first, 0xFF, 0xFF, 0xFF, 0x0E, 1]);
    }
}

fn fadt() -> Vec<u8> {
    let mut fadt = vec![0; 276];
    fadt[..4].copy_from_slice(b"FACP");
    fadt[48..52].copy_from_slice(&0xB2_u32.to_le_bytes());
    fadt[52] = 0xA0;
    fadt[56..60].copy_from_slice(&0x800_u32.to_le_bytes());
    fadt[64..68].copy_from_slice(&0x804_u32.to_le_bytes());
    fadt[88] = 4;
    fadt[89] = 2;
    fadt
}

#[test]
fn reads_the_ports() {
    let ports = power_ports(&fadt()).unwrap();
    assert_eq!((ports.control_a, ports.control_b), (0x804, None));
    assert_eq!((ports.status_a, ports.status_b), (Some(0x800), None));
    assert_eq!(ports.enable, Some((0xB2, 0xA0)));
    assert!(ports.fixed_button);

    // The table of ACPI 1.0 has no extended address.
    assert_eq!(power_ports(&fadt()[..116]).unwrap().control_a, 0x804);

    let mut other = fadt();
    other[172] = 1;
    other[176..184].copy_from_slice(&0x1804_u64.to_le_bytes());
    other[68..72].copy_from_slice(&0x904_u32.to_le_bytes());
    let ports = power_ports(&other).unwrap();
    assert_eq!((ports.control_a, ports.control_b), (0x1804, Some(0x904)));

    // An extended address in memory is no port.
    other[172] = 0;
    assert_eq!(power_ports(&other).unwrap().control_a, 0x804);
}

#[test]
fn a_button_with_byte_code_and_a_computer_without_registers() {
    let mut button = fadt();
    button[112] = 1 << 4;
    let ports = power_ports(&button).unwrap();
    assert!(!ports.fixed_button);
    assert_eq!(ports.control_a, 0x804);

    let mut reduced = fadt();
    reduced[114] = 1 << 4;
    assert_eq!(power_ports(&reduced), None);
    let mut none = fadt();
    none[64..68].fill(0);
    assert_eq!(power_ports(&none), None);
    assert_eq!(power_ports(b"FACP"), None);
    assert_eq!(power_ports(b""), None);
}

#[test]
fn the_writes_keep_the_other_bits() {
    assert_eq!(sleep_writes(0x0001, 5), [0x1401, 0x3401]);
    assert_eq!(sleep_writes(0x3C03, 0), [0x0003, 0x2003]);
}

/// The tables that CranOS builds for its own guests go through the same reader.
#[test]
fn reads_the_tables_of_our_guests() {
    let ram = cranos_runtime::guest_memory::GuestRamLayout::new(4 << 30);
    let tables = build_guest_acpi(&GuestAcpiConfig::new(2, ram)).tables;
    let find = |name: &[u8; 4]| {
        let at = tables.windows(4).position(|part| part == name).expect("table");
        let len = u32::from_le_bytes(tables[at + 4..at + 8].try_into().unwrap()) as usize;
        &tables[at..at + len]
    };
    assert_eq!(find_s5([find(b"DSDT")]), Ok(types(5, 0)));
    let ports = power_ports(find(b"FACP")).unwrap();
    assert_eq!((ports.control_a, ports.status_a), (ACPI_PM1A_CNT_PORT, Some(ACPI_PM1A_EVT_PORT)));
}
