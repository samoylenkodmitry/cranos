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

fn s3(code: &[u8]) -> Result<SleepType, SleepError> {
    find_s3([&table(code)[..]])
}

const fn types(a: u8, b: u8) -> SleepType {
    SleepType { a, b }
}

#[test]
fn reads_the_forms_of_the_package() {
    // Package (0x04) { Zero, Zero, Zero, Zero }. Type 0 is a value and no error.
    assert_eq!(s5(b"\x08_S5_\x12\x06\x04\x00\x00\x00\x00"), Ok(types(0, 0)));
    // Package (0x04) { 0x05, Zero, Zero, Zero }
    assert_eq!(
        s5(b"\x08_S5_\x12\x07\x04\x0A\x05\x00\x00\x00"),
        Ok(types(5, 0))
    );
    // Two byte numbers and a name that starts at the root.
    assert_eq!(
        s5(b"\x08\\_S5_\x12\x08\x04\x0A\x07\x0A\x07\x00\x00"),
        Ok(types(7, 7))
    );
    // A word, the number one and a length of two bytes.
    assert_eq!(
        s5(b"\x08_S5_\x12\x48\x00\x04\x0B\x06\x00\x01\x00"),
        Ok(types(6, 1))
    );
    // The old form with both types in one number.
    assert_eq!(s5(b"\x08_S5_\x12\x05\x01\x0B\x05\x02"), Ok(types(5, 2)));
}

#[test]
fn finds_the_package_between_other_code_and_in_a_later_table() {
    let mut code = b"\x5B\x82\x10_S5_\x08_S3_\x12\x06\x04\x01\x01\x00\x00".to_vec();
    code.extend_from_slice(b"\x08_S5_\x12\x07\x04\x0A\x05\x00\x00\x00\x70\x00");
    assert_eq!(s5(&code), Ok(types(5, 0)));
    assert_eq!(
        find_s5([&table(b"\x70")[..], &table(&code)[..]]),
        Ok(types(5, 0))
    );
}

#[test]
fn refuses_what_it_cannot_know() {
    assert_eq!(s5(b""), Err(SleepError::Missing));
    assert_eq!(find_s5([&b"DSDT"[..]]), Err(SleepError::Missing));
    // A method that returns the package needs byte code.
    assert_eq!(
        s5(b"\x14\x10_S5_\x00\xA4\x12\x06\x04\x00\x00\x00\x00"),
        Err(SleepError::Missing)
    );
    // An element is a name.
    assert_eq!(
        s5(b"\x08_S5_\x12\x09\x04SS5_\x00\x00\x00"),
        Err(SleepError::Missing)
    );
    // The register has three bits.
    assert_eq!(
        s5(b"\x08_S5_\x12\x07\x04\x0A\x08\x00\x00\x00"),
        Err(SleepError::Missing)
    );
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
        let _ = s5(&[
            0x08, b'_', b'S', b'5', b'_', 0x12, first, 0xFF, 0xFF, 0xFF, 0x0E, 1,
        ]);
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

// The tables that CranOS builds for its own guests go through the same reader.
#[test]
fn reads_the_tables_of_our_guests() {
    let ram = cranos_runtime::guest_memory::GuestRamLayout::new(4 << 30);
    let tables = build_guest_acpi(&GuestAcpiConfig::new(2, ram)).tables;
    let find = |name: &[u8; 4]| {
        let at = tables
            .windows(4)
            .position(|part| part == name)
            .expect("table");
        let len = u32::from_le_bytes(tables[at + 4..at + 8].try_into().unwrap()) as usize;
        &tables[at..at + len]
    };
    assert_eq!(find_s5([find(b"DSDT")]), Ok(types(5, 0)));
    let ports = power_ports(find(b"FACP")).unwrap();
    assert_eq!(
        (ports.control_a, ports.status_a),
        (ACPI_PM1A_CNT_PORT, Some(ACPI_PM1A_EVT_PORT))
    );
}

#[test]
fn reads_valid_ambiguous_and_missing_s3_packages() {
    // QEMU Q35 / ICH9 style: Name (_S3_, Package (0x04) { One, One, Zero, Zero })
    assert_eq!(s3(b"\x08_S3_\x12\x06\x04\x01\x01\x00\x00"), Ok(types(1, 1)));
    // Bare-metal AM4 / desktop style: Name (\_S3_, Package (0x04) { 0x03, 0x03, 0, 0 })
    assert_eq!(
        s3(b"\x08\\_S3_\x12\x08\x04\x0A\x03\x0A\x03\x00\x00"),
        Ok(types(3, 3))
    );
    // Asymmetric PM1a/PM1b with WordPrefix and two-byte PkgLength.
    assert_eq!(
        s3(b"\x08_S3_\x12\x48\x00\x04\x0B\x05\x00\x0A\x02\x00"),
        Ok(types(5, 2))
    );
    // Legacy packed single-element package.
    assert_eq!(s3(b"\x08_S3_\x12\x05\x01\x0B\x03\x01"), Ok(types(3, 1)));
    // Coexists with _S5_ in the same DSDT or across an SSDT without crosstalk.
    let mut mixed = b"\x08_S5_\x12\x07\x04\x0A\x05\x00\x00\x00".to_vec();
    mixed.extend_from_slice(b"\x08_S3_\x12\x07\x04\x0A\x03\x00\x00\x00");
    assert_eq!(s3(&mixed), Ok(types(3, 0)));
    assert_eq!(s5(&mixed), Ok(types(5, 0)));
    assert_eq!(
        find_s3([
            &table(b"\x08_S5_\x12\x06\x04\x00\x00\x00\x00")[..],
            &table(&mixed)[..]
        ]),
        Ok(types(3, 0))
    );

    // Missing / dynamic / out-of-range / truncated packages are refused.
    assert_eq!(s3(b""), Err(SleepError::Missing));
    assert_eq!(
        s3(b"\x08_S5_\x12\x07\x04\x0A\x05\x00\x00\x00"),
        Err(SleepError::Missing)
    );
    assert_eq!(
        s3(b"\x14\x10_S3_\x00\xA4\x12\x06\x04\x01\x01\x00\x00"),
        Err(SleepError::Missing)
    );
    assert_eq!(
        s3(b"\x08_S3_\x12\x07\x04\x0A\x08\x00\x00\x00"),
        Err(SleepError::Missing)
    );
    assert_eq!(s3(b"\x08_S3_\x12\x02\x00"), Err(SleepError::Missing));
    // Ambiguous conflicting _S3_ packages fail closed; identical duplicates succeed.
    let conflict = b"\x08_S3_\x12\x06\x04\x01\x01\x00\x00\x08_S3_\x12\x07\x04\x0A\x03\x00\x00\x00";
    assert_eq!(s3(conflict), Err(SleepError::Ambiguous));
    let duplicate = b"\x08_S3_\x12\x06\x04\x01\x01\x00\x00\x08_S3_\x12\x06\x04\x01\x01\x00\x00";
    assert_eq!(s3(duplicate), Ok(types(1, 1)));
}

#[test]
fn selects_32bit_and_64bit_facs_and_rejects_hardware_reduced() {
    let mut t = fadt();
    // Neither FIRMWARE_CTRL nor X_FIRMWARE_CTRL set -> None.
    assert_eq!(facs_address(&t), None);

    // 32-bit FIRMWARE_CTRL at offset 36 (also works on 116-byte ACPI 1.0 FADT).
    t[36..40].copy_from_slice(&0x7FF9_D000_u32.to_le_bytes());
    assert_eq!(facs_address(&t), Some(0x7FF9_D000));
    assert_eq!(facs_address(&t[..116]), Some(0x7FF9_D000));

    // 64-bit X_FIRMWARE_CTRL at offset 132 takes precedence when non-zero (including > 4 GiB).
    t[132..140].copy_from_slice(&0x0000_0001_2345_6000_u64.to_le_bytes());
    assert_eq!(facs_address(&t), Some(0x0000_0001_2345_6000));

    // Hardware-reduced ACPI (flag bit 20 -> byte 114 bit 4) rejects FACS even when address is set.
    let mut reduced = t.clone();
    reduced[114] |= 1 << 4;
    assert_eq!(facs_address(&reduced), None);
    assert_eq!(power_ports(&reduced), None);

    // Bad signature or too-short FADT rejected.
    let mut bad = t.clone();
    bad[0] = b'X';
    assert_eq!(facs_address(&bad), None);
    assert_eq!(facs_address(&t[..36]), None);
}

#[test]
fn validates_facs_header_waking_vector_and_checksum() {
    let mut facs = vec![0u8; FACS_MIN_LEN];
    facs[..4].copy_from_slice(b"FACS");
    facs[4..8].copy_from_slice(&(FACS_MIN_LEN as u32).to_le_bytes());
    facs[8..12].copy_from_slice(&0xDEAD_BEEF_u32.to_le_bytes());
    facs[20..24].copy_from_slice(&FACS_FLAG_64BIT_WAKE_SUPPORTED.to_le_bytes());
    facs[24..32].copy_from_slice(&0x0000_0000_0010_0000_u64.to_le_bytes());
    facs[32] = 2;
    facs[36..40].copy_from_slice(&FACS_OSPM_FLAG_64BIT_WAKE.to_le_bytes());

    let hdr = parse_facs(&facs).unwrap();
    assert_eq!(hdr.length, 64);
    assert_eq!(hdr.hardware_signature, 0xDEAD_BEEF);
    assert_eq!(hdr.version, 2);
    assert_eq!(hdr.ospm_flags, FACS_OSPM_FLAG_64BIT_WAKE);

    // Writing a valid < 1 MiB 16-byte-aligned waking vector clears X_Firmware_Waking_Vector and 64BIT_WAKE_F.
    set_facs_waking_vector(&mut facs, 0x9000).unwrap();
    let updated = parse_facs(&facs).unwrap();
    assert_eq!(updated.firmware_waking_vector, 0x9000);
    assert_eq!(updated.x_firmware_waking_vector, 0);
    assert_eq!(updated.ospm_flags & FACS_OSPM_FLAG_64BIT_WAKE, 0);

    // Clearing vector to 0 on resume is allowed.
    set_facs_waking_vector(&mut facs, 0).unwrap();
    assert_eq!(parse_facs(&facs).unwrap().firmware_waking_vector, 0);

    // Invalid waking vectors (page 0, unaligned, >= 1 MiB) are refused without mutating FACS.
    assert_eq!(validate_waking_vector(0x0000), None);
    assert_eq!(validate_waking_vector(0x0FF0), None);
    assert_eq!(validate_waking_vector(0x9004), None);
    assert_eq!(validate_waking_vector(u64::from(REAL_MODE_LIMIT)), None);
    assert_eq!(validate_waking_vector(0x9000), Some(0x9000));
    assert_eq!(
        set_facs_waking_vector(&mut facs, 0x0010_0000),
        Err(FacsError::InvalidWakingVector)
    );
    assert_eq!(
        set_facs_waking_vector(&mut facs, 0x9008),
        Err(FacsError::InvalidWakingVector)
    );
    assert_eq!(
        set_facs_waking_vector(&mut facs, 0x0500),
        Err(FacsError::InvalidWakingVector)
    );

    // Malformed FACS buffers fail cleanly.
    assert_eq!(parse_facs(&facs[..63]), Err(FacsError::TooShort));
    let mut bad_sig = facs.clone();
    bad_sig[0] = b'X';
    assert_eq!(parse_facs(&bad_sig), Err(FacsError::BadSignature));
    let mut bad_len = facs.clone();
    bad_len[4..8].copy_from_slice(&32_u32.to_le_bytes());
    assert_eq!(parse_facs(&bad_len), Err(FacsError::InvalidLength));
    bad_len[4..8].copy_from_slice(&128_u32.to_le_bytes());
    assert_eq!(parse_facs(&bad_len), Err(FacsError::InvalidLength));

    // ACPI checksum helper wraps modulo 256 (0 == valid table).
    let mut sdt = vec![0u8; 36];
    sdt[..4].copy_from_slice(b"FACP");
    sdt[4..8].copy_from_slice(&36_u32.to_le_bytes());
    let sum = acpi_checksum(&sdt);
    sdt[9] = 0u8.wrapping_sub(sum);
    assert_eq!(acpi_checksum(&sdt), 0);
}

#[test]
fn builds_pm1a_and_pm1b_s3_sleep_register_writes() {
    let mut t = fadt();
    // PM1a_CNT = 0x604, PM1b_CNT = 0x608, PM1a_STS = 0x600, PM1b_STS = 0x602.
    t[56..60].copy_from_slice(&0x600_u32.to_le_bytes());
    t[60..64].copy_from_slice(&0x602_u32.to_le_bytes());
    t[64..68].copy_from_slice(&0x604_u32.to_le_bytes());
    t[68..72].copy_from_slice(&0x608_u32.to_le_bytes());
    let ports = power_ports(&t).unwrap();

    // Preserve SCI_EN (bit 0) and BM_RLD (bit 1), overwrite stale SLP_TYP/SLP_EN bits.
    let plan = build_s3_writes(ports, types(1, 3), 0x3C03, 0x0001);
    assert_eq!(plan.clear_status_a, Some(0x600));
    assert_eq!(plan.clear_status_b, Some(0x602));
    assert_eq!(
        plan.pm1a,
        SleepRegisterWrites {
            port: 0x604,
            prepare: (1 << 10) | 0x0003,
            trigger: (1 << 13) | (1 << 10) | 0x0003,
        }
    );
    assert_eq!(
        plan.pm1b,
        Some(SleepRegisterWrites {
            port: 0x608,
            prepare: (3 << 10) | 0x0001,
            trigger: (1 << 13) | (3 << 10) | 0x0001,
        })
    );

    // PM1b absent yields pm1b = None.
    let single_ports = power_ports(&fadt()).unwrap();
    let single = build_s3_writes(single_ports, types(5, 0), ACPI_MODE, 0);
    assert_eq!(single.pm1a.port, 0x804);
    assert_eq!(single.pm1a.prepare, (5 << 10) | ACPI_MODE);
    assert_eq!(single.pm1a.trigger, (1 << 13) | (5 << 10) | ACPI_MODE);
    assert_eq!(single.pm1b, None);
}

#[test]
fn relocates_s3_waking_trampoline_and_selects_low_memory_page() {
    // Rejects page 0, unaligned, and >= 0x9F000 (EBDA / BIOS ROM).
    assert!(build_s3_trampoline(0x0000).is_none());
    assert!(build_s3_trampoline(0x9010).is_none());
    assert!(build_s3_trampoline(0x9F000).is_none());
    assert!(build_s3_trampoline(0x10_0000).is_none());

    for base in [0x9000_u32, 0x10000_u32, 0x20000_u32, TRAMPOLINE_MAX_PAGE] {
        let bytes = build_s3_trampoline(base).expect("valid trampoline base");
        assert_eq!(bytes.len(), S3_TRAMPOLINE_LEN);
        let seg = u16::from_le_bytes(bytes[0x03..0x05].try_into().unwrap());
        assert_eq!(seg, (base >> 4) as u16);
        let pm32 = u32::from_le_bytes(bytes[0x32..0x36].try_into().unwrap());
        assert_eq!(pm32, base + 0x38);
        let state_cr3 = u32::from_le_bytes(bytes[0x51..0x55].try_into().unwrap());
        assert_eq!(state_cr3, base + S3_WAKE_STATE_OFFSET);
        let state_efer = u32::from_le_bytes(bytes[0x61..0x65].try_into().unwrap());
        assert_eq!(state_efer, base + S3_WAKE_STATE_OFFSET + 0x18);
        let lm64 = u32::from_le_bytes(bytes[0x81..0x85].try_into().unwrap());
        assert_eq!(lm64, base + 0x87);
        let rdi_state = u32::from_le_bytes(bytes[0x93..0x97].try_into().unwrap());
        assert_eq!(rdi_state, base + S3_WAKE_STATE_OFFSET);
        let gdt_limit = u16::from_le_bytes(bytes[0xC0..0xC2].try_into().unwrap());
        let gdt_base = u32::from_le_bytes(bytes[0xC2..0xC6].try_into().unwrap());
        assert_eq!(gdt_limit, 31);
        assert_eq!(gdt_base, base + 0xA0);
    }

    // Standard UEFI low memory: prefers 0x9000 while skipping 0x7000/0x8000.
    let regions = [(0x0000, 0x9F000, true)];
    assert_eq!(
        select_trampoline_page(&regions, &[0x7000, 0x8000]),
        Some(0x9000)
    );
    // If 0x9000 is reserved (e.g. FACS or firmware), falls back to 0x1000.
    assert_eq!(
        select_trampoline_page(&regions, &[0x7000, 0x8000, 0x9000]),
        Some(0x1000)
    );
    // Falls back to BootReclaimable when no Usable low page exists.
    let reclaim = [(0x20000, 0x4000, false)];
    assert_eq!(
        select_trampoline_page(&reclaim, &[0x7000, 0x8000]),
        Some(0x20000)
    );
    // No memory below 1 MiB -> None.
    assert_eq!(
        select_trampoline_page(&[(0x10_0000, 0x1000_0000, true)], &[0x7000, 0x8000]),
        None
    );
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn s3_trampoline_bytes_match_gnu_as() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let asm = r#".intel_syntax noprefix
.section .rodata
.global __s3_tramp_start
__s3_tramp_start:
.code16
    cli
    cld
    mov ax, 0x0900
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov dword ptr [0x01BC], 1
    in al, 0x92
    test al, 2
    jnz 1f
    or al, 2
    and al, 0xFE
    out 0x92, al
1:
    .byte 0x66, 0x0F, 0x01, 0x16
    .word (__s3_gdt_desc - __s3_tramp_start)
    mov eax, cr0
    or eax, 1
    mov cr0, eax
    .byte 0x66, 0xEA
    .long 0x9000 + (__s3_pm32 - __s3_tramp_start)
    .word 0x0008
.code32
__s3_pm32:
    mov eax, 0x10
    mov ds, eax
    mov es, eax
    mov ss, eax
    mov fs, eax
    mov gs, eax
    mov eax, cr4
    or eax, 0x20
    mov cr4, eax
    mov eax, dword ptr [0x9100]
    mov cr3, eax
    mov ecx, 0xC0000080
    rdmsr
    mov ebx, dword ptr [0x9118]
    and ebx, 0x00000901
    or ebx, 0x00000100
    or eax, ebx
    wrmsr
    mov eax, cr0
    or eax, 0x80000000
    mov cr0, eax
    .byte 0xEA
    .long 0x9000 + (__s3_lm64 - __s3_tramp_start)
    .word 0x0018
.code64
__s3_lm64:
    mov eax, 0x10
    mov ds, eax
    mov es, eax
    mov ss, eax
    mov edi, 0x9100
    mov rax, qword ptr [rdi + 0x20]
    jmp rax
.balign 8
__s3_gdt:
    .quad 0x0000000000000000
    .quad 0x00CF9A000000FFFF
    .quad 0x00CF92000000FFFF
    .quad 0x00AF9A000000FFFF
__s3_gdt_desc:
    .word 31
    .long 0x9000 + (__s3_gdt - __s3_tramp_start)
"#;
    let dir = std::env::temp_dir().join(format!("cranos-s3-tramp-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let obj = dir.join("t.o");
    let bin = dir.join("t.bin");
    let mut child = Command::new("as")
        .args(["--64", "-o"])
        .arg(&obj)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(asm.as_bytes())
        .unwrap();
    assert!(child.wait().unwrap().success());
    assert!(
        Command::new("objcopy")
            .args(["-O", "binary", "-j", ".rodata"])
            .arg(&obj)
            .arg(&bin)
            .status()
            .unwrap()
            .success()
    );
    let expected = std::fs::read(&bin).unwrap();
    std::fs::remove_file(&bin).unwrap();
    std::fs::remove_file(&obj).unwrap();
    std::fs::remove_dir(&dir).unwrap();
    let built = build_s3_trampoline(0x9000).unwrap();
    assert_eq!(&built[..], &expected[..]);
}

#[test]
fn pci_s3_device_state_filters_chipset_bridges_and_masks_endpoint_bus_master() {
    // Unpopulated slots, host bridge (06:00), ISA/LPC bridge (06:01), and CardBus (type 2) skip.
    assert!(!PciS3DeviceState::should_save(0, 0, 0x03, 0x00));
    assert!(!PciS3DeviceState::should_save(u32::MAX, 0, 0x03, 0x00));
    assert!(!PciS3DeviceState::should_save(0x29C0_8086, 0, 0x06, 0x00));
    assert!(!PciS3DeviceState::should_save(0x2918_8086, 0x80, 0x06, 0x01));
    assert!(!PciS3DeviceState::should_save(0x1234_5678, 0x02, 0x06, 0x07));

    // VGA, NVMe, AHCI, e1000, SMBus endpoints and PCI-to-PCI bridges (06:04) are saved.
    assert!(PciS3DeviceState::should_save(0x1111_1234, 0x00, 0x03, 0x00));
    assert!(PciS3DeviceState::should_save(0x2922_8086, 0x80, 0x01, 0x06));
    assert!(PciS3DeviceState::should_save(0x2930_8086, 0x80, 0x0C, 0x05));
    assert!(PciS3DeviceState::should_save(0x3420_8086, 0x01, 0x06, 0x04));

    let vga = PciS3DeviceState {
        bus: 0,
        dev: 1,
        func: 0,
        header_type: PCI_HEADER_ENDPOINT,
        class: 0x03,
        subclass: 0x00,
        vendor_device: 0x1111_1234,
        command: PCI_CMD_IO_SPACE | PCI_CMD_MEMORY_SPACE | PCI_CMD_BUS_MASTER | (1 << 10),
        cache_latency: 0,
        regs_10_to_30: [0x8000_0008, 0, 0x8106_1000, 0, 0, 0, 0, 0, 0],
        intr_line_bridge_ctrl: 0,
        pm_cap_offset: None,
    };
    assert!(!vga.is_bridge());
    assert_eq!(
        vga.restore_command(),
        PCI_CMD_IO_SPACE | PCI_CMD_MEMORY_SPACE | (1 << 10)
    );
    assert_eq!(
        PciS3DeviceState::disable_decode_command(vga.command),
        1 << 10
    );

    let bridge = PciS3DeviceState {
        header_type: PCI_HEADER_BRIDGE | 0x80,
        class: 0x06,
        subclass: 0x04,
        command: PCI_CMD_IO_SPACE | PCI_CMD_MEMORY_SPACE | PCI_CMD_BUS_MASTER,
        ..vga
    };
    assert!(bridge.is_bridge());
    assert_eq!(
        bridge.restore_command(),
        PCI_CMD_IO_SPACE | PCI_CMD_MEMORY_SPACE | PCI_CMD_BUS_MASTER
    );

    // PMCSR D0 wake transitions only out of D1/D2/D3hot while preserving upper bits (PME_EN).
    assert_eq!(PciS3DeviceState::pmcsr_wake_d0(0x0100), None);
    assert_eq!(PciS3DeviceState::pmcsr_wake_d0(0x0103), Some(0x0100));
    assert_eq!(PciS3DeviceState::pmcsr_wake_d0(0x0001), Some(0x0000));
}
