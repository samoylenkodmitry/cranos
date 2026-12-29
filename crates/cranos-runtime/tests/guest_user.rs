use cranos_runtime::guest_user::{
    Access, CopyError, PageFault, Scope, StridedLayout, any_gpa, read, read_strided, user_gpa,
    write,
};
#[path = "support/guest_ram.rs"]
mod guest;
use guest::{RANGE, ROOT, Ram, WRITABLE_PAGE};

fn page_fault(address: u64, error_code: u32) -> CopyError {
    CopyError::Page(PageFault {
        address,
        error_code,
    })
}

#[test]
fn a_copy_follows_the_page_tables() {
    let ram = Ram::new();
    ram.map(RANGE, 0x20_0000, WRITABLE_PAGE);
    ram.map(RANGE + 4096, 0x10_0000, WRITABLE_PAGE);
    let sent: Vec<u8> = (0..6000).map(|i| (i * 7) as u8).collect();
    let mut got = vec![0; sent.len()];
    unsafe {
        write(&ram.table(), ROOT, RANGE + 100, &sent).unwrap();
        read(&ram.table(), ROOT, RANGE + 100, &mut got).unwrap();
        assert_eq!(
            user_gpa(&ram.table(), ROOT, RANGE + 4097, Access::Write),
            Ok(0x10_0001)
        );
    }
    assert_eq!(got, sent);
}

#[test]
fn a_large_page_keeps_the_low_address_bits() {
    let ram = Ram::new();
    // Bit 12 of a large entry selects a memory type. It belongs to no address.
    ram.set(
        0x3000 + (RANGE >> 21) * 8,
        0x20_0000 | 1 << 12 | 1 << 7 | WRITABLE_PAGE,
    );
    let gpa = unsafe { user_gpa(&ram.table(), ROOT, RANGE + 0x1_2345, Access::Read) };
    assert_eq!(gpa, Ok(0x21_2345));
}

#[test]
fn an_unusable_page_reports_the_fault_of_an_instruction() {
    let ram = Ram::new();
    let table = ram.table();
    let mut byte = [0];
    unsafe {
        assert_eq!(
            read(&table, ROOT, RANGE + 5, &mut byte),
            Err(page_fault(RANGE + 5, 0b100))
        );
        assert_eq!(
            write(&table, ROOT, RANGE + 5, &byte),
            Err(page_fault(RANGE + 5, 0b110))
        );
        // A program shares a read-only page after a fork.
        ram.map(RANGE, 0x20_0000, 0b101);
        assert_eq!(read(&table, ROOT, RANGE, &mut byte), Ok(()));
        assert_eq!(
            write(&table, ROOT, RANGE, &byte),
            Err(page_fault(RANGE, 0b111))
        );
        ram.map(RANGE, 0x20_0000, 0b011);
        assert_eq!(
            read(&table, ROOT, RANGE, &mut byte),
            Err(page_fault(RANGE, 0b101))
        );
        assert_eq!(any_gpa(&table, ROOT, RANGE), Some(0x20_0000));
    }
}

#[test]
fn an_address_without_memory_is_no_page_fault() {
    let ram = Ram::new();
    let table = ram.table();
    ram.map(RANGE, 1 << 40, WRITABLE_PAGE);
    let end = (1 << 47) - 1;
    unsafe {
        assert_eq!(write(&table, ROOT, RANGE, &[1]), Err(CopyError::Address));
        assert_eq!(write(&table, ROOT, end, &[1, 2]), Err(CopyError::Address));
        assert_eq!(
            write(&table, ROOT, u64::MAX, &[1, 2]),
            Err(CopyError::Address)
        );
        assert_eq!(
            user_gpa(&table, ROOT, 1 << 47, Access::Read),
            Err(CopyError::Address)
        );
        assert_eq!(write(&table, ROOT, RANGE, &[]), Ok(()));
    }
}

#[test]
fn read_strided_crosses_2m_directory_boundary_and_handles_huge_and_supervisor_pages() {
    let ram = Ram::new();
    let table = ram.table();
    // Map last page of RANGE's 2 MiB directory (0x5F_F000) and first page of next 2 MiB
    // directory (0x60_0000 via a second PT at 0x5000).
    let end_of_pd = RANGE + (511 * 4096);
    let next_pd = RANGE + (2 << 20);
    ram.set(0x3000 + (next_pd >> 21) * 8, 0x5000 | WRITABLE_PAGE);
    ram.map(end_of_pd, 0x10_0000, WRITABLE_PAGE);
    ram.set(0x5000, 0x11_0000 | WRITABLE_PAGE);

    let pattern: Vec<u8> = (0..6144).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();
    unsafe {
        write(&table, ROOT, end_of_pd + 1024, &pattern).unwrap();
    }

    // Tight rows across the 2 MiB PD boundary.
    let mut tight = vec![0u8; 6144];
    unsafe {
        read_strided(
            &table,
            ROOT,
            StridedLayout {
                gva: end_of_pd + 1024,
                stride: 1024,
                row_bytes: 1024,
                rows: 6,
            },
            &mut tight,
            Scope::User,
        )
        .unwrap();
    }
    assert_eq!(tight, pattern);

    // Strided rows skipping padding between rows across the same 2 MiB PD boundary.
    let mut strided = vec![0u8; 4 * 512];
    unsafe {
        read_strided(
            &table,
            ROOT,
            StridedLayout {
                gva: end_of_pd + 1024,
                stride: 1536,
                row_bytes: 512,
                rows: 4,
            },
            &mut strided,
            Scope::User,
        )
        .unwrap();
    }
    for row in 0..4 {
        assert_eq!(
            &strided[row * 512..(row + 1) * 512],
            &pattern[row * 1536..row * 1536 + 512]
        );
    }

    // 2 MiB huge page full-span read (multi-page copy in a single translation).
    let huge_va = RANGE + (4 << 20);
    ram.set(
        0x3000 + (huge_va >> 21) * 8,
        0x20_0000 | (1 << 7) | WRITABLE_PAGE,
    );
    let huge_src: Vec<u8> = (0..12_288).map(|i| (i ^ 0xA5) as u8).collect();
    let mut huge_dst = vec![0u8; huge_src.len()];
    unsafe {
        write(&table, ROOT, huge_va + 777, &huge_src).unwrap();
        read_strided(
            &table,
            ROOT,
            StridedLayout {
                gva: huge_va + 777,
                stride: 1024,
                row_bytes: 1024,
                rows: 12,
            },
            &mut huge_dst,
            Scope::User,
        )
        .unwrap();
    }
    assert_eq!(huge_dst, huge_src);

    // Supervisor-only page (no USER bit): Scope::User faults, Scope::Any succeeds.
    ram.map(RANGE, 0x12_0000, 0b011);
    let mut sup = [0u8; 64];
    unsafe {
        assert_eq!(
            read_strided(
                &table,
                ROOT,
                StridedLayout {
                    gva: RANGE,
                    stride: 64,
                    row_bytes: 64,
                    rows: 1,
                },
                &mut sup,
                Scope::User,
            ),
            Err(page_fault(RANGE, 0b101))
        );
        read_strided(
            &table,
            ROOT,
            StridedLayout {
                gva: RANGE,
                stride: 64,
                row_bytes: 64,
                rows: 1,
            },
            &mut sup,
            Scope::Any,
        )
        .unwrap();
    }
}
