use cranos_runtime::guest_user::{Access, CopyError, PageFault, any_gpa, read, user_gpa, write};
#[path = "support/guest_ram.rs"]
mod guest;
use guest::{RANGE, ROOT, Ram, WRITABLE_PAGE};

fn page_fault(address: u64, error_code: u32) -> CopyError {
    CopyError::Page(PageFault { address, error_code })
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
        assert_eq!(user_gpa(&ram.table(), ROOT, RANGE + 4097, Access::Write), Ok(0x10_0001));
    }
    assert_eq!(got, sent);
}

#[test]
fn a_large_page_keeps_the_low_address_bits() {
    let ram = Ram::new();
    // Bit 12 of a large entry selects a memory type. It belongs to no address.
    ram.set(0x3000 + (RANGE >> 21) * 8, 0x20_0000 | 1 << 12 | 1 << 7 | WRITABLE_PAGE);
    let gpa = unsafe { user_gpa(&ram.table(), ROOT, RANGE + 0x1_2345, Access::Read) };
    assert_eq!(gpa, Ok(0x21_2345));
}

#[test]
fn an_unusable_page_reports_the_fault_of_an_instruction() {
    let ram = Ram::new();
    let table = ram.table();
    let mut byte = [0];
    unsafe {
        assert_eq!(read(&table, ROOT, RANGE + 5, &mut byte), Err(page_fault(RANGE + 5, 0b100)));
        assert_eq!(write(&table, ROOT, RANGE + 5, &byte), Err(page_fault(RANGE + 5, 0b110)));
        // A program shares a read-only page after a fork.
        ram.map(RANGE, 0x20_0000, 0b101);
        assert_eq!(read(&table, ROOT, RANGE, &mut byte), Ok(()));
        assert_eq!(write(&table, ROOT, RANGE, &byte), Err(page_fault(RANGE, 0b111)));
        ram.map(RANGE, 0x20_0000, 0b011);
        assert_eq!(read(&table, ROOT, RANGE, &mut byte), Err(page_fault(RANGE, 0b101)));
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
        assert_eq!(write(&table, ROOT, u64::MAX, &[1, 2]), Err(CopyError::Address));
        assert_eq!(user_gpa(&table, ROOT, 1 << 47, Access::Read), Err(CopyError::Address));
        assert_eq!(write(&table, ROOT, RANGE, &[]), Ok(()));
    }
}
