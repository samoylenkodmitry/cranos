//! Guest RAM with page tables for one 2 MiB range of a program.
use cranos_runtime::guest_mem::GuestMemTable;
use core::sync::atomic::{AtomicU64, Ordering::Relaxed};

const BYTES: usize = 4 << 20;
/// The page table root for `cr3`.
pub const ROOT: u64 = 0x1000;
/// The start of the range of [`Ram::map`].
pub const RANGE: u64 = 0x40_0000;
/// The entry bits `Present | Writable | User`.
pub const WRITABLE_PAGE: u64 = 0b111;

pub struct Ram(Box<[AtomicU64]>);

impl Ram {
    pub fn new() -> Self {
        let ram = Self((0..BYTES / 8).map(|_| AtomicU64::new(0)).collect());
        for (table, index) in [(ROOT, 0), (0x2000, 0), (0x3000, RANGE >> 21)] {
            ram.set(table + index * 8, (table + 0x1000) | WRITABLE_PAGE);
        }
        ram
    }

    pub fn set(&self, gpa: u64, value: u64) {
        self.0[gpa as usize / 8].store(value, Relaxed);
    }

    /// Maps the page at `va` to `gpa` with the entry bits `flags`.
    pub fn map(&self, va: u64, gpa: u64, flags: u64) {
        assert_eq!(va >> 21, RANGE >> 21);
        self.set(0x4000 + (va >> 12 & 0x1FF) * 8, gpa | flags);
    }

    pub fn table(&self) -> GuestMemTable {
        GuestMemTable::linear(self.0.as_ptr() as u64, BYTES)
    }
}
