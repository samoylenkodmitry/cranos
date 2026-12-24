//! The programs that CranOS itself runs in a Linux guest.
//!
//! The kernel holds them in one archive (`scripts/linux_app/guest_tools.py`). It appends the archive
//! to the start disk of a program guest. Linux unpacks both. A later file replaces an earlier one,
//! so the first program of the guest is the new one too, also with an old start disk.

use alloc::vec::Vec;

use crate::vm_snapshot::sha256_chunk;

/// The archive of this kernel. A kernel without it keeps the tools of each image.
#[derive(Clone, Copy, Debug)]
pub struct GuestTools {
    archive: &'static [u8],
}

impl GuestTools {
    pub const fn new(archive: &'static [u8]) -> Self {
        Self { archive }
    }

    pub fn is_empty(&self) -> bool {
        self.archive.is_empty()
    }

    pub fn len(&self) -> usize {
        self.archive.len()
    }

    pub fn bytes(&self) -> &'static [u8] {
        self.archive
    }

    pub fn digest(&self) -> [u8; 32] {
        sha256_chunk(self.archive)
    }

    /// The start disk with the tools behind it. Each part starts at a multiple of four bytes.
    pub fn append_to(&self, start_disk: &[u8]) -> Vec<u8> {
        let start = start_disk.len().next_multiple_of(4);
        let mut both = Vec::with_capacity(start + self.archive.len());
        both.extend_from_slice(start_disk);
        both.resize(start, 0);
        both.extend_from_slice(self.archive);
        both
    }
}
