//! The programs that CranOS itself runs in a Linux guest.
//!
//! The kernel holds them in one archive (`scripts/linux_app/guest_tools.py`). It appends the archive
//! to the start disk of a program guest. Linux unpacks both. A later file replaces an earlier one,
//! so the first program of the guest is the new one too, also with an old start disk.

use alloc::vec::Vec;

use crate::vm_snapshot::sha256_chunk;

/// The images in which all tools of this kernel start. A guest tests the tools that use libraries of its image.
/// The next guest with the same libraries has no test. The guest gives the name of its libraries, so a wrong
/// name can only leave out a test. The list ends with the power.
#[derive(Debug)]
pub struct PassedImages {
    names: [u64; Self::MOST],
    next: usize,
}

impl PassedImages {
    const MOST: usize = 64;

    pub const fn new() -> Self {
        Self {
            names: [0; Self::MOST],
            next: 0,
        }
    }

    /// The question of a guest has 4 or 5 in the lowest byte and the name above it. 4 asks if the image is
    /// known, and 5 adds it. The answer is 1 for a known image.
    pub fn answer(&mut self, question: u64) -> u64 {
        let name = question >> 8;
        if name == 0 {
            return 0;
        }
        let known = self.names.contains(&name);
        if question & 0xff == 5 && !known {
            self.names[self.next] = name;
            self.next = (self.next + 1) % Self::MOST;
        }
        u64::from(known || question & 0xff == 5)
    }
}

impl Default for PassedImages {
    fn default() -> Self {
        Self::new()
    }
}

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

#[cfg(test)]
mod tests {
    use super::PassedImages;

    const ASK: u64 = 4;
    const PASSED: u64 = 5;

    #[test]
    fn an_image_is_known_after_its_tests_and_a_changed_one_is_not() {
        let mut images = PassedImages::new();
        let (image, changed) = (0xab_cdef << 8, 0xab_cdee << 8);
        assert_eq!(images.answer(image | ASK), 0);
        assert_eq!(images.answer(image | PASSED), 1);
        assert_eq!(images.answer(image | ASK), 1);
        assert_eq!(images.answer(changed | ASK), 0);
    }

    #[test]
    fn an_image_without_a_name_is_never_known() {
        let mut images = PassedImages::new();
        assert_eq!(images.answer(PASSED), 0);
        assert_eq!(images.answer(ASK), 0);
    }

    #[test]
    fn the_oldest_image_leaves_a_full_list() {
        let mut images = PassedImages::new();
        for name in 1..=PassedImages::MOST as u64 + 1 {
            // The second message changes nothing.
            images.answer(name << 8 | PASSED);
            images.answer(name << 8 | PASSED);
        }
        assert_eq!(images.answer(1 << 8 | ASK), 0);
        assert_eq!(images.answer(2 << 8 | ASK), 1);
        assert_eq!(images.answer((PassedImages::MOST as u64 + 1) << 8 | ASK), 1);
    }
}
