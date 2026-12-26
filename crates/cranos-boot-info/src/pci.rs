//! Optional SysV arguments R8/R9. No firmware pointers survive ExitBootServices.
//! Bus zero is mandatory and doubles as padding. Missing or incomplete
//! firmware data leaves the kernel on its legacy segment-zero scan.
pub const ROOTS_V1: u64 = u64::from_le_bytes(*b"CRANPCI1");

pub fn decode(tag: u64, packed: u64) -> Option<[u8; 8]> {
    let buses = packed.to_le_bytes();
    (tag == ROOTS_V1 && buses[0] == 0 && buses.windows(2).all(|w| w[0] == 0 || w[0] < w[1]))
        .then_some(buses)
}

/// Gather non-overlapping bus ranges from EFI_PCI_ROOT_BRIDGE_IO_PROTOCOL.
/// Each bridge must supply its complete range. Extra bridges use the fallback.
#[derive(Default)]
pub struct Roots {
    used: [u64; 4],
    first: [u8; 8],
    len: usize,
}

impl Roots {
    pub fn add(&mut self, resource: &[u8; 46]) -> Option<()> {
        // ACPI QWord address space descriptor for bus numbers.
        if resource[..4] != [0x8a, 43, 0, 2] || self.len == self.first.len() {
            return None;
        }
        let field = |i| u64::from_le_bytes(resource[i..i + 8].try_into().unwrap());
        let (first, last, translation, count) = (field(14), field(22), field(30), field(38));
        if first > last || last > 255 || translation != 0 || count != last - first + 1 {
            return None;
        }
        for bus in first..=last {
            let word = &mut self.used[bus as usize / 64];
            let bit = 1 << (bus % 64);
            if *word & bit != 0 {
                return None;
            }
            *word |= bit;
        }
        self.first[self.len] = first as u8;
        self.len += 1;
        Some(())
    }

    pub fn encode(mut self) -> Option<(u64, u64)> {
        if self.used[0] & 1 == 0 {
            return None;
        }
        self.first.sort_unstable();
        Some((ROOTS_V1, u64::from_le_bytes(self.first)))
    }
}

#[cfg(test)]
#[path = "tests/pci_tests.rs"]
mod tests;
