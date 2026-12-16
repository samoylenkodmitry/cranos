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
mod tests {
    use super::*;

    fn bus(first: u64, last: u64) -> [u8; 46] {
        let mut r = [0; 46];
        r[..4].copy_from_slice(&[0x8a, 43, 0, 2]);
        r[14..22].copy_from_slice(&first.to_le_bytes());
        r[22..30].copy_from_slice(&last.to_le_bytes());
        r[38..46].copy_from_slice(&(last - first + 1).to_le_bytes());
        r
    }

    #[test]
    fn roots_are_ordered_independently_of_handle_order() {
        let mut roots = Roots::default();
        roots.add(&bus(255, 255)).unwrap();
        roots.add(&bus(0, 127)).unwrap();
        roots.add(&bus(128, 254)).unwrap();
        let (tag, data) = roots.encode().unwrap();
        assert_eq!(decode(tag, data), Some([0, 0, 0, 0, 0, 0, 128, 255]));
        assert_eq!(decode(0, data), None);
        assert_eq!(decode(tag, 1), None);
        assert_eq!(decode(tag, 0x100), None);
        assert_eq!(decode(tag, 0x8080_0000_0000_0000), None);
    }

    #[test]
    fn missing_ambiguous_or_unrepresentable_roots_do_not_truncate() {
        let mut roots = Roots::default();
        roots.add(&bus(1, 255)).unwrap();
        assert!(roots.encode().is_none());
        let mut roots = Roots::default();
        roots.add(&bus(0, 63)).unwrap();
        assert!(roots.add(&bus(63, 127)).is_none());
        for malformed in [bus(0, 256), bus(0, u64::MAX - 1), [0; 46]] {
            assert!(Roots::default().add(&malformed).is_none());
        }
        for offset in [1, 3, 14, 22, 30, 38] {
            let mut r = bus(0, 255);
            r[offset] ^= 1;
            assert!(Roots::default().add(&r).is_none());
        }
        let mut roots = Roots::default();
        for bus_no in 0..8 {
            roots.add(&bus(bus_no, bus_no)).unwrap();
        }
        assert!(roots.add(&bus(8, 8)).is_none());
    }
}
