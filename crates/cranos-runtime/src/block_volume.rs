//! A trusted installation selects an opaque block volume by ID. The guest
//! sees sector zero of its filesystem and cannot address the identity header.
pub const HEADER: usize = 4096;
const MIB: u64 = 1 << 20;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Id([u8; 16]);

impl Id {
    pub fn parse(text: &str) -> Option<Self> {
        if text.len() != 32 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let mut bytes = [0; 16];
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&text[i * 2..i * 2 + 2], 16).ok()?;
        }
        (bytes != [0; 16]).then_some(Self(bytes))
    }

    pub fn header(self, len: u64) -> [u8; HEADER] {
        let mut page = [0; HEADER];
        page[..8].copy_from_slice(b"CRANVOL1");
        page[8..24].copy_from_slice(&self.0);
        page[24..32].copy_from_slice(&len.to_le_bytes());
        page
    }
}

/// A larger namespace can contain a smaller provisioned volume. Its
/// remaining space is outside the grant, even for a sector-aligned request.
pub fn capacity(id: Id, header: &[u8; HEADER], total: u64) -> Option<u64> {
    let len = u64::from_le_bytes(header[24..32].try_into().ok()?);
    (len.is_multiple_of(MIB)
        && (64 * MIB..=65536 * MIB).contains(&len)
        && len <= total.checked_sub(HEADER as u64)?
        && *header == id.header(len))
        .then_some(len)
}

pub fn translate(capacity: u64, offset: u64, len: usize) -> Option<u64> {
    let end = offset.checked_add(len as u64)?;
    if end > capacity || !offset.is_multiple_of(512) || !len.is_multiple_of(512) {
        return None;
    }
    end.checked_add(HEADER as u64)?;
    offset.checked_add(HEADER as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_a_provisioned_disk_matches() {
        let id = Id::parse("00112233445566778899aabbccddeeff").unwrap();
        let header = id.header(64 * MIB);
        assert_eq!(capacity(id, &header, 64 * MIB + 4096), Some(64 * MIB));
        assert_eq!(capacity(id, &header, 1_000_000_000_000), Some(64 * MIB));
        assert_eq!(capacity(id, &header, 64 * MIB), None);
        assert_eq!(capacity(id, &header, 512), None);
        for len in [0, 63 * MIB, 64 * MIB + 512, 65537 * MIB, u64::MAX] {
            assert_eq!(capacity(id, &id.header(len), u64::MAX), None);
        }
        let mut other = header;
        other[12] ^= 1;
        assert_eq!(capacity(id, &other, 128 * MIB), None);
        other = header;
        other[32] = 1;
        assert_eq!(capacity(id, &other, 128 * MIB), None);
        assert_ne!(id.header(MIB), id.header(2 * MIB));
        assert_eq!(id.header(64 * MIB)[8..11], [0, 17, 34]);
        assert!(Id::parse("00000000000000000000000000000000").is_none());
        assert!(Id::parse("00112233445566778899aabbccddeezz").is_none());
    }
    #[test]
    fn first_last_unaligned_and_wrapped_requests() {
        assert_eq!(translate(MIB, 0, 512), Some(4096));
        assert_eq!(translate(MIB, MIB - 512, 512), Some(MIB + 3584));
        assert_eq!(translate(MIB, MIB, 512), None);
        assert_eq!(translate(MIB, 3, 512), None);
        assert_eq!(translate(MIB, 0, 42), None);
        assert_eq!(translate(u64::MAX, u64::MAX - 511, 512), None);
    }
}
