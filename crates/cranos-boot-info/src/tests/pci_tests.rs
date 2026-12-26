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
