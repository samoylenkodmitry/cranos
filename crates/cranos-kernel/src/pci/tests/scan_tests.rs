use super::*;

#[test]
fn sparse_roots_nested_bridges_and_sparse_functions_match_full_scan() {
    let roots = [0, 0, 0, 0, 0, 0, 128, 255];
    let mut reads = 0;
    let config = |b, d, f, offset| {
        let (class, window) = match (b, d, f) {
            (0, 2, 0) => (0x0604_0000, [0, 40, 55, 0]),
            (40, 1, 0) => (0x0604_0000, [40, 53, 53, 0]),
            (53, 3, 0) => (0x0108_0200, [0; 4]),   // NVMe
            (128, 4, 0) => (0x0300_0000, [0; 4]),  // GPU
            (128, 4, 7) => (0x0403_0000, [0; 4]),  // HDA
            (255, 31, 0) => (0x0806_0000, [0; 4]), // IOMMU
            _ => return u32::MAX,
        };
        match offset {
            0 => 0x1111_1234,
            8 => class,
            12 => {
                if b == 128 {
                    1 << 23
                } else {
                    0
                }
            }
            16 => 0x4004,
            20 => 1,
            24 => u32::from_le_bytes(window),
            _ => panic!(),
        }
    };
    let (fast, buses) = enumerate(Some(roots), |b, d, f, o| {
        assert!([0, 40, 53, 128, 255].contains(&b));
        assert!(f == 0 || (b == 128 && d == 4));
        if o == 0 {
            reads += 1;
        }
        config(b, d, f, o)
    });
    let (full, _) = enumerate(None, config);
    assert_eq!(fast, full);
    assert_eq!(fast.len(), 6);
    assert_eq!(buses, 5);
    assert_eq!(reads, 5 * 32 + 7);
    assert_eq!(fast[2].bar0, 0x1_0000_4000);
}

#[test]
fn invalid_windows_fall_back_without_reprobing_or_losing_order() {
    for window in [
        [0, 12, 14, 0],  // mismatched primary
        [10, 10, 10, 0], // cycle
        [10, 12, 11, 0], // reversed
        [10, 15, 21, 0], // exceeds parent
        [10, 0, 0, 0],   // unconfigured
    ] {
        let mut reads = [[0u8; 32]; 256];
        let (devs, buses) = enumerate(Some([0; 8]), |b, d, f, o| {
            assert_eq!(f, 0);
            if o == 0 {
                reads[b as usize][d as usize] += 1;
            }
            if d != 1 || ![0, 7, 10, 200].contains(&b) {
                return u32::MAX;
            }
            match o {
                0 => 0x1234,
                8 if b == 0 || b == 10 => 0x0604_0000,
                24 if b == 0 => u32::from_le_bytes([0, 10, 20, 0]),
                24 => u32::from_le_bytes(window),
                _ => 0,
            }
        });
        assert_eq!(buses, 256);
        assert_eq!(reads, [[1; 32]; 256]);
        assert_eq!(
            devs.iter().map(|d| d.bus).collect::<Vec<_>>(),
            [0, 7, 10, 200]
        );
    }
}

#[test]
fn overlapping_siblings_and_empty_root_force_full_discovery() {
    for bridges in [true, false] {
        let (list, buses) = enumerate(Some([0; 8]), |b, d, _, o| {
            if b == 0 && d < 2 && bridges {
                match o {
                    0 => 0x1234,
                    8 => 0x0604_0000,
                    24 => u32::from_le_bytes([0, d + 1, 3, 0]),
                    _ => 0,
                }
            } else if b == 240 && d == 1 {
                if o == 0 { 0x5678 } else { 0 }
            } else {
                u32::MAX
            }
        });
        assert_eq!(buses, 256);
        assert_eq!(list.last().unwrap().vendor, 0x5678);
    }
}
