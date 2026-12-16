//! Segment-zero enumeration in ascending BDF order. Keep device probing
//! identical during a fallback, including the multifunction header rule.
extern crate alloc;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Device {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub vendor: u16,
    pub device: u16,
    pub class: u8,
    pub subclass: u8,
    pub prog_if: u8,
    pub bar0: u64,
    pub bar0_is_io: bool,
}

type Read<'a> = dyn FnMut(u8, u8, u8, u8) -> u32 + 'a;

pub fn enumerate(
    roots: Option<[u8; 8]>,
    mut read: impl FnMut(u8, u8, u8, u8) -> u32,
) -> (Vec<Device>, usize) {
    let mut list = Vec::new();
    let mut visited = [false; 256];
    let mut limits = [None; 256];
    if let Some(roots) = roots {
        // Each bus holds the highest legal subordinate bus in its parent
        // window. A child must follow its parent, so one forward pass
        // handles nested bridges without recursion or a depth limit.
        let mut end = 255;
        for root in roots.into_iter().rev() {
            limits[root as usize] = Some(end);
            if root == 0 {
                break;
            }
            end = root - 1;
        }
        for bus in 0..=255u8 {
            let Some(limit) = limits[bus as usize] else {
                continue;
            };
            visited[bus as usize] = true;
            if !probe_bus(bus, &mut read, &mut list, Some((&mut limits, limit))) {
                break;
            }
            if !limits[bus as usize + 1..].iter().any(Option::is_some) && !list.is_empty() {
                return (list, visited.iter().filter(|&&v| v).count());
            }
        }
    }
    // Legacy loader or inconsistent bridge registers. Fill only the missing
    // buses so discovery never probes a device twice.
    for bus in 0..=255u8 {
        if !visited[bus as usize] {
            probe_bus(bus, &mut read, &mut list, None);
        }
    }
    if roots.is_some() {
        list.sort_unstable_by_key(|d| (d.bus, d.dev, d.func));
    }
    (list, 256)
}

fn probe_bus(
    bus: u8,
    read: &mut Read<'_>,
    list: &mut Vec<Device>,
    mut topology: Option<(&mut [Option<u8>; 256], u8)>,
) -> bool {
    let mut valid = true;
    let mut children = [false; 256];
    for dev in 0..32 {
        for func in 0..8 {
            let id = read(bus, dev, func, 0);
            if id == u32::MAX || id == 0 {
                if func == 0 {
                    break;
                }
                continue;
            }
            let class_reg = read(bus, dev, func, 0x08);
            let class = (class_reg >> 24) as u8;
            let subclass = ((class_reg >> 16) & 0xFF) as u8;
            let prog_if = ((class_reg >> 8) & 0xFF) as u8;

            let bar0_lo = read(bus, dev, func, 0x10);
            let is_io = (bar0_lo & 1) != 0;
            let bar0 = if is_io {
                (bar0_lo & !0x3) as u64
            } else {
                let is_64 = ((bar0_lo >> 1) & 0x3) == 2;
                let bar0_hi = if is_64 { read(bus, dev, func, 0x14) } else { 0 };
                ((bar0_hi as u64) << 32) | ((bar0_lo & !0xF) as u64)
            };

            list.push(Device {
                bus,
                dev,
                func,
                vendor: (id & 0xFFFF) as u16,
                device: (id >> 16) as u16,
                class,
                subclass,
                prog_if,
                bar0,
                bar0_is_io: is_io,
            });

            if let Some((limits, limit)) = topology.as_mut()
                && class == 6
                && matches!(subclass, 4 | 7)
            {
                let [primary, secondary, last, _] = read(bus, dev, func, 0x18).to_le_bytes();
                if primary != bus || secondary <= bus || last < secondary || last > *limit {
                    valid = false;
                } else {
                    let window = &mut children[secondary as usize..=last as usize];
                    if window.contains(&true) {
                        valid = false;
                    }
                    window.fill(true);
                    limits[secondary as usize] = Some(last);
                }
            }
            if func == 0 && read(bus, dev, 0, 0x0c) & (1 << 23) == 0 {
                break;
            }
        }
    }
    valid
}

#[cfg(test)]
mod tests {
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
}
