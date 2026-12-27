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
    let mut list = Vec::with_capacity(32);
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
#[path = "tests/scan_tests.rs"]
mod tests;
