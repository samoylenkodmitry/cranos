//! Byte-aligned HID relative pointers. Keep boot protocol for other layouts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MouseReport {
    Narrow,
    Wide,
}

impl MouseReport {
    /// Recognize one button byte, relative X/Y and a signed vertical wheel.
    /// Extra fields after the wheel (e.g. consumer pan) do not affect offsets.
    pub fn from_descriptor(mut bytes: &[u8]) -> Option<Self> {
        let (mut page, mut size, mut count, mut bits) = (0, 0, 0, 0u32);
        let mut axes = [0; 3];
        let mut usages = [0; 8];
        let mut n = 0;
        let mut buttons = false;
        let mut depth = 0u32;
        while !bytes.is_empty() {
            let tag = bytes[0];
            let len = [0, 1, 2, 4][(tag & 3) as usize];
            let mut value = [0; 4];
            value[..len].copy_from_slice(bytes.get(1..1 + len)?);
            bytes = &bytes[1 + len..];
            let v = u32::from_le_bytes(value);
            match tag & !3 {
                0x04 => page = v,
                0x74 => size = v,
                0x94 => count = v,
                // Multiple reports and global push/pop need a different decoder.
                0x84 | 0xa4 | 0xb4 | 0xfc => return None,
                0x08 => {
                    *usages.get_mut(n)? = v;
                    n += 1;
                }
                0xa0 => depth += 1,
                0xc0 => depth = depth.checked_sub(1)?,
                0x80 => {
                    if depth == 0 || !(1..=32).contains(&size) || !(1..=64).contains(&count) {
                        return None;
                    }
                    if page == 9 && bits == 0 && size == 1 && (1..=8).contains(&count) && v & 3 == 2
                    {
                        buttons = true;
                    }
                    if page == 1 && v & 7 == 6 && n == count as usize {
                        for (i, &usage) in usages[..n].iter().enumerate() {
                            let field = bits + i as u32 * size;
                            match usage {
                                0x30 if field == 8 => axes[0] = size,
                                0x31 if field == 8 + axes[0] => axes[1] = size,
                                0x38 if field == 8 + axes[0] + axes[1] => axes[2] = size,
                                _ => {}
                            }
                        }
                    }
                    bits += size * count;
                    if bits > 512 {
                        return None;
                    }
                }
                _ => {}
            }
            if tag & 0x0c == 0 {
                n = 0;
            }
        }
        if depth != 0 || !buttons {
            return None;
        }
        match axes {
            [8, 8, 8] => Some(Self::Narrow),
            [16, 16, 8] => Some(Self::Wide),
            _ => None,
        }
    }

    pub fn decode(self, packet: &[u8]) -> Option<(i32, i32, i8)> {
        match (self, packet) {
            (Self::Narrow, &[_, x, y, wheel, ..]) => {
                Some((x as i8 as i32, y as i8 as i32, wheel as i8))
            }
            (Self::Wide, &[_, xl, xh, yl, yh, wheel, ..]) => Some((
                i16::from_le_bytes([xl, xh]) as i32,
                i16::from_le_bytes([yl, yh]) as i32,
                wheel as i8,
            )),
            _ => None,
        }
    }
}

#[cfg(test)]
#[path = "tests/hid_mouse_tests.rs"]
mod tests;
