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
mod tests {
    use super::MouseReport;

    #[test]
    fn wide_axes_and_horizontal_pan_do_not_alias_vertical_wheel() {
        let mut d = [
            5, 1, 9, 2, 0xa1, 1, 9, 1, 0xa1, 0, 5, 9, 0x19, 1, 0x29, 5, 0x15, 0, 0x25, 1, 0x75, 1,
            0x95, 5, 0x81, 2, 0x95, 3, 0x81, 1, 5, 1, 9, 0x30, 9, 0x31, 0x16, 0, 0x80, 0x26, 0xff,
            0x7f, 0x75, 16, 0x95, 2, 0x81, 6, 9, 0x38, 0x15, 0x80, 0x25, 0x7f, 0x75, 8, 0x95, 1,
            0x81, 6, 5, 0x0c, 0x0a, 0x38, 2, 0x95, 1, 0x81, 6, 0xc0, 0xc0,
        ];
        let report = MouseReport::from_descriptor(&d).unwrap();
        assert_eq!(
            report.decode(&[1, 2, 1, 0xff, 0xfe, 0xff, 2]),
            Some((258, -257, -1))
        );
        assert_eq!(report.decode(&[0; 5]), None);
        for i in 0..d.len() {
            assert_eq!(MouseReport::from_descriptor(&d[..i]), None);
        }
        d[43] = 8;
        let narrow = MouseReport::from_descriptor(&d).unwrap();
        assert_eq!(narrow.decode(&[0, 0xfe, 2, 1]), Some((-2, 2, 1)));
        d[47] = 2; // absolute axes
        assert_eq!(MouseReport::from_descriptor(&d), None);
        d[47] = 6;
        d[36] = 0x85; // report ID
        assert_eq!(MouseReport::from_descriptor(&d), None);
    }
}
