//! Relative pointer and scrolling for the five-contact precision touchpad report.
//! Tracking the contact identifiers prevents cursor jumps on finger replacement.
#[derive(Default)]
pub struct Tracker {
    fingers: u8,
    ids: u8,
    x: i32,
    y: i32,
    scroll: i32,
    tap: Option<(u64, i32, i32)>,
}

#[derive(Debug, Default, PartialEq)]
pub struct Pointer {
    pub dx: i32,
    pub dy: i32,
    pub wheel: i8,
    pub buttons: u8,
    pub tap: bool,
}

impl Tracker {
    pub fn update(&mut self, report: &[u8], ms: u64) -> Option<Pointer> {
        // A device in compatibility mode can send the relative mouse report.
        if let &[2, buttons, x, y] = report {
            *self = Self::default();
            return Some(Pointer {
                dx: x as i8 as i32,
                dy: y as i8 as i32,
                buttons: buttons & 3,
                ..Pointer::default()
            });
        }
        if report.len() != 30 || report[0] != 3 || report[28] > 5 {
            return None;
        }
        let mut event = Pointer {
            buttons: report[29] & 3,
            ..Pointer::default()
        };
        let (mut x, mut y, mut n, mut ids) = (0, 0, 0, 0u8);
        for point in report[1..26].chunks_exact(5).take(report[28] as usize) {
            if point[0] & 3 != 3 {
                continue;
            }
            let id = 1 << ((point[0] >> 2) & 7);
            let px = u16::from_le_bytes([point[1], point[2]]);
            let py = u16::from_le_bytes([point[3], point[4]]);
            if ids & id != 0 || px > 1267 || py > 703 {
                return None;
            }
            x += px as i32;
            y += py as i32;
            n += 1;
            ids |= id;
        }
        if n == 1 && self.fingers == 0 && event.buttons == 0 {
            self.tap = Some((ms, x, y));
        }
        if event.buttons != 0 || n > 1 || (self.fingers == 1 && n == 1 && self.ids != ids) {
            self.tap = None;
        }
        if let Some((start, x0, y0)) = self.tap {
            if ms.saturating_sub(start) > 200 || (n == 1 && (x.abs_diff(x0) + y.abs_diff(y0) > 26))
            {
                self.tap = None;
            } else if n == 0 {
                event.tap = report[28] == 0 || report[1] & 3 == 1;
                self.tap = None;
            }
        }
        if n == self.fingers && ids == self.ids {
            if n == 1 {
                event.dx = x - self.x;
                event.dy = y - self.y;
            } else if n == 2 {
                // The sum includes two fingers, so a 36-unit stroke contributes 72.
                self.scroll += y - self.y;
                event.wheel = (self.scroll / 72).clamp(-12, 12) as i8;
                self.scroll %= 72;
            }
        } else {
            self.scroll = 0;
        }
        self.x = x;
        self.y = y;
        self.fingers = n;
        self.ids = ids;
        Some(event)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(points: &[(u8, u16, u16)]) -> [u8; 30] {
        let mut bytes = [0; 30];
        bytes[0] = 3;
        bytes[28] = points.len() as u8;
        for (out, &(id, x, y)) in bytes[1..26].chunks_exact_mut(5).zip(points) {
            out[0] = (id << 2) | 3;
            out[1..3].copy_from_slice(&x.to_le_bytes());
            out[3..5].copy_from_slice(&y.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn moving_another_finger_does_not_teleport_the_cursor() {
        let mut pad = Tracker::default();
        assert_eq!(pad.update(&report(&[(1, 400, 80)]), 0).unwrap().dx, 0);
        assert_eq!(pad.update(&report(&[(1, 370, 80)]), 1).unwrap().dx, -30);
        assert_eq!(pad.update(&report(&[(2, 80, 70)]), 2).unwrap().dx, 0);
        assert!(!pad.update(&report(&[]), 3).unwrap().tap);
        assert_eq!(pad.update(&[2, 0, 255, 3], 5).unwrap().dx, -1);
    }

    #[test]
    fn two_fingers_scroll_without_motion_or_clicks() {
        let mut pad = Tracker::default();
        for (y, wheel) in [(100, 0), (120, 0), (136, 1), (64, -2)] {
            let ev = pad
                .update(&report(&[(2, 120, y), (4, 440, y)]), 10)
                .unwrap();
            assert_eq!(
                ev,
                Pointer {
                    wheel,
                    ..Pointer::default()
                }
            );
        }
        assert_eq!(
            pad.update(&report(&[(2, 120, 300)]), 20),
            Some(Pointer::default())
        );
        assert!(!pad.update(&report(&[]), 21).unwrap().tap);
    }

    #[test]
    fn taps_and_malformed_packets() {
        let mut pad = Tracker::default();
        assert!(pad.update(&[3, 0], 0).is_none());
        assert!(pad.update(&report(&[(0, 4000, 0)]), 0).is_none());
        assert!(pad.update(&report(&[(0, 4, 0), (0, 7, 0)]), 0).is_none());
        pad.update(&report(&[(3, 4, 5)]), 60);
        assert!(pad.update(&report(&[]), 200).unwrap().tap);
        pad.update(&report(&[(3, 4, 5)]), 210);
        assert!(!pad.update(&report(&[]), 460).unwrap().tap);
    }
}
