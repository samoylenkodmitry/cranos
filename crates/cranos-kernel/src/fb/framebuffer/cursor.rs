use super::super::*;
use super::state::Framebuffer;

pub(super) const CURSOR_W: usize = FB_CURSOR_W;
pub(super) const CURSOR_H: usize = FB_CURSOR_H;
pub(in crate::fb) const CURSOR_MASK: &[[u8; CURSOR_W]; CURSOR_H] = &FB_CURSOR_MASK;

impl Framebuffer {
    pub fn hide_cursor(&mut self) {
        if !self.cursor_drawn {
            return;
        }
        if !bar1_writes_allowed() {
            self.cursor_drawn = false;
            return;
        }
        let cx = self.cursor_x as usize;
        let cy = self.cursor_y as usize;
        for row in 0..CURSOR_H {
            let y = cy + row;
            if y >= self.height as usize {
                break;
            }
            for col in 0..CURSOR_W {
                let x = cx + col;
                if x >= self.width as usize {
                    break;
                }
                if CURSOR_MASK[row][col] != 0
                    && let Some(p) = self.bar1_pixel_ptr(x, y)
                {
                    let px = self.saved_under[row * CURSOR_W + col];
                    unsafe { p.write_volatile(px) };
                }
            }
        }
        unsafe { sfence() };
        self.cursor_drawn = false;
    }

    #[cfg(all(feature = "desktop-demo", feature = "wgpu-custom"))]
    pub fn reset_cursor_drawn(&mut self) {
        self.cursor_drawn = false;
    }

    pub fn draw_cursor_direct(&mut self, x: u32, y: u32, after_flip: bool) {
        if after_flip {
            self.cursor_drawn = false;
        }
        self.draw_cursor_inner(x, y, false);
    }

    pub fn draw_cursor(&mut self, x: u32, y: u32) {
        self.draw_cursor_inner(x, y, true);
    }

    pub(in crate::fb) fn draw_cursor_inner(&mut self, x: u32, y: u32, use_shadow: bool) {
        let clamped_x = x.min(self.width.saturating_sub(1));
        let clamped_y = y.min(self.height.saturating_sub(1));
        if DARK.load(Ordering::Acquire) {
            self.hide_cursor();
            return;
        }
        if !bar1_writes_allowed() {
            let moved = self.cursor_x != clamped_x || self.cursor_y != clamped_y;
            self.cursor_x = clamped_x;
            self.cursor_y = clamped_y;
            self.cursor_drawn = false;
            record_cursor_state(clamped_x, clamped_y, true, moved);
            if moved {
                self.frame_seq = self.frame_seq.wrapping_add(1);
            }
            return;
        }
        if self.cursor_drawn && self.cursor_x == clamped_x && self.cursor_y == clamped_y {
            record_cursor_state(clamped_x, clamped_y, true, false);
            return;
        }
        self.hide_cursor();
        self.cursor_x = clamped_x;
        self.cursor_y = clamped_y;
        let cx = self.cursor_x as usize;
        let cy = self.cursor_y as usize;
        let black = self.pack_rgb(8, 12, 20);
        let white = self.pack_rgb(248, 250, 252);
        let has_shadow =
            use_shadow && self.shadow.len() == (self.width as usize) * (self.height as usize);

        for row in 0..CURSOR_H {
            let py = cy + row;
            if py >= self.height as usize {
                break;
            }
            for col in 0..CURSOR_W {
                let px = cx + col;
                if px >= self.width as usize {
                    break;
                }
                let m = CURSOR_MASK[row][col];
                if m != 0
                    && let Some(p) = self.bar1_pixel_ptr(px, py)
                {
                    self.saved_under[row * CURSOR_W + col] = if has_shadow {
                        self.shadow[py * (self.width as usize) + px]
                    } else {
                        unsafe { p.read() }
                    };
                    unsafe {
                        p.write_volatile(if m == 1 { black } else { white });
                    }
                }
            }
        }
        unsafe { sfence() };
        self.cursor_drawn = true;
        record_cursor_state(self.cursor_x, self.cursor_y, true, true);
        self.frame_seq = self.frame_seq.wrapping_add(1);
    }
}
