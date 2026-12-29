use super::super::*;
use super::state::Framebuffer;

impl Framebuffer {
    /// Straight-alpha blends a solid rectangle into the RAM shadow buffer without flushing VRAM.
    #[allow(clippy::too_many_arguments)]
    pub fn fill_shadow_rect_alpha(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        r: u8,
        g: u8,
        b: u8,
        a: u8,
    ) {
        if w <= 0 || h <= 0 || a == 0 {
            return;
        }
        let fb_w = self.width as usize;
        if self.shadow.len() != fb_w * (self.height as usize) {
            return;
        }
        let Some((x0, y0, x1, y1)) = fb_clip_signed_rect_i32(x, y, w, h, self.width, self.height)
        else {
            return;
        };
        if a == 255 {
            let packed = self.pack_rgb(r, g, b);
            for row in y0..y1 {
                let start = row * fb_w + x0;
                self.shadow[start..row * fb_w + x1].fill(packed);
            }
            return;
        }
        let bgrx = self.format == PixelFormat::Bgrx8;
        #[cfg(feature = "avx2")]
        let avx2 = has_avx2();
        #[cfg(feature = "avx2")]
        let copy_w = x1 - x0;
        for row in y0..y1 {
            let start = row * fb_w + x0;
            #[cfg(feature = "avx2")]
            if avx2 {
                unsafe {
                    blend_solid_row_avx2(
                        self.shadow.as_mut_ptr().add(start),
                        copy_w,
                        r,
                        g,
                        b,
                        a,
                        bgrx,
                    );
                }
            } else {
                blend_solid_row_scalar(&mut self.shadow[start..row * fb_w + x1], r, g, b, a, bgrx);
            }
            #[cfg(not(feature = "avx2"))]
            blend_solid_row_scalar(&mut self.shadow[start..row * fb_w + x1], r, g, b, a, bgrx);
        }
    }

    /// Draws single-scale 5x7 ASCII text clipped to `clip` inside the RAM shadow buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_shadow_text(
        &mut self,
        x: i32,
        y: i32,
        clip_x0: i32,
        clip_y0: i32,
        clip_x1: i32,
        clip_y1: i32,
        text: &str,
        r: u8,
        g: u8,
        b: u8,
    ) {
        let fb_w = self.width as usize;
        if self.shadow.len() != fb_w * (self.height as usize) {
            return;
        }
        let cx0 = clip_x0.max(0).min(self.width as i32);
        let cy0 = clip_y0.max(0).min(self.height as i32);
        let cx1 = clip_x1.max(0).min(self.width as i32);
        let cy1 = clip_y1.max(0).min(self.height as i32);
        if cx1 <= cx0 || cy1 <= cy0 {
            return;
        }
        let packed = self.pack_rgb(r, g, b);
        let mut pen_x = x;
        for ch in text.bytes() {
            if pen_x >= cx1 {
                break;
            }
            if pen_x + 5 > cx0 {
                let rows = glyph_5x7(ch);
                for (ry, bits) in rows.iter().enumerate() {
                    let py = y + ry as i32;
                    if py < cy0 || py >= cy1 {
                        continue;
                    }
                    let row_off = (py as usize) * fb_w;
                    for rx in 0..5i32 {
                        if (bits & (1 << (4 - rx))) != 0 {
                            let px = pen_x + rx;
                            if px >= cx0 && px < cx1 {
                                self.shadow[row_off + px as usize] = packed;
                            }
                        }
                    }
                }
            }
            pen_x += 6;
        }
    }

    /// Mixes black into a part of one row. `cover` holds the density of each pixel and
    /// `strength` scales it. Both go from 0 to 255.
    pub fn darken_shadow_row(&mut self, x: u32, y: u32, cover: &[u8], strength: u32) {
        let start = y as usize * self.width as usize + x as usize;
        let Some(row) = self.shadow.get_mut(start..start + cover.len()) else {
            return;
        };
        fb_darken_shadow_row_u32(row, cover, strength);
    }

    /// Composites a sub-rectangle of row-major straight-alpha RGBA8 pixels into `self.shadow`.
    #[allow(clippy::too_many_arguments)]
    pub fn composite_rgba_rect(
        &mut self,
        dst_x: i32,
        dst_y: i32,
        w: u32,
        h: u32,
        src_x: u32,
        src_y: u32,
        src_stride_px: u32,
        rgba: &[u8],
        transparent: bool,
    ) {
        if w == 0 || h == 0 {
            return;
        }
        let fb_w = self.width as usize;
        if self.shadow.len() != fb_w * (self.height as usize) {
            return;
        }
        let Some((x0, y0, x1, y1)) = fb_clip_signed_rect_i64(
            dst_x as i64,
            dst_y as i64,
            w as i64,
            h as i64,
            self.width,
            self.height,
        ) else {
            return;
        };
        let skip_x = (x0 as i64 - dst_x as i64) as usize;
        let skip_y = (y0 as i64 - dst_y as i64) as usize;
        let copy_w = x1 - x0;
        let copy_h = y1 - y0;
        let stride_bytes = (src_stride_px as usize) * 4;
        let bgrx = self.format == PixelFormat::Bgrx8;
        #[cfg(feature = "avx2")]
        let avx2 = has_avx2();
        for row in 0..copy_h {
            let sy = src_y as usize + skip_y + row;
            let sx = src_x as usize + skip_x;
            let src_off = sy * stride_bytes + sx * 4;
            if src_off + copy_w * 4 > rgba.len() {
                break;
            }
            let sh_off = (y0 + row) * fb_w + x0;
            if !transparent {
                #[cfg(feature = "avx2")]
                if avx2 {
                    unsafe {
                        convert_rgba_row_avx2(
                            rgba.as_ptr().add(src_off),
                            self.shadow.as_mut_ptr().add(sh_off),
                            copy_w,
                            bgrx,
                            false,
                        );
                    }
                    continue;
                }
                composite_rgba_row_opaque_scalar(
                    &rgba[src_off..src_off + copy_w * 4],
                    &mut self.shadow[sh_off..sh_off + copy_w],
                    bgrx,
                );
            } else {
                #[cfg(feature = "avx2")]
                if avx2 {
                    unsafe {
                        composite_rgba_row_transparent_avx2(
                            rgba.as_ptr().add(src_off),
                            self.shadow.as_mut_ptr().add(sh_off),
                            copy_w,
                            bgrx,
                        );
                    }
                    continue;
                }
                composite_rgba_row_transparent_scalar(
                    &rgba[src_off..src_off + copy_w * 4],
                    &mut self.shadow[sh_off..sh_off + copy_w],
                    bgrx,
                );
            }
        }
    }
}
