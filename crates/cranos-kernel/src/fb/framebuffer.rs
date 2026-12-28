use super::*;

pub(super) const CURSOR_W: usize = FB_CURSOR_W;
pub(super) const CURSOR_H: usize = FB_CURSOR_H;
pub(super) const CURSOR_MASK: &[[u8; CURSOR_W]; CURSOR_H] = &FB_CURSOR_MASK;

pub struct Framebuffer {
    pub(super) ptr: *mut u32,
    pub(super) shadow: Vec<u32>,
    pub(super) publish_staging: Vec<u32>,
    pub(super) frame_seq: u64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: PixelFormat,
    pub(super) cursor_drawn: bool,
    pub(super) cursor_x: u32,
    pub(super) cursor_y: u32,
    pub(super) saved_under: [u32; CURSOR_W * CURSOR_H],
}

impl Framebuffer {
    pub fn new(info: FramebufferInfo) -> Self {
        let px_count = (info.width as usize).saturating_mul(info.height as usize);
        Self {
            ptr: info.phys_addr as *mut u32,
            shadow: alloc::vec![0u32; px_count],
            publish_staging: Vec::new(),
            frame_seq: 1,
            width: info.width,
            height: info.height,
            stride: info.stride_pixels,
            format: info.format,
            cursor_drawn: false,
            cursor_x: info.width / 2,
            cursor_y: info.height / 2,
            saved_under: [0; CURSOR_W * CURSOR_H],
        }
    }

    pub(super) fn mark_content_completed(&mut self) {
        self.frame_seq = self.frame_seq.wrapping_add(1);
        let seq = DESKTOP_CONTENT_SEQ
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1);
        if SNAPSHOT_PUBLISH_ENABLED.load(Ordering::Acquire) {
            self.publish_shadow_snapshot(seq);
        } else if !self.publish_staging.is_empty() {
            self.publish_staging = Vec::new();
        }
    }

    pub(super) fn publish_shadow_snapshot(&mut self, seq: u64) {
        let px_count = (self.width as usize).saturating_mul(self.height as usize);
        if px_count == 0 || self.shadow.len() != px_count {
            return;
        }
        // Copy off-lock into BSP-owned staging buffer, then swap into `PUBLISHED_SNAPSHOT` under a
        // brief lock so AP readers never observe a half-copied desktop frame.
        if self.publish_staging.len() != px_count {
            self.publish_staging.resize(px_count, 0);
        }
        self.publish_staging.copy_from_slice(&self.shadow);
        {
            let mut snap = PUBLISHED_SNAPSHOT.lock();
            core::mem::swap(&mut snap.pixels, &mut self.publish_staging);
            snap.width = self.width;
            snap.height = self.height;
            snap.is_bgrx = self.format == PixelFormat::Bgrx8;
            snap.content_seq = seq;
        }
        PUBLISHED_SNAPSHOT_SEQ.store(seq, Ordering::Release);
    }

    #[inline]
    pub fn shadow_rgb(&self, x: u32, y: u32) -> (u8, u8, u8) {
        let fb_w = self.width as usize;
        let idx = (y as usize).saturating_mul(fb_w).saturating_add(x as usize);
        let px = self.shadow.get(idx).copied().unwrap_or(0);
        unpack_rgb_px(px, self.format == PixelFormat::Bgrx8)
    }

    #[inline]
    pub fn pack_rgb(&self, r: u8, g: u8, b: u8) -> u32 {
        pack_rgb_fmt(self.format, r, g, b)
    }

    #[inline]
    pub(super) fn shadow_frame_view(&self) -> ShadowFrameView<'_> {
        ShadowFrameView {
            shadow: &self.shadow,
            width: self.width,
            height: self.height,
            is_bgrx: self.format == PixelFormat::Bgrx8,
            cursor: ShadowCursorOverlay {
                drawn: self.cursor_drawn,
                x: self.cursor_x,
                y: self.cursor_y,
            },
        }
    }

    #[inline]
    pub(super) fn bar1_pixel_ptr(&self, x: usize, y: usize) -> Option<*mut u32> {
        let shift_bytes = bar1_vram_shift_bytes();
        bar1_pixel_word_offset(x, y, self.stride as usize, shift_bytes)
            .map(|adj| unsafe { self.ptr.add(adj) })
    }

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

    pub(super) fn draw_cursor_inner(&mut self, x: u32, y: u32, use_shadow: bool) {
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

    /// Presents a pre-composited rectangle from `self.shadow` to GOP VRAM via RTX DMA or AVX2 WC.
    pub fn flush_shadow_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        if w == 0 || h == 0 || x >= self.width || y >= self.height {
            return;
        }
        let fb_w = self.width as usize;
        if self.shadow.len() != fb_w * (self.height as usize) {
            return;
        }
        if !bar1_writes_allowed() {
            self.mark_content_completed();
            return;
        }
        let copy_w = w.min(self.width - x) as usize;
        let copy_h = h.min(self.height - y) as usize;
        let rect_bytes = copy_w * copy_h * 4;
        let avx2 = has_avx2();
        let shift_bytes = bar1_vram_shift_bytes();
        let try_gpu = shift_bytes == 0
            && rect_bytes >= crate::nvgpu_ui::GPU_DMA_MIN_BYTES
            && crate::nvgpu_ui::is_ready();
        let t0 = crate::cpu::now_nanos();
        let mut presented_gpu = false;
        if try_gpu {
            for row in 0..copy_h {
                let sh_ptr = unsafe {
                    self.shadow
                        .as_ptr()
                        .add((y as usize + row) * fb_w + x as usize)
                };
                crate::nvgpu::flush_dma_pub(sh_ptr as u64, copy_w * 4);
            }
            if crate::nvgpu_ui::try_present_rect(x, y, copy_w as u32, copy_h as u32) {
                presented_gpu = true;
            }
        }
        if !presented_gpu {
            unsafe {
                copy_packed_rows_to_bar1(
                    self,
                    self.shadow.as_ptr(),
                    x as usize,
                    y as usize,
                    copy_w,
                    copy_h,
                    fb_w,
                    avx2,
                );
            }
        }
        let dt_us = crate::cpu::now_nanos().saturating_sub(t0) / 1000;
        UI_LAST_US.store(dt_us, Ordering::Relaxed);
        UI_TOTAL_US.fetch_add(dt_us, Ordering::Relaxed);
        UI_TOTAL_BYTES.fetch_add(rect_bytes as u64, Ordering::Relaxed);
        if presented_gpu {
            UI_GPU_BLITS.fetch_add(1, Ordering::Relaxed);
        } else {
            UI_CPU_BLITS.fetch_add(1, Ordering::Relaxed);
        }
        self.mark_content_completed();
    }
}

pub fn screen_dims() -> (u32, u32) {
    canvas_dims()
}

pub fn screen_frame_seq() -> u64 {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        0
    } else {
        unsafe { (*ptr).frame_seq }
    }
}

/// Encodes a tightly packed `width x height` 32-bit `BGRA8` or `RGBA8` buffer into a
/// top-down 24-bit BGR BMP image.
pub fn encode_topdown_bmp(width: u32, height: u32, pixels: &[u8], is_bgra: bool) -> Vec<u8> {
    let mut bmp = Vec::new();
    let _ = encode_topdown_bmp_into(width, height, pixels, is_bgra, &mut bmp);
    bmp
}

/// Encodes the current RAM shadow framebuffer (with cursor composited) into a standard
/// bottom-up 24-bit BGR BMP image at `scale` (1 = full native, 2 = half-res, 4 = quarter-res).
pub fn encode_screen_bmp(scale: u32) -> Option<Vec<u8>> {
    if !crate::gpu_compositor::sync_front_to_shadow_if_needed() {
        return None;
    }
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    let fb = unsafe { &*ptr };
    let view = fb.shadow_frame_view();
    let mut bmp = Vec::new();
    encode_shadow_bmp_into(&view, scale, &mut bmp).then_some(bmp)
}

/// Computes a fast content hash over a tile `(tx, ty, tw, th)` in the RAM shadow framebuffer,
/// incorporating cursor overlap so VNC incremental updates transmit only changed tiles.
pub fn tile_hash(tx: u32, ty: u32, tw: u32, th: u32) -> u64 {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return 0;
    }
    let fb = unsafe { &*ptr };
    let view = fb.shadow_frame_view();
    tile_hash_shadow(
        &view,
        PixelRect {
            x: tx,
            y: ty,
            w: tw,
            h: th,
        },
    )
}

/// Encodes a framebuffer rectangle directly into the VNC client's negotiated RFB PixelFormat.
#[allow(clippy::too_many_arguments)]
pub fn encode_rect_rfb(
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    bpp: u8,
    r_max: u16,
    g_max: u16,
    b_max: u16,
    r_shift: u8,
    g_shift: u8,
    b_shift: u8,
    big_endian: bool,
    out: &mut Vec<u8>,
) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &*ptr };
    let view = fb.shadow_frame_view();
    encode_rect_rfb_into(
        &view,
        PixelRect { x, y, w, h },
        RfbPixelFormat {
            bpp,
            big_endian,
            r_max,
            g_max,
            b_max,
            r_shift,
            g_shift,
            b_shift,
        },
        out,
    );
}
