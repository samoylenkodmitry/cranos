#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation hot-path helpers for framebuffer BMP/RFB encoding, KVM/VNC RFB
//! framing and `/input` JSON parsing, `CRNW`/`CRNF` remote window streaming, VirtIO-GPU probe
//! JSON, file-claim payloads, and zero-DOM CPU-topology & memory-pressure kernel status JSON.

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;

use crate::cpu_topology_policy::{
    AcousticEnvelope, CPU_TOPOLOGY_POLICY_VERSION, CpuTopologyPolicy, CpuTopologySelftestReport,
    PlacementPlan,
};
use crate::memory_pressure_policy::{
    MEMORY_PRESSURE_VERSION, MemoryPressurePolicy, MemoryPressureSelftestReport, MemorySnapshot,
    PressureReport, PressureState,
};
use crate::openai_sse::{push_i32_dec, push_json_escape_strict, push_u64_dec};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Width in pixels of the built-in CranOS arrow cursor mask.
pub const FB_CURSOR_W: usize = 12;
/// Height in pixels of the built-in CranOS arrow cursor mask.
pub const FB_CURSOR_H: usize = 16;

/// Built-in 12x16 hardware arrow cursor mask (`0` transparent, `1` black outline, `2` white fill).
pub const FB_CURSOR_MASK: [[u8; FB_CURSOR_W]; FB_CURSOR_H] = [
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 2, 2, 2, 1, 0, 0, 0, 0, 0, 0, 0],
    [1, 2, 2, 2, 2, 1, 0, 0, 0, 0, 0, 0],
    [1, 2, 2, 2, 2, 2, 1, 0, 0, 0, 0, 0],
    [1, 2, 2, 2, 2, 2, 2, 1, 0, 0, 0, 0],
    [1, 2, 2, 2, 2, 2, 2, 2, 1, 0, 0, 0],
    [1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 0, 0],
    [1, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 0],
    [1, 2, 2, 1, 2, 2, 1, 0, 0, 0, 0, 0],
    [1, 2, 1, 0, 1, 2, 2, 1, 0, 0, 0, 0],
    [1, 1, 0, 0, 1, 2, 2, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 2, 2, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
];

/// Software cursor overlay state for shadow-buffer capture and VNC encoding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowCursorOverlay {
    /// True when the cursor is visible on screen.
    pub drawn: bool,
    /// Cursor top-left X coordinate in pixels.
    pub x: u32,
    /// Cursor top-left Y coordinate in pixels.
    pub y: u32,
}

/// Borrowed view of the host RAM shadow framebuffer (`width * height` packed `u32` pixels).
#[derive(Clone, Copy, Debug)]
pub struct ShadowFrameView<'a> {
    /// Row-major `width * height` packed XRGB8888 / XBGR8888 pixels.
    pub shadow: &'a [u32],
    /// Framebuffer width in pixels.
    pub width: u32,
    /// Framebuffer height in pixels.
    pub height: u32,
    /// True for `Bgrx8` (`0x00RRGGBB`), false for `Rgbx8` (`0x00BBGGRR`).
    pub is_bgrx: bool,
    /// Live software cursor overlay.
    pub cursor: ShadowCursorOverlay,
}

/// Pixel rectangle `(x, y, width, height)` in framebuffer coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelRect {
    /// Left coordinate in pixels.
    pub x: u32,
    /// Top coordinate in pixels.
    pub y: u32,
    /// Width in pixels.
    pub w: u32,
    /// Height in pixels.
    pub h: u32,
}

/// Negotiated RFB 3.8 client pixel format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RfbPixelFormat {
    /// Bits per pixel (`8`, `16`, or `32`).
    pub bpp: u8,
    /// True when pixel words are big-endian.
    pub big_endian: bool,
    /// Maximum red channel value (>= 1).
    pub r_max: u16,
    /// Maximum green channel value (>= 1).
    pub g_max: u16,
    /// Maximum blue channel value (>= 1).
    pub b_max: u16,
    /// Red channel bit shift.
    pub r_shift: u8,
    /// Green channel bit shift.
    pub g_shift: u8,
    /// Blue channel bit shift.
    pub b_shift: u8,
}

impl RfbPixelFormat {
    /// Default 32bpp little-endian BGRX pixel format advertised by CranOS VNC.
    pub const DEFAULT_BGRX32: Self = Self {
        bpp: 32,
        big_endian: false,
        r_max: 255,
        g_max: 255,
        b_max: 255,
        r_shift: 16,
        g_shift: 8,
        b_shift: 0,
    };

    /// Returns `true` when this format matches the fast 32bpp little-endian BGRX layout.
    #[inline]
    pub const fn is_fast_bgrx32(self) -> bool {
        self.bpp == 32
            && !self.big_endian
            && self.r_max == 255
            && self.g_max == 255
            && self.b_max == 255
            && self.r_shift == 16
            && self.g_shift == 8
            && self.b_shift == 0
    }

    /// Returns the number of wire bytes per pixel (`1`, `2`, or `4`).
    #[inline]
    pub const fn bytes_per_pixel(self) -> usize {
        match self.bpp {
            32 => 4,
            16 => 2,
            _ => 1,
        }
    }
}

#[inline]
fn unpack_shadow_rgb(px: u32, is_bgrx: bool) -> (u8, u8, u8) {
    if is_bgrx {
        (
            ((px >> 16) & 0xFF) as u8,
            ((px >> 8) & 0xFF) as u8,
            (px & 0xFF) as u8,
        )
    } else {
        (
            (px & 0xFF) as u8,
            ((px >> 8) & 0xFF) as u8,
            ((px >> 16) & 0xFF) as u8,
        )
    }
}

#[inline]
fn sample_shadow_with_cursor(frame: &ShadowFrameView<'_>, x: usize, y: usize) -> (u8, u8, u8) {
    if frame.cursor.drawn {
        let cx = frame.cursor.x as usize;
        let cy = frame.cursor.y as usize;
        if x >= cx && y >= cy {
            let rx = x - cx;
            let ry = y - cy;
            if rx < FB_CURSOR_W && ry < FB_CURSOR_H {
                let m = FB_CURSOR_MASK[ry][rx];
                if m == 1 {
                    return (8, 12, 20);
                } else if m == 2 {
                    return (248, 250, 252);
                }
            }
        }
    }
    let idx = y * (frame.width as usize) + x;
    let px = frame.shadow.get(idx).copied().unwrap_or(0);
    unpack_shadow_rgb(px, frame.is_bgrx)
}

/// Encodes `frame` (with software cursor composited) as a standard bottom-up 24-bit BGR BMP at
/// `scale` (`1`, `2`, or `4`) directly into `out`, reusing `out`'s existing allocation.
pub fn encode_shadow_bmp_into(frame: &ShadowFrameView<'_>, scale: u32, out: &mut Vec<u8>) -> bool {
    let fw = frame.width as usize;
    let fh = frame.height as usize;
    if fw == 0 || fh == 0 {
        return false;
    }
    let Some(expected_px) = fw.checked_mul(fh) else {
        return false;
    };
    if frame.shadow.len() != expected_px {
        return false;
    }
    let sc = match scale {
        1 => 1usize,
        4 => 4usize,
        _ => 2usize,
    };
    let out_w = (fw / sc).max(1);
    let out_h = (fh / sc).max(1);
    let row_bytes = (out_w * 3 + 3) & !3;
    let pixel_bytes = row_bytes * out_h;
    let file_size = 54 + pixel_bytes;

    out.clear();
    out.resize(file_size, 0);

    out[0..2].copy_from_slice(b"BM");
    out[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
    out[10..14].copy_from_slice(&54u32.to_le_bytes());
    out[14..18].copy_from_slice(&40u32.to_le_bytes());
    out[18..22].copy_from_slice(&(out_w as i32).to_le_bytes());
    out[22..26].copy_from_slice(&(out_h as i32).to_le_bytes());
    out[26..28].copy_from_slice(&1u16.to_le_bytes());
    out[28..30].copy_from_slice(&24u16.to_le_bytes());
    out[34..38].copy_from_slice(&(pixel_bytes as u32).to_le_bytes());
    out[38..42].copy_from_slice(&2835u32.to_le_bytes());
    out[42..46].copy_from_slice(&2835u32.to_le_bytes());

    let cx = frame.cursor.x as usize;
    let cy = frame.cursor.y as usize;
    let cursor_on = frame.cursor.drawn;
    let is_bgrx = frame.is_bgrx;

    if sc == 1 {
        for (dst_row_idx, oy) in (0..out_h).rev().enumerate() {
            let dst_off = 54 + dst_row_idx * row_bytes;
            let (dst_px, _) = out[dst_off..dst_off + out_w * 3].as_chunks_mut::<3>();
            let src_row = &frame.shadow[oy * fw..oy * fw + out_w];
            if is_bgrx {
                for (&px, dp) in src_row.iter().zip(dst_px.iter_mut()) {
                    dp[0] = (px & 0xFF) as u8;
                    dp[1] = ((px >> 8) & 0xFF) as u8;
                    dp[2] = ((px >> 16) & 0xFF) as u8;
                }
            } else {
                for (&px, dp) in src_row.iter().zip(dst_px.iter_mut()) {
                    dp[0] = ((px >> 16) & 0xFF) as u8;
                    dp[1] = ((px >> 8) & 0xFF) as u8;
                    dp[2] = (px & 0xFF) as u8;
                }
            }
            if cursor_on && oy >= cy && oy < cy + FB_CURSOR_H {
                let ry = oy - cy;
                let rx_end = out_w.saturating_sub(cx).min(FB_CURSOR_W);
                for rx in 0..rx_end {
                    let m = FB_CURSOR_MASK[ry][rx];
                    if m == 1 {
                        dst_px[cx + rx] = [20, 12, 8];
                    } else if m == 2 {
                        dst_px[cx + rx] = [252, 250, 248];
                    }
                }
            }
        }
        return true;
    }

    let area = (sc * sc) as u32;
    let half = area / 2;
    let safe_box = out_w * sc <= fw && out_h * sc <= fh;
    for (dst_row_idx, oy) in (0..out_h).rev().enumerate() {
        let sy = oy * sc;
        let dst_off = 54 + dst_row_idx * row_bytes;
        let (dst_px, _) = out[dst_off..dst_off + out_w * 3].as_chunks_mut::<3>();
        let row_hits_cursor = cursor_on && sy + sc > cy && sy < cy + FB_CURSOR_H;
        if !row_hits_cursor && safe_box {
            if sc == 2 {
                let r0 = &frame.shadow[sy * fw..sy * fw + out_w * 2];
                let r1 = &frame.shadow[(sy + 1) * fw..(sy + 1) * fw + out_w * 2];
                let (c0, _) = r0.as_chunks::<2>();
                let (c1, _) = r1.as_chunks::<2>();
                if is_bgrx {
                    for ((p0, p1), dp) in c0.iter().zip(c1.iter()).zip(dst_px.iter_mut()) {
                        let b = (p0[0] & 0xFF) + (p0[1] & 0xFF) + (p1[0] & 0xFF) + (p1[1] & 0xFF);
                        let g = ((p0[0] >> 8) & 0xFF)
                            + ((p0[1] >> 8) & 0xFF)
                            + ((p1[0] >> 8) & 0xFF)
                            + ((p1[1] >> 8) & 0xFF);
                        let r = ((p0[0] >> 16) & 0xFF)
                            + ((p0[1] >> 16) & 0xFF)
                            + ((p1[0] >> 16) & 0xFF)
                            + ((p1[1] >> 16) & 0xFF);
                        dp[0] = ((b + 2) >> 2) as u8;
                        dp[1] = ((g + 2) >> 2) as u8;
                        dp[2] = ((r + 2) >> 2) as u8;
                    }
                } else {
                    for ((p0, p1), dp) in c0.iter().zip(c1.iter()).zip(dst_px.iter_mut()) {
                        let r = (p0[0] & 0xFF) + (p0[1] & 0xFF) + (p1[0] & 0xFF) + (p1[1] & 0xFF);
                        let g = ((p0[0] >> 8) & 0xFF)
                            + ((p0[1] >> 8) & 0xFF)
                            + ((p1[0] >> 8) & 0xFF)
                            + ((p1[1] >> 8) & 0xFF);
                        let b = ((p0[0] >> 16) & 0xFF)
                            + ((p0[1] >> 16) & 0xFF)
                            + ((p1[0] >> 16) & 0xFF)
                            + ((p1[1] >> 16) & 0xFF);
                        dp[0] = ((b + 2) >> 2) as u8;
                        dp[1] = ((g + 2) >> 2) as u8;
                        dp[2] = ((r + 2) >> 2) as u8;
                    }
                }
            } else {
                for (ox, dp) in dst_px.iter_mut().enumerate() {
                    let sx = ox * sc;
                    let (mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32);
                    for dy in 0..sc {
                        let row = &frame.shadow[(sy + dy) * fw + sx..(sy + dy) * fw + sx + sc];
                        for &px in row {
                            let (pr, pg, pb) = unpack_shadow_rgb(px, is_bgrx);
                            sr += u32::from(pr);
                            sg += u32::from(pg);
                            sb += u32::from(pb);
                        }
                    }
                    dp[0] = ((sb + half) / area) as u8;
                    dp[1] = ((sg + half) / area) as u8;
                    dp[2] = ((sr + half) / area) as u8;
                }
            }
        } else {
            for (ox, dp) in dst_px.iter_mut().enumerate() {
                let sx = ox * sc;
                let (mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32);
                for dy in 0..sc {
                    for dx in 0..sc {
                        let (pr, pg, pb) = sample_shadow_with_cursor(frame, sx + dx, sy + dy);
                        sr += u32::from(pr);
                        sg += u32::from(pg);
                        sb += u32::from(pb);
                    }
                }
                dp[0] = ((sb + half) / area) as u8;
                dp[1] = ((sg + half) / area) as u8;
                dp[2] = ((sr + half) / area) as u8;
            }
        }
    }
    true
}

/// Computes the FNV-1a content hash over `rect` in `frame`, mixing in cursor overlap when visible.
pub fn tile_hash_shadow(frame: &ShadowFrameView<'_>, rect: PixelRect) -> u64 {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let Some(expected) = w.checked_mul(h) else {
        return 0;
    };
    if frame.shadow.len() != expected {
        return 0;
    }
    let x0 = (rect.x as usize).min(w);
    let y0 = (rect.y as usize).min(h);
    let x1 = (rect.x as usize).saturating_add(rect.w as usize).min(w);
    let y1 = (rect.y as usize).saturating_add(rect.h as usize).min(h);
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for y in y0..y1 {
        let row = &frame.shadow[y * w + x0..y * w + x1];
        for &px in row {
            hash ^= u64::from(px);
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    }
    if frame.cursor.drawn {
        let cx = frame.cursor.x as usize;
        let cy = frame.cursor.y as usize;
        if cx < x1 && cx + FB_CURSOR_W > x0 && cy < y1 && cy + FB_CURSOR_H > y0 {
            hash ^= ((cx as u64) << 32) | (cy as u64) | 0xA5A5_0000_0000_0000;
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    }
    hash
}

#[inline]
fn pack_rfb_pixel(r: u8, g: u8, b: u8, fmt: RfbPixelFormat) -> u32 {
    let rv = ((u32::from(r) * u32::from(fmt.r_max) + 127) / 255) << (fmt.r_shift & 31);
    let gv = ((u32::from(g) * u32::from(fmt.g_max) + 127) / 255) << (fmt.g_shift & 31);
    let bv = ((u32::from(b) * u32::from(fmt.b_max) + 127) / 255) << (fmt.b_shift & 31);
    rv | gv | bv
}

/// Appends RFB raw pixel bytes for `rect` in `frame` encoded in `fmt` directly into `out`.
pub fn encode_rect_rfb_into(
    frame: &ShadowFrameView<'_>,
    rect: PixelRect,
    fmt: RfbPixelFormat,
    out: &mut Vec<u8>,
) {
    let fw = frame.width as usize;
    let fh = frame.height as usize;
    let Some(expected) = fw.checked_mul(fh) else {
        return;
    };
    if frame.shadow.len() != expected {
        return;
    }
    let x0 = (rect.x as usize).min(fw);
    let y0 = (rect.y as usize).min(fh);
    let x1 = (rect.x as usize).saturating_add(rect.w as usize).min(fw);
    let y1 = (rect.y as usize).saturating_add(rect.h as usize).min(fh);
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let rect_w = x1 - x0;
    let rect_h = y1 - y0;
    let bpp_bytes = fmt.bytes_per_pixel();
    let total_bytes = rect_w * rect_h * bpp_bytes;
    let old_len = out.len();
    out.resize(old_len + total_bytes, 0);

    let cx = frame.cursor.x as usize;
    let cy = frame.cursor.y as usize;
    let cursor_in_x = frame.cursor.drawn && cx < x1 && cx + FB_CURSOR_W > x0;

    if fmt.is_fast_bgrx32() {
        let (dst_chunks, _) = out[old_len..].as_chunks_mut::<4>();
        for row_i in 0..rect_h {
            let py = y0 + row_i;
            let dst_row = &mut dst_chunks[row_i * rect_w..(row_i + 1) * rect_w];
            let src_row = &frame.shadow[py * fw + x0..py * fw + x1];
            if frame.is_bgrx {
                for (&px, dst) in src_row.iter().zip(dst_row.iter_mut()) {
                    *dst = (px & 0x00FF_FFFF).to_le_bytes();
                }
            } else {
                for (&px, dst) in src_row.iter().zip(dst_row.iter_mut()) {
                    *dst = [
                        ((px >> 16) & 0xFF) as u8,
                        ((px >> 8) & 0xFF) as u8,
                        (px & 0xFF) as u8,
                        0,
                    ];
                }
            }
            if cursor_in_x && py >= cy && py < cy + FB_CURSOR_H {
                let ry = py - cy;
                let rx_start = x0.saturating_sub(cx);
                let rx_end = (x1 - cx).min(FB_CURSOR_W);
                for rx in rx_start..rx_end {
                    let m = FB_CURSOR_MASK[ry][rx];
                    if m == 1 {
                        dst_row[cx + rx - x0] = [20, 12, 8, 0];
                    } else if m == 2 {
                        dst_row[cx + rx - x0] = [252, 250, 248, 0];
                    }
                }
            }
        }
        return;
    }

    let cursor_black = pack_rfb_pixel(8, 12, 20, fmt);
    let cursor_white = pack_rfb_pixel(248, 250, 252, fmt);
    let dst = &mut out[old_len..];
    for row_i in 0..rect_h {
        let py = y0 + row_i;
        let src_row = &frame.shadow[py * fw + x0..py * fw + x1];
        let row_dst = &mut dst[row_i * rect_w * bpp_bytes..(row_i + 1) * rect_w * bpp_bytes];
        match fmt.bpp {
            32 => {
                let (chunks, _) = row_dst.as_chunks_mut::<4>();
                for (&px, slot) in src_row.iter().zip(chunks.iter_mut()) {
                    let (r, g, b) = unpack_shadow_rgb(px, frame.is_bgrx);
                    let val = pack_rfb_pixel(r, g, b, fmt);
                    *slot = if fmt.big_endian {
                        val.to_be_bytes()
                    } else {
                        val.to_le_bytes()
                    };
                }
                if cursor_in_x && py >= cy && py < cy + FB_CURSOR_H {
                    let ry = py - cy;
                    let rx_start = x0.saturating_sub(cx);
                    let rx_end = (x1 - cx).min(FB_CURSOR_W);
                    for rx in rx_start..rx_end {
                        let m = FB_CURSOR_MASK[ry][rx];
                        if m != 0 {
                            let val = if m == 1 { cursor_black } else { cursor_white };
                            chunks[cx + rx - x0] = if fmt.big_endian {
                                val.to_be_bytes()
                            } else {
                                val.to_le_bytes()
                            };
                        }
                    }
                }
            }
            16 => {
                let (chunks, _) = row_dst.as_chunks_mut::<2>();
                for (&px, slot) in src_row.iter().zip(chunks.iter_mut()) {
                    let (r, g, b) = unpack_shadow_rgb(px, frame.is_bgrx);
                    let val = pack_rfb_pixel(r, g, b, fmt) as u16;
                    *slot = if fmt.big_endian {
                        val.to_be_bytes()
                    } else {
                        val.to_le_bytes()
                    };
                }
                if cursor_in_x && py >= cy && py < cy + FB_CURSOR_H {
                    let ry = py - cy;
                    let rx_start = x0.saturating_sub(cx);
                    let rx_end = (x1 - cx).min(FB_CURSOR_W);
                    for rx in rx_start..rx_end {
                        let m = FB_CURSOR_MASK[ry][rx];
                        if m != 0 {
                            let val = (if m == 1 { cursor_black } else { cursor_white }) as u16;
                            chunks[cx + rx - x0] = if fmt.big_endian {
                                val.to_be_bytes()
                            } else {
                                val.to_le_bytes()
                            };
                        }
                    }
                }
            }
            _ => {
                for (&px, slot) in src_row.iter().zip(row_dst.iter_mut()) {
                    let (r, g, b) = unpack_shadow_rgb(px, frame.is_bgrx);
                    *slot = pack_rfb_pixel(r, g, b, fmt) as u8;
                }
                if cursor_in_x && py >= cy && py < cy + FB_CURSOR_H {
                    let ry = py - cy;
                    let rx_start = x0.saturating_sub(cx);
                    let rx_end = (x1 - cx).min(FB_CURSOR_W);
                    for rx in rx_start..rx_end {
                        let m = FB_CURSOR_MASK[ry][rx];
                        if m != 0 {
                            row_dst[cx + rx - x0] =
                                (if m == 1 { cursor_black } else { cursor_white }) as u8;
                        }
                    }
                }
            }
        }
    }
}

/// Decoded RFB 3.8 client-to-server message in the `Running` state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RfbClientMsg {
    /// `SetPixelFormat` carrying `Some(fmt)` when true-color 8/16/32bpp, or `None` when ignored.
    SetPixelFormat(Option<RfbPixelFormat>),
    /// `SetEncodings` skipped cleanly.
    SetEncodings,
    /// `FramebufferUpdateRequest`.
    FramebufferUpdateRequest {
        /// Incremental update flag.
        incremental: bool,
        /// Requested rectangle X.
        x: u16,
        /// Requested rectangle Y.
        y: u16,
        /// Requested rectangle width.
        w: u16,
        /// Requested rectangle height.
        h: u16,
    },
    /// `KeyEvent`.
    KeyEvent {
        /// True on key press, false on release.
        down: bool,
        /// X11 keysym value.
        keysym: u32,
    },
    /// `PointerEvent`.
    PointerEvent {
        /// Pointer button bitmask.
        mask: u8,
        /// Pointer X coordinate.
        x: u16,
        /// Pointer Y coordinate.
        y: u16,
    },
    /// `ClientCutText` skipped cleanly.
    ClientCutText,
}

/// Parse outcome returned by [`parse_rfb_running_msg`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RfbParseStatus {
    /// Incomplete frame; wait for additional bytes.
    NeedMore,
    /// Protocol violation; caller must disconnect.
    ProtocolError,
    /// Decoded message plus exact byte length to advance the RX cursor.
    Message {
        /// Decoded client message.
        msg: RfbClientMsg,
        /// Exact wire bytes consumed.
        consumed: usize,
    },
}

/// Parses one RFB 3.8 client message from `buf` without mutating or allocating.
pub fn parse_rfb_running_msg(buf: &[u8]) -> RfbParseStatus {
    if buf.is_empty() {
        return RfbParseStatus::NeedMore;
    }
    match buf[0] {
        0 => {
            if buf.len() < 20 {
                return RfbParseStatus::NeedMore;
            }
            let bpp = buf[4];
            let big_endian = buf[6] != 0;
            let true_color = buf[7] != 0;
            let fmt = if true_color && matches!(bpp, 8 | 16 | 32) {
                Some(RfbPixelFormat {
                    bpp,
                    big_endian,
                    r_max: u16::from_be_bytes([buf[8], buf[9]]).max(1),
                    g_max: u16::from_be_bytes([buf[10], buf[11]]).max(1),
                    b_max: u16::from_be_bytes([buf[12], buf[13]]).max(1),
                    r_shift: buf[14],
                    g_shift: buf[15],
                    b_shift: buf[16],
                })
            } else {
                None
            };
            RfbParseStatus::Message {
                msg: RfbClientMsg::SetPixelFormat(fmt),
                consumed: 20,
            }
        }
        2 => {
            if buf.len() < 4 {
                return RfbParseStatus::NeedMore;
            }
            let n = usize::from(u16::from_be_bytes([buf[2], buf[3]]));
            let need = 4 + n * 4;
            if buf.len() < need {
                return RfbParseStatus::NeedMore;
            }
            RfbParseStatus::Message {
                msg: RfbClientMsg::SetEncodings,
                consumed: need,
            }
        }
        3 => {
            if buf.len() < 10 {
                return RfbParseStatus::NeedMore;
            }
            RfbParseStatus::Message {
                msg: RfbClientMsg::FramebufferUpdateRequest {
                    incremental: buf[1] != 0,
                    x: u16::from_be_bytes([buf[2], buf[3]]),
                    y: u16::from_be_bytes([buf[4], buf[5]]),
                    w: u16::from_be_bytes([buf[6], buf[7]]),
                    h: u16::from_be_bytes([buf[8], buf[9]]),
                },
                consumed: 10,
            }
        }
        4 => {
            if buf.len() < 8 {
                return RfbParseStatus::NeedMore;
            }
            RfbParseStatus::Message {
                msg: RfbClientMsg::KeyEvent {
                    down: buf[1] != 0,
                    keysym: u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]),
                },
                consumed: 8,
            }
        }
        5 => {
            if buf.len() < 6 {
                return RfbParseStatus::NeedMore;
            }
            RfbParseStatus::Message {
                msg: RfbClientMsg::PointerEvent {
                    mask: buf[1],
                    x: u16::from_be_bytes([buf[2], buf[3]]),
                    y: u16::from_be_bytes([buf[4], buf[5]]),
                },
                consumed: 6,
            }
        }
        6 => {
            if buf.len() < 8 {
                return RfbParseStatus::NeedMore;
            }
            let len = u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
            if len > 65536 {
                return RfbParseStatus::ProtocolError;
            }
            let need = 8 + len;
            if buf.len() < need {
                return RfbParseStatus::NeedMore;
            }
            RfbParseStatus::Message {
                msg: RfbClientMsg::ClientCutText,
                consumed: need,
            }
        }
        _ => RfbParseStatus::ProtocolError,
    }
}

/// Appends an RFB 3.8 `ServerInit` message advertising 32bpp LE BGRX into `tx_buf`.
pub fn write_rfb_server_init(tx_buf: &mut Vec<u8>, width: u32, height: u32, desktop_name: &[u8]) {
    let w16 = width.max(64) as u16;
    let h16 = height.max(64) as u16;
    tx_buf.reserve(24 + desktop_name.len());
    tx_buf.extend_from_slice(&w16.to_be_bytes());
    tx_buf.extend_from_slice(&h16.to_be_bytes());
    tx_buf.push(32);
    tx_buf.push(24);
    tx_buf.push(0);
    tx_buf.push(1);
    tx_buf.extend_from_slice(&255u16.to_be_bytes());
    tx_buf.extend_from_slice(&255u16.to_be_bytes());
    tx_buf.extend_from_slice(&255u16.to_be_bytes());
    tx_buf.push(16);
    tx_buf.push(8);
    tx_buf.push(0);
    tx_buf.extend_from_slice(&[0u8; 3]);
    tx_buf.extend_from_slice(&(desktop_name.len() as u32).to_be_bytes());
    tx_buf.extend_from_slice(desktop_name);
}

/// Appends the 4-byte RFB `FramebufferUpdate` header into `tx_buf`.
#[inline]
pub fn write_rfb_fbu_header(tx_buf: &mut Vec<u8>, rect_count: u16) {
    let [hi, lo] = rect_count.to_be_bytes();
    tx_buf.extend_from_slice(&[0u8, 0u8, hi, lo]);
}

/// Appends a 12-byte RFB Raw-encoding rectangle header into `tx_buf`.
#[inline]
pub fn write_rfb_raw_rect_header(tx_buf: &mut Vec<u8>, x: u16, y: u16, w: u16, h: u16) {
    let mut hdr = [0u8; 12];
    hdr[0..2].copy_from_slice(&x.to_be_bytes());
    hdr[2..4].copy_from_slice(&y.to_be_bytes());
    hdr[4..6].copy_from_slice(&w.to_be_bytes());
    hdr[6..8].copy_from_slice(&h.to_be_bytes());
    tx_buf.extend_from_slice(&hdr);
}

#[inline]
fn find_quoted_key_value_tail<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    let hb = body.as_bytes();
    let kb = key.as_bytes();
    let needle_len = kb.len() + 2;
    if hb.len() < needle_len {
        return None;
    }
    let last = hb.len() - needle_len;
    let mut i = 0usize;
    while i <= last {
        if hb[i] == b'"' && hb[i + needle_len - 1] == b'"' && &hb[i + 1..i + 1 + kb.len()] == kb {
            let tail = &body[i + needle_len..];
            let colon = tail.find(':')?;
            return Some(tail[colon + 1..].trim_start());
        }
        i += 1;
    }
    None
}

/// Extracts a JSON string value for `key` from `body`, returning `Cow::Borrowed` with zero
/// heap allocation whenever the string contains no backslash escapes.
pub fn kvm_json_str_cow<'a>(body: &'a str, key: &str) -> Option<Cow<'a, str>> {
    let rest = find_quoted_key_value_tail(body, key)?;
    let inner = rest.strip_prefix('"')?;
    let bytes = inner.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' {
            return Some(Cow::Borrowed(&inner[..i]));
        }
        if b == b'\\' {
            let mut out = String::with_capacity(inner.len());
            out.push_str(&inner[..i]);
            let mut esc = true;
            for ch in inner[i + 1..].chars() {
                if esc {
                    out.push(match ch {
                        'n' => '\n',
                        'r' => '\r',
                        't' => '\t',
                        other => other,
                    });
                    esc = false;
                } else if ch == '\\' {
                    esc = true;
                } else if ch == '"' {
                    return Some(Cow::Owned(out));
                } else {
                    out.push(ch);
                }
            }
            return None;
        }
    }
    None
}

/// Extracts a signed integer JSON field for `key` from `body` without heap allocation.
pub fn kvm_json_int(body: &str, key: &str) -> Option<i64> {
    let rest = find_quoted_key_value_tail(body, key)?;
    let bytes = rest.as_bytes();
    let mut end = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if (i == 0 && b == b'-') || b.is_ascii_digit() {
            end = i + 1;
        } else {
            break;
        }
    }
    if end == 0 {
        None
    } else {
        rest[..end].parse::<i64>().ok()
    }
}

/// Extracts a boolean JSON field for `key` from `body` without heap allocation.
pub fn kvm_json_bool(body: &str, key: &str) -> bool {
    find_quoted_key_value_tail(body, key).is_some_and(|tail| tail.starts_with("true"))
}

/// Parses the `?scale=` query parameter (`1`, `4`, or default `2`) without allocating.
pub fn kvm_scale_param(path: &str) -> u32 {
    if let Some((_, query)) = path.split_once('?') {
        for pair in query.split('&') {
            if let Some((k, v)) = pair.split_once('=')
                && k == "scale"
            {
                return match v {
                    "1" => 1,
                    "4" => 4,
                    _ => 2,
                };
            }
        }
    }
    2
}

/// `CRNW` v1 request packet magic bytes.
pub const CRNW_MAGIC: [u8; 4] = *b"CRNW";
/// `CRNF` v1 frame response magic bytes.
pub const CRNF_MAGIC: [u8; 4] = *b"CRNF";
/// Remote window protocol version (`1`).
pub const CRNW_PROTO_VERSION: u8 = 1;
/// `BGRA8` wire pixel format identifier.
pub const CRNF_FMT_BGRA8: u8 = 1;
/// `RGBA8` wire pixel format identifier.
pub const CRNF_FMT_RGBA8: u8 = 2;
/// Maximum accepted remote window frame width.
pub const CRNW_MAX_WIDTH: u32 = 1920;
/// Maximum accepted remote window frame height.
pub const CRNW_MAX_HEIGHT: u32 = 1080;

/// Encodes a 16-byte `CRNW` v1 control/input packet on the stack.
#[inline]
pub fn encode_crnw_packet(kind: u8, flags: u16, a: i32, b: i32) -> [u8; 16] {
    let mut pkt = [0u8; 16];
    pkt[0..4].copy_from_slice(&CRNW_MAGIC);
    pkt[4] = CRNW_PROTO_VERSION;
    pkt[5] = kind;
    pkt[6..8].copy_from_slice(&flags.to_le_bytes());
    pkt[8..12].copy_from_slice(&a.to_le_bytes());
    pkt[12..16].copy_from_slice(&b.to_le_bytes());
    pkt
}

/// Validated `CRNF` v1 frame header parsed from 20 wire bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnfHeader {
    /// True when the wire pixels are `BGRA8` and need R/B swap to `RGBA8`.
    pub is_bgra: bool,
    /// Frame width in pixels (`1..=1920`).
    pub width: u32,
    /// Frame height in pixels (`1..=1080`).
    pub height: u32,
    /// Monotonic server frame sequence number.
    pub seq: u32,
    /// Exact expected byte length (`width * height * 4`).
    pub payload_bytes: usize,
}

/// Validation failure returned by [`parse_crnf_header`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrnfHeaderError {
    /// Bad magic bytes or unsupported protocol version.
    InvalidHeader,
    /// Unknown pixel format byte.
    UnsupportedFormat(u8),
    /// Frame dimensions zero, exceeding `1920x1080`, or overflowing.
    DimensionsOutOfRange {
        /// Wire width.
        width: u32,
        /// Wire height.
        height: u32,
    },
}

/// Validates a 20-byte `CRNF` v1 header fail-closed with zero allocations.
pub fn parse_crnf_header(hdr: &[u8; 20]) -> Result<CrnfHeader, CrnfHeaderError> {
    if hdr[0..4] != CRNF_MAGIC || hdr[4] != CRNW_PROTO_VERSION {
        return Err(CrnfHeaderError::InvalidHeader);
    }
    let is_bgra = match hdr[5] {
        CRNF_FMT_BGRA8 => true,
        CRNF_FMT_RGBA8 => false,
        other => return Err(CrnfHeaderError::UnsupportedFormat(other)),
    };
    let width = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    let height = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
    let seq = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4));
    if width == 0 || width > CRNW_MAX_WIDTH || height == 0 || height > CRNW_MAX_HEIGHT {
        return Err(CrnfHeaderError::DimensionsOutOfRange { width, height });
    }
    let Some(payload_bytes) = expected else {
        return Err(CrnfHeaderError::DimensionsOutOfRange { width, height });
    };
    Ok(CrnfHeader {
        is_bgra,
        width,
        height,
        seq,
        payload_bytes,
    })
}

/// Swaps B and R channels in-place across a packed 4-byte-per-pixel buffer.
#[inline]
pub fn bgra_to_rgba_in_place(pixels: &mut [u8]) {
    let (chunks, _) = pixels.as_chunks_mut::<4>();
    for px in chunks {
        px.swap(0, 2);
    }
}

#[inline]
fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

#[inline]
fn push_hex_u8(out: &mut String, v: u8) {
    let buf = [HEX_LOWER[(v >> 4) as usize], HEX_LOWER[(v & 0x0F) as usize]];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u64_fixed16(out: &mut String, v: u64) {
    let mut buf = [0u8; 18];
    buf[0] = b'0';
    buf[1] = b'x';
    for i in 0..16 {
        let shift = (15 - i) * 4;
        buf[2 + i] = HEX_LOWER[((v >> shift) & 0xF) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u64_compact(out: &mut String, v: u64) {
    out.push_str("0x");
    if v == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut i = 16usize;
    let mut rem = v;
    while rem > 0 {
        i -= 1;
        buf[i] = HEX_LOWER[(rem & 0xF) as usize];
        rem >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_ipv4(out: &mut String, ip: [u8; 4]) {
    push_u64_dec(out, u64::from(ip[0]));
    out.push('.');
    push_u64_dec(out, u64::from(ip[1]));
    out.push('.');
    push_u64_dec(out, u64::from(ip[2]));
    out.push('.');
    push_u64_dec(out, u64::from(ip[3]));
}

#[inline]
fn push_rgba_array(out: &mut String, px: [u8; 4]) {
    out.push('[');
    push_u64_dec(out, u64::from(px[0]));
    out.push(',');
    push_u64_dec(out, u64::from(px[1]));
    out.push(',');
    push_u64_dec(out, u64::from(px[2]));
    out.push(',');
    push_u64_dec(out, u64::from(px[3]));
    out.push(']');
}

#[inline]
fn push_opt_u64(out: &mut String, val: Option<u64>) {
    match val {
        Some(n) => push_u64_dec(out, n),
        None => out.push_str("null"),
    }
}

/// Snapshot of fields emitted by `remote_window::pull`.
#[derive(Clone, Copy, Debug)]
pub struct RemoteWindowPullView {
    /// Pulled frame width in pixels.
    pub width: u32,
    /// Pulled frame height in pixels.
    pub height: u32,
    /// Server sequence number.
    pub seq: u32,
    /// Total frames pulled in this session.
    pub frames: u64,
    /// Whether the frame was published to `live_window`.
    pub presented: bool,
    /// Pull duration in microseconds.
    pub pull_us: u64,
    /// Frame buffer length in bytes.
    pub buffer_bytes: usize,
    /// Top-left corner RGBA pixel sample.
    pub corner: [u8; 4],
    /// Center RGBA pixel sample.
    pub center: [u8; 4],
    /// FNV-1a 64-bit frame checksum.
    pub fnv1a64: u64,
}

/// Streams the `remote_window::pull` JSON response + trailing newline directly into `out`.
pub fn write_remote_window_pull_json(out: &mut String, v: &RemoteWindowPullView) {
    out.reserve(256);
    out.push_str("{\"ok\":true,\"connected\":true,\"width\":");
    push_u64_dec(out, u64::from(v.width));
    out.push_str(",\"height\":");
    push_u64_dec(out, u64::from(v.height));
    out.push_str(",\"seq\":");
    push_u64_dec(out, u64::from(v.seq));
    out.push_str(",\"frames\":");
    push_u64_dec(out, v.frames);
    out.push_str(",\"presented\":");
    push_bool(out, v.presented);
    out.push_str(",\"pull_us\":");
    push_u64_dec(out, v.pull_us);
    out.push_str(",\"buffer_bytes\":");
    push_u64_dec(out, v.buffer_bytes as u64);
    out.push_str(",\"corner\":");
    push_rgba_array(out, v.corner);
    out.push_str(",\"center\":");
    push_rgba_array(out, v.center);
    out.push_str(",\"fnv1a64\":\"");
    push_hex_u64_fixed16(out, v.fnv1a64);
    out.push_str("\"}\n");
}

/// Streams the `remote_window::send_input` JSON response + trailing newline directly into `out`.
pub fn write_remote_window_input_json(
    out: &mut String,
    kind: u8,
    flags: u16,
    a: i32,
    b: i32,
    events_sent: u64,
) {
    out.reserve(112);
    out.push_str("{\"ok\":true,\"kind\":");
    push_u64_dec(out, u64::from(kind));
    out.push_str(",\"flags\":");
    push_u64_dec(out, u64::from(flags));
    out.push_str(",\"a\":");
    push_i32_dec(out, a);
    out.push_str(",\"b\":");
    push_i32_dec(out, b);
    out.push_str(",\"events_sent\":");
    push_u64_dec(out, events_sent);
    out.push_str("}\n");
}

/// Active remote window session status fields.
#[derive(Clone, Copy, Debug)]
pub struct RemoteWindowStatusView {
    /// Connected peer IPv4 address.
    pub ip: [u8; 4],
    /// Connected peer TCP port.
    pub port: u16,
    /// Placement X coordinate on screen.
    pub dst_x: u32,
    /// Placement Y coordinate on screen.
    pub dst_y: u32,
    /// Latest frame width.
    pub width: u32,
    /// Latest frame height.
    pub height: u32,
    /// Latest frame sequence number.
    pub seq: u32,
    /// Total frames received.
    pub frames: u64,
    /// Total input events sent.
    pub events_sent: u64,
    /// Last pull duration in microseconds.
    pub last_pull_us: u64,
    /// Current frame buffer bytes.
    pub buffer_bytes: usize,
}

/// Streams `remote_window::status_json` + trailing newline directly into `out`.
pub fn write_remote_window_status_json(out: &mut String, active: Option<&RemoteWindowStatusView>) {
    let Some(s) = active else {
        out.push_str(
            "{\"ok\":true,\"connected\":false,\"host\":\"\",\"port\":0,\"width\":0,\"height\":0,\"seq\":0,\"frames\":0,\"events_sent\":0,\"last_pull_us\":0,\"buffer_bytes\":0}\n",
        );
        return;
    };
    out.reserve(224);
    out.push_str("{\"ok\":true,\"connected\":true,\"host\":\"");
    push_ipv4(out, s.ip);
    out.push_str("\",\"port\":");
    push_u64_dec(out, u64::from(s.port));
    out.push_str(",\"x\":");
    push_u64_dec(out, u64::from(s.dst_x));
    out.push_str(",\"y\":");
    push_u64_dec(out, u64::from(s.dst_y));
    out.push_str(",\"width\":");
    push_u64_dec(out, u64::from(s.width));
    out.push_str(",\"height\":");
    push_u64_dec(out, u64::from(s.height));
    out.push_str(",\"seq\":");
    push_u64_dec(out, u64::from(s.seq));
    out.push_str(",\"frames\":");
    push_u64_dec(out, s.frames);
    out.push_str(",\"events_sent\":");
    push_u64_dec(out, s.events_sent);
    out.push_str(",\"last_pull_us\":");
    push_u64_dec(out, s.last_pull_us);
    out.push_str(",\"buffer_bytes\":");
    push_u64_dec(out, s.buffer_bytes as u64);
    out.push_str("}\n");
}

/// Snapshot of fields emitted by `virtio_gpu::run_probe`.
#[derive(Clone, Copy, Debug)]
pub struct VirtioGpuProbeView {
    /// PCI bus number.
    pub bus: u8,
    /// PCI device number.
    pub dev: u8,
    /// PCI function number.
    pub func: u8,
    /// Reported scanout display width.
    pub display_w: u32,
    /// Reported scanout display height.
    pub display_h: u32,
    /// Active `controlq` ring size.
    pub qsize: u16,
    /// Active 2D resource ID.
    pub resource_id: u32,
    /// 2D present duration in microseconds.
    pub present_us: u64,
    /// Total completed scanout flushes.
    pub flushes: u64,
}

/// Streams the `virtio_gpu::run_probe` JSON response + trailing newline directly into `out`.
pub fn write_virtio_gpu_probe_json(out: &mut String, v: &VirtioGpuProbeView) {
    out.reserve(160);
    out.push_str("{\"ok\":true,\"pci\":\"");
    push_hex_u8(out, v.bus);
    out.push(':');
    push_hex_u8(out, v.dev);
    out.push('.');
    push_u64_dec(out, u64::from(v.func));
    out.push_str("\",\"display_w\":");
    push_u64_dec(out, u64::from(v.display_w));
    out.push_str(",\"display_h\":");
    push_u64_dec(out, u64::from(v.display_h));
    out.push_str(",\"qsize\":");
    push_u64_dec(out, u64::from(v.qsize));
    out.push_str(",\"resource_id\":");
    push_u64_dec(out, u64::from(v.resource_id));
    out.push_str(",\"present_us\":");
    push_u64_dec(out, v.present_us);
    out.push_str(",\"flushes\":");
    push_u64_dec(out, v.flushes);
    out.push_str("}\n");
}

/// Formats `"/{vol_name}{rel_path}"` directly into `out` without `format!` overhead.
pub fn join_volume_path_into(vol_name: &str, rel_path: &str, out: &mut String) {
    out.clear();
    out.reserve(1 + vol_name.len() + rel_path.len());
    out.push('/');
    out.push_str(vol_name);
    out.push_str(rel_path);
}

/// Returns the leading volume component from a canonical claim path (`"/vol0/..."` -> `Some("vol0")`).
#[inline]
pub fn claim_path_volume(path: &str) -> Option<&str> {
    let rest = path.strip_prefix('/')?;
    let vol = rest.split('/').next()?;
    (!vol.is_empty()).then_some(vol)
}

/// Builds a `file-claim-v1` RPC payload (`path || parts`) in one pre-sized allocation.
pub fn build_claim_payload(path: &str, parts: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(path.len() + parts.len());
    payload.extend_from_slice(path.as_bytes());
    payload.extend_from_slice(parts);
    payload
}

/// Borrowed snapshot of all fields emitted by `cpu_topology_policy::status_json`.
#[derive(Clone, Copy, Debug)]
pub struct CpuTopologyKernelStatusView<'a> {
    /// CPUID brand string.
    pub brand: &'a str,
    /// Whether AVX2 is supported.
    pub avx2: bool,
    /// Whether FMA is supported.
    pub fma: bool,
    /// Total physical cores detected.
    pub phys_cores: usize,
    /// Currently unreserved physical cores.
    pub unreserved_cores: usize,
    /// Bitmask of reserved dedicated core slots.
    pub reserved_mask: u64,
    /// Live CPU die temperature in °C when available.
    pub cpu_c: Option<u8>,
    /// Live CPU frequency in MHz.
    pub cpu_mhz: u32,
    /// Live CPU package power in watts when available.
    pub cpu_w: Option<u32>,
    /// Live CPU fan duty when available.
    pub fan_duty: Option<u8>,
    /// Active CPU topology policy.
    pub policy: CpuTopologyPolicy,
    /// Derived acoustic envelope for `policy`.
    pub envelope: AcousticEnvelope,
    /// Live LLM SIMD worker core plan.
    pub llm_plan: Option<PlacementPlan>,
    /// Live realtime VR/audio core plan.
    pub vr_plan: Option<PlacementPlan>,
    /// Live background build/pack core plan.
    pub bg_plan: Option<PlacementPlan>,
    /// Completed selftest execution count.
    pub selftest_runs: u64,
    /// Most recent selftest report if any.
    pub last_report: Option<CpuTopologySelftestReport>,
}

/// Streams `cpu_topology_policy::status_json` + trailing newline directly into `out`, using
/// `PlacementPlan::write_json_array_into` and `CpuTopologySelftestReport::write_json_into` with
/// zero `serde_json::Value` DOM allocation.
pub fn write_cpu_topology_kernel_status_json(
    out: &mut String,
    report_scratch: &mut String,
    v: &CpuTopologyKernelStatusView<'_>,
) {
    out.reserve(960 + v.brand.len());
    out.push_str("{\"ok\":true,\"version\":");
    push_u64_dec(out, u64::from(CPU_TOPOLOGY_POLICY_VERSION));
    out.push_str(",\"host\":{\"brand\":\"");
    push_json_escape_strict(out, v.brand);
    out.push_str("\",\"avx2\":");
    push_bool(out, v.avx2);
    out.push_str(",\"fma\":");
    push_bool(out, v.fma);
    out.push_str(",\"phys_cores\":");
    push_u64_dec(out, v.phys_cores as u64);
    out.push_str(",\"unreserved_cores\":");
    push_u64_dec(out, v.unreserved_cores as u64);
    out.push_str(",\"reserved_mask\":\"");
    push_hex_u64_compact(out, v.reserved_mask);
    out.push_str("\",\"cpu_c\":");
    push_opt_u64(out, v.cpu_c.map(u64::from));
    out.push_str(",\"cpu_mhz\":");
    push_u64_dec(out, u64::from(v.cpu_mhz));
    out.push_str(",\"cpu_w\":");
    push_opt_u64(out, v.cpu_w.map(u64::from));
    out.push_str(",\"fan_duty\":");
    push_opt_u64(out, v.fan_duty.map(u64::from));
    out.push_str("},\"policy\":{\"acoustic_mode\":\"");
    out.push_str(v.policy.acoustic_mode.as_str());
    out.push_str("\",\"min_interactive_reserve\":");
    push_u64_dec(out, u64::from(v.policy.min_interactive_reserve));
    out.push_str(",\"burst_dwell_ms\":");
    push_u64_dec(out, u64::from(v.policy.burst_dwell_ms));
    out.push_str(",\"max_fan_pct_quiet\":");
    push_u64_dec(out, u64::from(v.policy.max_fan_pct_quiet));
    out.push_str(",\"critical_c\":");
    push_u64_dec(out, u64::from(v.policy.critical_c));
    out.push_str(",\"smt_for_simd\":");
    push_bool(out, v.policy.smt_for_simd);
    out.push_str("},\"acoustic_envelope\":{\"package_ppt_watts\":");
    push_u64_dec(out, u64::from(v.envelope.package_ppt_watts));
    out.push_str(",\"target_temp_c\":");
    push_u64_dec(out, u64::from(v.envelope.target_temp_c));
    out.push_str(",\"quiet_floor_fan_pct\":");
    push_u64_dec(out, u64::from(v.envelope.quiet_floor_fan_pct));
    out.push_str(",\"max_fan_pct\":");
    push_u64_dec(out, u64::from(v.envelope.max_fan_pct));
    out.push_str(",\"emergency_bypass_c\":");
    push_u64_dec(out, u64::from(v.envelope.emergency_bypass_c));
    out.push_str(",\"max_ramp_up_pct_per_sec\":");
    push_u64_dec(out, u64::from(v.envelope.max_ramp_up_pct_per_sec));
    out.push_str(",\"max_ramp_down_pct_per_sec\":");
    push_u64_dec(out, u64::from(v.envelope.max_ramp_down_pct_per_sec));
    out.push_str(",\"prefer_deep_cc6_coalescing\":");
    push_bool(out, v.envelope.prefer_deep_cc6_coalescing);
    out.push_str("},\"live_plans\":{\"llm_simd_workers\":");
    match &v.llm_plan {
        Some(plan) => plan.write_json_array_into(out),
        None => out.push_str("[]"),
    }
    out.push_str(",\"realtime_vr_audio\":");
    match &v.vr_plan {
        Some(plan) => plan.write_json_array_into(out),
        None => out.push_str("[]"),
    }
    out.push_str(",\"background_build_or_pack\":");
    match &v.bg_plan {
        Some(plan) => plan.write_json_array_into(out),
        None => out.push_str("[]"),
    }
    out.push_str("},\"selftest\":{\"runs\":");
    push_u64_dec(out, v.selftest_runs);
    out.push_str(",\"last\":");
    match &v.last_report {
        Some(report) => {
            report.write_json_into(report_scratch);
            out.push_str(report_scratch);
        }
        None => out.push_str("null"),
    }
    out.push_str("}}\n");
}

/// Streams `cpu_topology_policy::selftest_json` + trailing newline directly into `out`.
pub fn write_cpu_topology_kernel_selftest_json(
    out: &mut String,
    report_scratch: &mut String,
    runs: u64,
    report: &CpuTopologySelftestReport,
) {
    report.write_json_into(report_scratch);
    out.reserve(96 + report_scratch.len());
    out.push_str("{\"ok\":true,\"version\":");
    push_u64_dec(out, u64::from(CPU_TOPOLOGY_POLICY_VERSION));
    out.push_str(",\"selftest_runs\":");
    push_u64_dec(out, runs);
    out.push_str(",\"report\":");
    out.push_str(report_scratch);
    out.push_str("}\n");
}

/// Snapshot of all fields emitted by `memory_pressure_policy::status_json`.
#[derive(Clone, Copy, Debug)]
pub struct MemoryPressureKernelStatusView {
    /// Current RAM watermark snapshot.
    pub snapshot: MemorySnapshot,
    /// Model arena used MiB.
    pub model_arena_used_mib: u32,
    /// Guest RAM used MiB.
    pub guest_ram_used_mib: u32,
    /// Current pressure hysteresis state.
    pub pressure: PressureState,
    /// Latest evaluation report if evaluation succeeded.
    pub eval: Option<PressureReport>,
    /// Active memory pressure policy.
    pub policy: MemoryPressurePolicy,
    /// Completed selftest execution count.
    pub selftest_runs: u64,
    /// Most recent selftest report if any.
    pub last_report: Option<MemoryPressureSelftestReport>,
}

/// Streams `memory_pressure_policy::status_json` + trailing newline directly into `out`, wiring
/// `MemoryPressureSelftestReport::write_json_into` with zero `serde_json::Value` DOM allocation.
pub fn write_memory_pressure_kernel_status_json(
    out: &mut String,
    report_scratch: &mut String,
    v: &MemoryPressureKernelStatusView,
) {
    out.reserve(920);
    out.push_str("{\"ok\":true,\"version\":");
    push_u64_dec(out, u64::from(MEMORY_PRESSURE_VERSION));
    out.push_str(",\"snapshot\":{\"total_ram_mib\":");
    push_u64_dec(out, u64::from(v.snapshot.total_ram_mib));
    out.push_str(",\"free_ram_mib\":");
    push_u64_dec(out, u64::from(v.snapshot.free_ram_mib));
    out.push_str(",\"free_pct_tenths\":");
    push_u64_dec(out, u64::from(v.snapshot.free_pct_tenths()));
    out.push_str(",\"model_arena_used_mib\":");
    push_u64_dec(out, u64::from(v.model_arena_used_mib));
    out.push_str(",\"guest_ram_used_mib\":");
    push_u64_dec(out, u64::from(v.guest_ram_used_mib));
    out.push_str("},\"state\":{\"tier\":\"");
    out.push_str(v.pressure.tier().as_str());
    out.push_str("\",\"transitions\":");
    push_u64_dec(out, v.pressure.transitions());
    out.push_str(",\"oom_terminations_planned\":");
    push_u64_dec(out, v.pressure.oom_terminations_planned());
    out.push_str(",\"unkillable_exhaustions\":");
    push_u64_dec(out, v.pressure.unkillable_exhaustions());
    out.push_str(",\"planned_actions\":");
    push_u64_dec(out, v.eval.map_or(0, |r| r.action_count as u64));
    out.push_str(",\"deficit_mib\":");
    push_u64_dec(out, u64::from(v.eval.map_or(0, |r| r.deficit_mib)));
    out.push_str(",\"critical_unkillable_exhaustion\":");
    push_bool(
        out,
        v.eval.is_some_and(|r| r.critical_unkillable_exhaustion),
    );
    out.push_str("},\"policy\":{\"elevated_enter_pct\":");
    push_u64_dec(out, u64::from(v.policy.elevated_enter_pct));
    out.push_str(",\"elevated_exit_pct\":");
    push_u64_dec(out, u64::from(v.policy.elevated_exit_pct));
    out.push_str(",\"high_enter_pct\":");
    push_u64_dec(out, u64::from(v.policy.high_enter_pct));
    out.push_str(",\"high_exit_pct\":");
    push_u64_dec(out, u64::from(v.policy.high_exit_pct));
    out.push_str(",\"critical_enter_pct\":");
    push_u64_dec(out, u64::from(v.policy.critical_enter_pct));
    out.push_str(",\"critical_exit_pct\":");
    push_u64_dec(out, u64::from(v.policy.critical_exit_pct));
    out.push_str(",\"max_compressed_pool_pct\":");
    push_u64_dec(out, u64::from(v.policy.max_compressed_pool_pct));
    out.push_str(",\"default_balloon_floor_pct\":");
    push_u64_dec(out, u64::from(v.policy.default_balloon_floor_pct));
    out.push_str(",\"max_reclaim_actions\":");
    push_u64_dec(out, u64::from(v.policy.max_reclaim_actions));
    out.push_str(",\"allow_compression\":");
    push_bool(out, v.policy.allow_compression);
    out.push_str("},\"selftest\":{\"runs\":");
    push_u64_dec(out, v.selftest_runs);
    out.push_str(",\"last\":");
    match &v.last_report {
        Some(report) => {
            report.write_json_into(report_scratch);
            out.push_str(report_scratch);
        }
        None => out.push_str("null"),
    }
    out.push_str("}}\n");
}

/// Streams `memory_pressure_policy::selftest_json` + trailing newline directly into `out`.
pub fn write_memory_pressure_kernel_selftest_json(
    out: &mut String,
    report_scratch: &mut String,
    runs: u64,
    report: &MemoryPressureSelftestReport,
) {
    report.write_json_into(report_scratch);
    out.reserve(96 + report_scratch.len());
    out.push_str("{\"ok\":true,\"version\":");
    push_u64_dec(out, u64::from(MEMORY_PRESSURE_VERSION));
    out.push_str(",\"selftest_runs\":");
    push_u64_dec(out, runs);
    out.push_str(",\"report\":");
    out.push_str(report_scratch);
    out.push_str("}\n");
}
