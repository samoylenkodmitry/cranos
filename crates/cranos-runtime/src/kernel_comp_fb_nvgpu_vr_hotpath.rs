#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation hot-path helpers for CranOS bare-metal compositor timing,
//! framebuffer 24-bit BGR BMP encoding, Turing 3D/UI parameter packing and diagnostics,
//! shader pack store errors, Steam VR library discovery paths, and VR capture naming.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{Debug, Display, Write as _};

use crate::openai_sse::push_u64_dec;
use crate::time_zone::DateTime;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

fn push_u64_padded(out: &mut String, mut val: u64, min_width: usize) {
    let mut buf = [b'0'; 20];
    let mut pos = buf.len();
    let mut digits = 0usize;
    loop {
        pos -= 1;
        buf[pos] = b'0' + (val % 10) as u8;
        val /= 10;
        digits += 1;
        if val == 0 {
            break;
        }
    }
    let width = min_width.min(buf.len());
    while digits < width {
        pos -= 1;
        buf[pos] = b'0';
        digits += 1;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn push_year_padded4(out: &mut String, year: i32) {
    if (0..=9999).contains(&year) {
        let y = year as u32;
        let buf = [
            b'0' + (y / 1000) as u8,
            b'0' + ((y / 100) % 10) as u8,
            b'0' + ((y / 10) % 10) as u8,
            b'0' + (y % 10) as u8,
        ];
        if let Ok(s) = core::str::from_utf8(&buf) {
            out.push_str(s);
        }
    } else {
        let _ = write!(out, "{year:04}");
    }
}

fn push_hex_prefixed(out: &mut String, mut val: u64) {
    out.push_str("0x");
    if val == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut pos = buf.len();
    while val > 0 {
        pos -= 1;
        buf[pos] = HEX_LOWER[(val & 0xF) as usize];
        val >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn push_hex_prefixed_u32_010(out: &mut String, val: u32) {
    let mut buf = [b'0'; 10];
    buf[0] = b'0';
    buf[1] = b'x';
    for idx in 0..8 {
        let shift = (7 - idx) * 4;
        buf[2 + idx] = HEX_LOWER[((val >> shift) & 0xF) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
const fn wr32_le(buf: &mut [u8], off: usize, val: u32) {
    let b = val.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
}

#[inline]
const fn wr64_le(buf: &mut [u8], off: usize, val: u64) {
    let b = val.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
    buf[off + 4] = b[4];
    buf[off + 5] = b[5];
    buf[off + 6] = b[6];
    buf[off + 7] = b[7];
}

// ============================================================================
// 1. Compositor Frame Timing P99 (`gpu_compositor.rs`)
// ============================================================================

/// Computes the exact 99th-percentile sample from `samples` (`idx = ((n * 99) / 100).min(n - 1)`)
/// using linear-time selection on a stack buffer for rings up to 128 entries (zero allocations).
pub fn p99_u64(samples: &[u64]) -> u64 {
    let n = samples.len();
    if n == 0 {
        return 0;
    }
    let idx = ((n * 99) / 100).min(n - 1);
    if n <= 128 {
        let mut buf = [0u64; 128];
        buf[..n].copy_from_slice(samples);
        let (_, nth, _) = buf[..n].select_nth_unstable(idx);
        *nth
    } else {
        let mut buf = samples.to_vec();
        let (_, nth, _) = buf.select_nth_unstable(idx);
        *nth
    }
}

// ============================================================================
// 2. Top-Down 24-bit BGR BMP Encoder (`fb.rs`)
// ============================================================================

/// Maximum uncompressed 24-bit BMP payload permitted by [`encode_topdown_bmp_into`] (128 MiB).
pub const MAX_TOPDOWN_BMP_BYTES: usize = 128 * 1024 * 1024;

/// Encodes a tightly packed `width x height` 32-bit `BGRA8` (`is_bgra == true`) or `RGBA8`
/// (`is_bgra == false`) buffer into a top-down 24-bit BGR BMP image directly inside `out`,
/// reusing `out`'s allocation without redundant full-frame zeroing on repeated captures.
pub fn encode_topdown_bmp_into(
    width: u32,
    height: u32,
    pixels: &[u8],
    is_bgra: bool,
    out: &mut Vec<u8>,
) -> bool {
    if width > i32::MAX as u32 || height > i32::MAX as u32 {
        out.clear();
        return false;
    }
    let w = width as usize;
    let h = height as usize;
    let Some(raw_row_bytes) = w.checked_mul(3) else {
        out.clear();
        return false;
    };
    let Some(padded) = raw_row_bytes.checked_add(3) else {
        out.clear();
        return false;
    };
    let row_stride = padded & !3;
    let Some(img_bytes) = row_stride.checked_mul(h) else {
        out.clear();
        return false;
    };
    let Some(file_size) = 54usize.checked_add(img_bytes) else {
        out.clear();
        return false;
    };
    let Some(src_row) = w.checked_mul(4) else {
        out.clear();
        return false;
    };
    if file_size > MAX_TOPDOWN_BMP_BYTES {
        out.clear();
        return false;
    }

    if out.len() < file_size {
        out.resize(file_size, 0);
    } else if out.len() > file_size {
        out.truncate(file_size);
    }

    let mut hdr = [0u8; 54];
    hdr[0] = b'B';
    hdr[1] = b'M';
    wr32_le(&mut hdr, 2, file_size as u32);
    wr32_le(&mut hdr, 10, 54);
    wr32_le(&mut hdr, 14, 40);
    wr32_le(&mut hdr, 18, (width as i32) as u32);
    wr32_le(&mut hdr, 22, (-(height as i32)) as u32);
    let planes = 1u16.to_le_bytes();
    hdr[26] = planes[0];
    hdr[27] = planes[1];
    let bpp = 24u16.to_le_bytes();
    hdr[28] = bpp[0];
    hdr[29] = bpp[1];
    wr32_le(&mut hdr, 34, img_bytes as u32);
    out[0..54].copy_from_slice(&hdr);

    if w == 0 || h == 0 {
        return true;
    }

    for y in 0..h {
        let s = y * src_row;
        let d = 54 + y * row_stride;
        if s >= pixels.len() {
            out[d..file_size].fill(0);
            break;
        }
        let avail_px = ((pixels.len() - s) / 4).min(w);
        let dst_row = &mut out[d..d + row_stride];
        let written_bytes = avail_px * 3;
        let (src_px, _) = pixels[s..s + avail_px * 4].as_chunks::<4>();
        let (dst_px, _) = dst_row[..written_bytes].as_chunks_mut::<3>();
        if is_bgra {
            for (sp, dp) in src_px.iter().zip(dst_px.iter_mut()) {
                dp[0] = sp[0];
                dp[1] = sp[1];
                dp[2] = sp[2];
            }
        } else {
            for (sp, dp) in src_px.iter().zip(dst_px.iter_mut()) {
                dp[0] = sp[2];
                dp[1] = sp[1];
                dp[2] = sp[0];
            }
        }
        if written_bytes < row_stride {
            dst_row[written_bytes..row_stride].fill(0);
        }
    }
    true
}

// ============================================================================
// 3. Turing 3D Hardware Descriptor Bit Packing & Pools (`nvgpu_3d.rs`)
// ============================================================================

/// Converts 8 `u32` Turing `TIC`/`TSC` descriptor words to 32 little-endian bytes without loops.
#[inline]
pub const fn words_to_le_bytes_32(words: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    wr32_le(&mut out, 0, words[0]);
    wr32_le(&mut out, 4, words[1]);
    wr32_le(&mut out, 8, words[2]);
    wr32_le(&mut out, 12, words[3]);
    wr32_le(&mut out, 16, words[4]);
    wr32_le(&mut out, 20, words[5]);
    wr32_le(&mut out, 24, words[6]);
    wr32_le(&mut out, 28, words[7]);
    out
}

/// Constructs an 8-word Turing `NVC597_TEXHEAD` v2 2D descriptor directly with bitwise field
/// packing (bit-exact with `clc597tex.h` header/pitch/block-linear fields).
#[inline]
#[expect(clippy::too_many_arguments)]
pub const fn encode_tic_2d_words(
    fmt: u32,
    dtype: u32,
    swizzle: [u32; 4],
    gpu_va: u64,
    width: u32,
    height: u32,
    pitch_or_gob: u32,
    block_linear: bool,
) -> [u32; 8] {
    let dt = dtype & 0x7;
    let w0 = (fmt & 0x7F)
        | (dt << 7)
        | (dt << 10)
        | (dt << 13)
        | (dt << 16)
        | ((swizzle[0] & 0x7) << 19)
        | ((swizzle[1] & 0x7) << 22)
        | ((swizzle[2] & 0x7) << 25)
        | ((swizzle[3] & 0x7) << 28);
    let (w1, w2, w3, tex_type) = if block_linear {
        let gob_h = if pitch_or_gob > 5 { 5 } else { pitch_or_gob };
        (
            (((gpu_va as u32) >> 9) & 0x007F_FFFF) << 9,
            (((gpu_va >> 32) as u32) & 0x0001_FFFF) | (3 << 21),
            ((gob_h & 0x7) << 3) | (1 << 16) | (1 << 17) | (1 << 18),
            1u32,
        )
    } else {
        (
            (((gpu_va as u32) >> 5) & 0x07FF_FFFF) << 5,
            (((gpu_va >> 32) as u32) & 0x0001_FFFF) | (2 << 21),
            ((pitch_or_gob >> 5) & 0xFFFF) | (1 << 16) | (1 << 17) | (1 << 18),
            7u32,
        )
    };
    let w_m1 = if width > 0 { width - 1 } else { 0 };
    let h_m1 = if height > 0 { height - 1 } else { 0 };
    let w4 = (w_m1 & 0x1_FFFF) | ((tex_type & 0xF) << 23) | (1 << 27) | (7 << 29);
    let w5 = (h_m1 & 0xFFFF) | (1 << 31);
    let w6 = (2 << 23) | (1 << 25);
    [w0, w1, w2, w3, w4, w5, w6, 0]
}

/// Constructs an 8-word Turing `NVC597_TEXSAMP` (`TSC`) descriptor matching Mesa NVK defaults.
#[inline]
pub const fn encode_tsc_words(
    addr_u: u32,
    addr_v: u32,
    addr_p: u32,
    mag: u32,
    min: u32,
    mip_linear: bool,
) -> [u32; 8] {
    let w0 = addr_u | (addr_v << 3) | (addr_p << 6) | (1 << 13) | (1 << 14) | (1 << 17);
    let mip = if mip_linear { 3u32 } else { 2u32 };
    let w1 = mag | (min << 4) | (mip << 6) | (2 << 8);
    [w0, w1, 0, 0, 0, 0, 0, 0]
}

#[inline]
const fn nvm_hdr_3d(subc: u32, mthd: u32, cnt: u32) -> u32 {
    (2 << 29) | (cnt << 16) | (subc << 13) | (mthd >> 2)
}

/// Builds the 28-word pushbuffer sequence binding `TIC` and `TSC` pools + invalidating texture
/// and sampler caches on both Compute (`subc=1`) and 3D (`subc=0`) subchannels.
#[inline]
pub const fn encode_turing_tex_pools_words(
    tic_va: u64,
    tic_max_index: u32,
    tsc_va: u64,
    tsc_max_index: u32,
) -> [u32; 28] {
    let tic_hi = (tic_va >> 32) as u32;
    let tic_lo = tic_va as u32;
    let tic_max = tic_max_index & 0x3F_FFFF;
    let tsc_hi = (tsc_va >> 32) as u32;
    let tsc_lo = tsc_va as u32;
    let tsc_max = tsc_max_index & 0xF_FFFF;
    [
        nvm_hdr_3d(1, 0x1574, 3),
        tic_hi,
        tic_lo,
        tic_max,
        nvm_hdr_3d(1, 0x155C, 3),
        tsc_hi,
        tsc_lo,
        tsc_max,
        nvm_hdr_3d(1, 0x1338, 1),
        0,
        nvm_hdr_3d(1, 0x1334, 1),
        0,
        nvm_hdr_3d(1, 0x1330, 1),
        0,
        nvm_hdr_3d(0, 0x1574, 3),
        tic_hi,
        tic_lo,
        tic_max,
        nvm_hdr_3d(0, 0x155C, 3),
        tsc_hi,
        tsc_lo,
        tsc_max,
        nvm_hdr_3d(0, 0x1338, 1),
        0,
        nvm_hdr_3d(0, 0x1334, 1),
        0,
        nvm_hdr_3d(0, 0x1330, 1),
        0,
    ]
}

// ============================================================================
// 4. CUDA `sm_75` UI Parameter Encoders & Diagnostics (`nvgpu_ui.rs`)
// ============================================================================

/// Encodes the 56-byte `ui_composite_rect` CUDA parameter block (`p_src` 8-byte aligned at +16).
#[inline]
#[expect(clippy::too_many_arguments)]
pub const fn encode_ui_composite_rect_params(
    dst_va: u64,
    dst_pitch_px: u32,
    src_va: u64,
    src_pitch_px: u32,
    dst_x: u32,
    dst_y: u32,
    src_x: u32,
    src_y: u32,
    w: u32,
    h: u32,
    flags: u32,
) -> [u8; 56] {
    let mut p = [0u8; 56];
    wr64_le(&mut p, 0, dst_va);
    wr32_le(&mut p, 8, dst_pitch_px);
    wr64_le(&mut p, 16, src_va);
    wr32_le(&mut p, 24, src_pitch_px);
    wr32_le(&mut p, 28, dst_x);
    wr32_le(&mut p, 32, dst_y);
    wr32_le(&mut p, 36, src_x);
    wr32_le(&mut p, 40, src_y);
    wr32_le(&mut p, 44, w);
    wr32_le(&mut p, 48, h);
    wr32_le(&mut p, 52, flags);
    p
}

/// Encodes the 56-byte `ui_frost_box_h` CUDA parameter block (`p_dst` 8-byte aligned at +16).
#[inline]
#[expect(clippy::too_many_arguments)]
pub const fn encode_ui_frost_h_params(
    dst_va: u64,
    dst_pitch_px: u32,
    scratch_va: u64,
    scratch_pitch_px: u32,
    dst_x: u32,
    hy0: u32,
    vw: u32,
    hh: u32,
    bound_x0: u32,
    bound_x1: u32,
    radius: u32,
) -> [u8; 56] {
    let mut p = [0u8; 56];
    wr64_le(&mut p, 0, dst_va);
    wr32_le(&mut p, 8, dst_pitch_px);
    wr64_le(&mut p, 16, scratch_va);
    wr32_le(&mut p, 24, scratch_pitch_px);
    wr32_le(&mut p, 28, dst_x);
    wr32_le(&mut p, 32, hy0);
    wr32_le(&mut p, 36, vw);
    wr32_le(&mut p, 40, hh);
    wr32_le(&mut p, 44, bound_x0);
    wr32_le(&mut p, 48, bound_x1);
    wr32_le(&mut p, 52, radius);
    p
}

/// Encodes the 88-byte `ui_frost_box_v_masked` CUDA parameter block.
#[inline]
#[expect(clippy::too_many_arguments)]
pub const fn encode_ui_frost_v_masked_params(
    scratch_va: u64,
    scratch_pitch_px: u32,
    mask_va: u64,
    mask_pitch_px: u32,
    dst_va: u64,
    dst_pitch_px: u32,
    dst_x: u32,
    dst_y: u32,
    mask_x: u32,
    mask_y: u32,
    vw: u32,
    vh: u32,
    hy0: u32,
    bound_y0: u32,
    bound_y1: u32,
    radius: u32,
    opacity: u32,
) -> [u8; 88] {
    let mut p = [0u8; 88];
    wr64_le(&mut p, 0, scratch_va);
    wr32_le(&mut p, 8, scratch_pitch_px);
    wr64_le(&mut p, 16, mask_va);
    wr32_le(&mut p, 24, mask_pitch_px);
    wr64_le(&mut p, 32, dst_va);
    wr32_le(&mut p, 40, dst_pitch_px);
    wr32_le(&mut p, 44, dst_x);
    wr32_le(&mut p, 48, dst_y);
    wr32_le(&mut p, 52, mask_x);
    wr32_le(&mut p, 56, mask_y);
    wr32_le(&mut p, 60, vw);
    wr32_le(&mut p, 64, vh);
    wr32_le(&mut p, 68, hy0);
    wr32_le(&mut p, 72, bound_y0);
    wr32_le(&mut p, 76, bound_y1);
    wr32_le(&mut p, 80, radius);
    wr32_le(&mut p, 84, opacity);
    p
}

/// Encodes the 28-byte `ui_aurora_1080p` CUDA parameter block.
#[inline]
pub const fn encode_ui_aurora_params(
    gop_va: u64,
    width: u32,
    height: u32,
    stride_px: u32,
    frame_idx: u32,
    is_bgrx: bool,
) -> [u8; 28] {
    let mut p = [0u8; 28];
    wr64_le(&mut p, 0, gop_va);
    wr32_le(&mut p, 8, width);
    wr32_le(&mut p, 12, height);
    wr32_le(&mut p, 16, stride_px);
    wr32_le(&mut p, 20, frame_idx);
    wr32_le(&mut p, 24, if is_bgrx { 1 } else { 0 });
    p
}

/// Encodes the 44-byte `ui_glass_blur_h` CUDA parameter block.
#[inline]
#[expect(clippy::too_many_arguments)]
pub const fn encode_ui_glass_h_params(
    gop_va: u64,
    scratch_va: u64,
    x: u32,
    y: u32,
    rw: u32,
    rh: u32,
    width: u32,
    stride_px: u32,
    radius: u32,
) -> [u8; 44] {
    let mut p = [0u8; 44];
    wr64_le(&mut p, 0, gop_va);
    wr64_le(&mut p, 8, scratch_va);
    wr32_le(&mut p, 16, x);
    wr32_le(&mut p, 20, y);
    wr32_le(&mut p, 24, rw);
    wr32_le(&mut p, 28, rh);
    wr32_le(&mut p, 32, width);
    wr32_le(&mut p, 36, stride_px);
    wr32_le(&mut p, 40, radius);
    p
}

/// Encodes the 48-byte `ui_glass_blur_v_tint` CUDA parameter block.
#[inline]
#[expect(clippy::too_many_arguments)]
pub const fn encode_ui_glass_v_tint_params(
    scratch_va: u64,
    gop_va: u64,
    x: u32,
    y: u32,
    rw: u32,
    rh: u32,
    stride_px: u32,
    radius: u32,
    tint_packed: u32,
    alpha_u8: u8,
) -> [u8; 48] {
    let mut p = [0u8; 48];
    wr64_le(&mut p, 0, scratch_va);
    wr64_le(&mut p, 8, gop_va);
    wr32_le(&mut p, 16, x);
    wr32_le(&mut p, 20, y);
    wr32_le(&mut p, 24, rw);
    wr32_le(&mut p, 28, rh);
    wr32_le(&mut p, 32, stride_px);
    wr32_le(&mut p, 36, radius);
    wr32_le(&mut p, 40, tint_packed);
    wr32_le(&mut p, 44, alpha_u8 as u32);
    p
}

/// Formats `nvgpu_ui::attach` fixed-range failure (`"GOP off {:#x}+{}B exceeds fixed UI layout ceiling {:#x}"`) into `out`.
pub fn write_ui_gop_range_err_into(out: &mut String, vram_off: u64, fb_bytes: u64, ceiling: u64) {
    out.clear();
    out.push_str("GOP off ");
    push_hex_prefixed(out, vram_off);
    out.push('+');
    push_u64_dec(out, fb_bytes);
    out.push_str("B exceeds fixed UI layout ceiling ");
    push_hex_prefixed(out, ceiling);
}

/// Formats `nvgpu_ui::attach` readback mismatch error directly into `out`.
pub fn write_ui_readback_mismatch_err_into(
    out: &mut String,
    sx: u32,
    sy: u32,
    bar1_px: u32,
    gpu_px: u32,
) {
    out.clear();
    out.push_str("readback mismatch at (");
    push_u64_dec(out, u64::from(sx));
    out.push(',');
    push_u64_dec(out, u64::from(sy));
    out.push_str("): bar1=");
    push_hex_prefixed_u32_010(out, bar1_px);
    out.push_str(" gpu=");
    push_hex_prefixed_u32_010(out, gpu_px);
}

/// Formats `nvgpu_ui::attach` corner XOR failure directly into `out`.
pub fn write_ui_corner_xor_err_into(out: &mut String, expected: u32, got: u32) {
    out.clear();
    out.push_str("corner XOR proof failed: expected=");
    push_hex_prefixed_u32_010(out, expected);
    out.push_str(" got=");
    push_hex_prefixed_u32_010(out, got);
}

/// Formats `nvgpu_ui::attach` success banner directly into `out`.
pub fn write_ui_attach_msg_into(
    out: &mut String,
    width: u32,
    height: u32,
    vram_off: u64,
    scratch_bytes: u64,
    ui_pool_bytes: u64,
) {
    out.clear();
    out.push_str("RTX 2070 DMA ");
    push_u64_dec(out, u64::from(width));
    out.push('x');
    push_u64_dec(out, u64::from(height));
    out.push_str(" @vram+");
    push_hex_prefixed(out, vram_off);
    out.push_str(" scratch=");
    push_u64_dec(out, scratch_bytes >> 20);
    out.push_str("MiB ui_pool=");
    push_u64_dec(out, ui_pool_bytes >> 20);
    out.push_str("MiB (verified)");
}

/// Formats `"avx2-fallback({err})"` directly into `out`.
pub fn write_ui_avx2_fallback_into(out: &mut String, err: &str) {
    out.clear();
    out.push_str("avx2-fallback(");
    out.push_str(err);
    out.push(')');
}

/// Formats `"frost H-pass scratch {} KiB exceeds gop_scratch {} KiB"` directly into `out`.
pub fn write_ui_frost_scratch_err_into(out: &mut String, scratch_need: u64, scratch_bytes: u64) {
    out.clear();
    out.push_str("frost H-pass scratch ");
    push_u64_dec(out, scratch_need >> 10);
    out.push_str(" KiB exceeds gop_scratch ");
    push_u64_dec(out, scratch_bytes >> 10);
    out.push_str(" KiB");
}

/// Formats `"glass blur rect {}x{} ({} KiB) exceeds GOP scratch ({} KiB)"` directly into `out`.
pub fn write_ui_glass_scratch_err_into(
    out: &mut String,
    rw: u32,
    rh: u32,
    need: u64,
    scratch_bytes: u64,
) {
    out.clear();
    out.push_str("glass blur rect ");
    push_u64_dec(out, u64::from(rw));
    out.push('x');
    push_u64_dec(out, u64::from(rh));
    out.push_str(" (");
    push_u64_dec(out, need >> 10);
    out.push_str(" KiB) exceeds GOP scratch (");
    push_u64_dec(out, scratch_bytes >> 10);
    out.push_str(" KiB)");
}

// ============================================================================
// 5. String Joining, Error Formatting & Path Join (`shader_pack_store`, `vr_*`)
// ============================================================================

/// Joins `items` separated by `sep` into `out` with a single exact capacity reservation.
pub fn join_strs_into(out: &mut String, items: &[String], sep: &str) {
    out.clear();
    if items.is_empty() {
        return;
    }
    let total_bytes: usize = items
        .iter()
        .map(String::len)
        .sum::<usize>()
        .saturating_add(items.len().saturating_sub(1).saturating_mul(sep.len()));
    if out.capacity() < total_bytes {
        out.reserve(total_bytes - out.capacity());
    }
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push_str(sep);
        }
        out.push_str(item);
    }
}

/// Sets `out` to `"{left}/{right}"`, reusing existing allocation capacity.
pub fn join_slash_into(out: &mut String, left: &str, right: &str) {
    out.clear();
    let need = left.len().saturating_add(1).saturating_add(right.len());
    if out.capacity() < need {
        out.reserve(need - out.capacity());
    }
    out.push_str(left);
    out.push('/');
    out.push_str(right);
}

/// Formats `err` into a single `String` without `format!` argument-array boilerplate.
pub fn format_display_err<E: Display>(err: E) -> String {
    let mut out = String::new();
    let _ = write!(out, "{err}");
    out
}

/// Formats `"{prefix}{err}"` into a single `String`.
pub fn format_prefixed_display_err<E: Display>(prefix: &str, err: E) -> String {
    let mut out = String::with_capacity(prefix.len() + 48);
    out.push_str(prefix);
    let _ = write!(out, "{err}");
    out
}

/// Formats `"{path}: {err}"` into a single `String`.
pub fn format_path_colon_display_err<E: Display>(path: &str, err: E) -> String {
    let mut out = String::with_capacity(path.len() + 64);
    out.push_str(path);
    out.push_str(": ");
    let _ = write!(out, "{err}");
    out
}

/// Writes `"/ntfs{vol}/{suffix}"` into `out` with zero heap allocations once `out` has capacity.
pub fn write_ntfs_steam_cand_into(out: &mut String, vol: usize, suffix: &str) {
    out.clear();
    out.push_str("/ntfs");
    push_u64_dec(out, vol as u64);
    out.push('/');
    out.push_str(suffix);
}

/// Writes `"{library_root}/steamapps/common/{install_dir}"` into `out`.
pub fn write_vr_game_dir_into(out: &mut String, library_root: &str, install_dir: &str) {
    out.clear();
    let need = library_root
        .len()
        .saturating_add(18)
        .saturating_add(install_dir.len());
    if out.capacity() < need {
        out.reserve(need - out.capacity());
    }
    out.push_str(library_root);
    out.push_str("/steamapps/common/");
    out.push_str(install_dir);
}

/// Formats `"VR game '{app_id}' not found in Steam libraries"`.
pub fn format_vr_game_missing_err(app_id: &str) -> String {
    let mut out = String::with_capacity(38 + app_id.len());
    out.push_str("VR game '");
    out.push_str(app_id);
    out.push_str("' not found in Steam libraries");
    out
}

/// Formats `"Failed to launch VR container for {game_name}: {started}"`.
pub fn format_vr_launch_err(game_name: &str, started: &str) -> String {
    let mut out = String::with_capacity(34 + game_name.len() + started.len());
    out.push_str("Failed to launch VR container for ");
    out.push_str(game_name);
    out.push_str(": ");
    out.push_str(started);
    out
}

/// Formats `"Launching {game_name} (AppID {app_id}) in CranVR"`.
pub fn format_vr_launch_ok(game_name: &str, app_id: &str) -> String {
    let mut out = String::with_capacity(28 + game_name.len() + app_id.len());
    out.push_str("Launching ");
    out.push_str(game_name);
    out.push_str(" (AppID ");
    out.push_str(app_id);
    out.push_str(") in CranVR");
    out
}

/// Formats `"{prefix}{err:?})"`.
pub fn format_vr_stop_err<E: Debug>(prefix: &str, err: &E) -> String {
    let mut out = String::with_capacity(prefix.len() + 32);
    out.push_str(prefix);
    let _ = write!(out, "{err:?})");
    out
}

/// Writes `"{prefix}-{year:04}-{month:02}-{day:02}-{hour:02}{minute:02}{second:02}-{seq:03}.{ext}"`
/// (or `"{prefix}-t{fallback_ms:09}-{seq:03}.{ext}"` when `at` is `None` or pre-2020) directly
/// into `out` with zero heap allocations once `out` has capacity.
pub fn write_vr_capture_filename_into(
    out: &mut String,
    prefix: &str,
    ext: &str,
    seq: u32,
    at: Option<DateTime>,
    fallback_ms: u64,
) {
    out.clear();
    out.push_str(prefix);
    if let Some(at) = at.filter(|dt| dt.year >= 2020) {
        out.push('-');
        push_year_padded4(out, at.year);
        out.push('-');
        push_u64_padded(out, u64::from(at.month), 2);
        out.push('-');
        push_u64_padded(out, u64::from(at.day), 2);
        out.push('-');
        push_u64_padded(out, u64::from(at.hour), 2);
        push_u64_padded(out, u64::from(at.minute), 2);
        push_u64_padded(out, u64::from(at.second), 2);
        out.push('-');
        push_u64_padded(out, u64::from(seq), 3);
        out.push('.');
        out.push_str(ext);
    } else {
        out.push_str("-t");
        push_u64_padded(out, fallback_ms, 9);
        out.push('-');
        push_u64_padded(out, u64::from(seq), 3);
        out.push('.');
        out.push_str(ext);
    }
}

/// Formats `"Headset capture exceeds {limit_mib} MiB limit."`.
pub fn format_capture_limit_err(limit_mib: usize) -> String {
    let mut out = String::with_capacity(40);
    out.push_str("Headset capture exceeds ");
    push_u64_dec(&mut out, limit_mib as u64);
    out.push_str(" MiB limit.");
    out
}
