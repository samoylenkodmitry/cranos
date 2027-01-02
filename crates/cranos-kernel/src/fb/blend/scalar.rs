#[cfg(any(feature = "avx2", test))]
#[inline]
pub fn pack_rgba_px(src: &[u8], bgrx: bool) -> u32 {
    if bgrx {
        (src[2] as u32) | ((src[1] as u32) << 8) | ((src[0] as u32) << 16)
    } else {
        (src[0] as u32) | ((src[1] as u32) << 8) | ((src[2] as u32) << 16)
    }
}

#[inline]
pub(super) const fn pack_rgb_const<const BGRX: bool>(r: u8, g: u8, b: u8) -> u32 {
    if BGRX {
        (b as u32) | ((g as u32) << 8) | ((r as u32) << 16)
    } else {
        (r as u32) | ((g as u32) << 8) | ((b as u32) << 16)
    }
}

#[inline]
pub fn unpack_rgb_px(px: u32, bgrx: bool) -> (u8, u8, u8) {
    if bgrx {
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

#[cfg(test)]
#[inline]
pub fn exact_div255(x: u32) -> u8 {
    let t = x + 128;
    ((t + (t >> 8)) >> 8) as u8
}

#[inline]
pub(super) const fn swar_blend_solid_px(dst: u32, bias_rb: u32, bias_g: u32, inv: u32) -> u32 {
    // Each 16-bit lane holds at most `255 * (255 - a) + 255 * a + 128 = 65_153`,
    // and `t + (t >> 8) <= 65_407 < 65_536`, so lanes never carry into one another.
    let t_rb = (dst & 0x00FF_00FF) * inv + bias_rb;
    let o_rb = ((t_rb + ((t_rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let t_g = ((dst >> 8) & 0xFF) * inv + bias_g;
    let o_g = (t_g + (t_g >> 8)) & 0x0000_FF00;
    o_rb | o_g
}

/// Blends constant `(r, g, b, a)` over `dst` using branchless SWAR RB+G arithmetic.
pub fn blend_solid_row_scalar(dst: &mut [u32], r: u8, g: u8, b: u8, a: u8, bgrx: bool) {
    if a == 0 || dst.is_empty() {
        return;
    }
    if a == 255 {
        let packed = if bgrx {
            pack_rgb_const::<true>(r, g, b)
        } else {
            pack_rgb_const::<false>(r, g, b)
        };
        dst.fill(packed);
        return;
    }
    let sa = u32::from(a);
    let inv = 255 - sa;
    let sr = u32::from(r) * sa;
    let sg = u32::from(g) * sa;
    let sb = u32::from(b) * sa;
    let bias_rb = if bgrx {
        ((sr + 128) << 16) | (sb + 128)
    } else {
        ((sb + 128) << 16) | (sr + 128)
    };
    let bias_g = sg + 128;
    for px in dst.iter_mut() {
        *px = swar_blend_solid_px(*px, bias_rb, bias_g, inv);
    }
}

fn composite_rgba_row_opaque_scalar_fmt<const BGRX: bool>(src: &[u8], dst: &mut [u32]) {
    let (src_px, _) = src.as_chunks::<4>();
    let count = dst.len().min(src_px.len());
    for (&s, px) in src_px[..count].iter().zip(dst[..count].iter_mut()) {
        *px = pack_rgb_const::<BGRX>(s[0], s[1], s[2]);
    }
}

/// Converts opaque RGBA8 pixels in `src` into packed `BGRX8`/`RGBX8` pixels in `dst`.
pub fn composite_rgba_row_opaque_scalar(src: &[u8], dst: &mut [u32], bgrx: bool) {
    if bgrx {
        composite_rgba_row_opaque_scalar_fmt::<true>(src, dst);
    } else {
        composite_rgba_row_opaque_scalar_fmt::<false>(src, dst);
    }
}

fn composite_rgba_row_transparent_scalar_fmt<const BGRX: bool>(src: &[u8], dst: &mut [u32]) {
    let (src_px, _) = src.as_chunks::<4>();
    let count = dst.len().min(src_px.len());
    for (&s, px) in src_px[..count].iter().zip(dst[..count].iter_mut()) {
        let a = s[3];
        if a == 0 {
            continue;
        }
        if a == 255 {
            *px = pack_rgb_const::<BGRX>(s[0], s[1], s[2]);
            continue;
        }
        let sa = u32::from(a);
        let inv = 255 - sa;
        let d = *px;
        let s_rb = if BGRX {
            (u32::from(s[0]) << 16) | u32::from(s[2])
        } else {
            (u32::from(s[2]) << 16) | u32::from(s[0])
        };
        let t_rb = s_rb * sa + (d & 0x00FF_00FF) * inv + 0x0080_0080;
        let o_rb = ((t_rb + ((t_rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
        let t_g = u32::from(s[1]) * sa + ((d >> 8) & 0xFF) * inv + 128;
        let o_g = (t_g + (t_g >> 8)) & 0x0000_FF00;
        *px = o_rb | o_g;
    }
}

/// Composites straight-alpha RGBA8 pixels in `src` over packed `dst` pixels.
pub fn composite_rgba_row_transparent_scalar(src: &[u8], dst: &mut [u32], bgrx: bool) {
    if bgrx {
        composite_rgba_row_transparent_scalar_fmt::<true>(src, dst);
    } else {
        composite_rgba_row_transparent_scalar_fmt::<false>(src, dst);
    }
}
