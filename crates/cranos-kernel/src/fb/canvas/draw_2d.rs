use core::sync::atomic::Ordering;

use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::fb_clip_signed_rect_i64;

use super::diag::glyph_5x7;
use super::live::LIVE_FB_PTR;
use super::session::{CANVAS_DIRTY, pack_rgb_fmt, with_canvas_target};

pub fn canvas_clear(rgb: u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let px = fb.pack_rgb(
        ((rgb >> 16) & 0xFF) as u8,
        ((rgb >> 8) & 0xFF) as u8,
        (rgb & 0xFF) as u8,
    );
    let w = fb.width as usize;
    let h = fb.height as usize;
    with_canvas_target(fb, |dst, stride| {
        if stride == w {
            let slice = unsafe { core::slice::from_raw_parts_mut(dst, w * h) };
            slice.fill(px);
        } else {
            for y in 0..h {
                let row = unsafe { core::slice::from_raw_parts_mut(dst.add(y * stride), w) };
                row.fill(px);
            }
        }
    });
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_pixel(x: i64, y: i64, rgb: u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() || x < 0 || y < 0 {
        return;
    }
    let fb = unsafe { &mut *ptr };
    if (x as u32) >= fb.width || (y as u32) >= fb.height {
        return;
    }
    let px = fb.pack_rgb(
        ((rgb >> 16) & 0xFF) as u8,
        ((rgb >> 8) & 0xFF) as u8,
        (rgb & 0xFF) as u8,
    );
    with_canvas_target(fb, |dst, stride| {
        unsafe { dst.add((y as usize) * stride + x as usize).write(px) };
    });
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_rect(x: i64, y: i64, w: i64, h: i64, rgb: u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() || w <= 0 || h <= 0 {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let Some((x0, y0, x1, y1)) = fb_clip_signed_rect_i64(x, y, w, h, fb.width, fb.height) else {
        return;
    };
    let px = fb.pack_rgb(
        ((rgb >> 16) & 0xFF) as u8,
        ((rgb >> 8) & 0xFF) as u8,
        (rgb & 0xFF) as u8,
    );
    let span = x1 - x0;
    with_canvas_target(fb, |dst, stride| {
        for py in y0..y1 {
            let row = unsafe { core::slice::from_raw_parts_mut(dst.add(py * stride + x0), span) };
            row.fill(px);
        }
    });
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_grad_v(x: i64, y: i64, w: i64, h: i64, rgb_top: u32, rgb_bot: u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() || w <= 0 || h <= 0 {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let Some((x0, y0, x1, y1)) = fb_clip_signed_rect_i64(x, y, w, h, fb.width, fb.height) else {
        return;
    };
    let fmt = fb.format;
    let r0 = ((rgb_top >> 16) & 0xFF) as i32;
    let g0 = ((rgb_top >> 8) & 0xFF) as i32;
    let b0 = (rgb_top & 0xFF) as i32;
    let r1 = ((rgb_bot >> 16) & 0xFF) as i32;
    let g1 = ((rgb_bot >> 8) & 0xFF) as i32;
    let b1 = (rgb_bot & 0xFF) as i32;
    let den = (h - 1).max(1) as i32;
    let span = x1 - x0;
    with_canvas_target(fb, |dst, stride| {
        for py in y0..y1 {
            let t = (py as i64 - y).clamp(0, h - 1) as i32;
            let r = (r0 + ((r1 - r0) * t) / den) as u8;
            let g = (g0 + ((g1 - g0) * t) / den) as u8;
            let b = (b0 + ((b1 - b0) * t) / den) as u8;
            let px = pack_rgb_fmt(fmt, r, g, b);
            let row = unsafe { core::slice::from_raw_parts_mut(dst.add(py * stride + x0), span) };
            row.fill(px);
        }
    });
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_line(mut x0: i64, mut y0: i64, x1: i64, y1: i64, rgb: u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let w = fb.width as i64;
    let h = fb.height as i64;
    let px = fb.pack_rgb(
        ((rgb >> 16) & 0xFF) as u8,
        ((rgb >> 8) & 0xFF) as u8,
        (rgb & 0xFF) as u8,
    );
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut steps = 0usize;
    with_canvas_target(fb, |dst, stride| {
        loop {
            if x0 >= 0 && y0 >= 0 && x0 < w && y0 < h {
                unsafe { dst.add((y0 as usize) * stride + x0 as usize).write(px) };
            }
            if (x0 == x1 && y0 == y1) || steps > 4096 {
                break;
            }
            steps += 1;
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x0 += sx;
            }
            if e2 <= dx {
                err += dx;
                y0 += sy;
            }
        }
    });
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_circle(cx: i64, cy: i64, r: i64, rgb: u32) {
    if r <= 0 {
        canvas_pixel(cx, cy, rgb);
        return;
    }
    let mut x = r;
    let mut y = 0i64;
    let mut err = 1 - r;
    while x >= y {
        canvas_pixel(cx + x, cy + y, rgb);
        canvas_pixel(cx + y, cy + x, rgb);
        canvas_pixel(cx - y, cy + x, rgb);
        canvas_pixel(cx - x, cy + y, rgb);
        canvas_pixel(cx - x, cy - y, rgb);
        canvas_pixel(cx - y, cy - x, rgb);
        canvas_pixel(cx + y, cy - x, rgb);
        canvas_pixel(cx + x, cy - y, rgb);
        y += 1;
        if err < 0 {
            err += 2 * y + 1;
        } else {
            x -= 1;
            err += 2 * (y - x) + 1;
        }
    }
}

pub fn canvas_fill_circle(cx: i64, cy: i64, r: i64, rgb: u32) {
    if r <= 0 {
        canvas_pixel(cx, cy, rgb);
        return;
    }
    let mut x = r;
    let mut y = 0i64;
    let mut err = 1 - r;
    while x >= y {
        canvas_rect(cx - x, cy + y, 2 * x + 1, 1, rgb);
        canvas_rect(cx - x, cy - y, 2 * x + 1, 1, rgb);
        canvas_rect(cx - y, cy + x, 2 * y + 1, 1, rgb);
        canvas_rect(cx - y, cy - x, 2 * y + 1, 1, rgb);
        y += 1;
        if err < 0 {
            err += 2 * y + 1;
        } else {
            x -= 1;
            err += 2 * (y - x) + 1;
        }
    }
}

pub fn canvas_tri(x0: i64, y0: i64, x1: i64, y1: i64, x2: i64, y2: i64, rgb: u32) {
    canvas_line(x0, y0, x1, y1, rgb);
    canvas_line(x1, y1, x2, y2, rgb);
    canvas_line(x2, y2, x0, y0, rgb);
}

/// Fast scanline-filled flat-shaded triangle rasterizer for bare-metal 3D meshes.
pub fn canvas_fill_tri(
    mut x0: i64,
    mut y0: i64,
    mut x1: i64,
    mut y1: i64,
    mut x2: i64,
    mut y2: i64,
    rgb: u32,
) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    if y0 > y1 {
        core::mem::swap(&mut x0, &mut x1);
        core::mem::swap(&mut y0, &mut y1);
    }
    if y1 > y2 {
        core::mem::swap(&mut x1, &mut x2);
        core::mem::swap(&mut y1, &mut y2);
    }
    if y0 > y1 {
        core::mem::swap(&mut x0, &mut x1);
        core::mem::swap(&mut y0, &mut y1);
    }
    if y0 == y2 {
        return;
    }
    let w = fb.width as i64;
    let h = fb.height as i64;
    let px = fb.pack_rgb(
        ((rgb >> 16) & 0xFF) as u8,
        ((rgb >> 8) & 0xFF) as u8,
        (rgb & 0xFF) as u8,
    );

    let total_h = (y2 - y0).max(1);
    let y_start = y0.max(0);
    let y_end = y2.min(h - 1);
    with_canvas_target(fb, |dst, stride| {
        for y in y_start..=y_end {
            let second_half = y > y1 || y1 == y0;
            let seg_h = if second_half {
                (y2 - y1).max(1)
            } else {
                (y1 - y0).max(1)
            };
            let mut ax = x0 + ((x2 - x0) * (y - y0)) / total_h;
            let mut bx = if second_half {
                x1 + ((x2 - x1) * (y - y1)) / seg_h
            } else {
                x0 + ((x1 - x0) * (y - y0)) / seg_h
            };
            if ax > bx {
                core::mem::swap(&mut ax, &mut bx);
            }
            let lx = ax.max(0);
            let rx = bx.min(w - 1);
            if rx >= lx {
                let span = (rx - lx + 1) as usize;
                let row = unsafe {
                    core::slice::from_raw_parts_mut(
                        dst.add((y as usize) * stride + lx as usize),
                        span,
                    )
                };
                row.fill(px);
            }
        }
    });
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_text(x: i64, y: i64, text: &str, rgb: u32, scale: i64) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let sc = scale.clamp(1, 8) as usize;
    let px = fb.pack_rgb(
        ((rgb >> 16) & 0xFF) as u8,
        ((rgb >> 8) & 0xFF) as u8,
        (rgb & 0xFF) as u8,
    );
    let width = fb.width;
    let height = fb.height;
    let mut cx = x;
    let mut cy = y;
    with_canvas_target(fb, |dst, stride| {
        for b in text.bytes() {
            if b == b'\n' {
                cx = x;
                cy += (9 * sc) as i64;
                continue;
            }
            let rows = glyph_5x7(b);
            for (ry, bits) in rows.iter().enumerate() {
                for rx in 0..5usize {
                    if (bits & (1 << (4 - rx))) != 0 {
                        for sy in 0..sc {
                            for sx in 0..sc {
                                let gx = cx + (rx * sc + sx) as i64;
                                let gy = cy + (ry * sc + sy) as i64;
                                if gx >= 0 && gy >= 0 && (gx as u32) < width && (gy as u32) < height
                                {
                                    unsafe {
                                        dst.add((gy as usize) * stride + gx as usize).write(px);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            cx += (6 * sc) as i64;
        }
    });
    CANVAS_DIRTY.store(true, Ordering::Release);
}
