//! Platform-independent CPU compositor primitives executing directly against [`CranosHal`].

use crate::geometry::{
    DECOR_CLOSE_W, DECOR_TITLE_H, PixelRect, intersect_rect, plan_corner_blit_strips,
};
use crate::hal::CranosHal;

/// Alpha-fills rectangle `(x, y, w, h)` clipped strictly to `clip` through [`CranosHal`].
#[allow(clippy::too_many_arguments)]
pub fn fill_clipped_via_hal<H: CranosHal>(
    hal: &mut H,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    clip: PixelRect,
    r: u8,
    g: u8,
    b: u8,
    a: u8,
) {
    let x0 = x.max(clip.x as i32);
    let y0 = y.max(clip.y as i32);
    let x1 = x.saturating_add(w).min((clip.x + clip.width) as i32);
    let y1 = y.saturating_add(h).min((clip.y + clip.height) as i32);
    if x1 > x0 && y1 > y0 {
        hal.fill_shadow_rect_alpha(x0, y0, x1 - x0, y1 - y0, r, g, b, a);
    }
}

/// Paints decorated window border, title bar, close button, and clipped title text via [`CranosHal`].
#[allow(clippy::too_many_arguments)]
pub fn paint_window_decorations_via_hal<H: CranosHal>(
    hal: &mut H,
    ox: i32,
    oy: i32,
    ow: i32,
    oh: i32,
    scale: f32,
    focused: bool,
    title: &str,
    clip: PixelRect,
) {
    let th = libm::roundf(DECOR_TITLE_H * scale) as i32;
    let (tr, tg, tb) = if focused { (26, 38, 62) } else { (16, 24, 40) };
    let (br, bg, bb) = if focused {
        (56, 189, 248)
    } else {
        (48, 62, 88)
    };
    fill_clipped_via_hal(hal, ox, oy, ow, oh, clip, br, bg, bb, 255);
    fill_clipped_via_hal(hal, ox + 1, oy + 1, ow - 2, th - 1, clip, tr, tg, tb, 255);
    let close_w = libm::roundf(DECOR_CLOSE_W * scale) as i32;
    let close_x = ox + ow - close_w - 1;
    fill_clipped_via_hal(
        hal,
        close_x,
        oy + 3,
        close_w - 3,
        th - 6,
        clip,
        225,
        29,
        72,
        235,
    );
    let dx0 = clip.x as i32;
    let dy0 = clip.y as i32;
    let dx1 = (clip.x + clip.width) as i32;
    let dy1 = (clip.y + clip.height) as i32;
    hal.draw_shadow_text(
        ox + 8,
        oy + (th - 7) / 2,
        dx0.max(ox + 4),
        dy0.max(oy),
        dx1.min(close_x - 4),
        dy1.min(oy + th),
        title,
        241,
        245,
        249,
    );
    hal.draw_shadow_text(
        close_x + (close_w - 8) / 2,
        oy + (th - 7) / 2,
        dx0.max(close_x),
        dy0.max(oy),
        dx1.min(ox + ow - 1),
        dy1.min(oy + th),
        "X",
        255,
        255,
        255,
    );
}

/// Composites a window surface into `hal`'s shadow buffer using the 3-strip corner-blend split
/// so opaque interiors skip per-pixel alpha blending while rounded corners stay anti-aliased.
#[allow(clippy::too_many_arguments)]
pub fn composite_surface_strips_via_hal<H: CranosHal>(
    hal: &mut H,
    content_x_px: i32,
    content_y_px: i32,
    surface_w: u32,
    surface_h: u32,
    corner_radius: u32,
    transparent: bool,
    rgba: &[u8],
    damage: PixelRect,
    screen_w: u32,
    screen_h: u32,
) -> usize {
    let (strips, count) = plan_corner_blit_strips(
        content_x_px,
        content_y_px,
        surface_w,
        surface_h,
        corner_radius,
        transparent,
        damage,
        screen_w,
        screen_h,
    );
    for strip in strips.into_iter().take(count).flatten() {
        hal.composite_rgba_rect(
            strip.dst_x,
            strip.dst_y,
            strip.width,
            strip.height,
            strip.src_x,
            strip.src_y,
            surface_w,
            rgba,
            strip.blend,
        );
    }
    count
}

/// Darkens drop-shadow rows outside `body` inside `intersect(reach, clip)` using precomputed
/// horizontal (`across`) and vertical (`down`) density profiles through [`CranosHal`].
#[allow(clippy::too_many_arguments)]
pub fn paint_shade_spans_via_hal<H: CranosHal>(
    hal: &mut H,
    body: (i32, i32, i32, i32),
    corner: i32,
    area: PixelRect,
    across: &[u8],
    down: &[u8],
    strength: u32,
) {
    let (left, top, right, bottom) = body;
    let (x0, x1) = (area.x as i32, (area.x + area.width) as i32);
    let (y0, y1) = (area.y as i32, (area.y + area.height) as i32);
    for y in y0..y1 {
        let Some(&down_v) = down.get((y - y0) as usize) else {
            break;
        };
        let row = u32::from(down_v) * strength / 255;
        if row == 0 {
            continue;
        }
        let mut dark = |from: i32, to: i32| {
            let (from, to) = (from.max(x0), to.min(x1));
            if from < to {
                let lo = (from - x0) as usize;
                let hi = (to - x0) as usize;
                if let Some(cover) = across.get(lo..hi) {
                    hal.darken_shadow_row(from as u32, y as u32, cover, row);
                }
            }
        };
        if y < top || y >= bottom {
            dark(x0, x1);
        } else {
            let inside = if y < top + corner || y >= bottom - corner {
                corner
            } else {
                0
            };
            dark(x0, left + inside);
            dark(right - inside, x1);
        }
    }
}

/// Computes whether a drop-shadow area intersects `clip` and extends outside the opaque window body.
#[inline]
pub fn shade_visible_area(
    body: (i32, i32, i32, i32),
    corner: i32,
    reach: PixelRect,
    clip: PixelRect,
) -> Option<PixelRect> {
    let area = intersect_rect(reach, clip)?;
    let (left, top, right, bottom) = body;
    let (x0, x1) = (area.x as i32, (area.x + area.width) as i32);
    let (y0, y1) = (area.y as i32, (area.y + area.height) as i32);
    if x0 >= left && x1 <= right && y0 >= top + corner && y1 <= bottom - corner {
        return None;
    }
    Some(area)
}

/// Flushes damaged rectangle `damage` to scanout, records timing & pixel metrics, and restores
/// the live cursor overlay through [`CranosHal`].
pub fn flush_cpu_frame_via_hal<H: CranosHal>(
    hal: &mut H,
    damage: PixelRect,
    cpu_t0_ns: u64,
    show_cursor: bool,
) {
    hal.flush_shadow_rect(damage.x, damage.y, damage.width, damage.height);
    let elapsed_us = hal.now_nanos().saturating_sub(cpu_t0_ns) / 1000;
    hal.record_cpu_frame_us(elapsed_us);
    if show_cursor || hal.is_live_cursor_active() {
        let (cx, cy) = hal.live_cursor_pos();
        hal.draw_cursor(cx, cy);
    }
}
