//! Soft shadow and round corners of the desktop windows.
//!
//! The host paints a shadow only outside the window body. The middle rows of a window stay
//! opaque, so the host copies them and blends the corner rows only.

use cranpose::WindowLevel;
use cranpose::prelude::Color;

use crate::theme::radius;

/// Reach of the shadow on each side of a window, in points.
pub const LEFT: f32 = 36.0;
pub const RIGHT: f32 = 36.0;
pub const TOP: f32 = REACH - DROP;
pub const BOTTOM: f32 = REACH + DROP;

const REACH: f32 = 36.0;
const DROP: f32 = 10.0;
// The shadow fades to less than one color step at `REACH`.
const SOFTNESS: f32 = 14.0;

const ACTIVE: u32 = 142;
const IDLE: u32 = 78;

/// Corner radius of a window in points. A window without a shadow fills its place, so it is
/// square.
pub fn corner(shadow: bool, level: WindowLevel, height: f32) -> f32 {
    if !shadow {
        return 0.0;
    }
    match level {
        WindowLevel::Normal => radius::WINDOW,
        // A hover label is lower than a menu, so its corners are smaller.
        _ => radius::PANEL.min(libm::roundf(height * 0.25)),
    }
}

// Coverage of the top left `radius` x `radius` corner of a window, row by row, plus outline weights.
fn fill_corner_tables(radius: u32, cover: &mut Vec<u8>, line: &mut Vec<f32>) {
    let r = radius as f32;
    let count = (radius * radius) as usize;
    cover.resize(count, 0);
    line.resize(count, 0.0);
    for i in 0..count {
        let x = i as u32 % radius;
        let y = i as u32 / radius;
        let dx = r - x as f32 - 0.5;
        let dy = r - y as f32 - 0.5;
        let dist = libm::sqrtf(dx * dx + dy * dy);
        let inside = (r - dist + 0.5).clamp(0.0, 1.0);
        cover[i] = libm::roundf(inside * 255.0) as u8;
        let far = (r - dist - 0.5).abs().min(1.0);
        line[i] = 1.0 - far * far * (3.0 - 2.0 * far);
    }
}

/// Round corners of one window surface.
#[derive(Default)]
pub struct Corners {
    radius: u32,
    cover: Vec<u8>,
    line_cover: Vec<f32>,
}

impl Corners {
    pub fn radius(&self) -> u32 {
        self.radius
    }

    /// Sets the radius. Returns `true` when the surface must draw its old corners again.
    pub fn set(&mut self, radius: u32) -> bool {
        if self.radius == radius {
            return false;
        }
        self.radius = radius;
        fill_corner_tables(radius, &mut self.cover, &mut self.line_cover);
        true
    }

    /// Limits the alpha of the corner pixels. A second call changes nothing.
    pub fn cut(&self, rgba: &mut [u8], width: u32, height: u32) {
        let r = self.radius;
        if r == 0 || width < 2 * r || height < 2 * r {
            return;
        }
        for (i, &cover) in self.cover.iter().enumerate() {
            if cover == 255 {
                continue;
            }
            let (x, y) = (i as u32 % r, i as u32 / r);
            for (px, py) in [
                (x, y),
                (width - 1 - x, y),
                (x, height - 1 - y),
                (width - 1 - x, height - 1 - y),
            ] {
                let a = (py as usize * width as usize + px as usize) * 4 + 3;
                if let Some(a) = rgba.get_mut(a) {
                    *a = (*a).min(cover);
                }
            }
        }
    }

    /// Draws the line of [`WindowEdge`](crate::chrome::WindowEdge) in `rows` of a window surface.
    /// These rows hold a new picture without this line. The result is opaque.
    pub fn line(&self, rgba: &mut [u8], width: u32, height: u32, rows: core::ops::Range<u32>, line: Color) {
        let r = self.radius;
        if width < 2 * r.max(1) || height < 2 * r.max(1) {
            return;
        }
        let ink = [line.r(), line.g(), line.b()].map(|c| c * 255.0);
        let alpha_line = line.a();
        let r_usize = r as usize;
        for y in rows {
            let from_edge = y.min(height - 1 - y);
            let mut draw = |x: u32| {
                let mx = x.min(width - 1 - x);
                let base_cover = if mx < r && from_edge < r {
                    self.line_cover[from_edge as usize * r_usize + mx as usize]
                } else if mx == 0 || from_edge == 0 {
                    1.0
                } else {
                    0.0
                };
                let cover = base_cover * alpha_line;
                let at = (y as usize * width as usize + x as usize) * 4;
                if let Some([red, green, blue, alpha]) = rgba.get_mut(at..at + 4) {
                    if cover > 0.0 {
                        for (old, ink) in [red, green, blue].into_iter().zip(ink) {
                            *old = libm::roundf(f32::from(*old) + (ink - f32::from(*old)) * cover) as u8;
                        }
                    }
                    *alpha = 255;
                }
            };
            let side = if from_edge == 0 { width / 2 } else if from_edge < r { r } else { 1 };
            (0..side).for_each(&mut draw);
            (width - side..width).for_each(&mut draw);
        }
    }
}

/// Shadow density along one axis, 0 to 255 for each pixel of `range`.
///
/// `start` and `end` are the edges of the window on this axis.
pub fn density(start: i32, end: i32, range: core::ops::Range<i32>, scale: f32, out: &mut Vec<u8>) {
    out.clear();
    let soft = SOFTNESS * scale * core::f32::consts::SQRT_2;
    let half = |distance: f32| 0.5 * (1.0 + libm::erff(distance / soft));
    out.extend(range.map(|at| {
        let at = at as f32 + 0.5;
        let cover = half(at - start as f32) + half(end as f32 - at) - 1.0;
        libm::roundf(cover.clamp(0.0, 1.0) * 255.0) as u8
    }));
}

/// Downward shift of the shadow in pixels.
pub fn drop_px(scale: f32) -> i32 {
    libm::roundf(DROP * scale) as i32
}

/// Opacity of the shadow below the window center, 0 to 255.
pub fn strength(active: bool, level: WindowLevel) -> u32 {
    if active || !matches!(level, WindowLevel::Normal) { ACTIVE } else { IDLE }
}

/// The part of a picture (left, top, right, bottom) with something to see. A menu or a hover label of
/// a program can have a clear margin. Its shadow starts at the picture and not at the margin.
pub fn visible_part(rgba: &[u8], width: u32, height: u32) -> (i32, i32, i32, i32) {
    let whole = (0, 0, width as i32, height as i32);
    if width == 0 || height == 0 {
        return whole;
    }
    let mut part = (whole.2, whole.3, 0, 0);
    for (y, row) in (0..).zip(rgba.chunks_exact(width as usize * 4)) {
        let (pixels, _) = row.as_chunks::<4>();
        if pixels.is_empty() {
            continue;
        }
        let (first, after) = if pixels[0][3] != 0 && pixels[pixels.len() - 1][3] != 0 {
            (0usize, pixels.len() as i32)
        } else {
            let Some(first) = pixels.iter().position(|px| px[3] != 0) else {
                continue;
            };
            let after = pixels.iter().rposition(|px| px[3] != 0).map_or(0, |last| last as i32 + 1);
            (first, after)
        };
        part = (part.0.min(first as i32), part.1.min(y), part.2.max(after), y + 1);
    }
    if part.0 < part.2 { part } else { whole }
}

/// Part of a shadow as a picture. `x` and `y` count from the top left corner of the window.
pub struct ShadowBand {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    /// Black with the density as alpha. The strength of the shadow is not in it.
    pub rgba: Vec<u8>,
}

fn fill_band_alpha(columns: core::ops::Range<i32>, rows: core::ops::Range<i32>, across: &[u8], down: &[u8]) -> ShadowBand {
    let mut rgba = vec![0u8; across.len() * down.len() * 4];
    let (pixels, _) = rgba.as_chunks_mut::<4>();
    let row_len = across.len().max(1);
    for (&y, out_row) in down.iter().zip(pixels.chunks_exact_mut(row_len)) {
        let y32 = u32::from(y);
        for (&x, px) in across.iter().zip(out_row) {
            px[3] = ((u32::from(x) * y32 + 127) / 255) as u8;
        }
    }
    ShadowBand {
        x: columns.start,
        y: rows.start,
        width: columns.len() as u32,
        height: rows.len() as u32,
        rgba,
    }
}

/// Shadow of a window of `width` x `height` pixels in four parts around it, for a compositor
/// that blends pictures. The upper and the lower part reach below the window as far as its
/// round corners show them.
pub fn shadow_bands(width: u32, height: u32, corner: u32, scale: f32) -> [ShadowBand; 4] {
    let px = |points: f32| libm::ceilf(points * scale) as i32;
    let (w, h) = (width as i32, height as i32);
    // Each part keeps at least one row beside the window. A compositor has no empty pictures.
    let inside = (corner as i32).min((h - 1) / 2);
    let (left, right) = (-px(LEFT), w + px(RIGHT));
    let drop = drop_px(scale);

    let full_x_range = left..right;
    let side_y_range = inside..h - inside;
    let top_y_range = -px(TOP)..inside;
    let bottom_y_range = h - inside..h + px(BOTTOM);
    let left_x_range = left..0;
    let right_x_range = w..right;

    let mut full_across = Vec::with_capacity(full_x_range.len());
    density(0, w, full_x_range.clone(), scale, &mut full_across);
    let left_len = (-left).max(0) as usize;
    let right_start = (w - left).max(0) as usize;
    let left_across = &full_across[..left_len.min(full_across.len())];
    let right_across = &full_across[right_start.min(full_across.len())..];

    let mut side_down = Vec::with_capacity(side_y_range.len());
    density(drop, h + drop, side_y_range.clone(), scale, &mut side_down);
    let mut top_down = Vec::with_capacity(top_y_range.len());
    density(drop, h + drop, top_y_range.clone(), scale, &mut top_down);
    let mut bottom_down = Vec::with_capacity(bottom_y_range.len());
    density(drop, h + drop, bottom_y_range.clone(), scale, &mut bottom_down);

    [
        fill_band_alpha(full_x_range.clone(), top_y_range, &full_across, &top_down),
        fill_band_alpha(left_x_range, side_y_range.clone(), left_across, &side_down),
        fill_band_alpha(right_x_range, side_y_range, right_across, &side_down),
        fill_band_alpha(full_x_range, bottom_y_range, &full_across, &bottom_down),
    ]
}

#[cfg(test)]
#[path = "tests/edge_tests.rs"]
mod tests;
