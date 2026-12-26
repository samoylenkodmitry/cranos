//! Soft shadow and round corners of the desktop windows.
//!
//! The host paints a shadow only outside the window body. The middle rows of a window stay
//! opaque, so the host copies them and blends the corner rows only.

use std::cell::RefCell;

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
        let w = width as usize;
        let h = height as usize;
        let r_usize = r as usize;
        if r == 0 || w < 2 * r_usize || h < 2 * r_usize {
            return;
        }
        let (pixels, _) = rgba.as_chunks_mut::<4>();
        if pixels.len() < w * h {
            for y in 0..r_usize {
                let top_row = y * w;
                let bot_row = (h - 1 - y) * w;
                let row_cov = &self.cover[y * r_usize..(y + 1) * r_usize];
                for (x, &cover) in row_cov.iter().enumerate() {
                    if cover == 255 {
                        continue;
                    }
                    let rx = w - 1 - x;
                    for at in [top_row + x, top_row + rx, bot_row + x, bot_row + rx] {
                        if let Some(a) = rgba.get_mut(at * 4 + 3) {
                            *a = (*a).min(cover);
                        }
                    }
                }
            }
            return;
        }
        for y in 0..r_usize {
            let top_row = y * w;
            let bot_row = (h - 1 - y) * w;
            let row_cov = &self.cover[y * r_usize..(y + 1) * r_usize];
            for (x, &cover) in row_cov.iter().enumerate() {
                if cover == 255 {
                    continue;
                }
                let rx = w - 1 - x;
                for at in [top_row + x, top_row + rx, bot_row + x, bot_row + rx] {
                    let a = &mut pixels[at][3];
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
        let w_usize = width as usize;
        let r_usize = r as usize;
        let (pixels, _) = rgba.as_chunks_mut::<4>();
        for y in rows {
            let from_edge = y.min(height - 1 - y);
            let row_off = y as usize * w_usize;
            let side = if from_edge == 0 { width / 2 } else if from_edge < r { r } else { 1 };
            let corner_row = if from_edge < r {
                &self.line_cover[from_edge as usize * r_usize..(from_edge as usize + 1) * r_usize]
            } else {
                &[]
            };
            let mut draw = |x: u32| {
                let mx = x.min(width - 1 - x);
                let base_cover = if mx < r && from_edge < r {
                    corner_row[mx as usize]
                } else if mx == 0 || from_edge == 0 {
                    1.0
                } else {
                    0.0
                };
                let cover = base_cover * alpha_line;
                if let Some(px) = pixels.get_mut(row_off + x as usize) {
                    if cover > 0.0 {
                        for (old, ink) in px[..3].iter_mut().zip(ink) {
                            *old = libm::roundf(f32::from(*old) + (ink - f32::from(*old)) * cover) as u8;
                        }
                    }
                    px[3] = 255;
                }
            };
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
    let fast_cutoff = if soft > 0.0 && soft.is_finite() { 5.0 * soft } else { f32::INFINITY };
    let start_f = start as f32;
    let end_f = end as f32;
    out.extend(range.map(|at| {
        let at_f = at as f32 + 0.5;
        let d_left = at_f - start_f;
        let d_right = end_f - at_f;
        if d_left >= fast_cutoff && d_right >= fast_cutoff {
            return 255;
        }
        if d_left <= -fast_cutoff || d_right <= -fast_cutoff {
            return 0;
        }
        let cover = half(d_left) + half(d_right) - 1.0;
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
#[derive(Default)]
pub struct ShadowBand {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    /// Black with the density as alpha. The strength of the shadow is not in it.
    pub rgba: Vec<u8>,
}

/// Reusable 1D density buffers for [`shadow_bands_into`].
#[derive(Default)]
pub struct ShadowScratch {
    across: Vec<u8>,
    down: Vec<u8>,
}

#[inline]
fn mul_255(a: u32, b: u32) -> u8 {
    let prod = a * b + 128;
    ((prod + (prod >> 8)) >> 8) as u8
}

fn fill_band_alpha_into(
    columns: core::ops::Range<i32>,
    rows: core::ops::Range<i32>,
    across: &[u8],
    down: &[u8],
    band: &mut ShadowBand,
) {
    let needed = across.len() * down.len() * 4;
    if band.rgba.len() < needed {
        band.rgba.resize(needed, 0);
    } else {
        band.rgba.truncate(needed);
    }
    let (pixels, _) = band.rgba.as_chunks_mut::<4>();
    let row_len = across.len().max(1);
    for (&y, out_row) in down.iter().zip(pixels.chunks_exact_mut(row_len)) {
        match y {
            0 => out_row.fill([0, 0, 0, 0]),
            255 => {
                for (&x, px) in across.iter().zip(out_row) {
                    *px = [0, 0, 0, x];
                }
            }
            _ => {
                let y32 = u32::from(y);
                for (&x, px) in across.iter().zip(out_row) {
                    *px = [0, 0, 0, mul_255(u32::from(x), y32)];
                }
            }
        }
    }
    band.x = columns.start;
    band.y = rows.start;
    band.width = columns.len() as u32;
    band.height = rows.len() as u32;
}

std::thread_local! {
    static SHADOW_SCRATCH: RefCell<ShadowScratch> = const { RefCell::new(ShadowScratch { across: Vec::new(), down: Vec::new() }) };
}

/// Fills all four [`ShadowBand`] buffers around a window reusing `scratch` and `out[*].rgba`
/// capacities, performing zero heap allocations once capacities are warmed up.
pub fn shadow_bands_into(
    width: u32,
    height: u32,
    corner: u32,
    scale: f32,
    scratch: &mut ShadowScratch,
    out: &mut [ShadowBand; 4],
) {
    let px = |points: f32| libm::ceilf(points * scale) as i32;
    let (w, h) = (width as i32, height as i32);
    // Each part keeps at least one row beside the window. A compositor has no empty pictures.
    let inside = (corner as i32).min((h - 1) / 2);
    let (left, right) = (-px(LEFT), w + px(RIGHT));
    let drop = drop_px(scale);

    let full_x_range = left..right;
    let top_y_range = -px(TOP)..inside;
    let side_y_range = inside..h - inside;
    let bottom_y_range = h - inside..h + px(BOTTOM);
    let full_y_range = top_y_range.start..bottom_y_range.end;
    let left_x_range = left..0;
    let right_x_range = w..right;

    density(0, w, full_x_range.clone(), scale, &mut scratch.across);
    density(drop, h + drop, full_y_range, scale, &mut scratch.down);

    let full_across = scratch.across.as_slice();
    let left_len = (-left).max(0) as usize;
    let right_start = (w - left).max(0) as usize;
    let left_across = &full_across[..left_len.min(full_across.len())];
    let right_across = &full_across[right_start.min(full_across.len())..];

    let top_len = top_y_range.len();
    let side_end = top_len + side_y_range.len();
    let top_down = &scratch.down[..top_len];
    let side_down = &scratch.down[top_len..side_end];
    let bottom_down = &scratch.down[side_end..];

    fill_band_alpha_into(full_x_range.clone(), top_y_range, full_across, top_down, &mut out[0]);
    fill_band_alpha_into(left_x_range, side_y_range.clone(), left_across, side_down, &mut out[1]);
    fill_band_alpha_into(right_x_range, side_y_range, right_across, side_down, &mut out[2]);
    fill_band_alpha_into(full_x_range, bottom_y_range, full_across, bottom_down, &mut out[3]);
}

/// Shadow of a window of `width` x `height` pixels in four parts around it, for a compositor
/// that blends pictures. The upper and the lower part reach below the window as far as its
/// round corners show them.
pub fn shadow_bands(width: u32, height: u32, corner: u32, scale: f32) -> [ShadowBand; 4] {
    let mut bands = core::array::from_fn(|_| ShadowBand::default());
    SHADOW_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            shadow_bands_into(width, height, corner, scale, &mut scratch, &mut bands);
            return;
        }
        let mut scratch = ShadowScratch::default();
        shadow_bands_into(width, height, corner, scale, &mut scratch, &mut bands);
    });
    bands
}

#[cfg(test)]
#[path = "tests/edge_tests.rs"]
mod tests;
