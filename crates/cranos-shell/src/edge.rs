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
/// The shadow fades to less than one color step at `REACH`.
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

/// Coverage of the top left `radius` x `radius` corner of a window, row by row.
fn corner_cover(radius: u32) -> Vec<u8> {
    let r = radius as f32;
    let mut out = vec![0u8; (radius * radius) as usize];
    for (i, cover) in out.iter_mut().enumerate() {
        let dx = r - (i as u32 % radius) as f32 - 0.5;
        let dy = r - (i as u32 / radius) as f32 - 0.5;
        let inside = (r - libm::sqrtf(dx * dx + dy * dy) + 0.5).clamp(0.0, 1.0);
        *cover = libm::roundf(inside * 255.0) as u8;
    }
    out
}

/// Round corners of one window surface.
#[derive(Default)]
pub struct Corners {
    radius: u32,
    cover: Vec<u8>,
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
        self.cover = corner_cover(radius);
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
        for y in rows {
            let from_edge = y.min(height - 1 - y);
            let mut draw = |x: u32| {
                let cover = self.line_cover(x.min(width - 1 - x), from_edge) * line.a();
                let at = (y as usize * width as usize + x as usize) * 4;
                if let Some([red, green, blue, alpha]) = rgba.get_mut(at..at + 4) {
                    for (old, ink) in [red, green, blue].into_iter().zip(ink) {
                        *old = libm::roundf(f32::from(*old) + (ink - f32::from(*old)) * cover) as u8;
                    }
                    *alpha = 255;
                }
            };
            let side = if from_edge == 0 { width / 2 } else if from_edge < r { r } else { 1 };
            (0..side).for_each(&mut draw);
            (width - side..width).for_each(&mut draw);
        }
    }

    /// Part of a pixel below the line. `x` and `y` count from the nearer edges.
    fn line_cover(&self, x: u32, y: u32) -> f32 {
        let r = self.radius;
        if x >= r || y >= r {
            return if x == 0 || y == 0 { 1.0 } else { 0.0 };
        }
        let (dx, dy) = ((r - x) as f32 - 0.5, (r - y) as f32 - 0.5);
        // Distance from the middle of the line. Cranpose uses the same smooth step.
        let far = (r as f32 - libm::sqrtf(dx * dx + dy * dy) - 0.5).abs().min(1.0);
        1.0 - far * far * (3.0 - 2.0 * far)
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
    let mut part = (whole.2, whole.3, 0, 0);
    for (y, row) in (0..).zip(rgba.chunks_exact((width as usize * 4).max(4))) {
        let seen = |px: &[u8]| px[3] != 0;
        let Some(first) = row.chunks_exact(4).position(seen) else {
            continue;
        };
        let after = row.chunks_exact(4).rposition(seen).map_or(0, |last| last as i32 + 1);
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
    let (mut across, mut down) = (Vec::new(), Vec::new());
    [
        (left..right, -px(TOP)..inside),
        (left..0, inside..h - inside),
        (w..right, inside..h - inside),
        (left..right, h - inside..h + px(BOTTOM)),
    ]
    .map(|(columns, rows)| {
        density(0, w, columns.clone(), scale, &mut across);
        density(drop, h + drop, rows.clone(), scale, &mut down);
        let mut rgba = Vec::with_capacity(across.len() * down.len() * 4);
        for &y in &down {
            for &x in &across {
                let alpha = (u32::from(x) * u32::from(y) + 127) / 255;
                rgba.extend_from_slice(&[0, 0, 0, alpha as u8]);
            }
        }
        ShadowBand {
            x: columns.start,
            y: rows.start,
            width: columns.len() as u32,
            height: rows.len() as u32,
            rgba,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shadow_ends_inside_the_damage_of_a_window() {
        for scale in [1.0f32, 2.0] {
            let pad = (LEFT * scale) as i32;
            let mut cover = Vec::new();
            density(0, 400, -pad - 1..400 + pad + 1, scale, &mut cover);
            let last = u32::from(*cover.last().unwrap()) * ACTIVE / 255;
            assert!(u32::from(cover[0]) * ACTIVE / 255 <= 1 && last <= 1);
            assert!(cover[pad as usize + 200] == 255);
        }
        assert_eq!(TOP + BOTTOM, LEFT + RIGHT);
    }

    #[test]
    fn a_clear_margin_is_not_part_of_the_picture() {
        let mut rgba = vec![0u8; 8 * 6 * 4];
        assert_eq!(visible_part(&rgba, 8, 6), (0, 0, 8, 6));
        for (x, y) in [(2, 1), (6, 3), (3, 4)] {
            rgba[(y * 8 + x) * 4 + 3] = 9;
        }
        assert_eq!(visible_part(&rgba, 8, 6), (2, 1, 7, 5));
        rgba.fill(255);
        assert_eq!(visible_part(&rgba, 8, 6), (0, 0, 8, 6));
        assert_eq!(visible_part(&[], 0, 0), (0, 0, 0, 0));
    }

    #[test]
    fn the_bands_hold_each_shadow_pixel_once() {
        for (w, h, corner, scale) in [
            (400u32, 300u32, 11u32, 1.0f32),
            (60, 24, 6, 1.0),
            (500, 90, 22, 2.0),
            (300, 23, 11, 1.0),
            (300, 22, 11, 1.0),
            (300, 21, 11, 1.0),
            (40, 1, 11, 1.0),
        ] {
            let bands = shadow_bands(w, h, corner, scale);
            let (left, top) = ((LEFT * scale) as i32, (TOP * scale) as i32);
            let (across, down) = (w as i32 + 2 * left, h as i32 + ((TOP + BOTTOM) * scale) as i32);
            let inside = (corner as i32).min((h as i32 - 1) / 2);
            let mut seen = vec![None; (across * down) as usize];
            for band in &bands {
                assert!(band.width > 0 && band.height > 0, "{w}x{h}");
                assert_eq!(band.rgba.len(), (band.width * band.height * 4) as usize);
                for (i, px) in band.rgba.chunks_exact(4).enumerate() {
                    let x = band.x + left + (i as u32 % band.width) as i32;
                    let y = band.y + top + (i as u32 / band.width) as i32;
                    let old = seen[(y * across + x) as usize].replace(px[3]);
                    assert_eq!(old, None, "two bands hold {x},{y}");
                }
            }
            let (mut columns, mut rows) = (Vec::new(), Vec::new());
            let drop = drop_px(scale);
            density(0, w as i32, -left..across - left, scale, &mut columns);
            density(drop, h as i32 + drop, -top..down - top, scale, &mut rows);
            for (i, alpha) in seen.iter().enumerate() {
                let (x, y) = (i as i32 % across - left, i as i32 / across - top);
                let below = (0..w as i32).contains(&x)
                    && (inside..h as i32 - inside).contains(&y);
                let want = u32::from(columns[i % across as usize])
                    * u32::from(rows[i / across as usize]);
                assert_eq!(*alpha, (!below).then_some(((want + 127) / 255) as u8), "{x},{y}");
            }
        }
    }

    #[test]
    fn corners_are_cut_once_and_the_middle_stays_opaque() {
        let mut corners = Corners::default();
        assert!(corners.set(11) && !corners.set(11));
        let (w, h) = (60u32, 40u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        corners.cut(&mut rgba, w, h);
        let first = rgba.clone();
        corners.cut(&mut rgba, w, h);
        assert_eq!(first, rgba);
        let alpha = |x: u32, y: u32| rgba[((y * w + x) * 4 + 3) as usize];
        assert_eq!([alpha(0, 0), alpha(59, 0), alpha(0, 39), alpha(59, 39)], [0; 4]);
        for y in 11..29 {
            assert!((0..w).all(|x| alpha(x, y) == 255));
        }
    }

    #[test]
    fn a_square_window_keeps_every_pixel() {
        let corners = Corners::default();
        let mut rgba = vec![255u8; 32 * 32 * 4];
        corners.cut(&mut rgba, 32, 32);
        assert!(rgba.iter().all(|&b| b == 255));
    }
}
