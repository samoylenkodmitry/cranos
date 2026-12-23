//! Wallpaper of the desktop: soft hills of light, computed once for a screen size.

use crate::theme::Appearance;

type Rgb = [f32; 3];

/// One hill: height of its ridge, its wave, and the colors at the ridge and far below it.
struct Hill {
    base: f32,
    waves: [(f32, f32, f32); 2],
    ridge: Rgb,
    foot: Rgb,
}

const DARK_SKY: [Rgb; 2] = [[22.0, 20.0, 52.0], [96.0, 52.0, 128.0]];
const DARK_HILLS: [Hill; 5] = [
    Hill { base: 0.40, waves: [(0.090, 3.1, 0.4), (0.030, 7.3, 1.9)], ridge: [232.0, 110.0, 138.0], foot: [118.0, 48.0, 128.0] },
    Hill { base: 0.52, waves: [(0.080, 2.7, 2.3), (0.034, 6.1, 0.2)], ridge: [196.0, 78.0, 152.0], foot: [84.0, 40.0, 126.0] },
    Hill { base: 0.63, waves: [(0.074, 3.6, 4.1), (0.026, 8.2, 2.7)], ridge: [124.0, 68.0, 178.0], foot: [48.0, 34.0, 112.0] },
    Hill { base: 0.75, waves: [(0.066, 2.9, 1.2), (0.026, 6.8, 3.9)], ridge: [66.0, 74.0, 182.0], foot: [24.0, 30.0, 90.0] },
    Hill { base: 0.88, waves: [(0.058, 3.3, 5.2), (0.020, 7.7, 0.9)], ridge: [34.0, 66.0, 148.0], foot: [12.0, 20.0, 60.0] },
];

const LIGHT_SKY: [Rgb; 2] = [[142.0, 190.0, 246.0], [252.0, 214.0, 204.0]];
const LIGHT_HILLS: [Hill; 5] = [
    Hill { base: 0.40, waves: [(0.090, 3.1, 0.4), (0.030, 7.3, 1.9)], ridge: [255.0, 212.0, 190.0], foot: [248.0, 156.0, 170.0] },
    Hill { base: 0.52, waves: [(0.080, 2.7, 2.3), (0.034, 6.1, 0.2)], ridge: [250.0, 170.0, 188.0], foot: [220.0, 128.0, 196.0] },
    Hill { base: 0.63, waves: [(0.074, 3.6, 4.1), (0.026, 8.2, 2.7)], ridge: [206.0, 150.0, 226.0], foot: [150.0, 128.0, 228.0] },
    Hill { base: 0.75, waves: [(0.066, 2.9, 1.2), (0.026, 6.8, 3.9)], ridge: [140.0, 162.0, 246.0], foot: [92.0, 138.0, 232.0] },
    Hill { base: 0.88, waves: [(0.058, 3.3, 5.2), (0.020, 7.7, 0.9)], ridge: [104.0, 172.0, 246.0], foot: [58.0, 120.0, 214.0] },
];

fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// Color of a hill at `depth` below its ridge.
fn hill_color(hill: &Hill, depth: f32) -> Rgb {
    let left = 1.0 - (depth * 3.4).clamp(0.0, 1.0);
    mix(hill.ridge, hill.foot, 1.0 - left * left)
}

/// Renders the wallpaper as RGBA rows. The work is linear in the number of pixels.
pub fn render(appearance: Appearance, width: u32, height: u32) -> Vec<u8> {
    let (sky, hills) = match appearance {
        Appearance::Dark => (&DARK_SKY, &DARK_HILLS),
        Appearance::Light => (&LIGHT_SKY, &LIGHT_HILLS),
    };
    let (w, h) = (width as usize, height as usize);
    let (inv_w, inv_h) = (1.0 / width.max(1) as f32, 1.0 / height.max(1) as f32);
    let ridges: Vec<[f32; 5]> = (0..w)
        .map(|x| {
            let u = x as f32 * inv_w;
            core::array::from_fn(|i| {
                let hill = &hills[i];
                hill.waves.iter().fold(hill.base, |y, &(size, turns, shift)| {
                    y + size * libm::sinf(u * turns + shift)
                })
            })
        })
        .collect();
    // An 8-level ordered pattern hides the steps of a slow gradient.
    const PATTERN: [[f32; 4]; 4] = [
        [0.03, 0.53, 0.16, 0.66], [0.78, 0.28, 0.91, 0.41], [0.22, 0.72, 0.09, 0.59], [0.97, 0.47, 0.84, 0.34],
    ];
    let mut out = vec![255u8; w * h * 4];
    // A soft edge of 1.5 rows keeps each ridge smooth without a second pass.
    let edge = height as f32 / 1.5;
    for (y, row) in out.chunks_exact_mut(w * 4).enumerate() {
        let v = y as f32 * inv_h;
        let base = mix(sky[0], sky[1], (v * 1.7).min(1.0));
        for (x, px) in row.chunks_exact_mut(4).enumerate() {
            let heights = &ridges[x];
            // The front hill that covers the pixel hides all behind it, so the colors start there.
            let first = (0..hills.len()).rev().find(|&i| v >= heights[i]);
            let mut c = first.map_or(base, |i| hill_color(&hills[i], v - heights[i]));
            for i in first.map_or(0, |i| i + 1)..hills.len() {
                let depth = v - heights[i];
                if depth <= -inv_h * 1.5 {
                    // The next hill casts a soft shade upwards on this one.
                    let near = 1.0 + depth * 14.0;
                    if near > 0.0 {
                        let shade = 1.0 - 0.13 * near * near;
                        c = [c[0] * shade, c[1] * shade, c[2] * shade];
                    }
                } else {
                    c = mix(c, hill_color(&hills[i], depth), depth * edge + 1.0);
                }
            }
            let dither = PATTERN[y & 3][x & 3];
            px[0] = (c[0] + dither) as u8;
            px[1] = (c[1] + dither) as u8;
            px[2] = (c[2] + dither) as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn covers_every_pixel_and_repeats_exactly() {
        for look in [Appearance::Dark, Appearance::Light] {
            let a = render(look, 320, 200);
            assert_eq!(a.len(), 320 * 200 * 4);
            assert!(a.chunks_exact(4).all(|p| p[3] == 255));
            assert_eq!(a, render(look, 320, 200));
        }
    }

    #[test]
    fn neighbor_pixels_stay_close_outside_the_ridges() {
        let a = render(Appearance::Dark, 640, 400);
        let jumps = a
            .chunks_exact(4)
            .zip(a[4..].chunks_exact(4))
            .filter(|(p, q)| p[0].abs_diff(q[0]) > 24)
            .count();
        assert!(jumps < 640 * 400 / 100, "{jumps}");
    }
}
