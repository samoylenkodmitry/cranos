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

/// Whole number colors with 8 bits after the point.
type Fixed = [u32; 3];

/// Ridge positions count eighths of a pixel, so an edge stays smooth.
const SUB: i32 = 8;
/// The color tables hold two values for each pixel of depth.
const STEP: i32 = SUB / 2;
/// Height of the soft edge of a ridge.
const EDGE: i32 = SUB * 3 / 2;

fn fixed(color: Rgb) -> Fixed {
    color.map(|c| (c * 256.0) as u32)
}

/// Colors of a hill from its ridge down to the depth where they no longer change.
fn hill_table(hill: &Hill, height: usize) -> Vec<Fixed> {
    let last = (height as f32 * 2.0 / 3.4) as usize + 1;
    (0..=last)
        .map(|at| {
            let left = 1.0 - (at as f32 / last as f32).min(1.0);
            fixed(mix(hill.ridge, hill.foot, 1.0 - left * left))
        })
        .collect()
}

/// Brightness of the shade that a hill casts upwards, from its ridge to the end of the shade.
fn shade_table(height: usize) -> Vec<u32> {
    let last = height * 2 / 14;
    (0..=last)
        .map(|at| {
            let near = 1.0 - at as f32 / (last + 1) as f32;
            ((1.0 - 0.13 * near * near) * 256.0) as u32
        })
        .collect()
}

/// The wallpaper of one screen size. The first frame of the desktop waits for the picture, so
/// the pixels take their colors from tables and several processors can draw parts of it.
pub struct Picture {
    width: usize,
    height: usize,
    sky: [Rgb; 2],
    /// Ridge of each hill in each column, in eighths of a pixel.
    ridges: Vec<[i32; 5]>,
    colors: [Vec<Fixed>; 5],
    shades: Vec<u32>,
}

/// What a band knows about one column.
#[derive(Clone, Copy)]
pub struct Column {
    /// Number of the front hill, or 0 for the sky.
    front: usize,
    /// Place where the next hill or its shade begins.
    calm: i32,
}

impl Picture {
    pub fn new(appearance: Appearance, width: u32, height: u32) -> Self {
        let (sky, hills) = match appearance {
            Appearance::Dark => (DARK_SKY, &DARK_HILLS),
            Appearance::Light => (LIGHT_SKY, &LIGHT_HILLS),
        };
        let (width, height) = (width as usize, height as usize);
        let ridges = (0..width)
            .map(|x| {
                let u = x as f32 / width as f32;
                core::array::from_fn(|i| {
                    let hill = &hills[i];
                    let y = hill.waves.iter().fold(hill.base, |y, &(size, turns, shift)| {
                        y + size * libm::sinf(u * turns + shift)
                    });
                    (y * (height as i32 * SUB) as f32) as i32
                })
            })
            .collect();
        Self {
            width,
            height,
            sky,
            ridges,
            colors: core::array::from_fn(|i| hill_table(&hills[i], height)),
            shades: shade_table(height),
        }
    }

    pub fn row_bytes(&self) -> usize {
        self.width * 4
    }

    /// Memory that `draw` needs. A processor without an allocator gets it from its caller.
    pub fn columns(&self) -> Vec<Column> {
        vec![Column { front: 0, calm: i32::MIN }; self.width]
    }

    fn color(&self, hill: usize, depth: i32) -> Fixed {
        let table = &self.colors[hill];
        table[((depth / STEP) as usize).min(table.len() - 1)]
    }

    /// Draws whole RGBA rows from row `first` on, with fresh `columns`.
    pub fn draw(&self, first: usize, rows: &mut [u8], columns: &mut [Column]) {
        // An ordered pattern hides the steps of a slow gradient.
        const PATTERN: [[u32; 4]; 4] =
            [[8, 136, 41, 169], [200, 72, 233, 105], [56, 184, 23, 151], [248, 120, 215, 87]];
        let reach = self.shades.len() as i32 * STEP;
        for (y, row) in (first..).zip(rows.chunks_exact_mut(self.row_bytes().max(1))) {
            let at = y as i32 * SUB;
            let t = (y as f32 * 1.7 / self.height as f32).min(1.0);
            let sky = fixed(mix(self.sky[0], self.sky[1], t));
            let pattern = &PATTERN[y & 3];
            for (x, ((px, ridges), Column { front, calm })) in
                row.chunks_exact_mut(4).zip(&self.ridges).zip(&mut *columns).enumerate()
            {
                let busy = at >= *calm;
                if busy {
                    // Every hill that has begun hides the hills behind it.
                    *front = ridges.iter().rposition(|&ridge| at >= ridge).map_or(0, |i| i + 1);
                    *calm = ridges[*front..].iter().fold(i32::MAX, |row, &r| row.min(r - reach));
                }
                let mut c = match *front {
                    0 => sky,
                    front => self.color(front - 1, at - ridges[front - 1]),
                };
                if busy {
                    for (i, &ridge) in ridges.iter().enumerate().skip(*front) {
                        c = self.approach(c, i, ridge - at, reach);
                    }
                }
                let dither = pattern[x & 3];
                let rgb = c.map(|c| ((c + dither) >> 8) as u8);
                px.copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
        }
    }

    /// Color of a pixel at `above` its next hill: the shade of this hill, then its soft edge.
    fn approach(&self, c: Fixed, hill: usize, above: i32, reach: i32) -> Fixed {
        if above >= reach {
            c
        } else if above >= EDGE {
            let shade = self.shades[(above / STEP) as usize];
            c.map(|c| (c * shade) >> 8)
        } else {
            let (ridge, rest) = (self.color(hill, 0), above as u32);
            core::array::from_fn(|n| (c[n] * rest + ridge[n] * (EDGE as u32 - rest)) / EDGE as u32)
        }
    }
}

/// Renders the whole wallpaper as RGBA rows.
pub fn render(appearance: Appearance, width: u32, height: u32) -> Vec<u8> {
    let picture = Picture::new(appearance, width, height);
    let mut out = vec![0; picture.row_bytes() * height as usize];
    picture.draw(0, &mut out, &mut picture.columns());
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
            // Bands that several processors draw join without a seam.
            let picture = Picture::new(look, 320, 200);
            let mut bands = vec![0; a.len()];
            for (i, band) in bands.chunks_mut(picture.row_bytes() * 17).enumerate() {
                picture.draw(i * 17, band, &mut picture.columns());
            }
            assert!(a == bands);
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
