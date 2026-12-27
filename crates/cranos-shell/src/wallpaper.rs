//! Wallpaper of the desktop: soft hills of light, computed once for a screen size.

use std::cell::RefCell;

use crate::theme::Appearance;

type Rgb = [f32; 3];

// One hill: height of its ridge, its wave, and the colors at the ridge and far below it.
struct Hill {
    base: f32,
    waves: [(f32, f32, f32); 2],
    ridge: Rgb,
    foot: Rgb,
}

const DARK_SKY: [Rgb; 2] = [[22.0, 20.0, 52.0], [96.0, 52.0, 128.0]];
const DARK_HILLS: [Hill; 5] = [
    Hill {
        base: 0.40,
        waves: [(0.090, 3.1, 0.4), (0.030, 7.3, 1.9)],
        ridge: [232.0, 110.0, 138.0],
        foot: [118.0, 48.0, 128.0],
    },
    Hill {
        base: 0.52,
        waves: [(0.080, 2.7, 2.3), (0.034, 6.1, 0.2)],
        ridge: [196.0, 78.0, 152.0],
        foot: [84.0, 40.0, 126.0],
    },
    Hill {
        base: 0.63,
        waves: [(0.074, 3.6, 4.1), (0.026, 8.2, 2.7)],
        ridge: [124.0, 68.0, 178.0],
        foot: [48.0, 34.0, 112.0],
    },
    Hill {
        base: 0.75,
        waves: [(0.066, 2.9, 1.2), (0.026, 6.8, 3.9)],
        ridge: [66.0, 74.0, 182.0],
        foot: [24.0, 30.0, 90.0],
    },
    Hill {
        base: 0.88,
        waves: [(0.058, 3.3, 5.2), (0.020, 7.7, 0.9)],
        ridge: [34.0, 66.0, 148.0],
        foot: [12.0, 20.0, 60.0],
    },
];

const LIGHT_SKY: [Rgb; 2] = [[142.0, 190.0, 246.0], [252.0, 214.0, 204.0]];
const LIGHT_HILLS: [Hill; 5] = [
    Hill {
        base: 0.40,
        waves: [(0.090, 3.1, 0.4), (0.030, 7.3, 1.9)],
        ridge: [255.0, 212.0, 190.0],
        foot: [248.0, 156.0, 170.0],
    },
    Hill {
        base: 0.52,
        waves: [(0.080, 2.7, 2.3), (0.034, 6.1, 0.2)],
        ridge: [250.0, 170.0, 188.0],
        foot: [220.0, 128.0, 196.0],
    },
    Hill {
        base: 0.63,
        waves: [(0.074, 3.6, 4.1), (0.026, 8.2, 2.7)],
        ridge: [206.0, 150.0, 226.0],
        foot: [150.0, 128.0, 228.0],
    },
    Hill {
        base: 0.75,
        waves: [(0.066, 2.9, 1.2), (0.026, 6.8, 3.9)],
        ridge: [140.0, 162.0, 246.0],
        foot: [92.0, 138.0, 232.0],
    },
    Hill {
        base: 0.88,
        waves: [(0.058, 3.3, 5.2), (0.020, 7.7, 0.9)],
        ridge: [104.0, 172.0, 246.0],
        foot: [58.0, 120.0, 214.0],
    },
];

fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

// Whole number colors with 8 bits after the point.
type Fixed = [u32; 3];

// Ridge positions count eighths of a pixel, so an edge stays smooth.
const SUB: i32 = 8;
// The color tables hold two values for each pixel of depth.
const STEP: i32 = SUB / 2;
// Height of the soft edge of a ridge.
const EDGE: i32 = SUB * 3 / 2;

fn fixed(color: Rgb) -> Fixed {
    color.map(|c| (c * 256.0) as u32)
}

// Colors of a hill from its ridge down to the depth where they no longer change.
fn fill_hill_table(hill: &Hill, height: usize, out: &mut Vec<Fixed>) {
    out.clear();
    let last = (height as f32 * 2.0 / 3.4) as usize + 1;
    out.extend((0..=last).map(|at| {
        let left = 1.0 - (at as f32 / last as f32).min(1.0);
        fixed(mix(hill.ridge, hill.foot, 1.0 - left * left))
    }));
}

// Brightness of the shade that a hill casts upwards, from its ridge to the end of the shade.
fn fill_shade_table(height: usize, out: &mut Vec<u32>) {
    out.clear();
    let last = height * 2 / 14;
    out.extend((0..=last).map(|at| {
        let near = 1.0 - at as f32 / (last + 1) as f32;
        ((1.0 - 0.13 * near * near) * 256.0) as u32
    }));
}

fn fill_ridges(width: usize, height: usize, hills: &[Hill; 5], out: &mut Vec<[i32; 5]>) {
    out.clear();
    let scale_y = (height as i32 * SUB) as f32;
    out.extend((0..width).map(|x| {
        let u = x as f32 / width as f32;
        core::array::from_fn(|i| {
            let hill = &hills[i];
            let y = hill
                .waves
                .iter()
                .fold(hill.base, |y, &(size, turns, shift)| {
                    y + size * libm::sinf(u * turns + shift)
                });
            (y * scale_y) as i32
        })
    }));
}

/// The wallpaper of one screen size. The first frame of the desktop waits for the picture, so
/// the pixels take their colors from tables and several processors can draw parts of it.
pub struct Picture {
    appearance: Appearance,
    width: usize,
    height: usize,
    sky: [Rgb; 2],
    // Smallest `at` (`y * SUB`) where any hill ridge or its shade can affect pixels.
    top_calm: i32,
    // Ridge of each hill in each column, in eighths of a pixel.
    ridges: Vec<[i32; 5]>,
    colors: [Vec<Fixed>; 5],
    shades: Vec<u32>,
}

/// What a band knows about one column.
#[derive(Clone, Copy)]
pub struct Column {
    // Number of the front hill, or 0 for the sky.
    front: usize,
    // Lowest ridge among hills still in front of `front` (`i32::MAX` when `front == 5`).
    next_ridge: i32,
    // Place where the next hill or its shade begins (`next_ridge.saturating_sub(reach)`).
    calm: i32,
}

fn min_ridge(ridges: &[[i32; 5]]) -> i32 {
    ridges.iter().flatten().copied().min().unwrap_or(i32::MAX)
}

impl Picture {
    pub fn new(appearance: Appearance, width: u32, height: u32) -> Self {
        let (sky, hills) = match appearance {
            Appearance::Dark => (DARK_SKY, &DARK_HILLS),
            Appearance::Light => (LIGHT_SKY, &LIGHT_HILLS),
        };
        let (w, h) = (width as usize, height as usize);
        let mut ridges = Vec::with_capacity(w);
        fill_ridges(w, h, hills, &mut ridges);
        let hill_cap = (h as f32 * 2.0 / 3.4) as usize + 2;
        let colors = core::array::from_fn(|i| {
            let mut tbl = Vec::with_capacity(hill_cap);
            fill_hill_table(&hills[i], h, &mut tbl);
            tbl
        });
        let mut shades = Vec::with_capacity(h * 2 / 14 + 1);
        fill_shade_table(h, &mut shades);
        let reach = shades.len() as i32 * STEP;
        let top_calm = min_ridge(&ridges).saturating_sub(reach);
        Self {
            appearance,
            width: w,
            height: h,
            sky,
            top_calm,
            ridges,
            colors,
            shades,
        }
    }

    /// Updates `self` for `(appearance, width, height)`, reusing existing table capacities
    /// and skipping geometry/shade recomputation when dimensions match.
    pub fn reset(&mut self, appearance: Appearance, width: u32, height: u32) {
        let (w, h) = (width as usize, height as usize);
        let same_dims = self.width == w && self.height == h;
        let same_look = self.appearance == appearance;
        if same_dims && same_look {
            return;
        }
        let (sky, hills) = match appearance {
            Appearance::Dark => (DARK_SKY, &DARK_HILLS),
            Appearance::Light => (LIGHT_SKY, &LIGHT_HILLS),
        };
        if !same_dims {
            self.width = w;
            self.height = h;
            fill_ridges(w, h, hills, &mut self.ridges);
            fill_shade_table(h, &mut self.shades);
            let reach = self.shades.len() as i32 * STEP;
            self.top_calm = min_ridge(&self.ridges).saturating_sub(reach);
        }
        self.appearance = appearance;
        self.sky = sky;
        for (dst, hill) in self.colors.iter_mut().zip(hills) {
            fill_hill_table(hill, h, dst);
        }
    }

    pub fn row_bytes(&self) -> usize {
        self.width * 4
    }

    /// Fills `out` with fresh column tracking state for `draw`, reusing capacity.
    pub fn reset_columns(&self, out: &mut Vec<Column>) {
        out.clear();
        out.resize(
            self.width,
            Column {
                front: 0,
                next_ridge: i32::MIN,
                calm: i32::MIN,
            },
        );
    }

    /// Memory that `draw` needs. A processor without an allocator gets it from its caller.
    pub fn columns(&self) -> Vec<Column> {
        let mut out = Vec::new();
        self.reset_columns(&mut out);
        out
    }

    #[inline]
    fn color(&self, hill: usize, depth: i32) -> Fixed {
        let table = &self.colors[hill];
        table[((depth as u32 >> 2) as usize).min(table.len() - 1)]
    }

    /// Draws whole RGBA rows from row `first` on, with fresh `columns`.
    pub fn draw(&self, first: usize, rows: &mut [u8], columns: &mut [Column]) {
        // An ordered pattern hides the steps of a slow gradient.
        const PATTERN: [[u32; 4]; 4] = [
            [8, 136, 41, 169],
            [200, 72, 233, 105],
            [56, 184, 23, 151],
            [248, 120, 215, 87],
        ];
        let reach = self.shades.len() as i32 * STEP;
        let row_bytes = self.row_bytes().max(1);
        let sky_cols_clean = (first as i32 * SUB) < self.top_calm
            && columns.iter().take(self.width).all(|c| c.front == 0);
        for (y, row) in (first..).zip(rows.chunks_exact_mut(row_bytes)) {
            let at = y as i32 * SUB;
            let t = (y as f32 * 1.7 / self.height as f32).min(1.0);
            let sky = fixed(mix(self.sky[0], self.sky[1], t));
            let pattern = &PATTERN[y & 3];
            let sky_px: [[u8; 4]; 4] = core::array::from_fn(|phase| {
                let dither = pattern[phase];
                [
                    ((sky[0] + dither) >> 8) as u8,
                    ((sky[1] + dither) >> 8) as u8,
                    ((sky[2] + dither) >> 8) as u8,
                    255,
                ]
            });
            let (pixels, _) = row.as_chunks_mut::<4>();
            let n = pixels.len().min(self.ridges.len()).min(columns.len());
            let pixels = &mut pixels[..n];
            if at < self.top_calm && sky_cols_clean {
                // Entire row is above every hill ridge and its shade: fill 4-pixel pattern directly.
                let (quads, tail) = pixels.as_chunks_mut::<4>();
                quads.fill(sky_px);
                for (i, px) in tail.iter_mut().enumerate() {
                    *px = sky_px[i];
                }
                continue;
            }
            let max_r = at + reach;
            let ridges_row = &self.ridges[..n];
            let cols = &mut columns[..n];
            for (x, ((px, ridges), col)) in pixels.iter_mut().zip(ridges_row).zip(cols).enumerate()
            {
                if at < col.calm {
                    if col.front == 0 {
                        *px = sky_px[x & 3];
                        continue;
                    }
                    let c = self.color(col.front - 1, at - ridges[col.front - 1]);
                    let dither = pattern[x & 3];
                    *px = [
                        ((c[0] + dither) >> 8) as u8,
                        ((c[1] + dither) >> 8) as u8,
                        ((c[2] + dither) >> 8) as u8,
                        255,
                    ];
                    continue;
                }
                if at >= col.next_ridge {
                    // Every hill that has begun hides the hills behind it.
                    col.front = ridges
                        .iter()
                        .rposition(|&ridge| at >= ridge)
                        .map_or(0, |i| i + 1);
                    let next = ridges[col.front..]
                        .iter()
                        .copied()
                        .min()
                        .unwrap_or(i32::MAX);
                    col.next_ridge = next;
                    col.calm = next.saturating_sub(reach);
                }
                let mut c = if col.front == 0 {
                    sky
                } else {
                    self.color(col.front - 1, at - ridges[col.front - 1])
                };
                if at >= col.calm {
                    for (i, &ridge) in ridges.iter().enumerate().skip(col.front) {
                        if ridge < max_r {
                            c = self.approach(c, i, ridge - at);
                        }
                    }
                }
                let dither = pattern[x & 3];
                *px = [
                    ((c[0] + dither) >> 8) as u8,
                    ((c[1] + dither) >> 8) as u8,
                    ((c[2] + dither) >> 8) as u8,
                    255,
                ];
            }
        }
    }

    // Color of a pixel at `above` its next hill: the shade of this hill, then its soft edge.
    #[inline]
    fn approach(&self, c: Fixed, hill: usize, above: i32) -> Fixed {
        if above >= EDGE {
            let shade = self.shades[(above as u32 >> 2) as usize];
            [
                (c[0] * shade) >> 8,
                (c[1] * shade) >> 8,
                (c[2] * shade) >> 8,
            ]
        } else {
            let (ridge, rest) = (self.color(hill, 0), above as u32);
            let inv = EDGE as u32 - rest;
            [
                (c[0] * rest + ridge[0] * inv) / EDGE as u32,
                (c[1] * rest + ridge[1] * inv) / EDGE as u32,
                (c[2] * rest + ridge[2] * inv) / EDGE as u32,
            ]
        }
    }
}

#[derive(Default)]
struct RenderCache {
    // Keep Dark and Light pictures separately so LookPicker/theme previews never thrash tables.
    pictures: [Option<Picture>; 2],
    columns: Vec<Column>,
}

impl RenderCache {
    fn picture_and_columns(
        &mut self,
        appearance: Appearance,
        width: u32,
        height: u32,
    ) -> (&Picture, &mut Vec<Column>) {
        let RenderCache { pictures, columns } = self;
        let slot = &mut pictures[match appearance {
            Appearance::Dark => 0,
            Appearance::Light => 1,
        }];
        let picture = match slot {
            Some(picture) => {
                picture.reset(appearance, width, height);
                picture
            }
            None => slot.insert(Picture::new(appearance, width, height)),
        };
        (picture, columns)
    }
}

std::thread_local! {
    static RENDER_CACHE: RefCell<RenderCache> = const { RefCell::new(RenderCache { pictures: [None, None], columns: Vec::new() }) };
}

fn draw_with_picture(picture: &Picture, height: u32, columns: &mut Vec<Column>, out: &mut Vec<u8>) {
    let len = picture.row_bytes() * height as usize;
    out.resize(len, 0);
    picture.reset_columns(columns);
    picture.draw(0, out, columns);
}

/// Renders the whole wallpaper into `out` reusing `columns`, `out`, and cached hill/shade tables.
pub fn render_into(
    appearance: Appearance,
    width: u32,
    height: u32,
    columns: &mut Vec<Column>,
    out: &mut Vec<u8>,
) {
    RENDER_CACHE.with(|cell| {
        if let Ok(mut cache) = cell.try_borrow_mut() {
            let (picture, _) = cache.picture_and_columns(appearance, width, height);
            draw_with_picture(picture, height, columns, out);
            return;
        }
        let picture = Picture::new(appearance, width, height);
        draw_with_picture(&picture, height, columns, out);
    });
}

/// Renders the whole wallpaper into `out`, reusing `out` and thread-cached hill/column buffers.
pub fn render_into_vec(appearance: Appearance, width: u32, height: u32, out: &mut Vec<u8>) {
    RENDER_CACHE.with(|cell| {
        if let Ok(mut cache) = cell.try_borrow_mut() {
            let (picture, columns) = cache.picture_and_columns(appearance, width, height);
            draw_with_picture(picture, height, columns, out);
            return;
        }
        let picture = Picture::new(appearance, width, height);
        let mut columns = Vec::new();
        draw_with_picture(&picture, height, &mut columns, out);
    });
}

/// Renders the whole wallpaper directly into an existing RGBA slice of length `width * height * 4`,
/// performing zero heap allocations when thread-local tables and columns are already warmed up.
pub fn render_into_slice(appearance: Appearance, width: u32, height: u32, out: &mut [u8]) -> usize {
    let needed = width as usize * height as usize * 4;
    if out.len() < needed {
        return 0;
    }
    RENDER_CACHE.with(|cell| {
        if let Ok(mut cache) = cell.try_borrow_mut() {
            let (picture, columns) = cache.picture_and_columns(appearance, width, height);
            picture.reset_columns(columns);
            picture.draw(0, &mut out[..needed], columns);
            return needed;
        }
        let picture = Picture::new(appearance, width, height);
        let mut columns = picture.columns();
        picture.draw(0, &mut out[..needed], &mut columns);
        needed
    })
}

/// Renders the whole wallpaper as RGBA rows.
pub fn render(appearance: Appearance, width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(width as usize * height as usize * 4);
    render_into_vec(appearance, width, height, &mut out);
    out
}

#[cfg(test)]
#[path = "tests/wallpaper_tests.rs"]
mod tests;
