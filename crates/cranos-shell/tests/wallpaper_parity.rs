use cranos_shell::theme::Appearance;
use cranos_shell::wallpaper::{self, Picture};

type Rgb = [f32; 3];
type Fixed = [u32; 3];

struct RefHill {
    base: f32,
    waves: [(f32, f32, f32); 2],
    ridge: Rgb,
    foot: Rgb,
}

const DARK_SKY: [Rgb; 2] = [[22.0, 20.0, 52.0], [96.0, 52.0, 128.0]];
const DARK_HILLS: [RefHill; 5] = [
    RefHill {
        base: 0.40,
        waves: [(0.090, 3.1, 0.4), (0.030, 7.3, 1.9)],
        ridge: [232.0, 110.0, 138.0],
        foot: [118.0, 48.0, 128.0],
    },
    RefHill {
        base: 0.52,
        waves: [(0.080, 2.7, 2.3), (0.034, 6.1, 0.2)],
        ridge: [196.0, 78.0, 152.0],
        foot: [84.0, 40.0, 126.0],
    },
    RefHill {
        base: 0.63,
        waves: [(0.074, 3.6, 4.1), (0.026, 8.2, 2.7)],
        ridge: [124.0, 68.0, 178.0],
        foot: [48.0, 34.0, 112.0],
    },
    RefHill {
        base: 0.75,
        waves: [(0.066, 2.9, 1.2), (0.026, 6.8, 3.9)],
        ridge: [66.0, 74.0, 182.0],
        foot: [24.0, 30.0, 90.0],
    },
    RefHill {
        base: 0.88,
        waves: [(0.058, 3.3, 5.2), (0.020, 7.7, 0.9)],
        ridge: [34.0, 66.0, 148.0],
        foot: [12.0, 20.0, 60.0],
    },
];

const LIGHT_SKY: [Rgb; 2] = [[142.0, 190.0, 246.0], [252.0, 214.0, 204.0]];
const LIGHT_HILLS: [RefHill; 5] = [
    RefHill {
        base: 0.40,
        waves: [(0.090, 3.1, 0.4), (0.030, 7.3, 1.9)],
        ridge: [255.0, 212.0, 190.0],
        foot: [248.0, 156.0, 170.0],
    },
    RefHill {
        base: 0.52,
        waves: [(0.080, 2.7, 2.3), (0.034, 6.1, 0.2)],
        ridge: [250.0, 170.0, 188.0],
        foot: [220.0, 128.0, 196.0],
    },
    RefHill {
        base: 0.63,
        waves: [(0.074, 3.6, 4.1), (0.026, 8.2, 2.7)],
        ridge: [206.0, 150.0, 226.0],
        foot: [150.0, 128.0, 228.0],
    },
    RefHill {
        base: 0.75,
        waves: [(0.066, 2.9, 1.2), (0.026, 6.8, 3.9)],
        ridge: [140.0, 162.0, 246.0],
        foot: [92.0, 138.0, 232.0],
    },
    RefHill {
        base: 0.88,
        waves: [(0.058, 3.3, 5.2), (0.020, 7.7, 0.9)],
        ridge: [104.0, 172.0, 246.0],
        foot: [58.0, 120.0, 214.0],
    },
];

const SUB: i32 = 8;
const STEP: i32 = SUB / 2;
const EDGE: i32 = SUB * 3 / 2;

fn ref_mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn ref_fixed(color: Rgb) -> Fixed {
    color.map(|c| (c * 256.0) as u32)
}

// Reference pixel-by-pixel baseline oracle before column ridge/calm caching.
fn reference_render(appearance: Appearance, width: u32, height: u32) -> Vec<u8> {
    const PATTERN: [[u32; 4]; 4] = [
        [8, 136, 41, 169],
        [200, 72, 233, 105],
        [56, 184, 23, 151],
        [248, 120, 215, 87],
    ];
    let (sky, hills) = match appearance {
        Appearance::Dark => (DARK_SKY, &DARK_HILLS),
        Appearance::Light => (LIGHT_SKY, &LIGHT_HILLS),
    };
    let (w, h) = (width as usize, height as usize);
    let ridges: Vec<[i32; 5]> = (0..w)
        .map(|x| {
            let u = x as f32 / w as f32;
            core::array::from_fn(|i| {
                let hill = &hills[i];
                let y = hill
                    .waves
                    .iter()
                    .fold(hill.base, |acc, &(size, turns, shift)| {
                        acc + size * libm::sinf(u * turns + shift)
                    });
                (y * (h as i32 * SUB) as f32) as i32
            })
        })
        .collect();
    let colors: [Vec<Fixed>; 5] = core::array::from_fn(|i| {
        let hill = &hills[i];
        let last = (h as f32 * 2.0 / 3.4) as usize + 1;
        (0..=last)
            .map(|at| {
                let left = 1.0 - (at as f32 / last as f32).min(1.0);
                ref_fixed(ref_mix(hill.ridge, hill.foot, 1.0 - left * left))
            })
            .collect()
    });
    let shades: Vec<u32> = {
        let last = h * 2 / 14;
        (0..=last)
            .map(|at| {
                let near = 1.0 - at as f32 / (last + 1) as f32;
                ((1.0 - 0.13 * near * near) * 256.0) as u32
            })
            .collect()
    };
    let reach = shades.len() as i32 * STEP;
    let mut out = vec![0u8; w * 4 * h];
    for (y, row) in out.chunks_exact_mut((w * 4).max(1)).enumerate() {
        let at = y as i32 * SUB;
        let t = (y as f32 * 1.7 / h as f32).min(1.0);
        let sky_px = ref_fixed(ref_mix(sky[0], sky[1], t));
        let pattern = &PATTERN[y & 3];
        for (x, (px, col_ridges)) in row
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&ridges)
            .enumerate()
        {
            let front = col_ridges
                .iter()
                .rposition(|&r| at >= r)
                .map_or(0, |i| i + 1);
            let mut c = match front {
                0 => sky_px,
                f => {
                    let tbl = &colors[f - 1];
                    tbl[(((at - col_ridges[f - 1]) / STEP) as usize).min(tbl.len() - 1)]
                }
            };
            for (i, &ridge) in col_ridges.iter().enumerate().skip(front) {
                let above = ridge - at;
                if above < reach {
                    if above >= EDGE {
                        let shade = shades[(above / STEP) as usize];
                        c = c.map(|v| (v * shade) >> 8);
                    } else {
                        let (r_col, rest) = (colors[i][0], above as u32);
                        c = core::array::from_fn(|n| {
                            (c[n] * rest + r_col[n] * (EDGE as u32 - rest)) / EDGE as u32
                        });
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
    out
}

#[test]
fn optimized_wallpaper_matches_reference_byte_for_byte_and_across_bands() {
    for look in [Appearance::Dark, Appearance::Light] {
        for (w, h) in [(1u32, 1u32), (63, 37), (320, 200), (640, 400)] {
            let expected = reference_render(look, w, h);
            let actual = wallpaper::render(look, w, h);
            assert_eq!(
                actual, expected,
                "single-pass mismatch for {look:?} at {w}x{h}"
            );

            let pic = Picture::new(look, w, h);
            for band_rows in [1usize, 13, 17, 99] {
                let mut banded = vec![0u8; expected.len()];
                for (i, band) in banded.chunks_mut(pic.row_bytes() * band_rows).enumerate() {
                    pic.draw(i * band_rows, band, &mut pic.columns());
                }
                assert_eq!(
                    banded, expected,
                    "multi-band mismatch for {look:?} at {w}x{h} band_rows={band_rows}"
                );
            }
        }
    }
}
