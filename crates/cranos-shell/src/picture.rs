//! Picture of a program from its Linux image. `scripts/linux_app/program_icon.py` writes the file.

use cranpose::prelude::*;
use cranpose_ui::{ImageBitmap, ImageSampling};

const MAGIC: &[u8; 8] = b"CRANICO1";
// Width and height of the picture in the file.
const SIDE: usize = 128;
/// Size of the file: the magic, the width, the height and four bytes for each pixel.
pub const FILE_BYTES: usize = 16 + SIDE * SIDE * 4;

/// One picture in up to three sizes. The clear border of the file is away.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Picture {
    // The largest one is first. Each other one has half the size of the one before it.
    sizes: Vec<ImageBitmap>,
}

impl Picture {
    /// Reads the file. A damaged file or an empty picture gives `None`.
    pub fn from_file(file: &[u8]) -> Option<Self> {
        let side = (SIDE as u32).to_le_bytes();
        if file.len() != FILE_BYTES || &file[..8] != MAGIC || file[8..12] != side || file[12..16] != side {
            return None;
        }
        let (mut pixels, mut side) = without_border(&file[16..])?;
        let mut sizes = Vec::with_capacity(3);
        let mut next_buf = Vec::new();
        loop {
            let last = side % 2 != 0 || side < 48;
            if last {
                sizes.push(ImageBitmap::from_rgba8(side as u32, side as u32, pixels).ok()?);
                return Some(Self { sizes });
            }
            downsample_half_into(&pixels, side, &mut next_buf);
            sizes.push(ImageBitmap::from_rgba8(side as u32, side as u32, pixels).ok()?);
            pixels = core::mem::take(&mut next_buf);
            side /= 2;
        }
    }

    /// Width of each size, the largest one first.
    pub fn sides(&self) -> Vec<u32> {
        self.sizes.iter().map(ImageBitmap::width).collect()
    }

    pub fn is_same(&self, other: &Self) -> bool {
        self.sizes[0].pixels() == other.sizes[0].pixels()
    }

    /// Draws the picture in the middle of `area`. A small picture keeps its size.
    pub fn draw(&self, scope: &mut dyn DrawScope, area: Rect) {
        let side = area.width.min(self.sizes[0].width() as f32);
        let place = Rect {
            x: area.x + (area.width - side) * 0.5,
            y: area.y + (area.height - side) * 0.5,
            width: side,
            height: side,
        };
        let fits = self.sizes.iter().rfind(|size| size.width() as f32 >= side).unwrap_or(&self.sizes[0]);
        scope.draw_image_at_sampled(place, fits.clone(), 1.0, None, ImageSampling::Linear);
    }
}

// Cuts the clear border. The middle of the picture stays in the middle.
fn without_border(pixels: &[u8]) -> Option<(Vec<u8>, usize)> {
    let clear = |x: usize, y: usize| pixels[(y * SIDE + x) * 4 + 3] == 0;
    let edge = (0..SIDE / 2).find(|&edge| {
        let last = SIDE - 1 - edge;
        let row_top = &pixels[edge * SIDE * 4 + edge * 4..edge * SIDE * 4 + (last + 1) * 4];
        let row_bot = &pixels[last * SIDE * 4 + edge * 4..last * SIDE * 4 + (last + 1) * 4];
        if row_top.as_chunks::<4>().0.iter().any(|px| px[3] != 0)
            || row_bot.as_chunks::<4>().0.iter().any(|px| px[3] != 0)
        {
            return true;
        }
        (edge..=last).any(|i| !clear(edge, i) || !clear(last, i))
    })?;
    // The next sizes need a side that is a multiple of four.
    let edge = edge / 2 * 2;
    let side = SIDE - 2 * edge;
    let row_bytes = side * 4;
    let mut out = Vec::with_capacity(side * row_bytes);
    for y in edge..edge + side {
        let start = (y * SIDE + edge) * 4;
        out.extend_from_slice(&pixels[start..start + row_bytes]);
    }
    Some((out, side))
}

/// Downsamples a square RGBA buffer by 2x into `out`, weighting colors by pixel alpha.
pub fn downsample_half_into(pixels: &[u8], side: usize, out: &mut Vec<u8>) {
    out.clear();
    let half_side = side / 2;
    let needed = half_side * half_side * 4;
    if needed == 0 || pixels.len() < half_side * 2 * side * 4 {
        return;
    }
    out.resize(needed, 0);
    let row_bytes = side * 4;
    let (out_pixels, _) = out.as_chunks_mut::<4>();
    let mut dst_idx = 0usize;
    for y in (0..half_side * 2).step_by(2) {
        let row0 = &pixels[y * row_bytes..(y + 1) * row_bytes];
        let row1 = &pixels[(y + 1) * row_bytes..(y + 2) * row_bytes];
        let (p0, _) = row0.as_chunks::<8>();
        let (p1, _) = row1.as_chunks::<8>();
        for (pair0, pair1) in p0.iter().zip(p1.iter()) {
            let (a00, a01, a10, a11) = (
                u32::from(pair0[3]),
                u32::from(pair0[7]),
                u32::from(pair1[3]),
                u32::from(pair1[7]),
            );
            let alpha = a00 + a01 + a10 + a11;
            let dst = &mut out_pixels[dst_idx];
            dst_idx += 1;
            if alpha == 0 {
                continue;
            }
            if alpha == 1020 {
                dst[0] = ((u32::from(pair0[0]) + u32::from(pair0[4]) + u32::from(pair1[0]) + u32::from(pair1[4]) + 2) >> 2) as u8;
                dst[1] = ((u32::from(pair0[1]) + u32::from(pair0[5]) + u32::from(pair1[1]) + u32::from(pair1[5]) + 2) >> 2) as u8;
                dst[2] = ((u32::from(pair0[2]) + u32::from(pair0[6]) + u32::from(pair1[2]) + u32::from(pair1[6]) + 2) >> 2) as u8;
                dst[3] = 255;
                continue;
            }
            let half_a = alpha >> 1;
            for ch in 0..3 {
                let sum = u32::from(pair0[ch]) * a00
                    + u32::from(pair0[ch + 4]) * a01
                    + u32::from(pair1[ch]) * a10
                    + u32::from(pair1[ch + 4]) * a11;
                dst[ch] = ((sum + half_a) / alpha) as u8;
            }
            dst[3] = ((alpha + 2) >> 2) as u8;
        }
    }
}
