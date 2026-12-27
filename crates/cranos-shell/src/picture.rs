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
        let mut pixels = Vec::new();
        let mut side = crop_border_into(file, &mut pixels)?;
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
        let mut out = Vec::with_capacity(self.sizes.len());
        for bmp in &self.sizes {
            out.push(bmp.width());
        }
        out
    }

    /// Stack-allocated widths (largest first) and count, avoiding heap allocation.
    pub fn sides_array(&self) -> ([u32; 3], usize) {
        let mut out = [0u32; 3];
        let n = self.sizes.len().min(3);
        for (dst, bmp) in out[..n].iter_mut().zip(&self.sizes[..n]) {
            *dst = bmp.width();
        }
        (out, n)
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
        let fits = self
            .sizes
            .iter()
            .rfind(|size| size.width() as f32 >= side)
            .unwrap_or(&self.sizes[0]);
        scope.draw_image_at_sampled(place, fits.clone(), 1.0, None, ImageSampling::Linear);
    }
}

/// Validates a `CRANICO1` icon file and copies its clear-trimmed square RGBA buffer into `out`,
/// returning the cropped side length and reusing `out`'s allocation.
pub fn crop_border_into(file: &[u8], out: &mut Vec<u8>) -> Option<usize> {
    let side_hdr = (SIDE as u32).to_le_bytes();
    if file.len() != FILE_BYTES
        || &file[..8] != MAGIC
        || file[8..12] != side_hdr
        || file[12..16] != side_hdr
    {
        return None;
    }
    let pixels = &file[16..];
    let (all_px, _) = pixels.as_chunks::<4>();
    let edge = (0..SIDE / 2).find(|&edge| {
        let last = SIDE - 1 - edge;
        let top_row = &all_px[edge * SIDE + edge..edge * SIDE + last + 1];
        let bot_row = &all_px[last * SIDE + edge..last * SIDE + last + 1];
        if top_row.iter().any(|px| px[3] != 0) || bot_row.iter().any(|px| px[3] != 0) {
            return true;
        }
        (edge + 1..last).any(|y| {
            let row = y * SIDE;
            all_px[row + edge][3] != 0 || all_px[row + last][3] != 0
        })
    })?;
    // The next sizes need a side that is a multiple of four.
    let edge = edge / 2 * 2;
    let side = SIDE - 2 * edge;
    let row_bytes = side * 4;
    out.clear();
    out.reserve(side * row_bytes);
    for y in edge..edge + side {
        let start = (y * SIDE + edge) * 4;
        out.extend_from_slice(&pixels[start..start + row_bytes]);
    }
    Some(side)
}

/// Downsamples a square RGBA buffer by 2x into `out`, weighting colors by pixel alpha.
pub fn downsample_half_into(pixels: &[u8], side: usize, out: &mut Vec<u8>) {
    let half_side = side / 2;
    let needed = half_side * half_side * 4;
    if needed == 0 || pixels.len() < half_side * 2 * side * 4 {
        out.clear();
        return;
    }
    if out.len() < needed {
        out.resize(needed, 0);
    } else {
        out.truncate(needed);
    }
    let row_bytes = side * 4;
    let (out_pixels, _) = out.as_chunks_mut::<4>();
    for (row_idx, out_row) in out_pixels.chunks_exact_mut(half_side).enumerate() {
        let y = row_idx * 2;
        let row0 = &pixels[y * row_bytes..(y + 1) * row_bytes];
        let row1 = &pixels[(y + 1) * row_bytes..(y + 2) * row_bytes];
        let (p0, _) = row0.as_chunks::<8>();
        let (p1, _) = row1.as_chunks::<8>();
        for (dst, (pair0, pair1)) in out_row.iter_mut().zip(p0.iter().zip(p1.iter())) {
            let [r00, g00, b00, a00b, r01, g01, b01, a01b] = *pair0;
            let [r10, g10, b10, a10b, r11, g11, b11, a11b] = *pair1;
            if a00b == a01b && a00b == a10b && a00b == a11b {
                if a00b == 0 {
                    *dst = [0; 4];
                } else {
                    *dst = [
                        ((u32::from(r00) + u32::from(r01) + u32::from(r10) + u32::from(r11) + 2)
                            >> 2) as u8,
                        ((u32::from(g00) + u32::from(g01) + u32::from(g10) + u32::from(g11) + 2)
                            >> 2) as u8,
                        ((u32::from(b00) + u32::from(b01) + u32::from(b10) + u32::from(b11) + 2)
                            >> 2) as u8,
                        a00b,
                    ];
                }
                continue;
            }
            let (a00, a01, a10, a11) = (
                u32::from(a00b),
                u32::from(a01b),
                u32::from(a10b),
                u32::from(a11b),
            );
            let alpha = a00 + a01 + a10 + a11;
            let half_a = alpha >> 1;
            *dst = [
                ((u32::from(r00) * a00
                    + u32::from(r01) * a01
                    + u32::from(r10) * a10
                    + u32::from(r11) * a11
                    + half_a)
                    / alpha) as u8,
                ((u32::from(g00) * a00
                    + u32::from(g01) * a01
                    + u32::from(g10) * a10
                    + u32::from(g11) * a11
                    + half_a)
                    / alpha) as u8,
                ((u32::from(b00) * a00
                    + u32::from(b01) * a01
                    + u32::from(b10) * a10
                    + u32::from(b11) * a11
                    + half_a)
                    / alpha) as u8,
                ((alpha + 2) >> 2) as u8,
            ];
        }
    }
}
