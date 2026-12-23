//! Picture of a program from its Linux image. `scripts/linux_app/program_icon.py` writes the file.

use cranpose::prelude::*;
use cranpose_ui::{ImageBitmap, ImageSampling};

const MAGIC: &[u8; 8] = b"CRANICO1";
/// Width and height of the picture in the file.
const SIDE: usize = 128;
/// Size of the file: the magic, the width, the height and four bytes for each pixel.
pub const FILE_BYTES: usize = 16 + SIDE * SIDE * 4;

/// One picture in up to three sizes. The clear border of the file is away.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Picture {
    /// The largest one is first. Each other one has half the size of the one before it.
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
        let mut sizes = Vec::new();
        loop {
            sizes.push(ImageBitmap::from_rgba8(side as u32, side as u32, pixels.clone()).ok()?);
            if side % 2 != 0 || side < 48 {
                return Some(Self { sizes });
            }
            (pixels, side) = (half(&pixels, side), side / 2);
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

/// Cuts the clear border. The middle of the picture stays in the middle.
fn without_border(pixels: &[u8]) -> Option<(Vec<u8>, usize)> {
    let clear = |x: usize, y: usize| pixels[(y * SIDE + x) * 4 + 3] == 0;
    let edge = (0..SIDE / 2).find(|&edge| {
        let last = SIDE - 1 - edge;
        (edge..=last).any(|i| !clear(i, edge) || !clear(i, last) || !clear(edge, i) || !clear(last, i))
    })?;
    // The next sizes need a side that is a multiple of four.
    let edge = edge / 2 * 2;
    let side = SIDE - 2 * edge;
    let rows = (edge..edge + side).flat_map(|y| {
        let start = (y * SIDE + edge) * 4;
        &pixels[start..start + side * 4]
    });
    Some((rows.copied().collect(), side))
}

/// Makes one pixel from each four. A clear pixel adds no color.
fn half(pixels: &[u8], side: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels.len() / 4);
    for y in (0..side).step_by(2) {
        for x in (0..side).step_by(2) {
            let four = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(dx, dy)| ((y + dy) * side + x + dx) * 4);
            let alpha: u32 = four.iter().map(|&at| u32::from(pixels[at + 3])).sum();
            for channel in 0..3 {
                let sum: u32 = four.iter().map(|&at| u32::from(pixels[at + channel]) * u32::from(pixels[at + 3])).sum();
                out.push((sum + alpha / 2).checked_div(alpha).unwrap_or(0) as u8);
            }
            out.push(((alpha + 2) / 4) as u8);
        }
    }
    out
}
