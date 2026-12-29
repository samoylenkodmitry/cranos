use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use super::texture::{CranosTexture, read_texture_bgra_into};

/// 3-slot offscreen `wgpu::Texture` swapchain presented to UEFI GOP scanout without drawing
/// directly into visible framebuffer memory.
///
/// Guarantees:
/// - `front_idx`, `back_idx`, and `flips` advance ONLY AFTER `present_vram_to_gop_paced`
///   succeeds with `!skipped_busy`. On busy/error, the previous front stays intact and the
///   same rendered back buffer retries cleanly.
/// - 3 slots allow capture readers to pin `front_idx` across subsequent flips.
#[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
pub struct DoubleBufferedTarget {
    textures: [wgpu::Texture; 3],
    views: [wgpu::TextureView; 3],
    front_idx: usize,
    back_idx: usize,
    width: u32,
    height: u32,
    flips: u64,
    skipped_presents: u64,
    readback_scratch: Vec<u8>,
}

#[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
impl DoubleBufferedTarget {
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Self {
        let make = |label| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (t0, v0) = make("cranos_swap_0");
        let (t1, v1) = make("cranos_swap_1");
        let (t2, v2) = make("cranos_swap_2");
        Self {
            textures: [t0, t1, t2],
            views: [v0, v1, v2],
            front_idx: 0,
            back_idx: 1,
            width,
            height,
            flips: 0,
            skipped_presents: 0,
            readback_scratch: Vec::new(),
        }
    }

    pub fn back(&self) -> (&wgpu::Texture, &wgpu::TextureView) {
        (&self.textures[self.back_idx], &self.views[self.back_idx])
    }

    pub fn flips(&self) -> u64 {
        self.flips
    }

    fn advance_front(&mut self, presented_slot: usize) {
        self.front_idx = presented_slot;
        self.back_idx = (presented_slot + 1) % self.textures.len();
        self.flips += 1;
    }

    pub fn flip_paced(
        &mut self,
        present_gop: bool,
        pace_vsync: bool,
    ) -> Result<Option<crate::nvgpu_ui::PresentStats>, String> {
        let completed = self.back_idx;
        if !present_gop {
            self.advance_front(completed);
            return Ok(None);
        }
        if !crate::nvgpu_ui::is_ready() {
            read_texture_bgra_into(&self.textures[completed], &mut self.readback_scratch);
            match crate::virtio_gpu::present_2d(
                self.width,
                self.height,
                &self.readback_scratch,
                true,
            ) {
                Ok(elapsed_us) => {
                    self.advance_front(completed);
                    return Ok(Some(crate::nvgpu_ui::PresentStats {
                        elapsed_us,
                        skipped_busy: false,
                        present_seq: self.flips,
                    }));
                }
                Err(err) => {
                    self.skipped_presents += 1;
                    return Err(err);
                }
            }
        }
        let Some(ct) = self.textures[completed].as_custom::<CranosTexture>() else {
            return Err(String::from("swapchain slot is not a CranosTexture"));
        };
        let is_bl = ct.inner.active_bl.load(Ordering::Acquire);
        let (src_va, stride) = if is_bl {
            let Some(bl) = ct.inner.bl_vram.lock().ok().and_then(|g| *g) else {
                return Err(String::from(
                    "swapchain slot missing block-linear VRAM backing",
                ));
            };
            (bl.gpu_va, ct.inner.bl_row_stride)
        } else {
            let Some(v) = ct.inner.vram else {
                return Err(String::from("swapchain slot missing pitch VRAM backing"));
            };
            (v.gpu_va, ct.inner.pitch_bytes)
        };
        let stats = crate::nvgpu_ui::present_vram_to_gop_paced(
            src_va,
            stride,
            self.width,
            self.height,
            is_bl,
            pace_vsync,
        )?;
        // Commit front_idx and flips ONLY AFTER presentation actually succeeded!
        if stats.skipped_busy {
            self.skipped_presents += 1;
        } else {
            self.advance_front(completed);
        }
        Ok(Some(stats))
    }

    pub fn readback_front_pixels(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.readback_front_pixels_into(&mut out);
        out
    }

    pub fn readback_front_pixels_into(&self, out: &mut Vec<u8>) {
        read_texture_bgra_into(&self.textures[self.front_idx], out);
    }
}
