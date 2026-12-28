use alloc::sync::Arc;
use alloc::vec;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use wgpu::custom::{DispatchBuffer, DispatchSampler, DispatchTexture};

use crate::nvgpu_3d::{SamplerAddress, SamplerFilter, TscDesc};
use crate::nvgpu_exec;
use crate::vram_arbiter;

use super::super::render_pass::{depth_format_info, map_compare};
use super::super::resources::{
    BufferInner, CranosBuffer, CranosSampler, CranosTexture, TextureInner,
};
use super::super::state::GLOBAL_STATS;
use super::backend::CranosDevice;

impl CranosDevice {
    pub(super) fn build_buffer(&self, desc: &wgpu::BufferDescriptor<'_>) -> DispatchBuffer {
        GLOBAL_STATS.buffers.fetch_add(1, Ordering::Relaxed);
        let alloc_bytes = desc.size.max(256).div_ceil(256) * 256;
        let vram = if nvgpu_exec::is_compute_ready() {
            vram_arbiter::alloc_ui_vram(alloc_bytes, 256).ok()
        } else {
            None
        };
        if vram.is_some() {
            GLOBAL_STATS.vram_buffers.fetch_add(1, Ordering::Relaxed);
        }
        DispatchBuffer::custom(CranosBuffer(Arc::new(BufferInner {
            size: desc.size,
            usage: desc.usage,
            vram,
            shadow: Mutex::new(vec![0u8; desc.size as usize]),
        })))
    }

    pub(super) fn build_texture(&self, desc: &wgpu::TextureDescriptor<'_>) -> DispatchTexture {
        GLOBAL_STATS.textures.fetch_add(1, Ordering::Relaxed);
        let depth_info = depth_format_info(desc.format);
        let (depth_format, bpp, pte_kind) = match depth_info {
            Some((f, b, k)) => (Some(f), b, k),
            None => (
                None,
                if matches!(
                    desc.format,
                    wgpu::TextureFormat::R8Unorm
                        | wgpu::TextureFormat::R8Snorm
                        | wgpu::TextureFormat::R8Uint
                        | wgpu::TextureFormat::R8Sint
                ) {
                    1u32
                } else {
                    4u32
                },
                0u8,
            ),
        };
        let (pitch_bytes, bytes) = if depth_format.is_some() {
            let row_b = desc.size.width.saturating_mul(bpp).div_ceil(64) * 64;
            let h_gob = desc.size.height.div_ceil(8) * 8;
            let total = (row_b as u64)
                .saturating_mul(h_gob as u64)
                .saturating_mul(desc.size.depth_or_array_layers as u64);
            (row_b, total)
        } else {
            // Turing `0xC597` linear color targets require 128-byte pitch alignment (Mesa `nil/image.rs`).
            let pitch = desc.size.width.saturating_mul(bpp).div_ceil(128) * 128;
            let total = (pitch as u64)
                .saturating_mul(desc.size.height as u64)
                .saturating_mul(desc.size.depth_or_array_layers as u64);
            (pitch, total)
        };
        let vram = if nvgpu_exec::is_compute_ready() {
            vram_arbiter::alloc_ui_vram_kind(bytes, 4096, pte_kind).ok()
        } else {
            None
        };
        if vram.is_some() {
            GLOBAL_STATS.vram_textures.fetch_add(1, Ordering::Relaxed);
        }
        let bgra = matches!(
            desc.format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let shadow_len = if depth_format.is_some() {
            0
        } else {
            (pitch_bytes as usize).saturating_mul(desc.size.height as usize)
        };
        DispatchTexture::custom(CranosTexture {
            size: desc.size,
            mip_level_count: desc.mip_level_count,
            sample_count: desc.sample_count,
            dimension: desc.dimension,
            format: desc.format,
            usage: desc.usage,
            view_dim: desc.texture_binding_view_dimension,
            inner: Arc::new(TextureInner {
                width: desc.size.width,
                height: desc.size.height,
                pitch_bytes,
                bl_row_stride: desc.size.width.saturating_mul(bpp).div_ceil(64) * 64,
                bpp,
                bgra,
                depth_format,
                vram,
                bl_vram: Mutex::new(None),
                active_bl: AtomicBool::new(false),
                scoped_backdrop: AtomicBool::new(false),
                shadow: Mutex::new(vec![0u8; shadow_len]),
            }),
        })
    }

    pub(super) fn build_sampler(&self, desc: &wgpu::SamplerDescriptor<'_>) -> DispatchSampler {
        let map_addr = |m: wgpu::AddressMode| match m {
            wgpu::AddressMode::Repeat => SamplerAddress::Wrap,
            wgpu::AddressMode::MirrorRepeat => SamplerAddress::Mirror,
            _ => SamplerAddress::ClampToEdge,
        };
        let map_flt = |f: wgpu::FilterMode| match f {
            wgpu::FilterMode::Linear => SamplerFilter::Linear,
            _ => SamplerFilter::Nearest,
        };
        let mip_linear = desc.mipmap_filter == wgpu::MipmapFilterMode::Linear;
        let mut tsc = TscDesc::new(
            map_addr(desc.address_mode_u),
            map_addr(desc.address_mode_v),
            map_flt(desc.mag_filter),
            map_flt(desc.min_filter),
            mip_linear,
        );
        if let Some(cmp) = desc.compare {
            tsc = tsc.with_depth_compare(map_compare(cmp).saturating_sub(0x0200));
        }
        DispatchSampler::custom(CranosSampler(tsc))
    }
}
