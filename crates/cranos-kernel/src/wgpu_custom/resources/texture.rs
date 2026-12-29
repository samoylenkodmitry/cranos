use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use wgpu::custom::{DispatchTextureView, TextureInterface, TextureViewInterface};

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::strip_row_padding;

use crate::nvgpu_exec;
use crate::vram_arbiter::{self, UiVramSlice};

use super::super::state::{
    record_backdrop_readback_denial, recycle_byte_scratch, take_byte_scratch,
};

#[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
pub(in crate::wgpu_custom) fn read_texture_bgra_into(tex: &wgpu::Texture, out: &mut Vec<u8>) {
    let Some(ct) = tex.as_custom::<CranosTexture>() else {
        out.clear();
        return;
    };
    if ct.inner.scoped_backdrop.load(Ordering::Acquire) {
        record_backdrop_readback_denial();
        out.clear();
        return;
    }
    let inner = &ct.inner;
    let row_bytes = (inner.width * inner.bpp) as usize;
    let height = inner.height as usize;
    let total = row_bytes * height;
    out.resize(total, 0);
    if nvgpu_exec::is_compute_ready()
        && vram_arbiter::can_submit_ui_gpu()
        && let Some(pitch_slice) = inner.vram
    {
        if inner.active_bl.load(Ordering::Acquire)
            && let Some(bl) = inner.bl_vram.lock().ok().and_then(|g| *g)
        {
            let _ = nvgpu_exec::with_compute(|st| {
                st.dma_copy_bl_to_pitch_sync(
                    pitch_slice.gpu_va,
                    bl.gpu_va,
                    inner.bl_row_stride,
                    inner.pitch_bytes,
                    row_bytes as u32,
                    inner.height,
                )
            });
        }
        let pitch_bytes = inner.pitch_bytes as usize;
        if pitch_bytes == row_bytes {
            if nvgpu_exec::with_compute(|st| st.download_bytes_from_vram(pitch_slice.gpu_va, out))
                .is_ok()
            {
                return;
            }
        } else {
            let pitch_total = pitch_bytes * height;
            let mut raw = take_byte_scratch(pitch_total, false);
            let ok = nvgpu_exec::with_compute(|st| {
                st.download_bytes_from_vram(pitch_slice.gpu_va, &mut raw)
            })
            .is_ok();
            if ok {
                strip_row_padding(out, row_bytes, &raw, pitch_bytes, height);
            }
            recycle_byte_scratch(raw);
            if ok {
                return;
            }
        }
    }
    if let Ok(sh) = inner.shadow.lock() {
        let n = total.min(sh.len());
        out[..n].copy_from_slice(&sh[..n]);
        if n < total {
            out[n..total].fill(0);
        }
    }
}

#[derive(Debug)]
pub(in crate::wgpu_custom) struct TextureInner {
    pub(in crate::wgpu_custom) width: u32,
    pub(in crate::wgpu_custom) height: u32,
    pub(in crate::wgpu_custom) pitch_bytes: u32,
    pub(in crate::wgpu_custom) bl_row_stride: u32,
    pub(in crate::wgpu_custom) bpp: u32,
    pub(in crate::wgpu_custom) bgra: bool,
    pub(in crate::wgpu_custom) depth_format: Option<u32>,
    pub(in crate::wgpu_custom) vram: Option<UiVramSlice>,
    pub(in crate::wgpu_custom) bl_vram: Mutex<Option<UiVramSlice>>,
    pub(in crate::wgpu_custom) active_bl: AtomicBool,
    pub(in crate::wgpu_custom) scoped_backdrop: AtomicBool,
    pub(in crate::wgpu_custom) shadow: Mutex<Vec<u8>>,
}

impl TextureInner {
    pub(in crate::wgpu_custom) fn ensure_bl_vram(&self) -> Option<UiVramSlice> {
        let mut guard = self.bl_vram.lock().ok()?;
        if guard.is_none() {
            let h_gob = self.height.div_ceil(8) * 8;
            let bytes = (self.bl_row_stride as u64).saturating_mul(h_gob as u64);
            *guard = vram_arbiter::alloc_ui_vram_kind(bytes, 4096, 0x06).ok();
        }
        *guard
    }
}

impl Drop for TextureInner {
    fn drop(&mut self) {
        if let Some(v) = self.vram
            && v.pool_alloc_id != 0
        {
            vram_arbiter::free_persistent_ui_slice(v);
        }
        if let Ok(guard) = self.bl_vram.lock()
            && let Some(bl) = *guard
            && bl.pool_alloc_id != 0
        {
            vram_arbiter::free_persistent_ui_slice(bl);
        }
    }
}

#[derive(Debug)]
pub(in crate::wgpu_custom) struct CranosTextureView(pub(in crate::wgpu_custom) Arc<TextureInner>);
impl TextureViewInterface for CranosTextureView {}

#[derive(Debug)]
pub(in crate::wgpu_custom) struct CranosTexture {
    pub(in crate::wgpu_custom) size: wgpu::Extent3d,
    pub(in crate::wgpu_custom) mip_level_count: u32,
    pub(in crate::wgpu_custom) sample_count: u32,
    pub(in crate::wgpu_custom) dimension: wgpu::TextureDimension,
    pub(in crate::wgpu_custom) format: wgpu::TextureFormat,
    pub(in crate::wgpu_custom) usage: wgpu::TextureUsages,
    pub(in crate::wgpu_custom) view_dim: Option<wgpu::TextureViewDimension>,
    pub(in crate::wgpu_custom) inner: Arc<TextureInner>,
}

impl TextureInterface for CranosTexture {
    fn create_view(&self, _: &wgpu::TextureViewDescriptor<'_>) -> DispatchTextureView {
        DispatchTextureView::custom(CranosTextureView(Arc::clone(&self.inner)))
    }
    fn destroy(&self) {}
    fn size(&self) -> wgpu::Extent3d {
        self.size
    }
    fn mip_level_count(&self) -> u32 {
        self.mip_level_count
    }
    fn sample_count(&self) -> u32 {
        self.sample_count
    }
    fn dimension(&self) -> wgpu::TextureDimension {
        self.dimension
    }
    fn format(&self) -> wgpu::TextureFormat {
        self.format
    }
    fn usage(&self) -> wgpu::TextureUsages {
        self.usage
    }
    fn texture_binding_view_dimension(&self) -> Option<wgpu::TextureViewDimension> {
        self.view_dim
    }
}
