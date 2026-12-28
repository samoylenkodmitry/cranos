// GPU resource objects (`Buffer`, `Texture`, `Sampler`, `BindGroup`, `RenderPipeline`, targets).

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::future::ready;
use core::ops::Range;
use core::pin::Pin;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use wgpu::custom::{
    BindGroupInterface, BindGroupLayoutInterface, BlasCompactCallback, BlasInterface,
    BufferInterface, BufferMapCallback, BufferMappedRangeInterface, ComputePipelineInterface,
    DispatchBindGroupLayout, DispatchBufferMappedRange, DispatchTextureView,
    ExternalTextureInterface, PipelineCacheInterface, PipelineLayoutInterface, QuerySetInterface,
    QueueWriteBufferInterface, RayTracingPipelineInterface, RenderBundleInterface,
    RenderPipelineInterface, SamplerInterface, ShaderCompilationInfoFuture, ShaderModuleInterface,
    SurfaceOutputDetailInterface, TextureInterface, TextureViewInterface, TlasInterface,
};

use crate::nvgpu_3d::{BlendState, TscDesc};
use crate::nvgpu_exec;
use crate::vram_arbiter::{self, UiVramSlice};
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::{
    InlineCopyList, InlineItemList,
};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::strip_row_padding;
use cranos_runtime::shader_handles::{OpaqueShaderHandle, ShaderSourceKind, SurfaceScope};

use super::bench::DRY_RUN_PB_ENCODE;
use super::state::{record_backdrop_readback_denial, recycle_byte_scratch, take_byte_scratch};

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

#[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
pub(super) fn read_texture_bgra_into(tex: &wgpu::Texture, out: &mut Vec<u8>) {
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
#[inline]
pub(super) fn buffer_gpu_span(vram: Option<UiVramSlice>, size: u64) -> Option<(u64, u64)> {
    vram.map(|v| (v.gpu_va, v.size)).or_else(|| {
        DRY_RUN_PB_ENCODE
            .load(Ordering::Relaxed)
            .then_some((0x1000_0000, size))
    })
}

#[derive(Debug, Clone)]
pub(super) struct StubHandle;
impl BindGroupLayoutInterface for StubHandle {}
impl BindGroupInterface for StubHandle {}
impl TextureViewInterface for StubHandle {}
impl SamplerInterface for StubHandle {}
impl PipelineLayoutInterface for StubHandle {}
impl RenderBundleInterface for StubHandle {}
impl TlasInterface for StubHandle {}
impl SurfaceOutputDetailInterface for StubHandle {
    fn texture_discard(&self) {}
    fn texture_release(&self) {}
}
impl ExternalTextureInterface for StubHandle {
    fn destroy(&self) {}
}
impl PipelineCacheInterface for StubHandle {
    fn get_data(&self) -> Option<Vec<u8>> {
        None
    }
}
impl BlasInterface for StubHandle {
    fn prepare_compact_async(&self, _cb: BlasCompactCallback) {}
    fn ready_for_compaction(&self) -> bool {
        false
    }
}
impl RenderPipelineInterface for StubHandle {
    fn get_bind_group_layout(&self, _: u32) -> DispatchBindGroupLayout {
        DispatchBindGroupLayout::custom(StubHandle)
    }
}
impl ComputePipelineInterface for StubHandle {
    fn get_bind_group_layout(&self, _: u32) -> DispatchBindGroupLayout {
        DispatchBindGroupLayout::custom(StubHandle)
    }
    fn get_subgroup_size(&self) -> Option<u32> {
        Some(32)
    }
}
impl RayTracingPipelineInterface for StubHandle {
    fn get_bind_group_layout(&self, _: u32) -> DispatchBindGroupLayout {
        DispatchBindGroupLayout::custom(StubHandle)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct UploadedStage {
    pub(super) hdr_va: u64,
    pub(super) code_bytes: u32,
    pub(super) num_gprs: u32,
    pub(super) slm_size: u32,
    pub(super) const_va: u64,
    pub(super) const_size: u32,
    pub(super) hdr_slice: Option<UiVramSlice>,
    pub(super) const_slice: Option<UiVramSlice>,
}

#[derive(Debug)]
pub(super) struct CranosShader {
    pub(super) label: String,
    pub(super) _word_count: usize,
    pub(super) _is_passthrough: bool,
    pub(super) source: Option<(ShaderSourceKind, u64)>,
    pub(super) handle: Option<OpaqueShaderHandle>,
}
impl ShaderModuleInterface for CranosShader {
    fn get_compilation_info(&self) -> Pin<Box<dyn ShaderCompilationInfoFuture>> {
        Box::pin(ready(wgpu::CompilationInfo {
            messages: Vec::new(),
        }))
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CranosSampler(pub(super) TscDesc);
impl SamplerInterface for CranosSampler {}

#[derive(Clone, Debug)]
pub(super) struct CranosBindGroupLayout(pub(super) InlineCopyList<u32, 8>);
impl wgpu::custom::BindGroupLayoutInterface for CranosBindGroupLayout {}

#[derive(Clone, Debug)]
pub(super) enum BoundResource {
    Buffer {
        binding: u32,
        va: u64,
        buf_end: u64,
        size: u32,
        explicit_size: bool,
        uniform: bool,
        storage: bool,
        dynamic_offset: bool,
        shadow_buf: Option<(Arc<BufferInner>, u64)>,
    },
    Texture {
        binding: u32,
        tex: Arc<TextureInner>,
    },
    Sampler {
        binding: u32,
        tsc: TscDesc,
    },
}

#[derive(Clone, Debug)]
pub(super) struct CranosBindGroup(pub(super) Arc<InlineItemList<BoundResource, 8>>);
impl BindGroupInterface for CranosBindGroup {}

#[derive(Debug)]
pub(super) struct RenderPipelineData {
    pub(super) owner_surface: SurfaceScope,
    pub(super) vs_handle: Option<OpaqueShaderHandle>,
    pub(super) fs_handle: Option<OpaqueShaderHandle>,
    pub(super) vs: Option<UploadedStage>,
    pub(super) fs: Option<UploadedStage>,
    pub(super) vs_tag: String,
    pub(super) fs_tag: String,
    pub(super) vertex_streams: InlineCopyList<(u32, bool), 8>,
    pub(super) vertex_attrs: InlineCopyList<(u32, u32), 16>,
    pub(super) blend: Option<BlendState>,
    pub(super) depth_test: bool,
    pub(super) depth_write: bool,
    pub(super) depth_func: u32,
    pub(super) topology: u32,
    pub(super) quad_composite_blend: Option<bool>,
}

#[derive(Clone, Debug)]
pub(super) struct CranosRenderPipeline(pub(super) Arc<RenderPipelineData>);

impl core::ops::Deref for CranosRenderPipeline {
    type Target = RenderPipelineData;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl RenderPipelineInterface for CranosRenderPipeline {
    fn get_bind_group_layout(&self, _: u32) -> DispatchBindGroupLayout {
        DispatchBindGroupLayout::custom(StubHandle)
    }
}

#[derive(Debug)]
pub(super) struct CranosQuerySet {
    pub(super) ty: wgpu::QueryType,
    pub(super) count: u32,
}
impl QuerySetInterface for CranosQuerySet {
    fn destroy(&self) {}
    fn ty(&self) -> wgpu::QueryType {
        self.ty
    }
    fn count(&self) -> u32 {
        self.count
    }
}

#[derive(Debug)]
pub(super) struct BufferInner {
    pub(super) size: u64,
    pub(super) usage: wgpu::BufferUsages,
    pub(super) vram: Option<UiVramSlice>,
    pub(super) shadow: Mutex<Vec<u8>>,
}

impl Drop for BufferInner {
    fn drop(&mut self) {
        if let Some(v) = self.vram
            && v.pool_alloc_id != 0
        {
            // Free ONLY this buffer's generation-checked allocation without touching any
            // unrelated retired spans in the shared persistent UI pool.
            vram_arbiter::free_persistent_ui_slice(v);
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct CranosBuffer(pub(super) Arc<BufferInner>);

#[derive(Debug)]
struct CranosMappedRange {
    buf: Arc<BufferInner>,
    offset: usize,
    data: Vec<u8>,
    dirty: bool,
}

impl Drop for CranosMappedRange {
    fn drop(&mut self) {
        if self.dirty {
            if let Ok(mut sh) = self.buf.shadow.lock() {
                let end = (self.offset + self.data.len()).min(sh.len());
                if end > self.offset {
                    sh[self.offset..end].copy_from_slice(&self.data[..end - self.offset]);
                }
            }
            if let Some(v) = self.buf.vram
                && vram_arbiter::can_submit_ui_gpu()
            {
                let _ = nvgpu_exec::with_compute(|st| {
                    st.upload_bytes_to_vram(v.gpu_va + self.offset as u64, &self.data)
                });
            }
        }
        recycle_byte_scratch(core::mem::take(&mut self.data));
    }
}

impl BufferMappedRangeInterface for CranosMappedRange {
    unsafe fn read_slice(&self) -> &[u8] {
        &self.data
    }
    unsafe fn write_slice(&mut self) -> wgpu::WriteOnly<'_, [u8]> {
        self.dirty = true;
        unsafe { wgpu::WriteOnly::new(NonNull::from(self.data.as_mut_slice())) }
    }
}

#[derive(Debug)]
pub(super) struct CranosStaging(pub(super) Vec<u8>);
impl Drop for CranosStaging {
    fn drop(&mut self) {
        recycle_byte_scratch(core::mem::take(&mut self.0));
    }
}
impl QueueWriteBufferInterface for CranosStaging {
    fn len(&self) -> usize {
        self.0.len()
    }
    unsafe fn write_slice(&mut self) -> wgpu::WriteOnly<'_, [u8]> {
        unsafe { wgpu::WriteOnly::new(NonNull::from(self.0.as_mut_slice())) }
    }
}

impl BufferInterface for CranosBuffer {
    fn map_async(&self, _mode: wgpu::MapMode, _range: Range<u64>, callback: BufferMapCallback) {
        callback(Ok(()));
    }
    fn get_mapped_range(
        &self,
        sub_range: Range<u64>,
    ) -> Result<DispatchBufferMappedRange, wgpu::MapRangeError> {
        let start = sub_range.start as usize;
        let end = (sub_range.end as usize).min(self.0.size as usize);
        let len = end.saturating_sub(start);
        let mut data = take_byte_scratch(len, false);
        if let Some(v) = self.0.vram
            && vram_arbiter::can_submit_ui_gpu()
            && nvgpu_exec::with_compute(|st| {
                st.download_bytes_from_vram(v.gpu_va + start as u64, &mut data)
            })
            .is_ok()
        {
            return Ok(DispatchBufferMappedRange::custom(CranosMappedRange {
                buf: Arc::clone(&self.0),
                offset: start,
                data,
                dirty: false,
            }));
        }
        let mut copied_shadow = false;
        if let Ok(sh) = self.0.shadow.lock()
            && start + len <= sh.len()
        {
            data.copy_from_slice(&sh[start..start + len]);
            copied_shadow = true;
        }
        if !copied_shadow {
            data.fill(0);
        }
        Ok(DispatchBufferMappedRange::custom(CranosMappedRange {
            buf: Arc::clone(&self.0),
            offset: start,
            data,
            dirty: false,
        }))
    }
    fn unmap(&self) {}
    fn destroy(&self) {}
    fn size(&self) -> u64 {
        self.0.size
    }
    fn usage(&self) -> wgpu::BufferUsages {
        self.0.usage
    }
}

#[derive(Debug)]
pub(super) struct TextureInner {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) pitch_bytes: u32,
    pub(super) bl_row_stride: u32,
    pub(super) bpp: u32,
    pub(super) bgra: bool,
    pub(super) depth_format: Option<u32>,
    pub(super) vram: Option<UiVramSlice>,
    pub(super) bl_vram: Mutex<Option<UiVramSlice>>,
    pub(super) active_bl: AtomicBool,
    pub(super) scoped_backdrop: AtomicBool,
    pub(super) shadow: Mutex<Vec<u8>>,
}

impl TextureInner {
    pub(super) fn ensure_bl_vram(&self) -> Option<UiVramSlice> {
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
pub(super) struct CranosTextureView(pub(super) Arc<TextureInner>);
impl TextureViewInterface for CranosTextureView {}

#[derive(Debug)]
pub(super) struct CranosTexture {
    pub(super) size: wgpu::Extent3d,
    pub(super) mip_level_count: u32,
    pub(super) sample_count: u32,
    pub(super) dimension: wgpu::TextureDimension,
    pub(super) format: wgpu::TextureFormat,
    pub(super) usage: wgpu::TextureUsages,
    pub(super) view_dim: Option<wgpu::TextureViewDimension>,
    pub(super) inner: Arc<TextureInner>,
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
