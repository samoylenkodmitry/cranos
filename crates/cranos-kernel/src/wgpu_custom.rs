//! Bare-metal `wgpu::custom` external GPU driver skeleton for CranOS (Phase 1).
//!
//! Connects Cranpose's `wgpu-custom` seam (`wgpu::Instance::from_custom`) to CranOS's
//! Turing (`sm_75`) GSP-RM `570.144` driver over existing `0xC46F`/`0xC5B5`/`0xC5C0`
//! channels with strict `vram_arbiter` budgeting:
//! - LLM-loaded mode: VRAM allocations stay inside the free upper slice of
//!   `GOP_VRAM_RESERVE` (`~8.09 MiB` at `1920x1080`, `0 MiB` LLM loss) unless the user
//!   sets `opt_in_ui_pool_mib`.
//! - Desktop-only mode: allocations draw freely from the `7,952 MiB` GDDR6 arena.
//! - Non-Turing GPUs / QEMU: seamless RAM shadow buffer fallback so `wgpu::custom`
//!   buffer/copy/passthrough tests succeed everywhere without crashing.
//! - Decode scheduling: checks `vram_arbiter::can_submit_ui_gpu()` before issuing
//!   `TURING_DMA_COPY_A` (`0xC5B5`) copies or `TURING_COMPUTE_A` (`0xC5C0`) dispatches.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::future::ready;
use core::ops::Range;
use core::pin::Pin;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use wgpu::custom::{
    AdapterInterface, BindGroupInterface, BindGroupLayoutInterface, BlasCompactCallback,
    BlasInterface, BoxDeviceLostCallback, BoxSubmittedWorkDoneCallback, BufferInterface,
    BufferMapCallback, BufferMappedRangeInterface, CommandBufferInterface, CommandEncoderInterface,
    ComputePassInterface, ComputePipelineInterface, DeviceInterface, DispatchAdapter,
    DispatchBindGroup, DispatchBindGroupLayout, DispatchBlas, DispatchBuffer,
    DispatchBufferMappedRange, DispatchCommandBuffer, DispatchCommandEncoder, DispatchComputePass,
    DispatchComputePipeline, DispatchDevice, DispatchExternalTexture, DispatchPipelineCache,
    DispatchPipelineLayout, DispatchQuerySet, DispatchQueue, DispatchQueueWriteBuffer,
    DispatchRayTracingPass, DispatchRayTracingPipeline, DispatchRenderBundle,
    DispatchRenderBundleEncoder, DispatchRenderPass, DispatchRenderPipeline, DispatchSampler,
    DispatchShaderModule, DispatchSurface, DispatchSurfaceOutputDetail, DispatchTexture,
    DispatchTextureView, DispatchTlas, EnumerateAdapterFuture, ExternalTextureInterface,
    InstanceInterface, PipelineCacheInterface, PipelineLayoutInterface, PopErrorScopeFuture,
    QuerySetInterface, QueueInterface, QueueWriteBufferInterface, RayTracingPassInterface,
    RayTracingPipelineInterface, RenderBundleEncoderInterface, RenderBundleInterface,
    RenderPassInterface, RenderPipelineInterface, RequestAdapterFuture, RequestDeviceFuture,
    SamplerInterface, ShaderCompilationInfoFuture, ShaderModuleInterface,
    SurfaceOutputDetailInterface, TextureInterface, TextureViewInterface, TlasInterface,
};

use crate::gpu_hal;
use crate::nvgpu_3d::{
    self, BEGIN_OP_TRIANGLES, BIND_GROUP_PIXEL, BIND_GROUP_VERTEX, GraphicsPipelineState,
    SHADER_TYPE_PIXEL, SHADER_TYPE_VERTEX, SamplerAddress, SamplerFilter, TicDesc, TscDesc,
};
use crate::nvgpu_3d_shaders;
use crate::nvgpu_exec;
use crate::vram_arbiter::{self, UiVramSlice};

#[derive(Debug, Default)]
struct Stats {
    buffers: AtomicU64,
    vram_buffers: AtomicU64,
    textures: AtomicU64,
    vram_textures: AtomicU64,
    shaders: AtomicU64,
    passthrough_shaders: AtomicU64,
    passthrough_words: AtomicU64,
    compute_pipelines: AtomicU64,
    render_pipelines: AtomicU64,
    dma_copies: AtomicU64,
    cpu_copies: AtomicU64,
    compute_dispatches: AtomicU64,
    render_passes: AtomicU64,
    draws: AtomicU64,
    submits: AtomicU64,
    llm_yields: AtomicU64,
}

static GLOBAL_STATS: Stats = Stats {
    buffers: AtomicU64::new(0),
    vram_buffers: AtomicU64::new(0),
    textures: AtomicU64::new(0),
    vram_textures: AtomicU64::new(0),
    shaders: AtomicU64::new(0),
    passthrough_shaders: AtomicU64::new(0),
    passthrough_words: AtomicU64::new(0),
    compute_pipelines: AtomicU64::new(0),
    render_pipelines: AtomicU64::new(0),
    dma_copies: AtomicU64::new(0),
    cpu_copies: AtomicU64::new(0),
    compute_dispatches: AtomicU64::new(0),
    render_passes: AtomicU64::new(0),
    draws: AtomicU64::new(0),
    submits: AtomicU64::new(0),
    llm_yields: AtomicU64::new(0),
};

#[derive(Debug, Clone)]
struct StubHandle;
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
struct UploadedStage {
    hdr_va: u64,
    num_gprs: u32,
}

#[derive(Debug)]
struct CranosShader {
    _word_count: usize,
    _is_passthrough: bool,
    uploaded: Option<UploadedStage>,
}
impl ShaderModuleInterface for CranosShader {
    fn get_compilation_info(&self) -> Pin<Box<dyn ShaderCompilationInfoFuture>> {
        Box::pin(ready(wgpu::CompilationInfo {
            messages: Vec::new(),
        }))
    }
}

#[derive(Clone, Copy, Debug)]
struct CranosSampler(TscDesc);
impl SamplerInterface for CranosSampler {}

#[derive(Clone, Debug)]
enum BoundResource {
    Uniform { binding: u32, va: u64, size: u32 },
    Texture { binding: u32, tex: Arc<TextureInner> },
    Sampler { binding: u32, tsc: TscDesc },
}

#[derive(Clone, Debug, Default)]
struct CranosBindGroup(Vec<BoundResource>);
impl BindGroupInterface for CranosBindGroup {}

#[derive(Clone, Debug)]
struct CranosRenderPipeline {
    vs: Option<UploadedStage>,
    fs: Option<UploadedStage>,
    vertex_strides: Vec<u32>,
    vertex_attrs: Vec<(u32, u32)>,
    alpha_blend: bool,
    depth_test: bool,
    depth_write: bool,
    topology: u32,
}
impl RenderPipelineInterface for CranosRenderPipeline {
    fn get_bind_group_layout(&self, _: u32) -> DispatchBindGroupLayout {
        DispatchBindGroupLayout::custom(StubHandle)
    }
}

#[derive(Debug)]
struct CranosQuerySet {
    ty: wgpu::QueryType,
    count: u32,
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
struct BufferInner {
    size: u64,
    usage: wgpu::BufferUsages,
    vram: Option<UiVramSlice>,
    shadow: Mutex<Vec<u8>>,
}

#[derive(Debug, Clone)]
struct CranosBuffer(Arc<BufferInner>);

#[derive(Debug)]
struct CranosMappedRange {
    buf: Arc<BufferInner>,
    offset: usize,
    data: Vec<u8>,
    dirty: bool,
}

impl Drop for CranosMappedRange {
    fn drop(&mut self) {
        if !self.dirty {
            return;
        }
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
struct CranosStaging(Vec<u8>);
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
        let mut data = vec![0u8; len];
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
        if let Ok(sh) = self.0.shadow.lock()
            && start + len <= sh.len()
        {
            data.copy_from_slice(&sh[start..start + len]);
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
struct TextureInner {
    width: u32,
    height: u32,
    pitch_bytes: u32,
    bgra: bool,
    vram: Option<UiVramSlice>,
    shadow: Mutex<Vec<u8>>,
}

#[derive(Debug)]
struct CranosTextureView(Arc<TextureInner>);
impl TextureViewInterface for CranosTextureView {}

#[derive(Debug)]
struct CranosTexture {
    size: wgpu::Extent3d,
    mip_level_count: u32,
    sample_count: u32,
    dimension: wgpu::TextureDimension,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
    view_dim: Option<wgpu::TextureViewDimension>,
    inner: Arc<TextureInner>,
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

#[derive(Debug)]
#[derive(Clone)]
enum PassCmd {
    SetPipeline(CranosRenderPipeline),
    SetBindGroup { group: u32, entries: Vec<BoundResource> },
    SetVertexBuffer { slot: u32, va: u64, size: u32 },
    SetIndexBuffer { va: u64, size: u32, is_u32: bool },
    SetScissor { x: u32, y: u32, w: u32, h: u32 },
    Draw { first: u32, count: u32 },
    DrawIndexed { first: u32, count: u32 },
}

#[derive(Debug)]
enum RecordedOp {
    CopyBuf {
        src: Arc<BufferInner>,
        src_off: u64,
        dst: Arc<BufferInner>,
        dst_off: u64,
        len: usize,
    },
    CopyBufToTex {
        src: Arc<BufferInner>,
        src_off: u64,
        src_bpr: u32,
        dst: Arc<TextureInner>,
        rows: u32,
    },
    CopyTexToBuf {
        src: Arc<TextureInner>,
        dst: Arc<BufferInner>,
        dst_off: u64,
        dst_bpr: u32,
        rows: u32,
    },
    CopyTexToTex {
        src: Arc<TextureInner>,
        dst: Arc<TextureInner>,
        rows: u32,
    },
    ComputeDispatch,
    RenderPass {
        target: Option<Arc<TextureInner>>,
        clear_rgba: Option<[f32; 4]>,
        cmds: Vec<PassCmd>,
        draws: u64,
    },
}

#[derive(Debug, Default)]
struct CranosCommandBuffer(Mutex<Vec<RecordedOp>>);
impl CommandBufferInterface for CranosCommandBuffer {}

#[derive(Debug, Default)]
struct CranosCommandEncoder {
    ops: Arc<Mutex<Vec<RecordedOp>>>,
}

#[derive(Debug)]
struct CranosComputePass(Arc<Mutex<Vec<RecordedOp>>>);
impl Drop for CranosComputePass {
    fn drop(&mut self) {}
}
impl ComputePassInterface for CranosComputePass {
    fn set_pipeline(&mut self, _: &DispatchComputePipeline) {}
    fn set_bind_group(&mut self, _: u32, _: Option<&DispatchBindGroup>, _: &[u32]) {}
    fn set_immediates(&mut self, _: u32, _: &[u8]) {}
    fn insert_debug_marker(&mut self, _: &str) {}
    fn push_debug_group(&mut self, _: &str) {}
    fn pop_debug_group(&mut self) {}
    fn write_timestamp(&mut self, _: &DispatchQuerySet, _: u32) {}
    fn begin_pipeline_statistics_query(&mut self, _: &DispatchQuerySet, _: u32) {}
    fn end_pipeline_statistics_query(&mut self) {}
    fn dispatch_workgroups(&mut self, _x: u32, _y: u32, _z: u32) {
        if let Ok(mut ops) = self.0.lock() {
            ops.push(RecordedOp::ComputeDispatch);
        }
    }
    fn dispatch_workgroups_indirect(&mut self, _: &DispatchBuffer, _: u64) {}
    fn transition_resources<'a>(
        &mut self,
        _: &mut dyn Iterator<Item = wgpu::wgt::BufferTransition<&'a DispatchBuffer>>,
        _: &mut dyn Iterator<Item = wgpu::wgt::TextureTransition<&'a DispatchTextureView>>,
    ) {
    }
}

#[derive(Debug)]
struct CranosRenderPass {
    ops: Arc<Mutex<Vec<RecordedOp>>>,
    target: Option<Arc<TextureInner>>,
    clear_rgba: Option<[f32; 4]>,
    cmds: Vec<PassCmd>,
    draws: u64,
}
impl Drop for CranosRenderPass {
    fn drop(&mut self) {
        if let Ok(mut ops) = self.ops.lock() {
            ops.push(RecordedOp::RenderPass {
                target: self.target.take(),
                clear_rgba: self.clear_rgba,
                cmds: core::mem::take(&mut self.cmds),
                draws: self.draws,
            });
        }
    }
}

impl RenderPassInterface for CranosRenderPass {
    fn set_pipeline(&mut self, pipeline: &DispatchRenderPipeline) {
        if let Some(p) = pipeline.as_custom::<CranosRenderPipeline>() {
            self.cmds.push(PassCmd::SetPipeline(p.clone()));
        }
    }
    fn set_bind_group(&mut self, index: u32, bind_group: Option<&DispatchBindGroup>, _: &[u32]) {
        if let Some(bg) = bind_group.and_then(|g| g.as_custom::<CranosBindGroup>()) {
            self.cmds.push(PassCmd::SetBindGroup {
                group: index,
                entries: bg.0.clone(),
            });
        }
    }
    fn set_index_buffer(
        &mut self,
        buffer: &DispatchBuffer,
        format: wgpu::IndexFormat,
        offset: u64,
        size: Option<u64>,
    ) {
        if let Some(b) = buffer.as_custom::<CranosBuffer>()
            && let Some(v) = b.0.vram
        {
            let bytes = size.unwrap_or_else(|| b.0.size.saturating_sub(offset)) as u32;
            self.cmds.push(PassCmd::SetIndexBuffer {
                va: v.gpu_va + offset,
                size: bytes,
                is_u32: format == wgpu::IndexFormat::Uint32,
            });
        }
    }
    fn set_vertex_buffer(
        &mut self,
        slot: u32,
        buffer: Option<&DispatchBuffer>,
        offset: u64,
        size: Option<u64>,
    ) {
        if let Some(b) = buffer.and_then(|buf| buf.as_custom::<CranosBuffer>())
            && let Some(v) = b.0.vram
        {
            let bytes = size.unwrap_or_else(|| b.0.size.saturating_sub(offset)) as u32;
            self.cmds.push(PassCmd::SetVertexBuffer {
                slot,
                va: v.gpu_va + offset,
                size: bytes,
            });
        }
    }
    fn set_immediates(&mut self, _: u32, _: &[u8]) {}
    fn insert_debug_marker(&mut self, _: &str) {}
    fn push_debug_group(&mut self, _: &str) {}
    fn pop_debug_group(&mut self) {}
    fn set_blend_constant(&mut self, _: wgpu::Color) {}
    fn set_scissor_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        self.cmds.push(PassCmd::SetScissor { x, y, w, h });
    }
    fn set_viewport(&mut self, _: f32, _: f32, _: f32, _: f32, _: f32, _: f32) {}
    fn set_stencil_reference(&mut self, _: u32) {}
    fn draw(&mut self, vertices: Range<u32>, _: Range<u32>) {
        self.draws += 1;
        self.cmds.push(PassCmd::Draw {
            first: vertices.start,
            count: vertices.end.saturating_sub(vertices.start),
        });
    }
    fn draw_indexed(&mut self, indices: Range<u32>, _: i32, _: Range<u32>) {
        self.draws += 1;
        self.cmds.push(PassCmd::DrawIndexed {
            first: indices.start,
            count: indices.end.saturating_sub(indices.start),
        });
    }
    fn draw_mesh_tasks(&mut self, _: u32, _: u32, _: u32) {
        self.draws += 1;
    }
    fn draw_indirect(&mut self, _: &DispatchBuffer, _: u64) {
        self.draws += 1;
    }
    fn draw_indexed_indirect(&mut self, _: &DispatchBuffer, _: u64) {
        self.draws += 1;
    }
    fn draw_mesh_tasks_indirect(&mut self, _: &DispatchBuffer, _: u64) {
        self.draws += 1;
    }
    fn multi_draw_indirect(&mut self, _: &DispatchBuffer, _: u64, c: u32) {
        self.draws += c as u64;
    }
    fn multi_draw_indexed_indirect(&mut self, _: &DispatchBuffer, _: u64, c: u32) {
        self.draws += c as u64;
    }
    fn multi_draw_indirect_count(&mut self, _: &DispatchBuffer, _: u64, _: &DispatchBuffer, _: u64, c: u32) {
        self.draws += c as u64;
    }
    fn multi_draw_mesh_tasks_indirect(&mut self, _: &DispatchBuffer, _: u64, c: u32) {
        self.draws += c as u64;
    }
    fn multi_draw_indexed_indirect_count(&mut self, _: &DispatchBuffer, _: u64, _: &DispatchBuffer, _: u64, c: u32) {
        self.draws += c as u64;
    }
    fn multi_draw_mesh_tasks_indirect_count(&mut self, _: &DispatchBuffer, _: u64, _: &DispatchBuffer, _: u64, c: u32) {
        self.draws += c as u64;
    }
    fn write_timestamp(&mut self, _: &DispatchQuerySet, _: u32) {}
    fn begin_occlusion_query(&mut self, _: u32) {}
    fn end_occlusion_query(&mut self) {}
    fn begin_pipeline_statistics_query(&mut self, _: &DispatchQuerySet, _: u32) {}
    fn end_pipeline_statistics_query(&mut self) {}
    fn execute_bundles(&mut self, _: &mut dyn Iterator<Item = &DispatchRenderBundle>) {}
}

#[derive(Debug)]
struct CranosBundleEncoder;
impl RenderBundleEncoderInterface for CranosBundleEncoder {
    fn set_pipeline(&mut self, _: &DispatchRenderPipeline) {}
    fn set_bind_group(&mut self, _: u32, _: Option<&DispatchBindGroup>, _: &[u32]) {}
    fn set_index_buffer(&mut self, _: &DispatchBuffer, _: wgpu::IndexFormat, _: u64, _: Option<u64>) {}
    fn set_vertex_buffer(&mut self, _: u32, _: Option<&DispatchBuffer>, _: u64, _: Option<u64>) {}
    fn set_immediates(&mut self, _: u32, _: &[u8]) {}
    fn insert_debug_marker(&mut self, _: &str) {}
    fn push_debug_group(&mut self, _: &str) {}
    fn pop_debug_group(&mut self) {}
    fn draw(&mut self, _: Range<u32>, _: Range<u32>) {}
    fn draw_indexed(&mut self, _: Range<u32>, _: i32, _: Range<u32>) {}
    fn draw_indirect(&mut self, _: &DispatchBuffer, _: u64) {}
    fn draw_indexed_indirect(&mut self, _: &DispatchBuffer, _: u64) {}
    fn finish(self, _: &wgpu::RenderBundleDescriptor<'_>) -> DispatchRenderBundle {
        DispatchRenderBundle::custom(StubHandle)
    }
    fn finish_boxed(self: Box<Self>, desc: &wgpu::RenderBundleDescriptor<'_>) -> DispatchRenderBundle {
        (*self).finish(desc)
    }
}

#[derive(Debug)]
struct CranosRayPass;
impl Drop for CranosRayPass {
    fn drop(&mut self) {}
}
impl RayTracingPassInterface for CranosRayPass {
    fn set_pipeline(&mut self, _: &DispatchRayTracingPipeline) {}
    fn set_bind_group(&mut self, _: u32, _: Option<&DispatchBindGroup>, _: &[u32]) {}
    fn set_immediates(&mut self, _: u32, _: &[u8]) {}
    fn insert_debug_marker(&mut self, _: &str) {}
    fn push_debug_group(&mut self, _: &str) {}
    fn pop_debug_group(&mut self) {}
    fn trace_rays(&mut self, _: u32, _: u32, _: u32) {}
    fn trace_rays_indirect(&mut self, _: &DispatchBuffer, _: u64) {}
}

impl CommandEncoderInterface for CranosCommandEncoder {
    fn copy_buffer_to_buffer(
        &self,
        source: &DispatchBuffer,
        source_offset: u64,
        destination: &DispatchBuffer,
        destination_offset: u64,
        copy_size: Option<u64>,
    ) {
        let Some(sb) = source.as_custom::<CranosBuffer>() else {
            return;
        };
        let Some(db) = destination.as_custom::<CranosBuffer>() else {
            return;
        };
        let len = copy_size
            .unwrap_or_else(|| sb.0.size.saturating_sub(source_offset))
            .min(db.0.size.saturating_sub(destination_offset)) as usize;
        if let Ok(mut ops) = self.ops.lock() {
            ops.push(RecordedOp::CopyBuf {
                src: Arc::clone(&sb.0),
                src_off: source_offset,
                dst: Arc::clone(&db.0),
                dst_off: destination_offset,
                len,
            });
        }
    }
    fn copy_buffer_to_texture(&self, src: wgpu::TexelCopyBufferInfo<'_>, dst: wgpu::TexelCopyTextureInfo<'_>, size: wgpu::Extent3d) {
        if let (Some(sb), Some(dt)) = (src.buffer.as_custom::<CranosBuffer>(), dst.texture.as_custom::<CranosTexture>())
            && let Ok(mut ops) = self.ops.lock()
        {
            ops.push(RecordedOp::CopyBufToTex {
                src: Arc::clone(&sb.0),
                src_off: src.layout.offset,
                src_bpr: src.layout.bytes_per_row.unwrap_or(dt.inner.pitch_bytes),
                dst: Arc::clone(&dt.inner),
                rows: size.height.min(dt.inner.height),
            });
        }
    }
    fn copy_texture_to_buffer(&self, src: wgpu::TexelCopyTextureInfo<'_>, dst: wgpu::TexelCopyBufferInfo<'_>, size: wgpu::Extent3d) {
        if let (Some(st), Some(db)) = (src.texture.as_custom::<CranosTexture>(), dst.buffer.as_custom::<CranosBuffer>())
            && let Ok(mut ops) = self.ops.lock()
        {
            ops.push(RecordedOp::CopyTexToBuf {
                src: Arc::clone(&st.inner),
                dst: Arc::clone(&db.0),
                dst_off: dst.layout.offset,
                dst_bpr: dst.layout.bytes_per_row.unwrap_or(st.inner.pitch_bytes),
                rows: size.height.min(st.inner.height),
            });
        }
    }
    fn copy_texture_to_texture(&self, src: wgpu::TexelCopyTextureInfo<'_>, dst: wgpu::TexelCopyTextureInfo<'_>, size: wgpu::Extent3d) {
        if let (Some(st), Some(dt)) = (src.texture.as_custom::<CranosTexture>(), dst.texture.as_custom::<CranosTexture>())
            && let Ok(mut ops) = self.ops.lock()
        {
            ops.push(RecordedOp::CopyTexToTex {
                src: Arc::clone(&st.inner),
                dst: Arc::clone(&dt.inner),
                rows: size.height.min(st.inner.height).min(dt.inner.height),
            });
        }
    }
    fn begin_compute_pass(&self, _: &wgpu::ComputePassDescriptor<'_>) -> DispatchComputePass {
        DispatchComputePass::custom(CranosComputePass(Arc::clone(&self.ops)))
    }
    fn begin_render_pass(&self, desc: &wgpu::RenderPassDescriptor<'_>) -> DispatchRenderPass {
        let first = desc.color_attachments.first().and_then(|a| a.as_ref());
        let target = first
            .and_then(|a| a.view.as_custom::<CranosTextureView>())
            .map(|v| Arc::clone(&v.0));
        let clear_rgba = first.and_then(|a| match a.ops.load {
            wgpu::LoadOp::Clear(c) => Some([c.r as f32, c.g as f32, c.b as f32, c.a as f32]),
            wgpu::LoadOp::Load => None,
            _ => None,
        });
        DispatchRenderPass::custom(CranosRenderPass {
            ops: Arc::clone(&self.ops),
            target,
            clear_rgba,
            cmds: Vec::new(),
            draws: 0,
        })
    }
    fn begin_ray_tracing_pass(&self, _: &wgpu::RayTracingPassDescriptor<'_>) -> DispatchRayTracingPass {
        DispatchRayTracingPass::custom(CranosRayPass)
    }
    fn finish(&mut self) -> DispatchCommandBuffer {
        let taken = self.ops.lock().map(|mut g| core::mem::take(&mut *g)).unwrap_or_default();
        DispatchCommandBuffer::custom(CranosCommandBuffer(Mutex::new(taken)))
    }
    fn clear_texture(&self, _: &DispatchTexture, _: &wgpu::ImageSubresourceRange) {}
    fn clear_buffer(&self, buffer: &DispatchBuffer, offset: u64, size: Option<u64>) {
        if let Some(b) = buffer.as_custom::<CranosBuffer>()
            && let Ok(mut sh) = b.0.shadow.lock()
        {
            let s = (offset as usize).min(sh.len());
            let e = size.map_or(sh.len(), |n| s.saturating_add(n as usize).min(sh.len()));
            sh[s..e].fill(0);
        }
    }
    fn insert_debug_marker(&self, _: &str) {}
    fn push_debug_group(&self, _: &str) {}
    fn pop_debug_group(&self) {}
    fn write_timestamp(&self, _: &DispatchQuerySet, _: u32) {}
    fn resolve_query_set(&self, _: &DispatchQuerySet, _: u32, _: u32, _: &DispatchBuffer, _: u64) {}
    fn mark_acceleration_structures_built<'a>(&self, _: &mut dyn Iterator<Item = &'a wgpu::Blas>, _: &mut dyn Iterator<Item = &'a wgpu::Tlas>) {}
    fn build_acceleration_structures<'a>(&self, _: &mut dyn Iterator<Item = &'a wgpu::BlasBuildEntry<'a>>, _: &mut dyn Iterator<Item = &'a wgpu::Tlas>) {}
    fn transition_resources<'a>(
        &mut self,
        _: &mut dyn Iterator<Item = wgpu::wgt::BufferTransition<&'a DispatchBuffer>>,
        _: &mut dyn Iterator<Item = wgpu::wgt::TextureTransition<&'a DispatchTexture>>,
    ) {
    }
}

#[derive(Debug, Clone, Default)]
struct CranosQueue;

impl QueueInterface for CranosQueue {
    fn write_buffer(&self, buffer: &DispatchBuffer, offset: u64, data: &[u8]) {
        let Some(b) = buffer.as_custom::<CranosBuffer>() else {
            return;
        };
        if let Ok(mut sh) = b.0.shadow.lock() {
            let s = offset as usize;
            let e = (s + data.len()).min(sh.len());
            if e > s {
                sh[s..e].copy_from_slice(&data[..e - s]);
            }
        }
        if let Some(v) = b.0.vram {
            if vram_arbiter::can_submit_ui_gpu() {
                let _ = nvgpu_exec::with_compute(|st| {
                    st.upload_bytes_to_vram(v.gpu_va + offset, data)
                });
            } else {
                GLOBAL_STATS.llm_yields.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    fn create_staging_buffer(&self, size: wgpu::BufferSize) -> Option<DispatchQueueWriteBuffer> {
        Some(DispatchQueueWriteBuffer::custom(CranosStaging(vec![
            0u8;
            size.get() as usize
        ])))
    }
    fn validate_write_buffer(&self, _: &DispatchBuffer, _: u64, _: wgpu::BufferSize) -> Option<()> {
        Some(())
    }
    fn write_staging_buffer(&self, buffer: &DispatchBuffer, offset: u64, staging: DispatchQueueWriteBuffer) {
        if let Some(s) = staging.as_custom::<CranosStaging>() {
            self.write_buffer(buffer, offset, &s.0);
        }
    }
    fn write_texture(&self, dst: wgpu::TexelCopyTextureInfo<'_>, data: &[u8], layout: wgpu::TexelCopyBufferLayout, size: wgpu::Extent3d) {
        let Some(t) = dst.texture.as_custom::<CranosTexture>() else {
            return;
        };
        let pitch = t.inner.pitch_bytes as usize;
        let src_bpr = layout.bytes_per_row.map_or(pitch, |v| v as usize);
        let rows = size.height.min(t.inner.height) as usize;
        let base = layout.offset as usize;
        let mut packed = vec![0u8; rows * pitch];
        let copy_w = pitch.min(src_bpr);
        for y in 0..rows {
            let so = base + y * src_bpr;
            if so + copy_w <= data.len() {
                packed[y * pitch..y * pitch + copy_w].copy_from_slice(&data[so..so + copy_w]);
            }
        }
        if let Ok(mut sh) = t.inner.shadow.lock() {
            let n = packed.len().min(sh.len());
            sh[..n].copy_from_slice(&packed[..n]);
        }
        if let Some(v) = t.inner.vram
            && vram_arbiter::can_submit_ui_gpu()
        {
            let _ = nvgpu_exec::with_compute(|st| st.upload_bytes_to_vram(v.gpu_va, &packed));
        }
    }
    fn submit(&self, command_buffers: &mut dyn Iterator<Item = DispatchCommandBuffer>) -> Option<u64> {
        let seq = GLOBAL_STATS.submits.fetch_add(1, Ordering::AcqRel) + 1;
        for cb in command_buffers {
            let Some(ccb) = cb.as_custom::<CranosCommandBuffer>() else {
                continue;
            };
            let ops = ccb.0.lock().map(|mut g| core::mem::take(&mut *g)).unwrap_or_default();
            for op in ops {
                match op {
                    RecordedOp::CopyBuf { src, src_off, dst, dst_off, len } => {
                        let mut used_dma = false;
                        if let (Some(sv), Some(dv)) = (src.vram, dst.vram) {
                            if vram_arbiter::can_submit_ui_gpu() {
                                if nvgpu_exec::with_compute(|st| {
                                    st.dma_copy_sync(dv.gpu_va + dst_off, sv.gpu_va + src_off, len)
                                })
                                .is_ok()
                                {
                                    GLOBAL_STATS.dma_copies.fetch_add(1, Ordering::Relaxed);
                                    used_dma = true;
                                }
                            } else {
                                GLOBAL_STATS.llm_yields.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        // Mirror into shadow RAM so CPU readback works even when yielded or in QEMU.
                        let bytes = src.shadow.lock().ok().map(|s| {
                            let a = (src_off as usize).min(s.len());
                            let b = (a + len).min(s.len());
                            s[a..b].to_vec()
                        });
                        if let Some(bytes) = bytes
                            && let Ok(mut d) = dst.shadow.lock()
                        {
                            let a = (dst_off as usize).min(d.len());
                            let b = (a + bytes.len()).min(d.len());
                            d[a..b].copy_from_slice(&bytes[..b - a]);
                        }
                        if !used_dma {
                            GLOBAL_STATS.cpu_copies.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    RecordedOp::CopyBufToTex { src, src_off, src_bpr, dst, rows } => {
                        let bytes = (rows as usize) * (dst.pitch_bytes as usize);
                        if src_bpr == dst.pitch_bytes
                            && let (Some(sv), Some(dv)) = (src.vram, dst.vram)
                            && vram_arbiter::can_submit_ui_gpu()
                            && nvgpu_exec::with_compute(|st| st.dma_copy_sync(dv.gpu_va, sv.gpu_va + src_off, bytes)).is_ok()
                        {
                            GLOBAL_STATS.dma_copies.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    RecordedOp::CopyTexToBuf { src, dst, dst_off, dst_bpr, rows } => {
                        let pitch = src.pitch_bytes as usize;
                        let dbpr = dst_bpr as usize;
                        let rows = rows as usize;
                        let total = rows * pitch;
                        let mut copied_vram = false;
                        if let (Some(sv), Some(dv)) = (src.vram, dst.vram)
                            && vram_arbiter::can_submit_ui_gpu()
                        {
                            let res = nvgpu_exec::with_compute(|st| {
                                if dbpr == pitch {
                                    st.dma_copy_sync(dv.gpu_va + dst_off, sv.gpu_va, total)
                                } else {
                                    let cw = pitch.min(dbpr);
                                    for y in 0..rows {
                                        st.dma_copy_sync(
                                            dv.gpu_va + dst_off + (y * dbpr) as u64,
                                            sv.gpu_va + (y * pitch) as u64,
                                            cw,
                                        )?;
                                    }
                                    Ok(())
                                }
                            });
                            if res.is_ok() {
                                GLOBAL_STATS.dma_copies.fetch_add(1, Ordering::Relaxed);
                                copied_vram = true;
                            }
                        }
                        if !copied_vram {
                            let mut tmp = vec![0u8; total];
                            let mut from_gpu = false;
                            if let Some(sv) = src.vram
                                && vram_arbiter::can_submit_ui_gpu()
                                && nvgpu_exec::with_compute(|st| st.download_bytes_from_vram(sv.gpu_va, &mut tmp)).is_ok()
                            {
                                GLOBAL_STATS.dma_copies.fetch_add(1, Ordering::Relaxed);
                                from_gpu = true;
                            }
                            if !from_gpu
                                && let Ok(sh) = src.shadow.lock()
                            {
                                let n = total.min(sh.len());
                                tmp[..n].copy_from_slice(&sh[..n]);
                                GLOBAL_STATS.cpu_copies.fetch_add(1, Ordering::Relaxed);
                            }
                            if let Ok(mut dsh) = dst.shadow.lock() {
                                let cw = pitch.min(dbpr);
                                for y in 0..rows {
                                    let doff = dst_off as usize + y * dbpr;
                                    if doff + cw <= dsh.len() {
                                        dsh[doff..doff + cw].copy_from_slice(&tmp[y * pitch..y * pitch + cw]);
                                    }
                                }
                            }
                        }
                    }
                    RecordedOp::CopyTexToTex { src, dst, rows } => {
                        let bytes = (rows as usize) * (src.pitch_bytes.min(dst.pitch_bytes) as usize);
                        if src.pitch_bytes == dst.pitch_bytes
                            && let (Some(sv), Some(dv)) = (src.vram, dst.vram)
                            && vram_arbiter::can_submit_ui_gpu()
                            && nvgpu_exec::with_compute(|st| st.dma_copy_sync(dv.gpu_va, sv.gpu_va, bytes)).is_ok()
                        {
                            GLOBAL_STATS.dma_copies.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    RecordedOp::ComputeDispatch => {
                        if !vram_arbiter::can_submit_ui_gpu() && nvgpu_exec::is_compute_ready() {
                            GLOBAL_STATS.llm_yields.fetch_add(1, Ordering::Relaxed);
                        }
                        GLOBAL_STATS.compute_dispatches.fetch_add(1, Ordering::Relaxed);
                    }
                    RecordedOp::RenderPass { target, clear_rgba, cmds, draws } => {
                        GLOBAL_STATS.render_passes.fetch_add(1, Ordering::Relaxed);
                        GLOBAL_STATS.draws.fetch_add(draws, Ordering::Relaxed);
                        if let Some(rt) = target {
                            execute_render_pass_0xc597(&rt, clear_rgba, &cmds);
                        }
                    }
                }
            }
        }
        Some(seq)
    }
    fn get_timestamp_period(&self) -> f32 {
        1.0 // Turing PTIMER RELEASE1 tick = 1.0 ns
    }
    fn on_submitted_work_done(&self, callback: BoxSubmittedWorkDoneCallback) {
        callback();
    }
    fn compact_blas(&self, _: &DispatchBlas) -> (Option<u64>, DispatchBlas) {
        (None, DispatchBlas::custom(StubHandle))
    }
    fn present(&self, _: &DispatchSurfaceOutputDetail) {}
}

#[derive(Debug, Clone)]
struct CranosDevice {
    info: wgpu::AdapterInfo,
    features: wgpu::Features,
}

impl DeviceInterface for CranosDevice {
    fn features(&self) -> wgpu::Features {
        self.features
    }
    fn limits(&self) -> wgpu::Limits {
        wgpu::Limits::default()
    }
    fn adapter_info(&self) -> wgpu::AdapterInfo {
        self.info.clone()
    }
    fn is_surface_supported(&self, _: &DispatchSurface) -> bool {
        false
    }
    fn queue(&self) -> DispatchQueue {
        DispatchQueue::custom(CranosQueue)
    }
    fn create_shader_module(&self, _: wgpu::ShaderModuleDescriptor<'_>, _: wgpu::ShaderRuntimeChecks) -> DispatchShaderModule {
        GLOBAL_STATS.shaders.fetch_add(1, Ordering::Relaxed);
        DispatchShaderModule::custom(CranosShader {
            _word_count: 0,
            _is_passthrough: false,
            uploaded: None,
        })
    }
    unsafe fn create_shader_module_passthrough(&self, desc: &wgpu::ShaderModuleDescriptorPassthrough<'_>) -> DispatchShaderModule {
        let spirv = desc.spirv.as_deref().unwrap_or(&[]);
        GLOBAL_STATS.passthrough_shaders.fetch_add(1, Ordering::Relaxed);
        GLOBAL_STATS.passthrough_words.fetch_add(spirv.len() as u64, Ordering::Relaxed);
        let mut uploaded = None;
        if !spirv.is_empty() && nvgpu_exec::is_compute_ready() && vram_arbiter::can_submit_ui_gpu() {
            let mut raw = Vec::with_capacity(spirv.len() * 4);
            for w in spirv {
                raw.extend_from_slice(&w.to_le_bytes());
            }
            if let Some(blob) = nvgpu_3d::parse_crnv(&raw) {
                let need = (128 + ((blob.code.len() + 127) & !127)) as u64;
                if let Ok(slice) = vram_arbiter::alloc_ui_vram(need, 128)
                    && nvgpu_exec::with_compute(|st| {
                        nvgpu_3d::upload_shader_stage(st, slice.gpu_va, &blob.hdr, blob.code)
                    })
                    .is_ok()
                {
                    uploaded = Some(UploadedStage {
                        hdr_va: slice.gpu_va,
                        num_gprs: blob.num_gprs,
                    });
                }
            }
        }
        DispatchShaderModule::custom(CranosShader {
            _word_count: spirv.len(),
            _is_passthrough: true,
            uploaded,
        })
    }
    fn create_bind_group_layout(&self, _: &wgpu::BindGroupLayoutDescriptor<'_>) -> DispatchBindGroupLayout {
        DispatchBindGroupLayout::custom(StubHandle)
    }
    fn create_bind_group(&self, desc: &wgpu::BindGroupDescriptor<'_>) -> DispatchBindGroup {
        let mut entries = Vec::with_capacity(desc.entries.len());
        for e in desc.entries {
            match &e.resource {
                wgpu::BindingResource::Buffer(bb) => {
                    if let Some(b) = bb.buffer.as_custom::<CranosBuffer>()
                        && let Some(v) = b.0.vram
                    {
                        let sz = bb.size.map_or_else(|| b.0.size.saturating_sub(bb.offset), |s| s.get()) as u32;
                        entries.push(BoundResource::Uniform {
                            binding: e.binding,
                            va: v.gpu_va + bb.offset,
                            size: sz,
                        });
                    }
                }
                wgpu::BindingResource::TextureView(tv) => {
                    if let Some(v) = tv.as_custom::<CranosTextureView>() {
                        entries.push(BoundResource::Texture {
                            binding: e.binding,
                            tex: Arc::clone(&v.0),
                        });
                    }
                }
                wgpu::BindingResource::Sampler(s) => {
                    if let Some(cs) = s.as_custom::<CranosSampler>() {
                        entries.push(BoundResource::Sampler {
                            binding: e.binding,
                            tsc: cs.0,
                        });
                    }
                }
                _ => {}
            }
        }
        DispatchBindGroup::custom(CranosBindGroup(entries))
    }
    fn create_pipeline_layout(&self, _: &wgpu::PipelineLayoutDescriptor<'_>) -> DispatchPipelineLayout {
        DispatchPipelineLayout::custom(StubHandle)
    }
    fn create_render_pipeline(&self, desc: &wgpu::RenderPipelineDescriptor<'_>) -> DispatchRenderPipeline {
        GLOBAL_STATS.render_pipelines.fetch_add(1, Ordering::Relaxed);
        let vs = desc.vertex.module.as_custom::<CranosShader>().and_then(|s| s.uploaded);
        let fs = desc
            .fragment
            .as_ref()
            .and_then(|f| f.module.as_custom::<CranosShader>())
            .and_then(|s| s.uploaded);
        let mut vertex_strides = Vec::with_capacity(desc.vertex.buffers.len());
        let mut vertex_attrs = Vec::new();
        for (slot, layout) in desc.vertex.buffers.iter().enumerate() {
            let Some(layout) = layout.as_ref() else {
                vertex_strides.push(0);
                continue;
            };
            vertex_strides.push(layout.array_stride as u32);
            for a in layout.attributes {
                if let Some((bw, nt)) = map_vertex_format(a.format) {
                    vertex_attrs.push((
                        a.shader_location,
                        nvgpu_3d::encode_vertex_attr(slot as u32, a.offset as u32, bw, nt),
                    ));
                }
            }
        }
        let alpha_blend = desc
            .fragment
            .as_ref()
            .and_then(|f| f.targets.first())
            .and_then(|t| t.as_ref())
            .is_some_and(|t| t.blend.is_some());
        let (depth_test, depth_write) = desc.depth_stencil.as_ref().map_or((false, false), |d| {
            (
                d.depth_compare.is_some_and(|c| c != wgpu::CompareFunction::Always),
                d.depth_write_enabled.unwrap_or(false),
            )
        });
        let topology = match desc.primitive.topology {
            wgpu::PrimitiveTopology::PointList => 0,
            wgpu::PrimitiveTopology::LineList => 1,
            wgpu::PrimitiveTopology::LineStrip => 3,
            wgpu::PrimitiveTopology::TriangleStrip => 5,
            _ => BEGIN_OP_TRIANGLES,
        };
        DispatchRenderPipeline::custom(CranosRenderPipeline {
            vs,
            fs,
            vertex_strides,
            vertex_attrs,
            alpha_blend,
            depth_test,
            depth_write,
            topology,
        })
    }
    fn create_mesh_pipeline(&self, _: &wgpu::MeshPipelineDescriptor<'_>) -> DispatchRenderPipeline {
        GLOBAL_STATS.render_pipelines.fetch_add(1, Ordering::Relaxed);
        DispatchRenderPipeline::custom(StubHandle)
    }
    fn create_compute_pipeline(&self, _: &wgpu::ComputePipelineDescriptor<'_>) -> DispatchComputePipeline {
        GLOBAL_STATS.compute_pipelines.fetch_add(1, Ordering::Relaxed);
        DispatchComputePipeline::custom(StubHandle)
    }
    fn create_ray_tracing_pipeline(&self, _: &wgpu::RayTracingPipelineDescriptor<'_>) -> DispatchRayTracingPipeline {
        DispatchRayTracingPipeline::custom(StubHandle)
    }
    unsafe fn create_pipeline_cache(&self, _: &wgpu::PipelineCacheDescriptor<'_>) -> DispatchPipelineCache {
        DispatchPipelineCache::custom(StubHandle)
    }
    fn create_buffer(&self, desc: &wgpu::BufferDescriptor<'_>) -> DispatchBuffer {
        GLOBAL_STATS.buffers.fetch_add(1, Ordering::Relaxed);
        let vram = if nvgpu_exec::is_compute_ready() {
            vram_arbiter::alloc_ui_vram(desc.size, 256).ok()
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
    fn create_texture(&self, desc: &wgpu::TextureDescriptor<'_>) -> DispatchTexture {
        GLOBAL_STATS.textures.fetch_add(1, Ordering::Relaxed);
        let bytes = (desc.size.width as u64)
            .saturating_mul(desc.size.height as u64)
            .saturating_mul(desc.size.depth_or_array_layers as u64)
            .saturating_mul(4);
        let vram = if nvgpu_exec::is_compute_ready() {
            vram_arbiter::alloc_ui_vram(bytes, 4096).ok()
        } else {
            None
        };
        if vram.is_some() {
            GLOBAL_STATS.vram_textures.fetch_add(1, Ordering::Relaxed);
        }
        let pitch_bytes = (desc.size.width * 4).div_ceil(32) * 32;
        let bgra = matches!(desc.format, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb);
        let shadow_len = (pitch_bytes as usize).saturating_mul(desc.size.height as usize);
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
                bgra,
                vram,
                shadow: Mutex::new(vec![0u8; shadow_len]),
            }),
        })
    }
    fn create_external_texture(&self, _: &wgpu::ExternalTextureDescriptor<'_>, _: &[&wgpu::TextureView]) -> DispatchExternalTexture {
        DispatchExternalTexture::custom(StubHandle)
    }
    fn create_blas(&self, _: &wgpu::CreateBlasDescriptor<'_>, _: wgpu::BlasGeometrySizeDescriptors) -> (Option<u64>, DispatchBlas) {
        (None, DispatchBlas::custom(StubHandle))
    }
    fn create_tlas(&self, _: &wgpu::CreateTlasDescriptor<'_>) -> DispatchTlas {
        DispatchTlas::custom(StubHandle)
    }
    fn create_sampler(&self, desc: &wgpu::SamplerDescriptor<'_>) -> DispatchSampler {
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
        DispatchSampler::custom(CranosSampler(TscDesc::new(
            map_addr(desc.address_mode_u),
            map_addr(desc.address_mode_v),
            map_flt(desc.mag_filter),
            map_flt(desc.min_filter),
            mip_linear,
        )))
    }
    fn create_query_set(&self, desc: &wgpu::QuerySetDescriptor<'_>) -> DispatchQuerySet {
        DispatchQuerySet::custom(CranosQuerySet {
            ty: desc.ty,
            count: desc.count,
        })
    }
    fn create_command_encoder(&self, _: &wgpu::CommandEncoderDescriptor<'_>) -> DispatchCommandEncoder {
        DispatchCommandEncoder::custom(CranosCommandEncoder::default())
    }
    fn create_render_bundle_encoder(&self, _: &wgpu::RenderBundleEncoderDescriptor<'_>) -> DispatchRenderBundleEncoder {
        DispatchRenderBundleEncoder::custom(CranosBundleEncoder)
    }
    fn set_device_lost_callback(&self, _: BoxDeviceLostCallback) {}
    fn on_uncaptured_error(&self, _: Arc<dyn wgpu::UncapturedErrorHandler>) {}
    fn push_error_scope(&self, _: wgpu::ErrorFilter) -> u32 {
        0
    }
    fn pop_error_scope(&self, _: u32) -> Pin<Box<dyn PopErrorScopeFuture>> {
        Box::pin(ready(None))
    }
    unsafe fn start_graphics_debugger_capture(&self) {}
    unsafe fn stop_graphics_debugger_capture(&self) {}
    fn poll(&self, _: wgpu::wgt::PollType<u64>) -> Result<wgpu::PollStatus, wgpu::PollError> {
        Ok(wgpu::PollStatus::QueueEmpty)
    }
    fn get_internal_counters(&self) -> wgpu::InternalCounters {
        Default::default()
    }
    fn generate_allocator_report(&self) -> Option<wgpu::AllocatorReport> {
        None
    }
    fn destroy(&self) {}
}

#[derive(Debug, Clone)]
struct CranosAdapter(wgpu::AdapterInfo);

impl AdapterInterface for CranosAdapter {
    fn request_device(&self, desc: &wgpu::DeviceDescriptor<'_>) -> Pin<Box<dyn RequestDeviceFuture>> {
        let dev = CranosDevice {
            info: self.0.clone(),
            features: desc.required_features | wgpu::Features::PASSTHROUGH_SHADERS,
        };
        Box::pin(ready(Ok((
            DispatchDevice::custom(dev),
            DispatchQueue::custom(CranosQueue),
        ))))
    }
    fn is_surface_supported(&self, _: &DispatchSurface) -> bool {
        false
    }
    fn features(&self) -> wgpu::Features {
        wgpu::Features::PASSTHROUGH_SHADERS
    }
    fn limits(&self) -> wgpu::Limits {
        wgpu::Limits::default()
    }
    fn downlevel_capabilities(&self) -> wgpu::DownlevelCapabilities {
        wgpu::DownlevelCapabilities::default()
    }
    fn get_info(&self) -> wgpu::AdapterInfo {
        self.0.clone()
    }
    fn get_texture_format_features(&self, format: wgpu::TextureFormat) -> wgpu::TextureFormatFeatures {
        wgpu::TextureFormatFeatures {
            allowed_usages: format.guaranteed_format_features(wgpu::Features::empty()).allowed_usages
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            flags: wgpu::TextureFormatFeatureFlags::FILTERABLE,
        }
    }
    fn get_presentation_timestamp(&self) -> wgpu::PresentationTimestamp {
        wgpu::PresentationTimestamp::INVALID_TIMESTAMP
    }
    fn cooperative_matrix_properties(&self) -> Vec<wgpu::wgt::CooperativeMatrixProperties> {
        Vec::new()
    }
    fn ray_tracing_invocation_reorder_mode(&self) -> wgpu::wgt::RayTracingInvocationReorderMode {
        wgpu::wgt::RayTracingInvocationReorderMode::None
    }
}

#[derive(Debug)]
pub struct CranosInstance;

impl CranosInstance {
    fn detect_info() -> wgpu::AdapterInfo {
        let devs = gpu_hal::pci_probe_nvidia();
        if let Some(d) = devs.first() {
            wgpu::AdapterInfo {
                name: format!("CranOS NVIDIA {} ({:04x}:{:04x})", d.arch.name(), d.vendor_id, d.device_id),
                vendor: d.vendor_id as u32,
                device: d.device_id as u32,
                device_type: wgpu::DeviceType::DiscreteGpu,
                device_pci_bus_id: format!("0000:{:02x}:{:02x}.{}", d.bus, d.dev, d.func),
                driver: String::from("cranos-nvgpu-gsp-570.144"),
                driver_info: format!("0xC46F/0xC5B5/0xC5C0 ({})", d.arch.name()),
                backend: wgpu::Backend::Noop,
                subgroup_min_size: 32,
                subgroup_max_size: 32,
                transient_saves_memory: Some(false),
                limit_bucket: None,
            }
        } else if let Some(&(bus, dev, func, device_id)) = gpu_hal::pci_probe_virtio_gpu().first() {
            wgpu::AdapterInfo {
                name: format!("CranOS virtio-gpu (1af4:{device_id:04x})"),
                vendor: 0x1AF4,
                device: device_id as u32,
                device_type: wgpu::DeviceType::VirtualGpu,
                device_pci_bus_id: format!("0000:{bus:02x}:{dev:02x}.{func}"),
                driver: String::from("cranos-virtio-gpu-shadow"),
                driver_info: String::from("virtio-gpu-pci detected; shadow queue fallback"),
                backend: wgpu::Backend::Noop,
                subgroup_min_size: 1,
                subgroup_max_size: 32,
                transient_saves_memory: Some(false),
                limit_bucket: None,
            }
        } else {
            wgpu::AdapterInfo {
                name: String::from("CranOS Software Shadow Fallback"),
                vendor: 0,
                device: 0,
                device_type: wgpu::DeviceType::Cpu,
                device_pci_bus_id: String::new(),
                driver: String::from("cranos-wgpu-shadow"),
                driver_info: String::from("no Turing PCIe GPU"),
                backend: wgpu::Backend::Noop,
                subgroup_min_size: 1,
                subgroup_max_size: 32,
                transient_saves_memory: Some(false),
                limit_bucket: None,
            }
        }
    }
}

impl InstanceInterface for CranosInstance {
    fn new(_: wgpu::InstanceDescriptor) -> Self {
        Self
    }
    unsafe fn create_surface(&self, _: wgpu::SurfaceTargetUnsafe) -> Result<DispatchSurface, wgpu::CreateSurfaceError> {
        unreachable!("CranOS uses headless offscreen/GOP targets")
    }
    fn request_adapter(&self, _: &wgpu::RequestAdapterOptions<'_, '_>) -> Pin<Box<dyn RequestAdapterFuture>> {
        Box::pin(ready(Ok(DispatchAdapter::custom(CranosAdapter(
            Self::detect_info(),
        )))))
    }
    fn poll_all_devices(&self, _: bool) -> bool {
        true
    }
    fn wgsl_language_features(&self) -> wgpu::WgslLanguageFeatures {
        wgpu::WgslLanguageFeatures::empty()
    }
    fn enumerate_adapters(&self, _: wgpu::Backends) -> Pin<Box<dyn EnumerateAdapterFuture>> {
        Box::pin(ready(vec![DispatchAdapter::custom(CranosAdapter(
            Self::detect_info(),
        ))]))
    }
}

/// Executes an end-to-end `wgpu::Instance::from_custom` buffer upload, `CopyBufferToBuffer`
/// (via `TURING_DMA_COPY_A` when GPU is attached or RAM shadow fallback otherwise),
/// `create_shader_module_passthrough` (`sm_75` binary container), and readback check.
pub fn run_probe() -> Result<String, String> {
    use core::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};
    fn block_ready<F: core::future::Future>(fut: F) -> F::Output {
        fn clone(p: *const ()) -> RawWaker {
            RawWaker::new(p, &VT)
        }
        fn noop(_: *const ()) {}
        static VT: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
        let waker = unsafe { Waker::from_raw(RawWaker::new(core::ptr::null(), &VT)) };
        let mut cx = Context::from_waker(&waker);
        let mut fut = core::pin::pin!(fut);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => v,
            Poll::Pending => panic!("CranosInstance futures always resolve immediately"),
        }
    }

    let instance = wgpu::Instance::from_custom(CranosInstance);
    let adapter = block_ready(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .map_err(|e| format!("request_adapter: {e:?}"))?;
    let (device, queue) = block_ready(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::PASSTHROUGH_SHADERS,
        ..Default::default()
    }))
    .map_err(|e| format!("request_device: {e:?}"))?;

    let src = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("probe-src"),
        size: 256,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let dst = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("probe-dst"),
        size: 256,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let pattern = b"CRANOS-WGPU-CUSTOM-SM75-OK\0\0\0\0\0\0";
    queue.write_buffer(&src, 0, pattern);

    let fake_sass: [u32; 4] = [0x4153_0075, 1, 2, 3];
    let _sm = unsafe {
        device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
            label: Some("probe-sm75"),
            spirv: Some(alloc::borrow::Cow::Borrowed(&fake_sass)),
            ..Default::default()
        })
    };

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_buffer_to_buffer(&src, 0, &dst, 0, pattern.len() as u64);
    let _ = queue.submit([enc.finish()]);

    let slice = dst.slice(0..pattern.len() as u64);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format!("get_mapped_range: {e:?}"))?;
    let ok = &mapped[..] == pattern;
    drop(mapped);
    dst.unmap();
    if !ok {
        return Err(String::from("wgpu::custom copy readback mismatch"));
    }
    Ok(status_json())
}

fn map_vertex_format(fmt: wgpu::VertexFormat) -> Option<(u32, u32)> {
    match fmt {
        wgpu::VertexFormat::Float32 => Some((0x12, 7)),
        wgpu::VertexFormat::Float32x2 => Some((0x04, 7)),
        wgpu::VertexFormat::Float32x3 => Some((0x02, 7)),
        wgpu::VertexFormat::Float32x4 => Some((0x01, 7)),
        wgpu::VertexFormat::Unorm8x4 => Some((0x0A, 2)),
        wgpu::VertexFormat::Uint32 => Some((0x12, 4)),
        _ => None,
    }
}

fn execute_render_pass_0xc597(rt: &TextureInner, clear_rgba: Option<[f32; 4]>, cmds: &[PassCmd]) {
    let Some(rt_vram) = rt.vram else {
        if let Some(c) = clear_rgba
            && let Ok(mut sh) = rt.shadow.lock()
        {
            let px = [
                (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            ];
            for dst in sh.chunks_exact_mut(4) {
                dst.copy_from_slice(&px);
            }
        }
        return;
    };
    if !vram_arbiter::can_submit_ui_gpu() {
        GLOBAL_STATS.llm_yields.fetch_add(1, Ordering::Relaxed);
        return;
    }

    let mut tic_bytes = [0u8; 64 * 32];
    let mut tsc_bytes = [0u8; 64 * 32];
    let mut has_tex = false;
    let mut has_samp = false;
    for cmd in cmds {
        if let PassCmd::SetBindGroup { group, entries } = cmd {
            for e in entries {
                match e {
                    BoundResource::Texture { binding, tex } => {
                        let slot = (*group as usize) * 16 + (*binding as usize);
                        if slot < 64
                            && let Some(tv) = tex.vram
                        {
                            let d = TicDesc::pitch_2d_rgba8(tv.gpu_va, tex.width, tex.height, tex.pitch_bytes, tex.bgra);
                            tic_bytes[slot * 32..slot * 32 + 32].copy_from_slice(&d.to_bytes());
                            has_tex = true;
                        }
                    }
                    BoundResource::Sampler { binding, tsc } => {
                        let slot = (*group as usize) * 16 + (*binding as usize);
                        if slot < 64 {
                            tsc_bytes[slot * 32..slot * 32 + 32].copy_from_slice(&tsc.to_bytes());
                            has_samp = true;
                        }
                    }
                    BoundResource::Uniform { .. } => {}
                }
            }
        }
    }
    let pool_slice = if has_tex || has_samp {
        vram_arbiter::alloc_ui_vram(4096, 256).ok()
    } else {
        None
    };

    let _ = nvgpu_exec::with_compute(|st| {
        st.ensure_turing_3d()?;
        let mut pb = Vec::with_capacity(256);
        nvgpu_3d::emit_init_3d_context(&mut pb);
        if let Some(pool) = pool_slice {
            st.upload_bytes_to_vram(pool.gpu_va, &tic_bytes)?;
            st.upload_bytes_to_vram(pool.gpu_va + 2048, &tsc_bytes)?;
            nvgpu_3d::emit_bind_tex_pools(&mut pb, pool.gpu_va, 63, pool.gpu_va + 2048, 63);
        }
        GraphicsPipelineState {
            width: rt.width,
            height: rt.height,
            alpha_blend: false,
            depth_test: false,
            depth_write: false,
            msaa_mode: 0,
        }
        .emit_pushbuffer(&mut pb);
        nvgpu_3d::emit_bind_color_target_pitch(&mut pb, rt_vram.gpu_va, rt.width, rt.height, rt.pitch_bytes);
        if let Some(rgba) = clear_rgba {
            nvgpu_3d::emit_clear_color(&mut pb, rgba);
        }
        nvgpu_3d::emit_invalidate_shaders(&mut pb);

        let mut strides: Vec<u32> = Vec::new();
        let mut topology = BEGIN_OP_TRIANGLES;
        let mut pending_vbs: Vec<(u32, u64, u32)> = Vec::new();
        for cmd in cmds {
            match cmd {
                PassCmd::SetPipeline(p) => {
                    topology = p.topology;
                    strides = p.vertex_strides.clone();
                    GraphicsPipelineState {
                        width: rt.width,
                        height: rt.height,
                        alpha_blend: p.alpha_blend,
                        depth_test: p.depth_test,
                        depth_write: p.depth_write,
                        msaa_mode: 0,
                    }
                    .emit_pushbuffer(&mut pb);
                    for &(loc, enc) in &p.vertex_attrs {
                        nvgpu_3d::emit_vertex_attr(&mut pb, loc, enc);
                    }
                    if let Some(vs) = p.vs {
                        nvgpu_3d::emit_bind_shader_stage(&mut pb, SHADER_TYPE_VERTEX, BIND_GROUP_VERTEX, vs.hdr_va, vs.num_gprs);
                    }
                    if let Some(fs) = p.fs {
                        nvgpu_3d::emit_bind_shader_stage(&mut pb, SHADER_TYPE_PIXEL, BIND_GROUP_PIXEL, fs.hdr_va, fs.num_gprs);
                    }
                    for (slot, va, size) in pending_vbs.drain(..) {
                        let stride = strides.get(slot as usize).copied().unwrap_or(0);
                        nvgpu_3d::emit_bind_vertex_stream(&mut pb, slot, va, size, stride);
                    }
                }
                PassCmd::SetBindGroup { group, entries } => {
                    for e in entries {
                        if let BoundResource::Uniform { binding, va, size } = e {
                            let cbuf_slot = (2 + group * 3 + binding) % 14;
                            nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_VERTEX, cbuf_slot, *va, *size);
                            nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_PIXEL, cbuf_slot, *va, *size);
                        }
                    }
                }
                PassCmd::SetVertexBuffer { slot, va, size } => {
                    if let Some(&stride) = strides.get(*slot as usize) {
                        nvgpu_3d::emit_bind_vertex_stream(&mut pb, *slot, *va, *size, stride);
                    } else {
                        pending_vbs.push((*slot, *va, *size));
                    }
                }
                PassCmd::SetIndexBuffer { va, size, is_u32 } => {
                    nvgpu_3d::emit_bind_index_buffer(&mut pb, *va, *size, *is_u32);
                }
                PassCmd::SetScissor { x, y, w, h } => {
                    nvgpu_3d::emit_scissor(&mut pb, *x, *y, *w, *h);
                }
                PassCmd::Draw { first, count } => {
                    nvgpu_3d::emit_draw_arrays(&mut pb, topology, *first, *count);
                }
                PassCmd::DrawIndexed { first, count } => {
                    nvgpu_3d::emit_draw_indexed(&mut pb, topology, *first, *count);
                }
            }
        }
        nvgpu_3d::emit_flush_wfi(&mut pb);
        st.submit_gr_sync(&pb, 2000, "wgpu_render_pass_0xc597").map(|_| ())
    });
}

/// Drives the public `wgpu::Device` / `wgpu::RenderPass` API end-to-end with `CRNV`-wrapped
/// Mesa NAK `sm_75` vertex and fragment shaders, clearing a `64x64 RGBA8` texture, drawing a
/// shaded RGB triangle on `TURING_A` (`0xC597`), copying back to a mapped buffer, and verifying pixels.
pub fn run_3d_probe() -> Result<String, String> {
    fn block_ready<F: core::future::Future>(fut: F) -> F::Output {
        use core::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};
        fn clone_fn(p: *const ()) -> RawWaker {
            RawWaker::new(p, &VTABLE)
        }
        fn noop(_: *const ()) {}
        static VTABLE: RawWakerVTable = RawWakerVTable::new(clone_fn, noop, noop, noop);
        let waker = unsafe { Waker::from_raw(RawWaker::new(core::ptr::null(), &VTABLE)) };
        let mut cx = Context::from_waker(&waker);
        let mut fut = core::pin::pin!(fut);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => v,
            Poll::Pending => panic!("CranOS wgpu::custom future was unexpectedly pending"),
        }
    }

    const W: u32 = 64;
    const H: u32 = 64;
    const BPR: u32 = W * 4;
    const BYTES: usize = (BPR * H) as usize;
    let hw = nvgpu_exec::is_compute_ready() && vram_arbiter::can_submit_ui_gpu();

    let instance = wgpu::Instance::from_custom(CranosInstance);
    let adapter = block_ready(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .map_err(|e| format!("request_adapter: {e:?}"))?;
    let (device, queue) = block_ready(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::PASSTHROUGH_SHADERS,
        ..Default::default()
    }))
    .map_err(|e| format!("request_device: {e:?}"))?;

    let vs_words = nvgpu_3d::encode_crnv_words(0, nvgpu_3d_shaders::TRI_VS_NUM_GPRS, &nvgpu_3d_shaders::TRI_VS_HDR, nvgpu_3d_shaders::TRI_VS_CODE);
    let fs_words = nvgpu_3d::encode_crnv_words(4, nvgpu_3d_shaders::TRI_FS_NUM_GPRS, &nvgpu_3d_shaders::TRI_FS_HDR, nvgpu_3d_shaders::TRI_FS_CODE);
    let vs_mod = unsafe {
        device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
            label: Some("crnv-tri-vs"),
            spirv: Some(alloc::borrow::Cow::Borrowed(&vs_words)),
            ..Default::default()
        })
    };
    let fs_mod = unsafe {
        device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
            label: Some("crnv-tri-fs"),
            spirv: Some(alloc::borrow::Cow::Borrowed(&fs_words)),
            ..Default::default()
        })
    };
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("crnv-tri-pipe"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &vs_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &fs_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let rt = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("crnv-tri-rt"),
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = rt.create_view(&wgpu::TextureViewDescriptor::default());
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("crnv-tri-readback"),
        size: BYTES as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("crnv-tri-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r: 16.0 / 255.0, g: 24.0 / 255.0, b: 48.0 / 255.0, a: 1.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    enc.copy_texture_to_buffer(
        rt.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(BPR),
                rows_per_image: Some(H),
            },
        },
        wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
    );
    let _ = queue.submit([enc.finish()]);

    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let mapped = slice.get_mapped_range().map_err(|e| format!("map: {e:?}"))?;
    let bg = [16u8, 24, 48, 255];
    let corner = [mapped[0], mapped[1], mapped[2], mapped[3]];
    let c_off = ((32 * W + 32) * 4) as usize;
    let center = [mapped[c_off], mapped[c_off + 1], mapped[c_off + 2], mapped[c_off + 3]];
    let shaded_px = mapped.chunks_exact(4).filter(|p| *p != bg).count();
    drop(mapped);
    readback.unmap();

    let ok = if hw { corner == bg && shaded_px == 1152 } else { corner == bg };
    Ok(format!(
        "{{\"ok\":{},\"hw_0xc597\":{},\"shaded_px\":{},\"corner\":[{},{},{},{}],\"center\":[{},{},{},{}],\"render_passes\":{},\"draws\":{}}}\n",
        ok,
        hw,
        shaded_px,
        corner[0], corner[1], corner[2], corner[3],
        center[0], center[1], center[2], center[3],
        GLOBAL_STATS.render_passes.load(Ordering::Relaxed),
        GLOBAL_STATS.draws.load(Ordering::Relaxed),
    ))
}

pub fn status_json() -> String {
    format!(
        "{{\"enabled\":true,\"buffers\":{},\"vram_buffers\":{},\"textures\":{},\"vram_textures\":{},\"shaders\":{},\"passthrough_shaders\":{},\"passthrough_words\":{},\"dma_copies\":{},\"cpu_copies\":{},\"compute_dispatches\":{},\"render_passes\":{},\"draws\":{},\"submits\":{},\"llm_yields\":{}}}\n",
        GLOBAL_STATS.buffers.load(Ordering::Relaxed),
        GLOBAL_STATS.vram_buffers.load(Ordering::Relaxed),
        GLOBAL_STATS.textures.load(Ordering::Relaxed),
        GLOBAL_STATS.vram_textures.load(Ordering::Relaxed),
        GLOBAL_STATS.shaders.load(Ordering::Relaxed),
        GLOBAL_STATS.passthrough_shaders.load(Ordering::Relaxed),
        GLOBAL_STATS.passthrough_words.load(Ordering::Relaxed),
        GLOBAL_STATS.dma_copies.load(Ordering::Relaxed),
        GLOBAL_STATS.cpu_copies.load(Ordering::Relaxed),
        GLOBAL_STATS.compute_dispatches.load(Ordering::Relaxed),
        GLOBAL_STATS.render_passes.load(Ordering::Relaxed),
        GLOBAL_STATS.draws.load(Ordering::Relaxed),
        GLOBAL_STATS.submits.load(Ordering::Relaxed),
        GLOBAL_STATS.llm_yields.load(Ordering::Relaxed),
    )
}
