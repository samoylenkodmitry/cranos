use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::future::ready;
use core::pin::Pin;

use wgpu::custom::{
    BindGroupInterface, BindGroupLayoutInterface, DispatchBindGroupLayout, QuerySetInterface,
    RenderPipelineInterface, SamplerInterface, ShaderCompilationInfoFuture, ShaderModuleInterface,
};

use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::{
    InlineCopyList, InlineItemList,
};
use cranos_runtime::shader_handles::{OpaqueShaderHandle, ShaderSourceKind, SurfaceScope};

use crate::nvgpu_3d::{BlendState, TscDesc};
use crate::vram_arbiter::UiVramSlice;

use super::buffer::BufferInner;
use super::stub::StubHandle;
use super::texture::TextureInner;

#[derive(Clone, Copy, Debug)]
pub(in crate::wgpu_custom) struct UploadedStage {
    pub(in crate::wgpu_custom) hdr_va: u64,
    pub(in crate::wgpu_custom) code_bytes: u32,
    pub(in crate::wgpu_custom) num_gprs: u32,
    pub(in crate::wgpu_custom) slm_size: u32,
    pub(in crate::wgpu_custom) const_va: u64,
    pub(in crate::wgpu_custom) const_size: u32,
    pub(in crate::wgpu_custom) hdr_slice: Option<UiVramSlice>,
    pub(in crate::wgpu_custom) const_slice: Option<UiVramSlice>,
}

#[derive(Debug)]
pub(in crate::wgpu_custom) struct CranosShader {
    pub(in crate::wgpu_custom) label: String,
    pub(in crate::wgpu_custom) _word_count: usize,
    pub(in crate::wgpu_custom) _is_passthrough: bool,
    pub(in crate::wgpu_custom) source: Option<(ShaderSourceKind, u64)>,
    pub(in crate::wgpu_custom) handle: Option<OpaqueShaderHandle>,
}

impl ShaderModuleInterface for CranosShader {
    fn get_compilation_info(&self) -> Pin<Box<dyn ShaderCompilationInfoFuture>> {
        Box::pin(ready(wgpu::CompilationInfo {
            messages: Vec::new(),
        }))
    }
}

#[derive(Clone, Copy, Debug)]
pub(in crate::wgpu_custom) struct CranosSampler(pub(in crate::wgpu_custom) TscDesc);
impl SamplerInterface for CranosSampler {}

#[derive(Clone, Debug)]
pub(in crate::wgpu_custom) struct CranosBindGroupLayout(
    pub(in crate::wgpu_custom) InlineCopyList<u32, 8>,
);
impl BindGroupLayoutInterface for CranosBindGroupLayout {}

#[derive(Clone, Debug)]
pub(in crate::wgpu_custom) enum BoundResource {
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
pub(in crate::wgpu_custom) struct CranosBindGroup(
    pub(in crate::wgpu_custom) Arc<InlineItemList<BoundResource, 8>>,
);
impl BindGroupInterface for CranosBindGroup {}

#[derive(Debug)]
pub(in crate::wgpu_custom) struct RenderPipelineData {
    pub(in crate::wgpu_custom) owner_surface: SurfaceScope,
    pub(in crate::wgpu_custom) vs_handle: Option<OpaqueShaderHandle>,
    pub(in crate::wgpu_custom) fs_handle: Option<OpaqueShaderHandle>,
    pub(in crate::wgpu_custom) vs: Option<UploadedStage>,
    pub(in crate::wgpu_custom) fs: Option<UploadedStage>,
    pub(in crate::wgpu_custom) vs_tag: String,
    pub(in crate::wgpu_custom) fs_tag: String,
    pub(in crate::wgpu_custom) vertex_streams: InlineCopyList<(u32, bool), 8>,
    pub(in crate::wgpu_custom) vertex_attrs: InlineCopyList<(u32, u32), 16>,
    pub(in crate::wgpu_custom) blend: Option<BlendState>,
    pub(in crate::wgpu_custom) depth_test: bool,
    pub(in crate::wgpu_custom) depth_write: bool,
    pub(in crate::wgpu_custom) depth_func: u32,
    pub(in crate::wgpu_custom) topology: u32,
    pub(in crate::wgpu_custom) quad_composite_blend: Option<bool>,
}

#[derive(Clone, Debug)]
pub(in crate::wgpu_custom) struct CranosRenderPipeline(
    pub(in crate::wgpu_custom) Arc<RenderPipelineData>,
);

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
pub(in crate::wgpu_custom) struct CranosQuerySet {
    pub(in crate::wgpu_custom) ty: wgpu::QueryType,
    pub(in crate::wgpu_custom) count: u32,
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
