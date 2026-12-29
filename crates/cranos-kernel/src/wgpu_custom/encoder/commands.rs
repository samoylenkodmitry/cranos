use alloc::sync::Arc;
use alloc::vec::Vec;
use std::sync::Mutex;

use wgpu::custom::CommandBufferInterface;

use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::InlineItemList;
use cranos_runtime::wgpu_batch::DynOffsets;

use super::super::resources::{BoundResource, BufferInner, CranosRenderPipeline, TextureInner};

#[derive(Debug, Clone)]
pub(in crate::wgpu_custom) enum PassCmd {
    SetPipeline(CranosRenderPipeline),
    SetBindGroup {
        group: u32,
        entries: Arc<InlineItemList<BoundResource, 8>>,
        dyn_offsets: DynOffsets,
    },
    SetVertexBuffer {
        slot: u32,
        va: u64,
        size: u32,
    },
    SetIndexBuffer {
        va: u64,
        size: u32,
        is_u32: bool,
    },
    SetScissor {
        x: u32,
        y: u32,
        w: u32,
        h: u32,
    },
    SetViewport {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        min_d: f32,
        max_d: f32,
    },
    Draw {
        first: u32,
        count: u32,
        first_inst: u32,
        inst_count: u32,
    },
    DrawIndexed {
        first: u32,
        count: u32,
        base_vertex: i32,
        first_inst: u32,
        inst_count: u32,
    },
}

#[derive(Debug)]
pub(in crate::wgpu_custom) enum RecordedOp {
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
        src_x: u32,
        src_y: u32,
        dst: Arc<TextureInner>,
        dst_x: u32,
        dst_y: u32,
        width: u32,
        rows: u32,
    },
    ComputeDispatch,
    RenderPass {
        target: Option<Arc<TextureInner>>,
        clear_rgba: Option<[f32; 4]>,
        depth_target: Option<Arc<TextureInner>>,
        clear_depth: Option<f32>,
        clear_stencil: Option<u32>,
        cmds: Vec<PassCmd>,
        draws: u64,
    },
}

#[derive(Debug, Default)]
pub(in crate::wgpu_custom) struct CranosCommandBuffer(
    pub(in crate::wgpu_custom) Mutex<Vec<RecordedOp>>,
);

impl CommandBufferInterface for CranosCommandBuffer {}
