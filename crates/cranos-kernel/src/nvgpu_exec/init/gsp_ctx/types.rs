use alloc::vec::Vec;

#[derive(Clone, Copy)]
pub(in crate::nvgpu_exec::init) struct PromoteChan {
    pub(in crate::nvgpu_exec::init) client: u32,
    pub(in crate::nvgpu_exec::init) subdev: u32,
    pub(in crate::nvgpu_exec::init) ch_obj: u32,
}

#[derive(Clone, Copy)]
pub(in crate::nvgpu_exec::init) struct GrCtxDesc {
    pub(in crate::nvgpu_exec::init) id: u16,
    pub(in crate::nvgpu_exec::init) size: u64,
    pub(in crate::nvgpu_exec::init) global: bool,
    pub(in crate::nvgpu_exec::init) init: bool,
    pub(in crate::nvgpu_exec::init) ro: bool,
}

pub(in crate::nvgpu_exec::init) struct GoldenGrContext {
    pub(in crate::nvgpu_exec::init) gr_runlist: u32,
    pub(in crate::nvgpu_exec::init) copy_eng: u32,
    pub(in crate::nvgpu_exec::init) copy_runlist: u32,
    pub(in crate::nvgpu_exec::init) priv_gr_ch: u32,
    pub(in crate::nvgpu_exec::init) grctx_descs: [GrCtxDesc; 9],
    pub(in crate::nvgpu_exec::init) golden_bufs: Vec<(u16, u64, u64)>,
}
