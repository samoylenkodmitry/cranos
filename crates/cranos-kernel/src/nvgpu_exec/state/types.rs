use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::gpu_vas::{GpuVasId, GpuVasToken};
use cranos_runtime::vram_layout::VramLayout;

use crate::nvgpu_card::SharedCardState;

use super::super::channel::GpChannel;
use super::super::mmu::GpuMmu;
use super::super::model_fence::ModelFence;

#[derive(Clone, Copy)]
pub struct LoadedKernels {
    pub vec_add: u64,
    pub bw_read: u64,
    pub repack_q8_0: u64,
    pub embed_q8_0_f32: u64,
    pub rms_norm_quant_q8_0: u64,
    pub quant_f32_to_q8_0: u64,
    pub swiglu_quant_q8_0: u64,
    pub matvec_q8_0_dp4a: u64,
    pub rope_kv_store_f16: u64,
    pub gqa_attn_f16_hd128: u64,
    pub argmax_f32: u64,
    pub ui_aurora_1080p: u64,
    pub ui_composite_rect: u64,
    pub ui_frost_box_h: u64,
    pub ui_frost_box_v_masked: u64,
    pub ui_glass_blur_h: u64,
    pub ui_glass_blur_v_tint: u64,
}

pub(in crate::nvgpu_exec) struct NativeComputeState {
    pub(in crate::nvgpu_exec) arch: cranos_nv::NvArch,
    pub(in crate::nvgpu_exec) classes: cranos_nv::NvClassIds,
    pub(in crate::nvgpu_exec) bar0: u64,
    pub(in crate::nvgpu_exec) mmu: GpuMmu,
    pub(in crate::nvgpu_exec) user_dev: u32,
    pub(in crate::nvgpu_exec) user_subdev: u32,
    pub(in crate::nvgpu_exec) user_vas: u32,
    pub(in crate::nvgpu_exec) priv_gr_ch: u32,
    pub(in crate::nvgpu_exec) user_gr_ch: u32,
    pub(in crate::nvgpu_exec) next_rm_handle: u32,
    pub(in crate::nvgpu_exec) turing_3d_obj: Option<u32>,
    pub(in crate::nvgpu_exec) compute_ch: GpChannel,
    // Keep the arena pinned if the session disappears between submit and poll.
    pub(in crate::nvgpu_exec) model_fence: ModelFence,
    pub(in crate::nvgpu_exec) copy_ch: GpChannel,
    // Reusable single-kernel QMD + cbuf0 slot in coherent sysmem (1 KiB).
    pub(in crate::nvgpu_exec) scratch_qmd_va: u64,
    pub(in crate::nvgpu_exec) scratch_qmd_pa: u64,
    // Reusable 16 MiB coherent sysmem staging buffer for DMA uploads/downloads.
    pub(in crate::nvgpu_exec) stage_sys_va: u64,
    pub(in crate::nvgpu_exec) stage_sys_pa: u64,
    pub(in crate::nvgpu_exec) stage_bytes: usize,
    pub(in crate::nvgpu_exec) remap_failed: bool,
    // Cached read-only 2 MiB-huge-page GPU VA mapping of the host physical Model Arena.
    pub(in crate::nvgpu_exec) arena_ro_map: Option<(u64, u64, u64)>,
    // Tracks dynamic P0 compute boost so native GSP stays at cool idle P8 at rest (#415 point 128).
    pub(in crate::nvgpu_exec) boost_active: bool,
    pub(in crate::nvgpu_exec) boost_refresh_ns: u64,
    // Isolated per-client VAS tracker registration for this bare-metal Turing PDB.
    pub(in crate::nvgpu_exec) vas_id: Option<GpuVasId>,
    // Per-client GMMU domain token for bare-metal native compute client.
    pub(in crate::nvgpu_exec) domain_token: Option<GpuVasToken>,
    // Reusable pushbuffer scratch for `dma_copy_batch_async` (eliminates per-submit heap allocs).
    pub(in crate::nvgpu_exec) copy_pb_scratch: Vec<u32>,
}

pub(in crate::nvgpu_exec) enum ComputeBackend {
    Native(Box<NativeComputeState>),
    Shared(Box<SharedCardState>),
}

pub struct ComputeState {
    pub(in crate::nvgpu_exec) backend: ComputeBackend,
    pub kernels: LoadedKernels,
    pub stage_bytes: usize,
    pub(crate) guest_target_va: u64,
}

impl ComputeState {
    #[inline]
    pub fn is_native(&self) -> bool {
        matches!(self.backend, ComputeBackend::Native(_))
    }

    #[inline]
    pub fn is_shared_card(&self) -> bool {
        matches!(self.backend, ComputeBackend::Shared(_))
    }

    #[inline]
    pub fn is_lost(&self) -> bool {
        match &self.backend {
            ComputeBackend::Native(_) => false,
            ComputeBackend::Shared(s) => s.is_lost(),
        }
    }

    pub(in crate::nvgpu_exec) fn native(&self) -> Result<&NativeComputeState, String> {
        match &self.backend {
            ComputeBackend::Native(n) => Ok(n),
            ComputeBackend::Shared(_) => Err(String::from("native bare-metal GPU required")),
        }
    }

    pub(in crate::nvgpu_exec) fn native_mut(&mut self) -> Result<&mut NativeComputeState, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => Ok(n),
            ComputeBackend::Shared(_) => Err(String::from("native bare-metal GPU required")),
        }
    }

    #[inline]
    pub fn bar0(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => n.bar0,
            ComputeBackend::Shared(_) => 0,
        }
    }

    #[inline]
    pub fn vram_layout(&self) -> VramLayout {
        match &self.backend {
            ComputeBackend::Native(n) => n.mmu.layout,
            ComputeBackend::Shared(_) => panic!("vram_layout requires native bare-metal GPU"),
        }
    }
}
