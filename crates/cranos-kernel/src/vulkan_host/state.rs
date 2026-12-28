use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::cpu;
use crate::nvgpu;
use crate::nvgpu_exec;
use crate::nvgpu_kernels::NvKernelBlob;
use crate::nvgpu_ui;
use crate::sync::SpinMutex;
use crate::vram_arbiter::{self, UiVramSlice};
use cranos_runtime::live_surface_batch::FlatHandleMap;
use cranos_runtime::vulkan::{
    BandPresentOutcome, CompositeDestination, CompositeRectCall, PhysicalDeviceProperties,
    PresentSubrectCall, SurfacePresentPlan, VenusBackend, VenusPresentOp, VkDeviceMemory, VkResult,
    VramSlab, VulkanDeviceState, execute_direct_dma_bands,
};

pub(super) static VULKAN_SLAB: SpinMutex<Option<UiVramSlice>> = SpinMutex::new(None);
pub(super) static BENCH_BUSY: AtomicBool = AtomicBool::new(false);
pub(super) static TOTAL_SUBMITS: AtomicU64 = AtomicU64::new(0);
pub(super) static TOTAL_RENDER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(super) static TOTAL_COMPUTE_DISPATCHES: AtomicU64 = AtomicU64::new(0);
pub(super) static TOTAL_DMA_COPIES: AtomicU64 = AtomicU64::new(0);
pub(super) static TOTAL_ZERO_COPY_PRESENTS: AtomicU64 = AtomicU64::new(0);
pub(super) static TOTAL_VENUS_CMDS: AtomicU64 = AtomicU64::new(0);
pub(super) static LAST_RENDER_US: AtomicU64 = AtomicU64::new(0);
pub(super) static LAST_COMPUTE_US: AtomicU64 = AtomicU64::new(0);
pub(super) static LAST_DMA_US: AtomicU64 = AtomicU64::new(0);
pub(super) static LAST_PRESENT_US: AtomicU64 = AtomicU64::new(0);
pub(super) static LAST_VENUS_US: AtomicU64 = AtomicU64::new(0);

/// Resets cached Vulkan slab handle after GPU teardown/re-init.
pub fn reset_slab() {
    *VULKAN_SLAB.lock() = None;
}

pub(super) fn gpu_leased_to_vm() -> bool {
    crate::gpu_bridge::is_service_ready()
        || crate::gpu_bridge::is_service_stopping()
        || crate::gpu_bridge::is_direct_gpu_active()
}

/// Ensures bare-metal Turing GSP-RM + `nvgpu_exec` + `nvgpu_ui` + `0xC597` 3D engine are live.
/// Refuses to interfere if an active Linux `gpu-service` VM currently owns PCIe passthrough.
pub fn ensure_turing_ready() -> Result<u64, String> {
    if gpu_leased_to_vm() {
        return Err(String::from(
            "GPU is currently leased to Linux gpu-service VM; stop Venus guest apps first",
        ));
    }
    let t0 = cpu::now_nanos();
    if !nvgpu_exec::is_compute_ready() || !nvgpu_ui::is_ready() {
        let _ = nvgpu::init_gsp()?;
    }
    if !vram_arbiter::can_submit_ui_gpu() {
        return Err(String::from("GPU busy with LLM decode batch or not ready"));
    }
    nvgpu_exec::with_compute(|st| st.ensure_turing_3d())?;
    Ok(cpu::now_nanos().saturating_sub(t0) / 1000)
}

pub(super) fn ensure_vulkan_slab() -> Result<UiVramSlice, String> {
    let mut guard = VULKAN_SLAB.lock();
    if let Some(slice) = *guard {
        return Ok(slice);
    }
    let slab_bytes = vram_arbiter::vulkan_slab_bytes();
    let slice = vram_arbiter::alloc_ui_vram(slab_bytes, 4096)?;
    *guard = Some(slice);
    Ok(slice)
}

#[derive(Clone, Copy)]
pub(super) enum NativePipeline {
    Graphics {
        vs_mem: VkDeviceMemory,
        fs_mem: VkDeviceMemory,
        vs_va: u64,
        vs_gprs: u32,
        fs_va: u64,
        fs_gprs: u32,
        alpha_blend: bool,
    },
    Compute {
        prog_mem: VkDeviceMemory,
        prog_va: u64,
        kernel: &'static NvKernelBlob,
        param_bytes: [u8; 64],
        param_len: usize,
        block_x: u32,
    },
}

/// Logical bare-metal CranOS Vulkan device backed by a Turing GPU VRAM slab.
pub struct NativeVulkanDevice {
    pub props: PhysicalDeviceProperties,
    pub state: VulkanDeviceState,
    pub(super) vram: VramSlab,
    pub(super) pipelines: FlatHandleMap<NativePipeline>,
    pub(super) next_pipeline: u64,
    pub(super) submit_pb: Vec<u32>,
    pub(super) submit_transient_vram: Vec<VkDeviceMemory>,
    pub(super) present_calls_scratch: Vec<PresentSubrectCall>,
    pub(super) composite_calls_scratch: Vec<CompositeRectCall>,
    pub(super) venus_replies_scratch: Vec<u8>,
}

pub(super) struct KernelVenusBackend<'a> {
    pub(super) vram: &'a mut VramSlab,
    pub(super) composite_dst: Option<CompositeDestination>,
    pub(super) actual_presents: u64,
}

impl VenusBackend for KernelVenusBackend<'_> {
    fn alloc_vram(
        &mut self,
        state: &mut VulkanDeviceState,
        size_bytes: u64,
        align: u64,
    ) -> Result<VkDeviceMemory, VkResult> {
        self.vram.alloc(state, size_bytes, align)
    }

    fn free_vram(&mut self, state: &mut VulkanDeviceState, memory: VkDeviceMemory) {
        let _ = self.vram.free(state, memory);
    }

    fn on_present(&mut self, op: VenusPresentOp) -> Result<u64, VkResult> {
        let cur_seq = TOTAL_ZERO_COPY_PRESENTS.load(Ordering::Acquire);
        match op.plan {
            SurfacePresentPlan::NoOp => Ok(cur_seq),
            SurfacePresentPlan::DirectDma(calls) => {
                let stats = execute_direct_dma_bands(&calls, false, cur_seq, |call, pace| {
                    let s = nvgpu_ui::present_vram_subrect(
                        call.src_va,
                        call.src_stride_bytes,
                        call.src_x,
                        call.src_y,
                        call.dst_x,
                        call.dst_y,
                        call.width,
                        call.height,
                        pace,
                    )
                    .map_err(|_| VkResult::ErrorDeviceLost)?;
                    Ok(BandPresentOutcome {
                        elapsed_us: s.elapsed_us,
                        skipped_busy: s.skipped_busy,
                        present_seq: s.present_seq,
                    })
                })
                .map_err(|(err, _)| err)?;
                self.actual_presents = self.actual_presents.saturating_add(1);
                Ok(stats.present_seq)
            }
            SurfacePresentPlan::Composite(calls) => {
                let Some(dst) = self.composite_dst else {
                    return Err(VkResult::ErrorFormatNotSupported);
                };
                for call in &calls {
                    nvgpu_ui::composite_vram_rect(
                        dst.dst_va,
                        dst.dst_pitch_px,
                        call.src_va,
                        call.src_pitch_px,
                        call.dst_x,
                        call.dst_y,
                        call.src_x,
                        call.src_y,
                        call.width,
                        call.height,
                        call.blend,
                        call.swap_rb,
                        call.straight_alpha,
                        call.opacity,
                    )
                    .map_err(|_| VkResult::ErrorDeviceLost)?;
                }
                self.actual_presents = self.actual_presents.saturating_add(1);
                Ok(cur_seq.saturating_add(self.actual_presents))
            }
        }
    }
}
