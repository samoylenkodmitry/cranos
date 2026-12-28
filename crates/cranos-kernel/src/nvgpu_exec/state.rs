use crate::kprintln;
use crate::nvgpu::flush_dma_pub;
use crate::nvgpu_card::{GpuSysBuf, SharedCardLeaveJob, SharedCardState};
use crate::nvgpu_kernels::NvKernelBlob;
use crate::sync::SpinMutex;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::gpu_vas::{GpuVasId, GpuVasManager};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::write_nvexec_fixed_range_err_into;
use cranos_runtime::vram_layout::VramLayout;

use super::channel::GpChannel;
use super::init::upload_kernel;
use super::mmu::{GpuMmu, PteFlags, align_up};
use super::model_fence::ModelFence;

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

pub(super) struct NativeComputeState {
    pub(super) arch: cranos_nv::NvArch,
    pub(super) classes: cranos_nv::NvClassIds,
    pub(super) bar0: u64,
    pub(super) mmu: GpuMmu,
    pub(super) user_dev: u32,
    pub(super) user_subdev: u32,
    pub(super) user_vas: u32,
    pub(super) priv_gr_ch: u32,
    pub(super) user_gr_ch: u32,
    pub(super) next_rm_handle: u32,
    pub(super) turing_3d_obj: Option<u32>,
    pub(super) compute_ch: GpChannel,
    // Keep the arena pinned if the session disappears between submit and poll.
    pub(super) model_fence: ModelFence,
    pub(super) copy_ch: GpChannel,
    // Reusable single-kernel QMD + cbuf0 slot in coherent sysmem (1 KiB).
    pub(super) scratch_qmd_va: u64,
    pub(super) scratch_qmd_pa: u64,
    // Reusable 16 MiB coherent sysmem staging buffer for DMA uploads/downloads.
    pub(super) stage_sys_va: u64,
    pub(super) stage_sys_pa: u64,
    pub(super) stage_bytes: usize,
    pub(super) remap_failed: bool,
    // Cached read-only 2 MiB-huge-page GPU VA mapping of the host physical Model Arena.
    pub(super) arena_ro_map: Option<(u64, u64, u64)>,
    // Tracks dynamic P0 compute boost so native GSP stays at cool idle P8 at rest (#415 point 128).
    pub(super) boost_active: bool,
    pub(super) boost_refresh_ns: u64,
    // Isolated per-client VAS tracker registration for this bare-metal Turing PDB.
    pub(super) vas_id: Option<GpuVasId>,
    // Per-client GMMU domain token for bare-metal native compute client.
    pub(super) domain_token: Option<cranos_runtime::gpu_vas::GpuVasToken>,
    // Reusable pushbuffer scratch for `dma_copy_batch_async` (eliminates per-submit heap allocs).
    pub(super) copy_pb_scratch: Vec<u32>,
}

pub(super) enum ComputeBackend {
    Native(Box<NativeComputeState>),
    Shared(Box<SharedCardState>),
}

pub struct ComputeState {
    pub(super) backend: ComputeBackend,
    pub kernels: LoadedKernels,
    pub stage_bytes: usize,
    pub(crate) guest_target_va: u64,
}

pub(super) static mut COMPUTE: Option<ComputeState> = None;
static GPU_VAS: SpinMutex<Option<GpuVasManager>> = SpinMutex::new(None);

pub(super) fn with_vas_manager<R>(f: impl FnOnce(&mut GpuVasManager) -> R) -> R {
    let mut guard = GPU_VAS.lock();
    let mgr = guard.get_or_insert_with(GpuVasManager::default);
    f(mgr)
}

/// Returns a read-only JSON snapshot of isolated per-client GPU Virtual Address Spaces,
/// distinct hardware PDBs, physical confinement counters, and pending TLB invalidations.
pub fn vas_status_json() -> String {
    with_vas_manager(|mgr| mgr.status_json(is_compute_ready(), is_shared_compute_ready()))
}

/// Returns a read-only JSON snapshot of the per-client 5-level Turing GMMU VAS domain.
pub fn vas_clients_json() -> String {
    crate::gpu_vas_host::clients_status_json(is_compute_ready(), is_shared_compute_ready())
}

/// Runs the isolated bare-metal per-client GPU VAS & 5-level Turing GMMU verification suite.
pub fn vas_selftest_json() -> String {
    crate::gpu_vas_host::run_selftest_json()
}

pub fn with_compute<R>(
    f: impl FnOnce(&mut ComputeState) -> Result<R, String>,
) -> Result<R, String> {
    let st = unsafe { (*core::ptr::addr_of_mut!(COMPUTE)).as_mut() }
        .ok_or_else(|| String::from("GPU compute engine not initialized (POST /gpu/init first)"))?;
    f(st)
}

/// Returns `true` ONLY when the bare-metal native GSP compute/3D engine owns the GPU.
/// UI/3D/Vulkan/PRAMIN consumers MUST gate on this so they never touch bare-metal registers
/// while `gpu_service` owns the card.
pub fn is_compute_ready() -> bool {
    unsafe {
        (*core::ptr::addr_of!(COMPUTE))
            .as_ref()
            .is_some_and(ComputeState::is_native)
    }
}

/// Sets or clears dynamic P0 compute boost on the native GSP driver (`#415` point 128).
/// Uses a bounded 10 s duration (refreshed every 3 s while computing) and clears explicitly to
/// idle P8 once the last step finishes. No-op when native compute is inactive or on shared card.
pub fn set_compute_boost(active: bool) {
    let Some(st) = (unsafe { (*core::ptr::addr_of_mut!(COMPUTE)).as_mut() }) else {
        return;
    };
    st.set_perf_boost(active);
}

/// Returns `true` while dynamic P0 compute boost is asserted on native GSP.
pub fn is_compute_boost_active() -> bool {
    unsafe {
        (*core::ptr::addr_of!(COMPUTE))
            .as_ref()
            .is_some_and(|st| matches!(&st.backend, ComputeBackend::Native(n) if n.boost_active))
    }
}

/// Queries the live P-state of the native GSP driver (`None` when native compute is inactive).
pub fn native_pstate() -> Option<u32> {
    let st = unsafe { (*core::ptr::addr_of!(COMPUTE)).as_ref()? };
    st.is_native().then(|| st.query_pstate())
}

/// Returns `true` when the shared GPU-service compute worker is open and healthy.
pub fn is_shared_compute_ready() -> bool {
    unsafe {
        (*core::ptr::addr_of!(COMPUTE))
            .as_ref()
            .is_some_and(|st| st.is_shared_card() && !st.is_lost())
    }
}

pub(crate) fn shared_bar0() -> Option<u64> {
    match unsafe { (*core::ptr::addr_of!(COMPUTE)).as_ref() } {
        Some(ComputeState {
            backend: ComputeBackend::Shared(card),
            ..
        }) if !card.is_lost() => Some(card.bar0()),
        _ => None,
    }
}

/// Returns `true` when a shared compute backend is installed but its worker or service died.
pub fn is_shared_compute_lost() -> bool {
    unsafe {
        (*core::ptr::addr_of!(COMPUTE))
            .as_ref()
            .is_some_and(|st| st.is_shared_card() && st.is_lost())
    }
}

/// Returns `true` when either native bare-metal compute OR a healthy shared compute worker is
/// ready for LLM inference.
pub fn is_llm_compute_ready() -> bool {
    is_compute_ready() || is_shared_compute_ready()
}

pub fn is_compute_paused() -> bool {
    crate::nvgpu_card::is_compute_paused()
}

/// Pauses new LLM GPU submissions at a batch boundary and waits for active GPU work to drain,
/// preserving the channel, weights, KV cache, and expert cache (zero replay on resume).
pub fn pause_compute() -> Result<(), String> {
    crate::nvgpu_card::set_compute_paused(true);
    if is_llm_compute_ready()
        && let Err(err) = with_compute(|st| st.drain_idle(2_000))
    {
        crate::nvgpu_card::set_compute_paused(false);
        return Err(err);
    }
    Ok(())
}

/// Resumes LLM GPU submissions immediately on the preserved channel and KV state.
pub fn resume_compute() {
    crate::nvgpu_card::set_compute_paused(false);
}

/// Installs an already opened [`SharedCardState`] into the global compute slot (unless native
/// bare-metal compute took ownership in the meantime).
pub fn install_shared_compute(shared: SharedCardState) -> bool {
    if is_compute_ready() {
        shared.teardown();
        return false;
    }
    if is_shared_compute_ready() || is_shared_compute_lost() {
        teardown_shared();
    }
    let kernels = shared.kernels;
    let stage_bytes = shared.stage_bytes();
    unsafe {
        COMPUTE = Some(ComputeState {
            backend: ComputeBackend::Shared(Box::new(shared)),
            kernels,
            stage_bytes,
            guest_target_va: 0,
        });
    }
    true
}

/// Opens a hardware shared compute worker on the running `gpu_service` if native compute is not
/// active and the service is ready. Rejects `software=true` workers cleanly.
pub fn try_attach_shared_compute() -> bool {
    if is_compute_ready() || is_shared_compute_ready() {
        return true;
    }
    if is_shared_compute_lost() {
        teardown_shared();
    }
    if !crate::gpu_bridge::is_card_service_ready()
        || crate::nvgpu_card::is_shared_card_unsupported()
    {
        return false;
    }
    match SharedCardState::open_hardware() {
        Ok(shared) => install_shared_compute(shared),
        Err(err) => {
            kprintln!("[nvgpu-card] shared compute attach skipped: {}", err);
            false
        }
    }
}

/// Ensures any active shared-card weights `ReadWindow` is unmapped before releasing the model arena.
/// If normal `CardGive` cannot run (e.g. lost worker), tears down the shared compute link first so
/// the worker is reaped before closing the IOMMU window.
pub fn release_shared_weights_window() {
    let need_teardown = unsafe {
        match (*core::ptr::addr_of_mut!(COMPUTE)).as_mut() {
            Some(st) => match &mut st.backend {
                ComputeBackend::Shared(s) => s.ensure_weights_window_closed().is_err(),
                ComputeBackend::Native(_) => false,
            },
            None => false,
        }
    };
    if need_teardown {
        teardown_shared();
    }
}

/// Detaches any installed shared compute backend for non-blocking `CardClose` teardown
/// (leaving native bare-metal compute untouched). Returns `Some(job)` whenever either a shared
/// backend was detached or the underlying `CardLink` is not yet closed.
pub fn begin_teardown_shared() -> Option<SharedCardLeaveJob> {
    crate::nvgpu_card::set_compute_paused(false);
    let is_shared = unsafe {
        (*core::ptr::addr_of!(COMPUTE))
            .as_ref()
            .is_some_and(ComputeState::is_shared_card)
    };
    if is_shared
        && let Some(ComputeState {
            backend: ComputeBackend::Shared(shared),
            ..
        }) = unsafe { (*core::ptr::addr_of_mut!(COMPUTE)).take() }
    {
        return Some(shared.into_leave_job());
    }
    if !crate::gpu_bridge::is_card_link_closed() {
        return Some(SharedCardLeaveJob::start_link_only());
    }
    None
}

/// Tears down only the shared compute backend (leaving native bare-metal compute untouched).
pub fn teardown_shared() {
    crate::nvgpu_card::set_compute_paused(false);
    let is_shared = unsafe {
        (*core::ptr::addr_of!(COMPUTE))
            .as_ref()
            .is_some_and(ComputeState::is_shared_card)
    };
    if is_shared
        && let Some(ComputeState {
            backend: ComputeBackend::Shared(shared),
            ..
        }) = unsafe { (*core::ptr::addr_of_mut!(COMPUTE)).take() }
    {
        shared.teardown();
    }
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

    pub(super) fn native(&self) -> Result<&NativeComputeState, String> {
        match &self.backend {
            ComputeBackend::Native(n) => Ok(n),
            ComputeBackend::Shared(_) => Err(String::from("native bare-metal GPU required")),
        }
    }

    pub(super) fn native_mut(&mut self) -> Result<&mut NativeComputeState, String> {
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

    pub fn alloc_vram_mapped(&mut self, size: u64, align: u64) -> Result<(u64, u64), String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => n.mmu.valloc_vram(size, align, false, false),
            ComputeBackend::Shared(s) => s.alloc_vram_mapped(size),
        }
    }

    pub fn alloc_vram_zeroed_mapped(
        &mut self,
        size: u64,
        align: u64,
    ) -> Result<(u64, u64), String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => n.mmu.valloc_vram(size, align, true, false),
            ComputeBackend::Shared(s) => s.alloc_vram_zeroed_mapped(size),
        }
    }

    /// Allocates one reclaimable VRAM slab (returns `(gpu_va, card_id)` where `card_id` is `0` on native).
    pub fn alloc_vram_slab(&mut self, size: u64, align: u64) -> Result<(u64, u32), String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                let (va, _) = n.mmu.valloc_vram(size, align, false, false)?;
                Ok((va, 0))
            }
            ComputeBackend::Shared(s) => s.alloc_vram_slab(size),
        }
    }

    /// Returns the already-mapped read-only weights GPU VA if present, without issuing any RPC.
    #[inline]
    pub fn weights_window_va(&self, phys: u64, cap: u64) -> Option<u64> {
        match &self.backend {
            ComputeBackend::Native(n) => n
                .arena_ro_map
                .filter(|&(mp, ml, _)| mp == phys && ml >= cap)
                .map(|(_, _, va)| va),
            ComputeBackend::Shared(s) => s.weights_window_va(phys, cap),
        }
    }

    /// Starts non-blocking VRAM slab allocation (`Ok(Some(..))` immediately on native,
    /// `Ok(None)` when an async shared-card `CardTake` was queued; poll with [`poll_vram_slab`]).
    pub fn start_vram_slab(&mut self, size: u64, align: u64) -> Result<Option<(u64, u32)>, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                let (va, _) = n.mmu.valloc_vram(size, align, false, false)?;
                Ok(Some((va, 0)))
            }
            ComputeBackend::Shared(s) => {
                s.start_vram_slab(size)?;
                Ok(None)
            }
        }
    }

    /// Polls an in-flight shared [`start_vram_slab`] without blocking Core 0.
    pub fn poll_vram_slab(&mut self) -> Option<Result<(u64, u32), String>> {
        match &mut self.backend {
            ComputeBackend::Native(_) => None,
            ComputeBackend::Shared(s) => s.poll_vram_slab(),
        }
    }

    /// Starts non-blocking GPU-visible sysmem allocation (`Ok(Some(..))` immediately on native,
    /// `Ok(None)` when an async shared-card `CardTake(Shared)` was queued; poll with [`poll_sys_buf`]).
    pub fn start_sys_buf(&mut self, size: u64, align: u64) -> Result<Option<GpuSysBuf>, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                let sz = align_up(size.max(1), 0x1000);
                let (va, pa) = n.mmu.valloc_sysmem(sz, align)?;
                Ok(Some(GpuSysBuf::from_native(va, pa, sz as usize)))
            }
            ComputeBackend::Shared(s) => {
                s.start_sys_buf(size)?;
                Ok(None)
            }
        }
    }

    /// Polls an in-flight shared [`start_sys_buf`] without blocking Core 0.
    pub fn poll_sys_buf(&mut self) -> Option<Result<GpuSysBuf, String>> {
        match &mut self.backend {
            ComputeBackend::Native(_) => None,
            ComputeBackend::Shared(s) => s.poll_sys_buf(),
        }
    }

    /// Advances one non-blocking VRAM slab allocation (`waiting` tracks an in-flight shared RPC).
    /// Returns `Ok(Some((va, card_id)))` once allocated, or `Ok(None)` while awaiting reply.
    pub fn step_vram_slab(
        &mut self,
        waiting: &mut bool,
        size: u64,
        align: u64,
    ) -> Result<Option<(u64, u32)>, String> {
        if *waiting {
            let Some(res) = self.poll_vram_slab() else {
                return Ok(None);
            };
            *waiting = false;
            res.map(Some)
        } else {
            match self.start_vram_slab(size, align)? {
                Some(v) => Ok(Some(v)),
                None => {
                    *waiting = true;
                    Ok(None)
                }
            }
        }
    }

    /// Advances one non-blocking GPU-visible sysmem allocation (`waiting` tracks an in-flight RPC).
    /// Returns `Ok(Some(buf))` once allocated, or `Ok(None)` while awaiting reply.
    pub fn step_sys_buf(
        &mut self,
        waiting: &mut bool,
        size: u64,
        align: u64,
    ) -> Result<Option<GpuSysBuf>, String> {
        if *waiting {
            let Some(res) = self.poll_sys_buf() else {
                return Ok(None);
            };
            *waiting = false;
            res.map(Some)
        } else {
            match self.start_sys_buf(size, align)? {
                Some(buf) => Ok(Some(buf)),
                None => {
                    *waiting = true;
                    Ok(None)
                }
            }
        }
    }

    /// Returns one shared-card VRAM slab after draining in-flight copy and compute fences.
    pub fn give_vram_slab(&mut self, card_id: u32) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Native(_) => Ok(()),
            ComputeBackend::Shared(s) => s.give_vram_slab(card_id),
        }
    }

    /// Non-blocking check whether all submitted copy and compute work has completed.
    pub fn is_gpu_idle(&mut self) -> Result<bool, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                let c_seq = n.compute_ch.sem_seq;
                let d_seq = n.copy_ch.sem_seq;
                let c_done = c_seq == 0 || {
                    core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
                    let cur =
                        unsafe { core::ptr::read_volatile(n.compute_ch.sem_sys_pa as *const u32) };
                    cur.wrapping_sub(c_seq) < 0x8000_0000
                };
                let d_done = d_seq == 0 || {
                    core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
                    let cur =
                        unsafe { core::ptr::read_volatile(n.copy_ch.sem_sys_pa as *const u32) };
                    cur.wrapping_sub(d_seq) < 0x8000_0000
                };
                Ok(c_done && d_done)
            }
            ComputeBackend::Shared(s) => s.is_gpu_idle(),
        }
    }

    /// Starts an asynchronous shared-card `CardGive` for one VRAM slab without blocking Core 0.
    /// Returns `Ok(true)` immediately on native or if already released, `Ok(false)` while in flight.
    pub fn start_give_vram_slab(&mut self, card_id: u32) -> Result<bool, String> {
        match &mut self.backend {
            ComputeBackend::Native(_) => Ok(true),
            ComputeBackend::Shared(s) => s.start_give_vram_slab(card_id),
        }
    }

    /// Polls an in-flight shared [`Self::start_give_vram_slab`] without blocking Core 0.
    pub fn poll_give_vram_slab(&mut self) -> Option<Result<(), String>> {
        match &mut self.backend {
            ComputeBackend::Native(_) => None,
            ComputeBackend::Shared(s) => s.poll_give_vram_slab(),
        }
    }

    /// Allocates GPU-visible coherent sysmem abstracted behind [`GpuSysBuf`] (contiguous on native,
    /// safe `SharedMemory::enter`-guarded pages on shared GPU service).
    pub fn alloc_sys_buf(&mut self, size: u64, align: u64) -> Result<GpuSysBuf, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                let sz = align_up(size.max(1), 0x1000);
                let (va, pa) = n.mmu.valloc_sysmem(sz, align)?;
                Ok(GpuSysBuf::from_native(va, pa, sz as usize))
            }
            ComputeBackend::Shared(s) => s.alloc_sys_buf(size),
        }
    }

    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    pub(super) fn alloc_vram_kind_inner(
        &mut self,
        size: u64,
        align: u64,
        kind: u8,
        zero: bool,
    ) -> Result<(u64, u64), String> {
        let n = self.native_mut()?;
        let a = align.max(0x1000);
        let sz = align_up(size.max(1), 0x1000);
        let pa = if zero {
            n.mmu.alloc_vram_zeroed(sz, a)?
        } else {
            n.mmu.alloc_vram(sz, a)?
        };
        let va = n.mmu.alloc_va(sz, a);
        n.mmu.map_range_kind(
            va,
            pa,
            sz,
            PteFlags {
                sysmem: false,
                uncached: false,
                priv_bit: false,
                ro_bit: false,
            },
            kind,
        )?;
        Ok((va, pa))
    }

    /// Allocates zeroed VRAM mapped with an explicit Turing `NV_MMU_VER2_PTE_KIND` (`0x06` for `ZF32`).
    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    pub fn alloc_vram_kind_mapped(
        &mut self,
        size: u64,
        align: u64,
        kind: u8,
    ) -> Result<(u64, u64), String> {
        self.alloc_vram_kind_inner(size, align, kind, true)
    }

    /// Allocates unzeroed VRAM mapped with an explicit Turing `NV_MMU_VER2_PTE_KIND`.
    #[allow(dead_code)]
    pub fn alloc_vram_kind_unzeroed_mapped(
        &mut self,
        size: u64,
        align: u64,
        kind: u8,
    ) -> Result<(u64, u64), String> {
        self.alloc_vram_kind_inner(size, align, kind, false)
    }

    /// Maps an alias of the fixed UI VRAM reservation (`[0 .. layout.pt_vram_base)`) using an
    /// explicit Turing `NV_MMU_VER2_PTE_KIND`.
    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    pub fn map_vram_fixed_kind(&mut self, phys: u64, size: u64, kind: u8) -> Result<u64, String> {
        let n = self.native_mut()?;
        let sz = align_up(size.max(1), 0x1000);
        if !n.mmu.layout.covers_fixed_ui_range(phys, sz) {
            let mut msg = String::with_capacity(96);
            write_nvexec_fixed_range_err_into(
                "map_vram_fixed_kind",
                phys,
                sz,
                n.mmu.layout.pt_vram_base,
                &mut msg,
            );
            return Err(msg);
        }
        let va = n.mmu.alloc_va(sz, 0x1000);
        n.mmu.map_range_kind(
            va,
            phys,
            sz,
            PteFlags {
                sysmem: false,
                uncached: false,
                priv_bit: false,
                ro_bit: false,
            },
            kind,
        )?;
        Ok(va)
    }

    /// Maps an existing fixed UI VRAM range inside `[0 .. layout.pt_vram_base)` without
    /// advancing the LLM model VRAM allocation cursor.
    pub fn map_vram_fixed(&mut self, phys: u64, size: u64, uncached: bool) -> Result<u64, String> {
        let n = self.native_mut()?;
        let sz = align_up(size.max(1), 0x1000);
        if !n.mmu.layout.covers_fixed_ui_range(phys, sz) {
            let mut msg = String::with_capacity(96);
            write_nvexec_fixed_range_err_into(
                "map_vram_fixed",
                phys,
                sz,
                n.mmu.layout.pt_vram_base,
                &mut msg,
            );
            return Err(msg);
        }
        let align = if (phys & ((2 << 20) - 1)) == 0 && sz >= (2 << 20) {
            2 << 20
        } else {
            0x1000
        };
        let va = n.mmu.alloc_va(sz, align);
        n.mmu.map_range(
            va,
            phys,
            sz,
            PteFlags {
                sysmem: false,
                uncached,
                priv_bit: false,
                ro_bit: false,
            },
        )?;
        Ok(va)
    }

    /// Maps an existing physically contiguous RAM range (e.g. the 2 MiB-aligned GGUF Model Arena)
    /// read-only into GPU 48-bit VA using 2 MiB huge pages for zero-copy CE DMA expert streaming.
    pub fn map_sysmem_existing_ro(&mut self, phys: u64, size: u64) -> Result<u64, String> {
        let n = self.native_mut()?;
        let align = if (phys & ((2 << 20) - 1)) == 0 && size >= (2 << 20) {
            2 << 20
        } else {
            0x1000
        };
        let sz = align_up(size.max(1), 0x1000);
        let va = n.mmu.alloc_va(sz, align);
        n.mmu.map_range(
            va,
            phys,
            sz,
            PteFlags {
                sysmem: true,
                uncached: true,
                priv_bit: false,
                ro_bit: true,
            },
        )?;
        Ok(va)
    }

    /// Returns a cached read-only GPU VA mapping covering the 2 MiB-aligned weights-only range.
    pub fn ensure_model_arena_ro(&mut self, phys: u64, cap: u64) -> Result<u64, String> {
        if phys == 0 || cap == 0 {
            return Ok(0);
        }
        let n = match &mut self.backend {
            ComputeBackend::Native(n) => n,
            ComputeBackend::Shared(s) => return s.ensure_model_arena_ro(phys, cap),
        };
        if let Some((mp, ml, mva)) = n.arena_ro_map
            && mp == phys
            && ml >= cap
        {
            return Ok(mva);
        }
        let align = if (phys & ((2 << 20) - 1)) == 0 && cap >= (2 << 20) {
            2 << 20
        } else {
            0x1000
        };
        let sz = align_up(cap.max(1), 0x1000);
        let va = n.mmu.alloc_va(sz, align);
        n.mmu.map_range(
            va,
            phys,
            sz,
            PteFlags {
                sysmem: true,
                uncached: true,
                priv_bit: false,
                ro_bit: true,
            },
        )?;
        n.mmu.flush_tlb();
        n.arena_ro_map = Some((phys, cap, va));
        Ok(va)
    }

    /// Starts non-blocking read-only model-arena mapping for shared compute (`Ok(None)` while
    /// `CardTake(Window)` is in flight; `Ok(Some(va))` when immediately ready).
    pub fn start_model_arena_ro(&mut self, phys: u64, cap: u64) -> Result<Option<u64>, String> {
        match &mut self.backend {
            ComputeBackend::Native(_) => self.ensure_model_arena_ro(phys, cap).map(Some),
            ComputeBackend::Shared(s) => s.start_model_arena_ro(phys, cap),
        }
    }

    /// Polls an in-flight shared `CardTake(Window)` started by [`start_model_arena_ro`].
    pub fn poll_model_arena_ro(&mut self) -> Option<Result<u64, String>> {
        match &mut self.backend {
            ComputeBackend::Native(_) => None,
            ComputeBackend::Shared(s) => s.poll_model_arena_ro(),
        }
    }

    /// Advances non-blocking close of any active or pending shared-card weights `ReadWindow`.
    /// Returns `Ok(true)` once closed (immediately on native).
    pub fn step_close_weights_window(&mut self) -> Result<bool, String> {
        match &mut self.backend {
            ComputeBackend::Native(_) => Ok(true),
            ComputeBackend::Shared(s) => s.step_close_weights_window(),
        }
    }

    /// Closes any active or pending shared-card weights `ReadWindow` once upload no longer reads host RAM.
    pub fn close_weights_window(&mut self) {
        if let ComputeBackend::Shared(s) = &mut self.backend {
            let _ = s.ensure_weights_window_closed();
        }
    }

    pub fn flush_tlb(&self) {
        if let ComputeBackend::Native(n) = &self.backend {
            n.mmu.flush_tlb();
        }
    }

    pub fn upload_kernel_blob(&mut self, blob: &NvKernelBlob) -> Result<u64, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => upload_kernel(&mut n.mmu, blob),
            ComputeBackend::Shared(s) => s.upload_kernel_blob(blob),
        }
    }

    pub fn zero_vram_range(&mut self, dst_va: u64, len: usize) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        match &mut self.backend {
            ComputeBackend::Shared(s) => s.zero_vram_range(dst_va, len),
            ComputeBackend::Native(n) => {
                let clear_len = len.min(n.stage_bytes);
                let stage_pa = n.stage_sys_pa;
                let stage_va = n.stage_sys_va;
                unsafe {
                    core::ptr::write_bytes(stage_pa as *mut u8, 0, clear_len);
                }
                flush_dma_pub(stage_pa, clear_len);
                let mut off = 0usize;
                while off < len {
                    let chunk = (len - off).min(clear_len);
                    self.dma_copy_sync(dst_va + off as u64, stage_va, chunk)?;
                    off += chunk;
                }
                Ok(())
            }
        }
    }

    /// A returning model must never rewind over allocations made by the desktop.
    pub fn model_arena_empty(&self) -> bool {
        match &self.backend {
            ComputeBackend::Native(n) => {
                n.mmu.model_vram_mark != 0 && n.mmu.vram_cur == n.mmu.model_vram_mark
            }
            ComputeBackend::Shared(s) => s.model_arena_empty(),
        }
    }

    /// Advances non-blocking reclamation of model VRAM and sysmem allocations.
    /// When `keep_weights_window` is `true`, preserves any already-mapped weights `ReadWindow`.
    pub fn step_reset_model_arena(&mut self, keep_weights_window: bool) -> Result<bool, String> {
        if let ComputeBackend::Native(n) = &self.backend
            && let Some((target, deadline)) = n.model_fence.pending()
            && !self.poll_model_sem(target, deadline, "model_reclaim")?
        {
            return Ok(false);
        }
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                if n.mmu.model_vram_mark != 0 {
                    n.mmu.vram_cur = n.mmu.model_vram_mark;
                }
                Ok(true)
            }
            ComputeBackend::Shared(s) => s.step_reset_model_arena(keep_weights_window),
        }
    }

    pub fn reset_model_arena(&mut self) {
        match &mut self.backend {
            ComputeBackend::Native(_) => {
                // A later upload retries this step before allocating any model memory.
                let _ = self.step_reset_model_arena(false);
            }
            ComputeBackend::Shared(s) => s.reset_model_arena(),
        }
    }

    pub fn vram_cursor(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => n.mmu.vram_cur,
            ComputeBackend::Shared(s) => s.vram_cursor(),
        }
    }

    pub fn restore_vram_cursor(&mut self, mark: u64) {
        match &mut self.backend {
            ComputeBackend::Native(n) => n.mmu.vram_cur = mark,
            ComputeBackend::Shared(s) => s.restore_vram_cursor(mark),
        }
    }

    pub(super) fn sys_cursor(&self) -> usize {
        match &self.backend {
            ComputeBackend::Native(_) => 0,
            ComputeBackend::Shared(s) => s.sys_cursor(),
        }
    }

    pub(super) fn restore_sys_cursor(&mut self, mark: usize) {
        if let ComputeBackend::Shared(s) = &mut self.backend {
            s.restore_sys_cursor(mark);
        }
    }

    pub fn vram_total_mib(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => {
                n.mmu
                    .layout
                    .vram_alloc_limit
                    .saturating_sub(n.mmu.layout.vram_alloc_base)
                    >> 20
            }
            ComputeBackend::Shared(s) => s.vram_total_mib(),
        }
    }

    pub fn vram_budget_mib(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => {
                n.mmu
                    .layout
                    .vram_alloc_limit
                    .saturating_sub(n.mmu.layout.vram_alloc_base)
                    >> 20
            }
            ComputeBackend::Shared(s) => s.vram_budget_mib(),
        }
    }

    pub fn vram_used_mib(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => {
                n.mmu.vram_cur.saturating_sub(n.mmu.layout.vram_alloc_base) >> 20
            }
            ComputeBackend::Shared(s) => s.vram_used_mib(),
        }
    }

    pub fn vram_free_mib(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => {
                n.mmu.layout.vram_alloc_limit.saturating_sub(n.mmu.vram_cur) >> 20
            }
            ComputeBackend::Shared(s) => s.vram_free_mib(),
        }
    }

    pub fn vram_solo_free_mib(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(_) => self.vram_free_mib(),
            ComputeBackend::Shared(s) => s.vram_solo_free_mib(),
        }
    }
}
