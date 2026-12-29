use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use crate::kprintln;
use crate::nvgpu;
use cranos_runtime::gpu_vas::{
    GpuClientId, GpuMapFlags, GpuMapRequest, GpuMemAperture, GpuPageSize, GpuPhysSpan, GpuVasId,
};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    NvexecInitNote, write_nvexec_gsp_events_err_into, write_nvexec_init_note_into,
};

use super::super::mmu::{
    CMD_BUS_FLUSH_WITH_SYSMEMBAR, CMD_PERF_GET_CURRENT_PSTATE, FERMI_VASPACE_A, GpuMmu,
    NV01_DEVICE_0, NV20_SUBDEVICE_0, PRIV_ROOT, USER_ROOT, align_up, compute_live_vram_layout,
    flush_tlb_for_pdb, rd32_le, wr32_le, wr64_le,
};
use super::super::model_fence::ModelFence;
use super::super::state::{
    COMPUTE, ComputeBackend, ComputeState, NativeComputeState, is_compute_ready, teardown_shared,
    with_vas_manager,
};
use super::channel_setup::{ChannelSpec, UserChannelCtx, create_user_channel, init_subchannels};
use super::gsp_ctx::{alloc_rm_client, gen_h, setup_golden_gr_context, unset_page_dir};
use super::kernels::upload_all_kernels;

pub(super) struct InitCleanup {
    pub(super) priv_up: bool,
    pub(super) user_up: bool,
    pub(super) user_dev: u32,
    pub(super) user_vas: u32,
    pub(super) vas_bound: bool,
}

impl InitCleanup {
    fn rollback(&mut self) {
        if self.vas_bound {
            unset_page_dir(USER_ROOT, self.user_dev, self.user_vas);
            self.vas_bound = false;
        }
        if self.user_up {
            let _ = nvgpu::rpc_free_client(USER_ROOT);
            self.user_up = false;
        }
        if self.priv_up {
            let _ = nvgpu::rpc_free_client(PRIV_ROOT);
            self.priv_up = false;
        }
    }
}

pub fn init_compute() -> Result<String, String> {
    if is_compute_ready() {
        return Ok(String::from("compute already up"));
    }
    let mut cl = InitCleanup {
        priv_up: false,
        user_up: false,
        user_dev: 0,
        user_vas: 0,
        vas_bound: false,
    };
    match init_compute_inner(&mut cl) {
        Ok(note) => Ok(note),
        Err(e) => {
            let errs = nvgpu::drain_gsp_events();
            cl.rollback();
            if errs.is_empty() {
                Err(e)
            } else {
                let mut msg = String::with_capacity(e.len() + 20 + errs.len() * 32);
                write_nvexec_gsp_events_err_into(&e, &errs, &mut msg);
                Err(msg)
            }
        }
    }
}

fn register_native_vas(
    root_paddr: u64,
    scratch_qmd_va: u64,
    scratch_qmd_pa: u64,
    stage_sys_va: u64,
    stage_sys_pa: u64,
    stage_bytes: usize,
) -> Option<GpuVasId> {
    with_vas_manager(
        |mgr| match mgr.create_vas(GpuClientId(1), root_paddr, "native-compute") {
            Ok(vas_id) => {
                if let Ok(qmd_phys) =
                    GpuPhysSpan::new(GpuMemAperture::SysmemCoherent, scratch_qmd_pa, 0x1000)
                {
                    let _ = mgr.map_fixed(
                        scratch_qmd_va,
                        &GpuMapRequest {
                            vas_id,
                            phys: qmd_phys,
                            page_size: GpuPageSize::Page4K,
                            flags: GpuMapFlags::read_write_uncached(0),
                            allow_shared_ro: false,
                        },
                    );
                }
                if let Ok(stage_phys) = GpuPhysSpan::new(
                    GpuMemAperture::SysmemCoherent,
                    stage_sys_pa,
                    stage_bytes as u64,
                ) {
                    let _ = mgr.map_fixed(
                        stage_sys_va,
                        &GpuMapRequest {
                            vas_id,
                            phys: stage_phys,
                            page_size: GpuPageSize::Page2M,
                            flags: GpuMapFlags::read_write_uncached(0),
                            allow_shared_ro: false,
                        },
                    );
                }
                Some(vas_id)
            }
            Err(err) => {
                kprintln!("[nvgpu] warn: native VAS registration skipped: {}", err);
                None
            }
        },
    )
}

fn init_compute_inner(cl: &mut InitCleanup) -> Result<String, String> {
    let bar0 = nvgpu::gpu_bar0().ok_or_else(|| String::from("GSP bar0 unavailable"))?;
    let mut nh: u32 = 0xCF00_0000;
    let vram_layout = compute_live_vram_layout()?;
    kprintln!(
        "[nvgpu] vram_layout: gop=[{:#x}..{:#x}) scratch=[{:#x}..{:#x}) ui_pool=[{:#x}..{:#x}) pt=[{:#x}..{:#x}) arena=[{:#x}..{:#x})",
        vram_layout.fb_off,
        vram_layout.gop_end,
        vram_layout.gop_scratch_base,
        vram_layout.gop_scratch_end,
        vram_layout.ui_pool_base,
        vram_layout.ui_pool_end,
        vram_layout.pt_vram_base,
        vram_layout.pt_vram_limit,
        vram_layout.vram_alloc_base,
        vram_layout.vram_alloc_limit,
    );
    let mut mmu = GpuMmu::new(bar0, vram_layout)?;
    let nv_arch = nvgpu::probed_nv_arch();
    let nv_classes = nv_arch.active_classes_or_turing();

    let golden = setup_golden_gr_context(&mut mmu, &mut nh, nv_classes, cl)?;

    // --- 2. User client + P0 PERF_BOOST + standalone COMPUTE & COPY channels (nouveau r570 TU106) ---
    alloc_rm_client(USER_ROOT)?;
    cl.user_up = true;

    let mut udev_p = [0u8; 56];
    wr32_le(&mut udev_p, 4, USER_ROOT);
    let u_dev = gen_h(&mut nh);
    nvgpu::rpc_rm_alloc(USER_ROOT, USER_ROOT, u_dev, NV01_DEVICE_0, &udev_p)?;
    cl.user_dev = u_dev;

    let u_sub = gen_h(&mut nh);
    nvgpu::rpc_rm_alloc(USER_ROOT, u_dev, u_sub, NV20_SUBDEVICE_0, &[0u8; 4])?;

    let pstate_init =
        nvgpu::rpc_rm_control(USER_ROOT, u_sub, CMD_PERF_GET_CURRENT_PSTATE, &[0u8; 4])
            .ok()
            .filter(|r| r.len() >= 4)
            .map(|r| rd32_le(&r, 0))
            .unwrap_or(0xFFFF_FFFF);
    kprintln!(
        "[nvgpu] initial idle pstate: {:#x} (dynamic P0 boost armed on compute)",
        pstate_init
    );

    let mut vas_p = [0u8; 48];
    wr32_le(&mut vas_p, 4, 1 << 3); // IS_EXTERNALLY_OWNED (matches nouveau r535_mmu_vaspace_new)
    wr64_le(&mut vas_p, 8, 0x0001_FFFF_FB00_0000); // vaSize
    wr64_le(&mut vas_p, 40, 0x1000); // vaBase
    let u_vas = gen_h(&mut nh);
    nvgpu::rpc_rm_alloc(USER_ROOT, u_dev, u_vas, FERMI_VASPACE_A, &vas_p)?;
    cl.user_vas = u_vas;

    nvgpu::rpc_set_page_directory(USER_ROOT, u_dev, u_vas, mmu.root.vram_paddr, 4)?;
    cl.vas_bound = true;

    let ch_ctx = UserChannelCtx {
        bar0,
        vram_alloc_base: vram_layout.vram_alloc_base,
        vram_alloc_limit: vram_layout.vram_alloc_limit,
        nv_classes,
        u_dev,
        u_sub,
        u_vas,
        grctx_descs: &golden.grctx_descs,
        golden_bufs: &golden.golden_bufs,
    };
    let (mut compute_ch, user_gr_ch) = create_user_channel(
        &ch_ctx,
        &mut mmu,
        &mut nh,
        ChannelSpec {
            is_compute: true,
            cid: 4,
            eng_type: 1,
            runlist: golden.gr_runlist,
        },
    )?;
    let (mut copy_ch, _) = create_user_channel(
        &ch_ctx,
        &mut mmu,
        &mut nh,
        ChannelSpec {
            is_compute: false,
            cid: 5,
            eng_type: golden.copy_eng,
            runlist: golden.copy_runlist,
        },
    )?;

    // Flush BUS/L2 & TLB after mapping all page tables.
    let _ = nvgpu::rpc_rm_control(USER_ROOT, u_sub, CMD_BUS_FLUSH_WITH_SYSMEMBAR, &[]);
    mmu.flush_tlb();

    // Allocate shader local memory backing for 18 TPCs (36 SMs on TU106M).
    let lmem_per_tpc: u64 = 0x12_0000; // 1.125 MiB per TPC (0x240/thread * 32 * 64 warps)
    let (lmem_va, _) = mmu.valloc_vram(32 << 20, 2 << 20, false, false)?;

    let kernels = upload_all_kernels(&mut mmu)?;

    let (scratch_qmd_va, scratch_qmd_pa) = mmu.valloc_sysmem(0x1000, 0x1000)?;
    // The render target belongs to the driver for its whole lifetime. Keep
    // it out of guest memory, model allocations and the desktop framebuffer.
    let (guest_target_va, _) = mmu.valloc_vram(
        cranos_runtime::render::MAX_BYTES as u64,
        0x1000,
        true,
        false,
    )?;
    let stage_bytes: usize = 16 << 20; // 16 MiB coherent DMA staging buffer
    let (stage_sys_va, stage_sys_pa) = mmu.valloc_sysmem(stage_bytes as u64, 2 << 20)?;
    mmu.flush_tlb();

    init_subchannels(
        bar0,
        nv_classes,
        lmem_va,
        lmem_per_tpc,
        &mut compute_ch,
        &mut copy_ch,
    )?;

    // Save watermark so LLM loads/unloads reclaim 100% of model data VRAM.
    mmu.model_vram_mark = align_up(mmu.vram_cur, 2 << 20);
    mmu.vram_cur = mmu.model_vram_mark;

    let free_mib = vram_layout.vram_alloc_limit.saturating_sub(mmu.vram_cur) >> 20;
    let mut note = String::with_capacity(128);
    write_nvexec_init_note_into(
        NvexecInitNote {
            compute_token: compute_ch.token,
            compute_gp_get: compute_ch.gp_get(bar0),
            copy_token: copy_ch.token,
            copy_gp_get: copy_ch.gp_get(bar0),
            pstate_init,
            free_mib,
        },
        &mut note,
    );
    kprintln!("[nvgpu] {}", note);

    teardown_shared();
    let native_vas_id = register_native_vas(
        mmu.root.vram_paddr,
        scratch_qmd_va,
        scratch_qmd_pa,
        stage_sys_va,
        stage_sys_pa,
        stage_bytes,
    );
    let domain_token = crate::gpu_vas_host::create_client_vas(
        GpuClientId(1),
        "native-compute",
        cranos_runtime::gpu_vas::GpuClientQuota::default(),
    )
    .ok();
    unsafe {
        COMPUTE = Some(ComputeState {
            backend: ComputeBackend::Native(Box::new(NativeComputeState {
                arch: nv_arch,
                classes: nv_classes,
                bar0,
                mmu,
                user_dev: u_dev,
                user_subdev: u_sub,
                user_vas: u_vas,
                priv_gr_ch: golden.priv_gr_ch,
                user_gr_ch,
                next_rm_handle: nh,
                turing_3d_obj: None,
                model_fence: ModelFence::new(compute_ch.sem_va, compute_ch.sem_sys_pa),
                compute_ch,
                copy_ch,
                scratch_qmd_va,
                scratch_qmd_pa,
                stage_sys_va,
                stage_sys_pa,
                stage_bytes,
                remap_failed: false,
                arena_ro_map: None,
                boost_active: false,
                boost_refresh_ns: 0,
                vas_id: native_vas_id,
                domain_token,
                copy_pb_scratch: Vec::with_capacity(100 * 9 + 6),
            })),
            kernels,
            stage_bytes,
            guest_target_va,
        });
    }
    Ok(note)
}

pub fn teardown() {
    crate::nvgpu_card::set_compute_paused(false);
    if let Some(st) = unsafe { (*core::ptr::addr_of_mut!(COMPUTE)).take() } {
        match st.backend {
            ComputeBackend::Native(n) => {
                if let Some(tok) = n.domain_token {
                    let _ = crate::gpu_vas_host::destroy_client_vas(GpuClientId(1), tok);
                }
                if let Some(vas_id) = n.vas_id {
                    flush_tlb_for_pdb(n.bar0, n.mmu.root.vram_paddr, false);
                    with_vas_manager(|mgr| {
                        let _ = mgr.destroy_vas(vas_id);
                    });
                }
                unset_page_dir(USER_ROOT, n.user_dev, n.user_vas);
                let _ = nvgpu::rpc_free_client(USER_ROOT);
                let _ = nvgpu::rpc_free_client(PRIV_ROOT);
            }
            ComputeBackend::Shared(s) => s.teardown(),
        }
    }
}
