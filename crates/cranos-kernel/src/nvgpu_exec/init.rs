use crate::nvgpu::{self, flush_dma_pub, pramin_read, pramin_write, rd32_pub};
use crate::nvgpu_kernels::{self, NvKernelBlob};
use crate::{kprintln, mem};
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::gpu_vas::{
    GpuClientId, GpuMapFlags, GpuMapRequest, GpuMemAperture, GpuPageSize, GpuPhysSpan,
    encode_instance_block_pdb,
};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    NvexecInitNote, write_nvexec_gsp_events_err_into, write_nvexec_init_note_into,
    write_nvexec_prefixed_display_err_into, write_nvexec_promote_fail_err_into,
    write_nvexec_promote_missing_err_into,
};
use cranos_runtime::nvgpu_host_hotpath::push_fifo_engine_entry_into;

use super::channel::GpChannel;
use super::mmu::{
    CMD_BUS_FLUSH_WITH_SYSMEMBAR, CMD_DMA_UNSET_PAGE_DIRECTORY, CMD_FIFO_GET_DEVICE_INFO_TABLE,
    CMD_GPFIFO_BIND, CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN, CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_INT,
    CMD_GPFIFO_SCHEDULE, CMD_GPU_PROMOTE_CTX, CMD_KGR_GET_CONTEXT_BUFFERS_INFO,
    CMD_PERF_GET_CURRENT_PSTATE, CMD_VASPACE_COPY_SERVER_RESERVED_PDES, FERMI_VASPACE_A,
    GPFIFO_ENTRIES, GPU_VA_RESERVED_PDES, GPU_VA_RESERVED_SIZE, GpuMmu, LOCAL_MEM_WINDOW,
    NV_PCCSR_CHANNEL_INST_BASE, NV01_DEVICE_0, NV01_ROOT, NV20_SUBDEVICE_0, NVC5B5_LAUNCH_DMA,
    NVC5B5_SET_OBJECT, NVC5B5_SET_SEMAPHORE_A, NVC5C0_SET_OBJECT, NVC5C0_SET_SHADER_LOCAL_MEMORY_A,
    NVC5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, NVC5C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A,
    NVC5C0_SET_SHADER_SHARED_MEMORY_WINDOW_A, NVC5C0_SET_SPA_VERSION, NVC46F_NON_STALL_INTERRUPT,
    NVC46F_SEM_ADDR_LO, PRIV_ROOT, PUSHBUF_DWORDS, PUSHBUF_SLOTS, SHARED_MEM_WINDOW, USER_ROOT,
    align_up, compute_live_vram_layout, flush_tlb_for_pdb, nvm_hdr, rd32_le, wr_mem_desc, wr16_le,
    wr32_le, wr64_le,
};
use super::model_fence::ModelFence;
use super::state::{
    COMPUTE, ComputeBackend, ComputeState, LoadedKernels, NativeComputeState, is_compute_ready,
    teardown_shared, with_vas_manager,
};

#[derive(Clone, Copy)]
struct PromoteChan {
    client: u32,
    subdev: u32,
    ch_obj: u32,
}

#[derive(Clone, Copy)]
struct GrCtxDesc {
    id: u16,
    size: u64,
    global: bool,
    init: bool,
    ro: bool,
}

pub(super) fn gen_h(next: &mut u32) -> u32 {
    let h = *next;
    *next = next.wrapping_add(1);
    h
}

fn promote_ctx(
    label: &str,
    mmu: &mut GpuMmu,
    chan: PromoteChan,
    golden: bool,
    descs: &[GrCtxDesc],
    golden_bufs: Option<&[(u16, u64, u64)]>,
) -> Result<Vec<(u16, u64, u64)>, String> {
    let PromoteChan {
        client,
        subdev,
        ch_obj,
    } = chan;
    // Matches nouveau r535_gr_promote_ctx (upstream TU106 r570 flow):
    // - golden=true initializes all buffers; bufferId 10 (PRIV_ACCESS_MAP) has bNonmapped=1.
    // - golden=false allocates fresh MAIN(0) and PATCH(2), skips 11 (UNRESTRICTED_PRIV_ACCESS_MAP),
    //   and promotes the already-mapped global VAs (3,4,5,6,9,10) with bInitialize=0.
    let mut params = [0u8; 560]; // NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS
    wr32_le(&mut params, 0, 1); // engineType = GRAPHICS
    wr32_le(&mut params, 12, client); // hChanClient
    wr32_le(&mut params, 16, ch_obj); // hObject
    let mut out = Vec::with_capacity(descs.len());
    let mut count = 0u32;
    for d in descs {
        if d.size == 0 {
            continue;
        }
        let alloc = golden || !d.global;
        if !alloc && d.id == 11 {
            // Skip UNRESTRICTED_PRIV_ACCESS_MAP on non-golden channels.
            continue;
        }
        let b_init = d.init && alloc;
        let b_nonmapped = alloc && d.id == 10;
        let (va, pa) = if alloc {
            let align = if d.id == 5 {
                d.size.next_power_of_two().max(2 << 20)
            } else {
                0x1000
            };
            mmu.valloc_vram_flags(d.size, align, true, false, true, d.ro)?
        } else {
            let prev = golden_bufs
                .and_then(|s| s.iter().find(|e| e.0 == d.id))
                .ok_or_else(|| {
                    let mut msg = String::with_capacity(label.len() + 40);
                    write_nvexec_promote_missing_err_into(label, d.id, &mut msg);
                    msg
                })?;
            (prev.1, prev.2)
        };
        let off = 48 + (count as usize) * 32;
        wr64_le(&mut params, off, if b_init { pa } else { 0 });
        wr64_le(&mut params, off + 8, if !b_nonmapped { va } else { 0 });
        wr64_le(&mut params, off + 16, if b_init { d.size } else { 0 });
        wr32_le(&mut params, off + 24, if b_init { 0x4 } else { 0 }); // physAttr = VID_MEM
        wr16_le(&mut params, off + 28, d.id);
        params[off + 30] = if b_init { 1 } else { 0 }; // bInitialize
        params[off + 31] = if b_nonmapped { 1 } else { 0 }; // bNonmapped
        out.push((d.id, va, pa));
        count += 1;
    }
    wr32_le(&mut params, 40, count);
    mmu.flush_tlb();
    nvgpu::rpc_rm_control(client, subdev, CMD_GPU_PROMOTE_CTX, &params).map_err(|e| {
        let mut msg = String::with_capacity(label.len() + e.len() + 32);
        write_nvexec_promote_fail_err_into(label, count, &e, &mut msg);
        msg
    })?;
    Ok(out)
}

fn alloc_rm_client(client: u32) -> Result<(), String> {
    let mut p = [0u8; 120]; // NV0000_ALLOC_PARAMETERS (r570_gsp_client_ctor)
    wr32_le(&mut p, 0, client); // hClient
    wr32_le(&mut p, 4, 0xFFFF_FFFF); // processID = ~0
    nvgpu::rpc_rm_alloc(client, 0, client, NV01_ROOT, &p)
}

fn unset_page_dir(client: u32, dev: u32, vas: u32) {
    let mut p = [0u8; 8];
    wr32_le(&mut p, 0, vas);
    wr32_le(&mut p, 4, 1); // subDeviceId
    let _ = nvgpu::rpc_rm_control(client, dev, CMD_DMA_UNSET_PAGE_DIRECTORY, &p);
}

pub(super) fn upload_kernel(mmu: &mut GpuMmu, k: &NvKernelBlob) -> Result<u64, String> {
    // Include 16 KiB trailing guard zeros so SM instruction prefetch never faults.
    let alloc_sz = align_up(k.code.len() as u64, 0x1000) + 0x4000;
    let (va, pa) = mmu.valloc_vram(alloc_sz, 0x1000, true, false)?;
    pramin_write(mmu.bar0, pa, k.code);
    Ok(va)
}

struct InitCleanup {
    priv_up: bool,
    user_up: bool,
    user_dev: u32,
    user_vas: u32,
    vas_bound: bool,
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

    // --- 1. Private client: golden GR context image (TU106 r570) ---
    alloc_rm_client(PRIV_ROOT)?;
    cl.priv_up = true;

    let mut dev_p = [0u8; 56];
    wr32_le(&mut dev_p, 4, PRIV_ROOT); // hClientShare
    let p_dev = gen_h(&mut nh);
    nvgpu::rpc_rm_alloc(PRIV_ROOT, PRIV_ROOT, p_dev, NV01_DEVICE_0, &dev_p)?;

    let p_sub = gen_h(&mut nh);
    nvgpu::rpc_rm_alloc(PRIV_ROOT, p_dev, p_sub, NV20_SUBDEVICE_0, &[0u8; 4])?;

    let p_vas = gen_h(&mut nh);
    nvgpu::rpc_rm_alloc(PRIV_ROOT, p_dev, p_vas, FERMI_VASPACE_A, &[0u8; 48])?;

    // Fetch engine/runlist table.
    let di_req = [0u8; 3212];
    let di_resp = nvgpu::rpc_rm_control(PRIV_ROOT, p_sub, CMD_FIFO_GET_DEVICE_INFO_TABLE, &di_req)?;
    let di_cnt = rd32_le(&di_resp, 4).min(32) as usize;
    let mut gr_runlist: u32 = 0;
    let mut ce_eng: Option<(u32, u32)> = None;
    let mut ce_async: Option<(u32, u32)> = None;
    let mut di_summary = String::with_capacity(di_cnt * 6);
    for i in 0..di_cnt {
        let e = 12 + i * 100;
        let eng_type = rd32_le(&di_resp, e + 8); // engineData[2]
        let rl_id = rd32_le(&di_resp, e + 12); // engineData[3]
        push_fifo_engine_entry_into(&mut di_summary, eng_type, rl_id);
        if eng_type == 1 {
            gr_runlist = rl_id;
        } else if (9..=18).contains(&eng_type) {
            if ce_eng.is_none() {
                ce_eng = Some((eng_type, rl_id));
            }
            if ce_async.is_none() && rl_id != gr_runlist {
                ce_async = Some((eng_type, rl_id));
            }
        }
    }
    let (copy_eng, copy_runlist) = ce_async.or(ce_eng).unwrap_or((1, gr_runlist));
    kprintln!(
        "[nvgpu] FIFO table ({}): [{}] GR=1:r{} CE={}:r{}",
        di_cnt,
        di_summary,
        gr_runlist,
        copy_eng,
        copy_runlist
    );

    // Copy server-reserved top 3 PDE levels (512 MiB window at GPU_VA_RESERVED_PDES).
    let top3 = mmu.ensure_top3(GPU_VA_RESERVED_PDES)?;
    let mut copy_p = [0u8; 184];
    wr64_le(&mut copy_p, 8, GPU_VA_RESERVED_SIZE);
    wr64_le(&mut copy_p, 16, GPU_VA_RESERVED_PDES);
    wr64_le(
        &mut copy_p,
        24,
        GPU_VA_RESERVED_PDES + GPU_VA_RESERVED_SIZE - 1,
    );
    wr32_le(&mut copy_p, 32, 3); // numLevelsToCopy
    let lvl_sizes: [u64; 3] = [32, 0x1000, 0x1000]; // PDE3=4*8B, PDE2=4K, PDE1=4K
    let lvl_shifts: [u8; 3] = [47, 38, 29];
    for i in 0..3 {
        let lo = 40 + i * 24;
        wr64_le(&mut copy_p, lo, top3[i]);
        wr64_le(&mut copy_p, lo + 8, lvl_sizes[i]);
        wr32_le(&mut copy_p, lo + 16, 1); // aperture = VID_MEM
        copy_p[lo + 20] = lvl_shifts[i];
    }
    nvgpu::rpc_rm_control(
        PRIV_ROOT,
        p_vas,
        CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
        &copy_p,
    )?;

    // Allocate golden GPFIFO channel (0xC46F Turing, 0xC56F Ampere/Ada).
    let nv_arch = nvgpu::probed_nv_arch();
    let nv_classes = nv_arch.active_classes_or_turing();
    let (gg_va, gg_pa) = mmu.valloc_vram(0x1000, 0x1000, true, false)?;
    let (_, g_ramfc_pa) = mmu.valloc_vram(0x1000, 0x1000, true, false)?;
    let g_mthd_pa = mmu.alloc_vram_zeroed(0x5000, 0x1000)?;
    let mut gg_p = [0u8; 368];
    wr64_le(&mut gg_p, 8, gg_va);
    wr32_le(&mut gg_p, 16, 32); // gpFifoEntries
    wr32_le(&mut gg_p, 20, 0x0020_0320); // flags: PRIV | USERD_IDX=3 | USERD_PAGE_FIXED
    wr32_le(&mut gg_p, 28, p_vas); // hVASpace
    wr64_le(&mut gg_p, 64, 32 * 8); // userdOffset[0]
    wr32_le(&mut gg_p, 128, 1); // engineType = GRAPHICS
    wr32_le(&mut gg_p, 132, 3); // cid
    wr_mem_desc(&mut gg_p, 144, g_ramfc_pa, 0x1000, 2, 0); // instanceMem
    wr_mem_desc(&mut gg_p, 168, gg_pa + 32 * 8, 0x20, 2, 0); // userdMem
    wr_mem_desc(&mut gg_p, 192, g_ramfc_pa, 0x200, 2, 0); // ramfcMem
    wr_mem_desc(&mut gg_p, 216, g_mthd_pa, 0x5000, 2, 0); // mthdbufMem
    wr32_le(&mut gg_p, 244, 0x1A); // internalFlags
    let p_ch = gen_h(&mut nh);
    nvgpu::rpc_rm_alloc(PRIV_ROOT, p_dev, p_ch, nv_classes.gpfifo, &gg_p)?;

    // Query GR context buffer sizes from GSP (matches nouveau r535_gr_get_ctxbuf_info).
    let ctx_req = [0u8; 1664];
    let ctx_resp =
        nvgpu::rpc_rm_control(PRIV_ROOT, p_sub, CMD_KGR_GET_CONTEXT_BUFFERS_INFO, &ctx_req)?;
    let ctx_info = |idx: usize, add: u64, force_align: Option<u64>| -> u64 {
        let sz = rd32_le(&ctx_resp, idx * 8) as u64;
        let al = rd32_le(&ctx_resp, idx * 8 + 4) as u64;
        if sz == 0 {
            return 0;
        }
        align_up(sz + add, force_align.unwrap_or(al.max(0x1000)))
    };
    let gr_sz = ctx_info(0, 0x4_0000, None);
    let patch_sz = ctx_info(16, 0, None);
    let pam_sz = ctx_info(24, 0, None);
    let grctx_descs = [
        GrCtxDesc {
            id: 0,
            size: gr_sz,
            global: false,
            init: true,
            ro: false,
        }, // MAIN
        GrCtxDesc {
            id: 2,
            size: patch_sz,
            global: false,
            init: true,
            ro: false,
        }, // PATCH
        GrCtxDesc {
            id: 3,
            size: ctx_info(17, 0, None),
            global: true,
            init: false,
            ro: false,
        }, // BUNDLE_CB
        GrCtxDesc {
            id: 4,
            size: ctx_info(18, 0, None),
            global: true,
            init: false,
            ro: false,
        }, // PAGEPOOL
        GrCtxDesc {
            id: 5,
            size: ctx_info(19, 0, Some(2 << 20)),
            global: true,
            init: false,
            ro: false,
        }, // ATTRIBUTE_CB
        GrCtxDesc {
            id: 6,
            size: ctx_info(20, 0, None),
            global: true,
            init: false,
            ro: false,
        }, // RTV_CB_GLOBAL
        GrCtxDesc {
            id: 9,
            size: ctx_info(23, 0, None),
            global: true,
            init: true,
            ro: false,
        }, // FECS_EVENT
        GrCtxDesc {
            id: 10,
            size: pam_sz,
            global: true,
            init: true,
            ro: true,
        }, // PRIV_ACCESS_MAP
        GrCtxDesc {
            id: 11,
            size: pam_sz,
            global: true,
            init: true,
            ro: true,
        }, // UNRESTRICTED_PRIV_ACCESS_MAP
    ];
    let golden_bufs = promote_ctx(
        "golden",
        &mut mmu,
        PromoteChan {
            client: PRIV_ROOT,
            subdev: p_sub,
            ch_obj: p_ch,
        },
        true,
        &grctx_descs,
        None,
    )?;

    let p_comp = gen_h(&mut nh);
    nvgpu::rpc_rm_alloc(PRIV_ROOT, p_ch, p_comp, nv_classes.compute, &[])?;
    let p_dma = gen_h(&mut nh);
    nvgpu::rpc_rm_alloc(PRIV_ROOT, p_ch, p_dma, nv_classes.dma_copy, &[])?;
    kprintln!(
        "[nvgpu] golden GR context ready (gr_sz={}KiB patch={}KiB)",
        gr_sz >> 10,
        patch_sz >> 10
    );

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

    let mut make_channel = |is_compute: bool,
                            cid: u32,
                            eng_type: u32,
                            runlist: u32|
     -> Result<(GpChannel, u32), String> {
        let ring_bytes = (GPFIFO_ENTRIES as u64) * 8;
        let (ring_va, ring_pa) = mmu.valloc_vram(ring_bytes + 0x1000, 0x1000, true, true)?;
        let userd_pa = ring_pa + ring_bytes;
        let (_, ramfc_pa) = mmu.valloc_vram(0x1000, 0x1000, true, true)?;
        let mthd_sys_pa = mem::alloc_dma_zeroed(0x5000, 0x1000)
            .ok_or_else(|| String::from("alloc mthdbuf sysmem failed"))?;
        flush_dma_pub(mthd_sys_pa, 0x5000);
        let (pb_va, pb_sys_pa) =
            mmu.valloc_sysmem((PUSHBUF_DWORDS * 4 * PUSHBUF_SLOTS) as u64, 0x1000)?;
        let (sem_va, sem_sys_pa) = mmu.valloc_sysmem(0x1000, 0x1000)?;

        // Pre-populate instance block PDB (gp100_vmm_join + gv100_vmm_join).
        let (pdb_lo, pdb_hi) = encode_instance_block_pdb(mmu.root.vram_paddr).map_err(|e| {
            let mut msg = String::with_capacity(64);
            write_nvexec_prefixed_display_err_into("invalid root PDB: ", &e, &mut msg);
            msg
        })?;
        let mut pdb_hdr = [0u8; 8];
        wr32_le(&mut pdb_hdr, 0, pdb_lo);
        wr32_le(&mut pdb_hdr, 4, pdb_hi);
        pramin_write(bar0, ramfc_pa + 0x200, &pdb_hdr);
        let mut sc_mask = [0u8; 8];
        wr32_le(&mut sc_mask, 0, 1); // subctx 0 valid
        pramin_write(bar0, ramfc_pa + 0x298, &sc_mask);
        pramin_write(bar0, ramfc_pa + 0x2A0, &pdb_hdr);

        // Match nouveau r570_chan_alloc exactly: userdOffset=0, userdMem.size=0x200,
        // cacheAttrib=1 (UNCACHED) for VRAM inst/userd/ramfc, mthdbuf in sysmem (1, 0).
        let userd_i = cid & 7;
        let flags = (1u32 << 5) | (userd_i << 8) | (1u32 << 21); // PRIV | USERD_IDX | USERD_PAGE_FIXED
        let mut cp = [0u8; 368];
        wr64_le(&mut cp, 8, ring_va);
        wr32_le(&mut cp, 16, GPFIFO_ENTRIES);
        wr32_le(&mut cp, 20, flags);
        wr32_le(&mut cp, 28, u_vas); // hVASpace
        wr32_le(&mut cp, 128, eng_type);
        wr32_le(&mut cp, 132, cid);
        wr_mem_desc(&mut cp, 144, ramfc_pa, 0x1000, 2, 1); // instanceMem (FBMEM, UNCACHED)
        wr_mem_desc(&mut cp, 168, userd_pa, 0x200, 2, 1); // userdMem (FBMEM, UNCACHED)
        wr_mem_desc(&mut cp, 192, ramfc_pa, 0x200, 2, 1); // ramfcMem (FBMEM, UNCACHED)
        wr_mem_desc(&mut cp, 216, mthd_sys_pa, 0x5000, 1, 0); // mthdbufMem (SYSMEM, CACHED)
        wr32_le(&mut cp, 244, 0x1A); // internalFlags

        let ch_obj = gen_h(&mut nh);
        let ch_resp = nvgpu::rpc_rm_alloc_resp(USER_ROOT, u_dev, ch_obj, nv_classes.gpfifo, &cp)?;
        let resp_cid = if ch_resp.len() >= 136 {
            rd32_le(&ch_resp, 132)
        } else {
            cid
        };

        let cls_obj = gen_h(&mut nh);
        if is_compute {
            // Promote GR context BEFORE allocating compute class (per nouveau r535_gr_chan_new).
            promote_ctx(
                "user_gr",
                &mut mmu,
                PromoteChan {
                    client: USER_ROOT,
                    subdev: u_sub,
                    ch_obj,
                },
                false,
                &grctx_descs,
                Some(&golden_bufs),
            )?;
            nvgpu::rpc_rm_alloc(USER_ROOT, ch_obj, cls_obj, nv_classes.compute, &[])?;
        } else if eng_type >= 9 {
            let mut ce_p = [0u8; 8]; // NVC0B5_ALLOCATION_PARAMETERS
            wr32_le(&mut ce_p, 0, 1); // VERSION_1
            wr32_le(&mut ce_p, 4, eng_type);
            nvgpu::rpc_rm_alloc(USER_ROOT, ch_obj, cls_obj, nv_classes.dma_copy, &ce_p)?;
        } else {
            nvgpu::rpc_rm_alloc(USER_ROOT, ch_obj, cls_obj, nv_classes.dma_copy, &[])?;
        }

        nvgpu::rpc_rm_control(USER_ROOT, ch_obj, CMD_GPFIFO_BIND, &eng_type.to_le_bytes())?;
        nvgpu::rpc_rm_control(USER_ROOT, ch_obj, CMD_GPFIFO_SCHEDULE, &[1u8, 0u8])?;

        // Locate actual hardware ChID in PFIFO channel table (0x800000) matching ramfc_pa >> 12.
        let want_pfn = (ramfc_pa >> 12) as u32;
        let mut hw_chid = if resp_cid != 0 { resp_cid } else { cid };
        for i in 0..64u32 {
            let v = rd32_pub(bar0, NV_PCCSR_CHANNEL_INST_BASE + i * 8);
            if (v & 0x8000_0000) != 0 && (v & 0x0FFF_FFFF) == want_pfn {
                hw_chid = i;
                break;
            }
        }
        let ccsr0 = rd32_pub(bar0, NV_PCCSR_CHANNEL_INST_BASE + hw_chid * 8);
        let ccsr1 = rd32_pub(bar0, NV_PCCSR_CHANNEL_INST_BASE + hw_chid * 8 + 4);
        let hw_rl = (ccsr1 >> 16) & 0xF;
        let mut r_userd = [0u8; 8];
        let mut r_gp = [0u8; 8];
        pramin_read(bar0, ramfc_pa + 0x008, &mut r_userd);
        pramin_read(bar0, ramfc_pa + 0x048, &mut r_gp);

        // On Turing (TU10x) doorbell handle is (runlist << 16) | hw_chid.
        let (tok_src, raw_tok) = if let Ok(r) = nvgpu::rpc_rm_control(
            USER_ROOT,
            ch_obj,
            CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_INT,
            &[0xFFu8; 4],
        ) {
            ("int", rd32_le(&r, 0))
        } else if let Ok(r) = nvgpu::rpc_rm_control(
            USER_ROOT,
            ch_obj,
            CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
            &[0xFFu8; 4],
        ) {
            ("pub", rd32_le(&r, 0))
        } else {
            ("hw", (runlist << 16) | hw_chid)
        };
        let token = if (raw_tok >> 16) != 0 {
            raw_tok
        } else {
            (runlist << 16) | (raw_tok & 0xFFFF)
        };
        // Follow RAMFC USERD base if GSP programmed a non-zero offset within VRAM.
        let r_userd_u64 = u64::from_le_bytes(r_userd) & !0xFFu64;
        let eff_userd_pa = if r_userd_u64 >= vram_layout.vram_alloc_base
            && r_userd_u64 < vram_layout.vram_alloc_limit
        {
            r_userd_u64
        } else {
            userd_pa
        };
        kprintln!(
            "[nvgpu] ch cid={}->{} hw={} eng={} rl={}(hw={}) tok={:#x}({}) ccsr=({:#x},{:#x}) userd={:#x}(ramfc={:#x}) gp={:#x}",
            cid,
            resp_cid,
            hw_chid,
            eng_type,
            runlist,
            hw_rl,
            token,
            tok_src,
            ccsr0,
            ccsr1,
            userd_pa,
            r_userd_u64,
            u64::from_le_bytes(r_gp),
        );
        Ok((
            GpChannel {
                ring_vram_pa: ring_pa,
                userd_vram_pa: eff_userd_pa,
                ramfc_vram_pa: ramfc_pa,
                pb_va,
                pb_sys_pa,
                sem_va,
                sem_sys_pa,
                sem_seq: 0,
                put: 0,
                chid: hw_chid,
                token,
            },
            ch_obj,
        ))
    };

    let (mut compute_ch, user_gr_ch) = make_channel(true, 4, 1, gr_runlist)?;
    let (mut copy_ch, _) = make_channel(false, 5, copy_eng, copy_runlist)?;

    // Flush BUS/L2 & TLB after mapping all page tables.
    let _ = nvgpu::rpc_rm_control(USER_ROOT, u_sub, CMD_BUS_FLUSH_WITH_SYSMEMBAR, &[]);
    mmu.flush_tlb();

    // Allocate shader local memory backing for 18 TPCs (36 SMs on TU106M).
    let lmem_per_tpc: u64 = 0x12_0000; // 1.125 MiB per TPC (0x240/thread * 32 * 64 warps)
    let (lmem_va, _) = mmu.valloc_vram(32 << 20, 2 << 20, false, false)?;

    // Upload all 11 precompiled sm_75 SASS kernels into VRAM.
    let kernels = LoadedKernels {
        vec_add: upload_kernel(&mut mmu, &nvgpu_kernels::K_VEC_ADD)?,
        bw_read: upload_kernel(&mut mmu, &nvgpu_kernels::K_BW_READ)?,
        repack_q8_0: upload_kernel(&mut mmu, &nvgpu_kernels::K_REPACK_Q8_0)?,
        embed_q8_0_f32: upload_kernel(&mut mmu, &nvgpu_kernels::K_EMBED_Q8_0_F32)?,
        rms_norm_quant_q8_0: upload_kernel(&mut mmu, &nvgpu_kernels::K_RMS_NORM_QUANT_Q8_0)?,
        quant_f32_to_q8_0: upload_kernel(&mut mmu, &nvgpu_kernels::K_QUANT_F32_TO_Q8_0)?,
        swiglu_quant_q8_0: upload_kernel(&mut mmu, &nvgpu_kernels::K_SWIGLU_QUANT_Q8_0)?,
        matvec_q8_0_dp4a: upload_kernel(&mut mmu, &nvgpu_kernels::K_MATVEC_Q8_0_DP4A)?,
        rope_kv_store_f16: upload_kernel(&mut mmu, &nvgpu_kernels::K_ROPE_KV_STORE_F16)?,
        gqa_attn_f16_hd128: upload_kernel(&mut mmu, &nvgpu_kernels::K_GQA_ATTN_F16_HD128)?,
        argmax_f32: upload_kernel(&mut mmu, &nvgpu_kernels::K_ARGMAX_F32)?,
        ui_aurora_1080p: upload_kernel(&mut mmu, &crate::nvgpu_ui_kernels::K_UI_AURORA_1080P)?,
        ui_composite_rect: upload_kernel(&mut mmu, &crate::nvgpu_ui_kernels::K_UI_COMPOSITE_RECT)?,
        ui_frost_box_h: upload_kernel(&mut mmu, &crate::nvgpu_ui_kernels::K_UI_FROST_BOX_H)?,
        ui_frost_box_v_masked: upload_kernel(
            &mut mmu,
            &crate::nvgpu_ui_kernels::K_UI_FROST_BOX_V_MASKED,
        )?,
        ui_glass_blur_h: upload_kernel(&mut mmu, &crate::nvgpu_ui_kernels::K_UI_GLASS_BLUR_H)?,
        ui_glass_blur_v_tint: upload_kernel(
            &mut mmu,
            &crate::nvgpu_ui_kernels::K_UI_GLASS_BLUR_V_TINT,
        )?,
    };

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

    // Initialize COMPUTE subchannel 1 & verify semaphore release over PCIe.
    compute_ch.sem_seq = 1;
    let c_sem = compute_ch.sem_va;
    let init_comp = [
        nvm_hdr(1, NVC5C0_SET_OBJECT, 1),
        nv_classes.compute,
        nvm_hdr(1, NVC5C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A, 2),
        (LOCAL_MEM_WINDOW >> 32) as u32,
        LOCAL_MEM_WINDOW as u32,
        nvm_hdr(1, NVC5C0_SET_SHADER_SHARED_MEMORY_WINDOW_A, 2),
        (SHARED_MEM_WINDOW >> 32) as u32,
        SHARED_MEM_WINDOW as u32,
        nvm_hdr(1, NVC5C0_SET_SPA_VERSION, 1),
        nv_classes.spa_version(),
        nvm_hdr(1, NVC5C0_SET_SHADER_LOCAL_MEMORY_A, 2),
        (lmem_va >> 32) as u32,
        lmem_va as u32,
        nvm_hdr(1, NVC5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, 3),
        (lmem_per_tpc >> 32) as u32,
        lmem_per_tpc as u32,
        0xFF,
        nvm_hdr(0, NVC46F_SEM_ADDR_LO, 5),
        c_sem as u32,
        (c_sem >> 32) as u32,
        1,
        0,
        0x0110_0001, // RELEASE | WFI_EN | 64BIT
        nvm_hdr(0, NVC46F_NON_STALL_INTERRUPT, 1),
        0,
    ];
    compute_ch.submit(bar0, &init_comp);
    compute_ch.wait_sem(bar0, 1, 3000, "compute_init")?;

    // Initialize COPY subchannel 4 & verify semaphore release.
    copy_ch.sem_seq = 1;
    let d_sem = copy_ch.sem_va;
    let init_copy = [
        nvm_hdr(4, NVC5B5_SET_OBJECT, 1),
        nv_classes.dma_copy,
        nvm_hdr(4, NVC5B5_SET_SEMAPHORE_A, 3),
        (d_sem >> 32) as u32,
        d_sem as u32,
        1,
        nvm_hdr(4, NVC5B5_LAUNCH_DMA, 1),
        (1 << 2) | (1 << 3),
    ];
    copy_ch.submit(bar0, &init_copy);
    copy_ch.wait_sem(bar0, 1, 3000, "copy_init")?;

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
    let native_vas_id = with_vas_manager(|mgr| {
        match mgr.create_vas(GpuClientId(1), mmu.root.vram_paddr, "native-compute") {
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
        }
    });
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
                priv_gr_ch: p_ch,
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
