use alloc::string::String;

use crate::kprintln;
use crate::nvgpu;
use cranos_runtime::nvgpu_host_hotpath::push_fifo_engine_entry_into;

use super::super::super::mmu::{
    CMD_FIFO_GET_DEVICE_INFO_TABLE, CMD_KGR_GET_CONTEXT_BUFFERS_INFO,
    CMD_VASPACE_COPY_SERVER_RESERVED_PDES, FERMI_VASPACE_A, GPU_VA_RESERVED_PDES,
    GPU_VA_RESERVED_SIZE, GpuMmu, NV01_DEVICE_0, NV20_SUBDEVICE_0, PRIV_ROOT, align_up, rd32_le,
    wr_mem_desc, wr32_le, wr64_le,
};
use super::super::lifecycle::InitCleanup;
use super::client::{alloc_rm_client, gen_h};
use super::promote::promote_ctx;
use super::types::{GoldenGrContext, GrCtxDesc, PromoteChan};

fn query_fifo_engines(p_sub: u32) -> Result<(u32, u32, u32), String> {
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
    Ok((gr_runlist, copy_eng, copy_runlist))
}

fn copy_server_reserved_pdes(mmu: &mut GpuMmu, p_vas: u32) -> Result<(), String> {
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
    Ok(())
}

fn alloc_golden_gpfifo_channel(
    mmu: &mut GpuMmu,
    nh: &mut u32,
    p_dev: u32,
    p_vas: u32,
    gpfifo_class: u32,
) -> Result<u32, String> {
    // Allocate golden GPFIFO channel (0xC46F Turing, 0xC56F Ampere/Ada).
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
    let p_ch = gen_h(nh);
    nvgpu::rpc_rm_alloc(PRIV_ROOT, p_dev, p_ch, gpfifo_class, &gg_p)?;
    Ok(p_ch)
}

fn query_gr_ctx_descs(p_sub: u32) -> Result<([GrCtxDesc; 9], u64, u64), String> {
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
    let descs = [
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
    Ok((descs, gr_sz, patch_sz))
}

pub(in crate::nvgpu_exec::init) fn setup_golden_gr_context(
    mmu: &mut GpuMmu,
    nh: &mut u32,
    nv_classes: cranos_nv::NvClassIds,
    cl: &mut InitCleanup,
) -> Result<GoldenGrContext, String> {
    // --- 1. Private client: golden GR context image (TU106 r570) ---
    alloc_rm_client(PRIV_ROOT)?;
    cl.priv_up = true;

    let mut dev_p = [0u8; 56];
    wr32_le(&mut dev_p, 4, PRIV_ROOT); // hClientShare
    let p_dev = gen_h(nh);
    nvgpu::rpc_rm_alloc(PRIV_ROOT, PRIV_ROOT, p_dev, NV01_DEVICE_0, &dev_p)?;

    let p_sub = gen_h(nh);
    nvgpu::rpc_rm_alloc(PRIV_ROOT, p_dev, p_sub, NV20_SUBDEVICE_0, &[0u8; 4])?;

    let p_vas = gen_h(nh);
    nvgpu::rpc_rm_alloc(PRIV_ROOT, p_dev, p_vas, FERMI_VASPACE_A, &[0u8; 48])?;

    let (gr_runlist, copy_eng, copy_runlist) = query_fifo_engines(p_sub)?;
    copy_server_reserved_pdes(mmu, p_vas)?;
    let p_ch = alloc_golden_gpfifo_channel(mmu, nh, p_dev, p_vas, nv_classes.gpfifo)?;
    let (grctx_descs, gr_sz, patch_sz) = query_gr_ctx_descs(p_sub)?;

    let golden_bufs = promote_ctx(
        "golden",
        mmu,
        PromoteChan {
            client: PRIV_ROOT,
            subdev: p_sub,
            ch_obj: p_ch,
        },
        true,
        &grctx_descs,
        None,
    )?;

    let p_comp = gen_h(nh);
    nvgpu::rpc_rm_alloc(PRIV_ROOT, p_ch, p_comp, nv_classes.compute, &[])?;
    let p_dma = gen_h(nh);
    nvgpu::rpc_rm_alloc(PRIV_ROOT, p_ch, p_dma, nv_classes.dma_copy, &[])?;
    kprintln!(
        "[nvgpu] golden GR context ready (gr_sz={}KiB patch={}KiB)",
        gr_sz >> 10,
        patch_sz >> 10
    );

    Ok(GoldenGrContext {
        gr_runlist,
        copy_eng,
        copy_runlist,
        priv_gr_ch: p_ch,
        grctx_descs,
        golden_bufs,
    })
}
