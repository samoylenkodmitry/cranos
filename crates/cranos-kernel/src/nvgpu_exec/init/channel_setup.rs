use alloc::string::String;

use crate::nvgpu::{self, flush_dma_pub, pramin_read, pramin_write, rd32_pub};
use crate::{kprintln, mem};
use cranos_runtime::gpu_vas::encode_instance_block_pdb;
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::write_nvexec_prefixed_display_err_into;

use super::super::channel::GpChannel;
use super::super::mmu::{
    CMD_GPFIFO_BIND, CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN, CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_INT,
    CMD_GPFIFO_SCHEDULE, GPFIFO_ENTRIES, GpuMmu, LOCAL_MEM_WINDOW, NV_PCCSR_CHANNEL_INST_BASE,
    NVC5B5_LAUNCH_DMA, NVC5B5_SET_OBJECT, NVC5B5_SET_SEMAPHORE_A, NVC5C0_SET_OBJECT,
    NVC5C0_SET_SHADER_LOCAL_MEMORY_A, NVC5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A,
    NVC5C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A, NVC5C0_SET_SHADER_SHARED_MEMORY_WINDOW_A,
    NVC5C0_SET_SPA_VERSION, NVC46F_NON_STALL_INTERRUPT, NVC46F_SEM_ADDR_LO, PUSHBUF_DWORDS,
    PUSHBUF_SLOTS, SHARED_MEM_WINDOW, USER_ROOT, nvm_hdr, rd32_le, wr_mem_desc, wr32_le, wr64_le,
};
use super::gsp_ctx::{GrCtxDesc, PromoteChan, gen_h, promote_ctx};

pub(super) struct UserChannelCtx<'a> {
    pub(super) bar0: u64,
    pub(super) vram_alloc_base: u64,
    pub(super) vram_alloc_limit: u64,
    pub(super) nv_classes: cranos_nv::NvClassIds,
    pub(super) u_dev: u32,
    pub(super) u_sub: u32,
    pub(super) u_vas: u32,
    pub(super) grctx_descs: &'a [GrCtxDesc],
    pub(super) golden_bufs: &'a [(u16, u64, u64)],
}

#[derive(Clone, Copy)]
pub(super) struct ChannelSpec {
    pub(super) is_compute: bool,
    pub(super) cid: u32,
    pub(super) eng_type: u32,
    pub(super) runlist: u32,
}

pub(super) fn create_user_channel(
    ctx: &UserChannelCtx<'_>,
    mmu: &mut GpuMmu,
    nh: &mut u32,
    spec: ChannelSpec,
) -> Result<(GpChannel, u32), String> {
    let ChannelSpec {
        is_compute,
        cid,
        eng_type,
        runlist,
    } = spec;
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
    pramin_write(ctx.bar0, ramfc_pa + 0x200, &pdb_hdr);
    let mut sc_mask = [0u8; 8];
    wr32_le(&mut sc_mask, 0, 1); // subctx 0 valid
    pramin_write(ctx.bar0, ramfc_pa + 0x298, &sc_mask);
    pramin_write(ctx.bar0, ramfc_pa + 0x2A0, &pdb_hdr);

    // Match nouveau r570_chan_alloc exactly: userdOffset=0, userdMem.size=0x200,
    // cacheAttrib=1 (UNCACHED) for VRAM inst/userd/ramfc, mthdbuf in sysmem (1, 0).
    let userd_i = cid & 7;
    let flags = (1u32 << 5) | (userd_i << 8) | (1u32 << 21); // PRIV | USERD_IDX | USERD_PAGE_FIXED
    let mut cp = [0u8; 368];
    wr64_le(&mut cp, 8, ring_va);
    wr32_le(&mut cp, 16, GPFIFO_ENTRIES);
    wr32_le(&mut cp, 20, flags);
    wr32_le(&mut cp, 28, ctx.u_vas); // hVASpace
    wr32_le(&mut cp, 128, eng_type);
    wr32_le(&mut cp, 132, cid);
    wr_mem_desc(&mut cp, 144, ramfc_pa, 0x1000, 2, 1); // instanceMem (FBMEM, UNCACHED)
    wr_mem_desc(&mut cp, 168, userd_pa, 0x200, 2, 1); // userdMem (FBMEM, UNCACHED)
    wr_mem_desc(&mut cp, 192, ramfc_pa, 0x200, 2, 1); // ramfcMem (FBMEM, UNCACHED)
    wr_mem_desc(&mut cp, 216, mthd_sys_pa, 0x5000, 1, 0); // mthdbufMem (SYSMEM, CACHED)
    wr32_le(&mut cp, 244, 0x1A); // internalFlags

    let ch_obj = gen_h(nh);
    let ch_resp =
        nvgpu::rpc_rm_alloc_resp(USER_ROOT, ctx.u_dev, ch_obj, ctx.nv_classes.gpfifo, &cp)?;
    let resp_cid = if ch_resp.len() >= 136 {
        rd32_le(&ch_resp, 132)
    } else {
        cid
    };

    let cls_obj = gen_h(nh);
    if is_compute {
        // Promote GR context BEFORE allocating compute class (per nouveau r535_gr_chan_new).
        promote_ctx(
            "user_gr",
            mmu,
            PromoteChan {
                client: USER_ROOT,
                subdev: ctx.u_sub,
                ch_obj,
            },
            false,
            ctx.grctx_descs,
            Some(ctx.golden_bufs),
        )?;
        nvgpu::rpc_rm_alloc(USER_ROOT, ch_obj, cls_obj, ctx.nv_classes.compute, &[])?;
    } else if eng_type >= 9 {
        let mut ce_p = [0u8; 8]; // NVC0B5_ALLOCATION_PARAMETERS
        wr32_le(&mut ce_p, 0, 1); // VERSION_1
        wr32_le(&mut ce_p, 4, eng_type);
        nvgpu::rpc_rm_alloc(USER_ROOT, ch_obj, cls_obj, ctx.nv_classes.dma_copy, &ce_p)?;
    } else {
        nvgpu::rpc_rm_alloc(USER_ROOT, ch_obj, cls_obj, ctx.nv_classes.dma_copy, &[])?;
    }

    nvgpu::rpc_rm_control(USER_ROOT, ch_obj, CMD_GPFIFO_BIND, &eng_type.to_le_bytes())?;
    nvgpu::rpc_rm_control(USER_ROOT, ch_obj, CMD_GPFIFO_SCHEDULE, &[1u8, 0u8])?;

    // Locate actual hardware ChID in PFIFO channel table (0x800000) matching ramfc_pa >> 12.
    let want_pfn = (ramfc_pa >> 12) as u32;
    let mut hw_chid = if resp_cid != 0 { resp_cid } else { cid };
    for i in 0..64u32 {
        let v = rd32_pub(ctx.bar0, NV_PCCSR_CHANNEL_INST_BASE + i * 8);
        if (v & 0x8000_0000) != 0 && (v & 0x0FFF_FFFF) == want_pfn {
            hw_chid = i;
            break;
        }
    }
    let ccsr0 = rd32_pub(ctx.bar0, NV_PCCSR_CHANNEL_INST_BASE + hw_chid * 8);
    let ccsr1 = rd32_pub(ctx.bar0, NV_PCCSR_CHANNEL_INST_BASE + hw_chid * 8 + 4);
    let hw_rl = (ccsr1 >> 16) & 0xF;
    let mut r_userd = [0u8; 8];
    let mut r_gp = [0u8; 8];
    pramin_read(ctx.bar0, ramfc_pa + 0x008, &mut r_userd);
    pramin_read(ctx.bar0, ramfc_pa + 0x048, &mut r_gp);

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
    let eff_userd_pa = if r_userd_u64 >= ctx.vram_alloc_base && r_userd_u64 < ctx.vram_alloc_limit {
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
}

pub(super) fn init_subchannels(
    bar0: u64,
    nv_classes: cranos_nv::NvClassIds,
    lmem_va: u64,
    lmem_per_tpc: u64,
    compute_ch: &mut GpChannel,
    copy_ch: &mut GpChannel,
) -> Result<(), String> {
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
    Ok(())
}
