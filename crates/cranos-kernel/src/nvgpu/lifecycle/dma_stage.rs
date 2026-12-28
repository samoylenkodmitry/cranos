use alloc::string::String;
use alloc::vec::Vec;
use core::ptr::write_volatile;

use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::ring0::GpuDeviceInfo;

use super::super::falcon::*;
use super::super::mmio::*;
use super::super::types::*;
use super::super::vbios::*;
use super::init_job::GspFirmwareBlobs;

pub(super) struct StagedGspBoot {
    pub(super) state: NvGpuState,
    pub(super) fwsec_frts_phys: u64,
    pub(super) fwsec_desc: FwsecDescV2,
    pub(super) booter_load: HsBooterImage,
    pub(super) radix3_phys: u64,
    pub(super) shm_phys: u64,
}

pub(super) fn stage_gsp_boot(
    pci: GpuDeviceInfo,
    chip_boot0: u32,
    saved_bar1_block: u32,
    fb_size: u64,
    blobs: GspFirmwareBlobs,
    t0: u64,
) -> Result<StagedGspBoot, String> {
    let bar0 = pci.bar0;
    let chip_id = chip_id_from_boot0(chip_boot0);

    // 1. Read VBIOS from PROM and parse FWSEC_PROD (0x85) v2 descriptor.
    let vbios = parse_vbios_from_prom(bar0)?;
    kprintln!(
        "[nvgpu] VBIOS ok (rom={:#x} fwsec v{} imem={:#x} dmem={:#x})",
        vbios.raw.len(),
        vbios.fwsec.version,
        vbios.fwsec.imem_load_size,
        vbios.fwsec.dmem_load_size
    );

    // 2. Parse the 5 signed tu106 570.144 firmware blobs.
    let GspFirmwareBlobs {
        acr_blob,
        bl_blob,
        booter_load_blob,
        booter_unload_blob,
        gsp_elf,
    } = blobs;
    let (acr_bl_code, acr_bl_boot_addr) = parse_acr_bl(&acr_blob)?;
    let booter_load = parse_hs_booter("booter_load", &booter_load_blob)?;
    let booter_unload = parse_hs_booter("booter_unload", &booter_unload_blob)?;
    let fw_ms = (cpu::now_nanos() - t0) / 1_000_000;
    kprintln!(
        "[nvgpu] parsed 5 fw blobs in {} ms (gsp.bin={} B)",
        fw_ms,
        gsp_elf.len()
    );

    // 3. Parse bootloader.bin RM_RISCV_UCODE_DESC and copy bootloader image to DMA.
    if rd_u32_le(&bl_blob, 0)? != 0x10DE {
        return Err(String::from("bad bootloader.bin magic"));
    }
    let bl_hdr_off = rd_u32_le(&bl_blob, 12)? as usize;
    let bl_data_off = rd_u32_le(&bl_blob, 16)? as usize;
    let bl_data_sz = rd_u32_le(&bl_blob, 20)? as usize;
    let app_version = rd_u32_le(&bl_blob, bl_hdr_off + 28)?;
    let manifest_off = rd_u32_le(&bl_blob, bl_hdr_off + 32)? as u64;
    let monitor_data_off = rd_u32_le(&bl_blob, bl_hdr_off + 40)? as u64;
    let monitor_code_off = rd_u32_le(&bl_blob, bl_hdr_off + 48)? as u64;

    let bl_dma_phys = mem::alloc_dma_zeroed(bl_data_sz, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc bootloader DMA failed"))?;
    unsafe {
        core::ptr::copy_nonoverlapping(
            bl_blob.as_ptr().add(bl_data_off),
            bl_dma_phys as *mut u8,
            bl_data_sz,
        );
    }
    flush_dma_range(bl_dma_phys, bl_data_sz);

    // 4. Extract .fwimage and the architecture-matched signature section from gsp.bin ELF64.
    let gsp_sig_section = probed_nv_arch()
        .gsp_firmware_profile()
        .map_or(".fwsignature_tu10x", |p| p.gsp_sig_section);
    let fwimage = find_elf64_section(&gsp_elf, ".fwimage")?;
    let fwsig = find_elf64_section(&gsp_elf, gsp_sig_section)?;
    let fwimage_len = fwimage.len();
    let fwsig_len = fwsig.len();
    let radix3_phys = build_radix3_for_image(fwimage)?;

    let sig_alloc = align_up_usize(fwsig_len, GSP_PAGE_SIZE);
    let sig_dma_phys = mem::alloc_dma_zeroed(sig_alloc, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc signature DMA failed"))?;
    unsafe {
        core::ptr::copy_nonoverlapping(fwsig.as_ptr(), sig_dma_phys as *mut u8, fwsig_len);
    }
    flush_dma_range(sig_dma_phys, sig_alloc);
    drop(gsp_elf);
    drop(bl_blob);
    drop(acr_blob);
    drop(booter_load_blob);
    drop(booter_unload_blob);

    // 5. Compute exact TU106 LIBOS2 WPR2 layout at top of 8 GiB VRAM.
    let layout = compute_wpr_layout(bar0, fb_size, bl_data_sz as u64, fwimage_len as u64);
    kprintln!(
        "[nvgpu] WPR2 layout: rsvd={:#x} wpr2={:#x}..{:#x} heap={:#x}({}MiB) elf={:#x} boot={:#x} frts={:#x} vga={:#x}",
        layout.non_wpr_addr,
        layout.wpr2_addr,
        layout.wpr2_end,
        layout.heap_addr,
        layout.heap_size >> 20,
        layout.elf_addr,
        layout.boot_addr,
        layout.frts_addr,
        layout.vga_addr,
    );

    // 6. Allocate shared RPC queues (PTE table + 256 KiB cmdq + 256 KiB msgq).
    let q_pages = (QUEUE_SIZE * 2) / GSP_PAGE_SIZE;
    let pte_cnt = q_pages + (q_pages * 8).div_ceil(GSP_PAGE_SIZE);
    let pt_size = align_up_usize(pte_cnt * 8, GSP_PAGE_SIZE);
    let shm_size = pt_size + QUEUE_SIZE * 2;
    let shm_phys = mem::alloc_dma_zeroed(shm_size, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc GSP shm DMA failed"))?;
    unsafe {
        let ptes = core::slice::from_raw_parts_mut(shm_phys as *mut u64, pte_cnt);
        for (i, slot) in ptes.iter_mut().enumerate() {
            *slot = shm_phys + (i as u64) * GSP_PAGE_SIZE as u64;
        }
    }
    let cmdq_phys = shm_phys + pt_size as u64;
    let msgq_phys = cmdq_phys + QUEUE_SIZE as u64;
    let msgq_count = ((QUEUE_SIZE - GSP_PAGE_SIZE) / GSP_PAGE_SIZE) as u32;
    let cmdq_tx = MsgqTxHeader {
        version: 0,
        size: QUEUE_SIZE as u32,
        msg_size: GSP_PAGE_SIZE as u32,
        msg_count: msgq_count,
        write_ptr: 0,
        flags: 1,
        rx_hdr_off: core::mem::size_of::<MsgqTxHeader>() as u32,
        entry_off: GSP_PAGE_SIZE as u32,
    };
    unsafe {
        write_volatile(cmdq_phys as *mut MsgqTxHeader, cmdq_tx);
    }
    flush_dma_range(shm_phys, shm_size);

    // 7. Allocate RMARGS (r570 GSP_ARGUMENTS_CACHED).
    let rm_args_phys = mem::alloc_dma_zeroed(GSP_PAGE_SIZE, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc rm_args DMA failed"))?;
    let rm_args = GspArgumentsCached {
        shared_mem_phys_addr: shm_phys,
        page_table_entry_count: pte_cnt as u32,
        _pad0: 0,
        cmd_queue_offset: pt_size as u64,
        stat_queue_offset: (pt_size + QUEUE_SIZE) as u64,
        sr_old_level: 0,
        sr_flags: 0,
        sr_in_pm_transition: 0,
        _pad1: [0; 3],
        gpu_instance: 0,
        b_dmem_stack: 1,
        _pad2: [0; 7],
        profiler_pa: 0,
        profiler_size: 0,
    };
    unsafe {
        write_volatile(rm_args_phys as *mut GspArgumentsCached, rm_args);
    }
    flush_dma_range(rm_args_phys, GSP_PAGE_SIZE);

    // 8. Allocate LIBOS2 log buffers (with PTE arrays) and libos_args page.
    let log_sz = 0x1_0000usize;
    let loginit_phys = mem::alloc_dma_zeroed(log_sz, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc loginit DMA failed"))?;
    let logintr_phys = mem::alloc_dma_zeroed(log_sz, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc logintr DMA failed"))?;
    let logrm_phys = mem::alloc_dma_zeroed(log_sz, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc logrm DMA failed"))?;
    fill_libos_log_ptes(loginit_phys, log_sz);
    fill_libos_log_ptes(logintr_phys, log_sz);
    fill_libos_log_ptes(logrm_phys, log_sz);

    let libos_args_phys = mem::alloc_dma_zeroed(GSP_PAGE_SIZE, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc libos_args DMA failed"))?;
    let entries = [
        LibosMemoryRegionInitArg {
            id8: libos_id8("LOGINIT"),
            pa: loginit_phys,
            size: log_sz as u64,
            kind: LIBOS_MEMORY_REGION_CONTIGUOUS,
            loc: LIBOS_MEMORY_REGION_LOC_SYSMEM,
            pad: [0; 6],
        },
        LibosMemoryRegionInitArg {
            id8: libos_id8("LOGINTR"),
            pa: logintr_phys,
            size: log_sz as u64,
            kind: LIBOS_MEMORY_REGION_CONTIGUOUS,
            loc: LIBOS_MEMORY_REGION_LOC_SYSMEM,
            pad: [0; 6],
        },
        LibosMemoryRegionInitArg {
            id8: libos_id8("LOGRM"),
            pa: logrm_phys,
            size: log_sz as u64,
            kind: LIBOS_MEMORY_REGION_CONTIGUOUS,
            loc: LIBOS_MEMORY_REGION_LOC_SYSMEM,
            pad: [0; 6],
        },
        LibosMemoryRegionInitArg {
            id8: libos_id8("RMARGS"),
            pa: rm_args_phys,
            size: GSP_PAGE_SIZE as u64,
            kind: LIBOS_MEMORY_REGION_CONTIGUOUS,
            loc: LIBOS_MEMORY_REGION_LOC_SYSMEM,
            pad: [0; 6],
        },
    ];
    unsafe {
        core::ptr::copy_nonoverlapping(
            entries.as_ptr(),
            libos_args_phys as *mut LibosMemoryRegionInitArg,
            entries.len(),
        );
    }
    flush_dma_range(libos_args_phys, GSP_PAGE_SIZE);

    // 9. Populate GspFwWprMeta (256 bytes).
    let wpr_meta_phys = mem::alloc_dma_zeroed(GSP_PAGE_SIZE, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc wpr_meta DMA failed"))?;
    let wpr_meta = GspFwWprMeta {
        magic: GSP_FW_WPR_META_MAGIC,
        revision: GSP_FW_WPR_META_REVISION,
        sysmem_addr_of_radix3_elf: radix3_phys,
        size_of_radix3_elf: layout.elf_size,
        sysmem_addr_of_bootloader: bl_dma_phys,
        size_of_bootloader: layout.boot_size,
        bootloader_code_offset: monitor_code_off,
        bootloader_data_offset: monitor_data_off,
        bootloader_manifest_offset: manifest_off,
        sysmem_addr_of_signature: sig_dma_phys,
        size_of_signature: fwsig_len as u64,
        gsp_fw_rsvd_start: layout.non_wpr_addr,
        non_wpr_heap_offset: layout.non_wpr_addr,
        non_wpr_heap_size: layout.non_wpr_size,
        gsp_fw_wpr_start: layout.wpr2_addr,
        gsp_fw_heap_offset: layout.heap_addr,
        gsp_fw_heap_size: layout.heap_size,
        gsp_fw_offset: layout.elf_addr,
        boot_bin_offset: layout.boot_addr,
        frts_offset: layout.frts_addr,
        frts_size: layout.frts_size,
        gsp_fw_wpr_end: layout.wpr2_end,
        fb_size: layout.fb_size,
        vga_workspace_offset: layout.vga_addr,
        vga_workspace_size: layout.vga_size,
        boot_count: 0,
        partition_rpc_addr: 0,
        partition_rpc_req_off: 0,
        partition_rpc_rep_off: 0,
        elf_code_offset: 0,
        elf_data_offset: 0,
        elf_code_size: 0,
        elf_data_size: 0,
        ls_ucode_version: 0,
        gsp_fw_heap_vf_partition_count: 0,
        flags: 0,
        padding: [0; 2],
        pmu_reserved_size: 0,
        verified: 0,
    };
    unsafe {
        write_volatile(wpr_meta_phys as *mut GspFwWprMeta, wpr_meta);
    }
    flush_dma_range(wpr_meta_phys, GSP_PAGE_SIZE);

    // 10. Build patched FWSEC-FRTS (boot) and FWSEC-SB (teardown) DMA images.
    let fwsec_frts_phys =
        build_patched_fwsec_dma(&vbios, FWSEC_CMD_FRTS, layout.frts_addr, layout.frts_size)?;
    let fwsec_sb_phys = build_patched_fwsec_dma(&vbios, FWSEC_CMD_SB, 0, 0)?;
    let fwsec_desc = vbios.fwsec.clone();
    drop(vbios);

    let state = NvGpuState {
        pci,
        bar0,
        chip_boot0,
        chip_id,
        saved_bar1_block,
        layout,
        app_version,
        wpr_meta_phys,
        libos_args_phys,
        loginit_phys,
        logintr_phys,
        logrm_phys,
        cmdq_phys,
        msgq_phys,
        msgq_count,
        cmdq_seq: 0,
        fwsec_sb_dma_phys: fwsec_sb_phys,
        fwsec_sb_desc: fwsec_desc.clone(),
        acr_bl_code,
        acr_bl_boot_addr,
        booter_unload,
        gpu_name: String::from("TU106M"),
        fb_bus_width: 0,
        l2_cache_size: 0,
        bar1_pde_base: 0,
        bar2_pde_base: 0,
        h_internal_client: 0,
        h_internal_device: 0,
        h_internal_subdevice: 0,
        seq_count: 0,
        init_ms: 0,
        gsp_running: false,
        last_errors: Vec::new(),
        rpc_tx_buf: Vec::new(),
    };

    Ok(StagedGspBoot {
        state,
        fwsec_frts_phys,
        fwsec_desc,
        booter_load,
        radix3_phys,
        shm_phys,
    })
}
