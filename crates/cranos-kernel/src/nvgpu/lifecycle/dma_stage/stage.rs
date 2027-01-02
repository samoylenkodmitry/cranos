use alloc::string::String;
use alloc::vec::Vec;

use crate::kprintln;
use crate::nvgpu::falcon::compute_wpr_layout;
use crate::nvgpu::lifecycle::init_job::GspFirmwareBlobs;
use crate::nvgpu::mmio::chip_id_from_boot0;
use crate::nvgpu::types::{FWSEC_CMD_FRTS, FWSEC_CMD_SB, FwsecDescV2, HsBooterImage, NvGpuState};
use crate::nvgpu::vbios::{build_patched_fwsec_dma, parse_vbios_from_prom};
use crate::ring0::GpuDeviceInfo;

use super::firmware::stage_firmware_blobs;
use super::libos::stage_libos_logs;
use super::queues::stage_rpc_queues_and_rm_args;
use super::wpr_meta::stage_wpr_meta;

pub(in super::super) struct StagedGspBoot {
    pub(in super::super) state: NvGpuState,
    pub(in super::super) fwsec_frts_phys: u64,
    pub(in super::super) fwsec_desc: FwsecDescV2,
    pub(in super::super) booter_load: HsBooterImage,
    pub(in super::super) radix3_phys: u64,
    pub(in super::super) shm_phys: u64,
}

pub(in super::super) fn stage_gsp_boot(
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

    let fw = stage_firmware_blobs(blobs, t0)?;

    // 5. Compute exact TU106 LIBOS2 WPR2 layout at top of 8 GiB VRAM.
    let layout = compute_wpr_layout(bar0, fb_size, fw.bl_data_sz as u64, fw.fwimage_len as u64);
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

    let q = stage_rpc_queues_and_rm_args()?;
    let logs = stage_libos_logs(q.rm_args_phys)?;
    let wpr_meta_phys = stage_wpr_meta(&layout, &fw)?;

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
        app_version: fw.app_version,
        wpr_meta_phys,
        libos_args_phys: logs.libos_args_phys,
        loginit_phys: logs.loginit_phys,
        logintr_phys: logs.logintr_phys,
        logrm_phys: logs.logrm_phys,
        cmdq_phys: q.cmdq_phys,
        msgq_phys: q.msgq_phys,
        msgq_count: q.msgq_count,
        cmdq_seq: 0,
        fwsec_sb_dma_phys: fwsec_sb_phys,
        fwsec_sb_desc: fwsec_desc.clone(),
        acr_bl_code: fw.acr_bl_code,
        acr_bl_boot_addr: fw.acr_bl_boot_addr,
        booter_unload: fw.booter_unload,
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
        booter_load: fw.booter_load,
        radix3_phys: fw.radix3_phys,
        shm_phys: q.shm_phys,
    })
}
