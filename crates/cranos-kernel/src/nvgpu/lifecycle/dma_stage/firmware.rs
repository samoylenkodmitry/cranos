use alloc::string::String;
use alloc::vec::Vec;

use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::nvgpu::falcon::build_radix3_for_image;
use crate::nvgpu::lifecycle::init_job::GspFirmwareBlobs;
use crate::nvgpu::mmio::{align_up_usize, flush_dma_range, probed_nv_arch, rd_u32_le};
use crate::nvgpu::types::{GSP_PAGE_SIZE, HsBooterImage};
use crate::nvgpu::vbios::{find_elf64_section, parse_acr_bl, parse_hs_booter};

pub(super) struct StagedFirmware {
    pub(super) acr_bl_code: Vec<u8>,
    pub(super) acr_bl_boot_addr: u32,
    pub(super) booter_load: HsBooterImage,
    pub(super) booter_unload: HsBooterImage,
    pub(super) app_version: u32,
    pub(super) manifest_off: u64,
    pub(super) monitor_data_off: u64,
    pub(super) monitor_code_off: u64,
    pub(super) bl_data_sz: usize,
    pub(super) bl_dma_phys: u64,
    pub(super) fwimage_len: usize,
    pub(super) fwsig_len: usize,
    pub(super) radix3_phys: u64,
    pub(super) sig_dma_phys: u64,
}

pub(super) fn stage_firmware_blobs(
    blobs: GspFirmwareBlobs,
    t0: u64,
) -> Result<StagedFirmware, String> {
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

    Ok(StagedFirmware {
        acr_bl_code,
        acr_bl_boot_addr,
        booter_load,
        booter_unload,
        app_version,
        manifest_off,
        monitor_data_off,
        monitor_code_off,
        bl_data_sz,
        bl_dma_phys,
        fwimage_len,
        fwsig_len,
        radix3_phys,
        sig_dma_phys,
    })
}
