use alloc::format;
use alloc::string::String;
use core::sync::atomic::{Ordering, fence};

use super::super::mmio::{mask32, rd32, wr32};
use super::super::types::{
    FALCON_DMAIDX_PHYS_SYS_NCOH, FLCN_BOOTVEC, FLCN_CPUCTL, FLCN_DMACTL, FLCN_FBIF_CTL,
    FLCN_FBIF_TRANSCFG_BASE, FLCN_HWCFG, FLCN_MAILBOX0, FLCN_MAILBOX1, FLCN_SCTL, FlcnBlDmemDescV2,
    FwsecDescV2, HsBooterImage, NV_PGSP_BASE, NV_PSEC_BASE,
};
use super::engine::{falcon_full_reset, falcon_pio_wr_dmem, falcon_pio_wr_imem, falcon_wait_halt};

pub(in crate::nvgpu) fn run_fwsec_on_gsp(
    bar0: u64,
    chip_boot0: u32,
    fw_phys: u64,
    desc: &FwsecDescV2,
    acr_code: &[u8],
    acr_boot_addr: u32,
    label: &str,
) -> Result<(), String> {
    falcon_full_reset(bar0, NV_PGSP_BASE, chip_boot0)?;
    mask32(bar0, NV_PGSP_BASE + FLCN_FBIF_CTL, 0x80, 0x80);
    wr32(bar0, NV_PGSP_BASE + FLCN_DMACTL, 0);

    let hwcfg = rd32(bar0, NV_PGSP_BASE + FLCN_HWCFG);
    let code_limit = (hwcfg & 0x1FF) << 8;
    let boot_sz = acr_code.len() as u32;
    if boot_sz == 0 || boot_sz > code_limit || (boot_sz & 0xFF) != 0 {
        return Err(format!(
            "{}: invalid acr_bl size {:#x} vs IMEM {:#x}",
            label, boot_sz, code_limit
        ));
    }

    // Load acr/bl at top of GSP IMEM with virtual start_tag.
    falcon_pio_wr_imem(
        bar0,
        NV_PGSP_BASE,
        code_limit - boot_sz,
        acr_code,
        (acr_boot_addr >> 8) as u16,
        false,
    );

    let bl_desc = FlcnBlDmemDescV2 {
        reserved: [0; 4],
        signature: [0; 4],
        ctx_dma: FALCON_DMAIDX_PHYS_SYS_NCOH,
        code_dma_base: fw_phys,
        non_sec_code_off: desc.imem_phys_base,
        non_sec_code_size: desc.imem_load_size.saturating_sub(desc.imem_sec_size),
        sec_code_off: desc.imem_sec_base,
        sec_code_size: desc.imem_sec_size,
        code_entry_point: 0,
        data_dma_base: fw_phys + desc.dmem_offset as u64,
        data_size: desc.dmem_load_size,
        argc: 0,
        argv: 0,
    };
    mask32(
        bar0,
        NV_PGSP_BASE + FLCN_FBIF_TRANSCFG_BASE + FALCON_DMAIDX_PHYS_SYS_NCOH * 4,
        0x7,
        0x5,
    );
    let bl_bytes = unsafe {
        core::slice::from_raw_parts(
            &bl_desc as *const FlcnBlDmemDescV2 as *const u8,
            core::mem::size_of::<FlcnBlDmemDescV2>(),
        )
    };
    falcon_pio_wr_dmem(bar0, NV_PGSP_BASE, 0, bl_bytes);

    fence(Ordering::SeqCst);
    wr32(bar0, NV_PGSP_BASE + FLCN_MAILBOX0, 0);
    wr32(bar0, NV_PGSP_BASE + FLCN_BOOTVEC, acr_boot_addr);
    wr32(bar0, NV_PGSP_BASE + FLCN_CPUCTL, 0x2);

    falcon_wait_halt(bar0, NV_PGSP_BASE, 2000)?;
    let mb0 = rd32(bar0, NV_PGSP_BASE + FLCN_MAILBOX0);
    let mb1 = rd32(bar0, NV_PGSP_BASE + FLCN_MAILBOX1);
    if mb0 != 0 {
        return Err(format!(
            "{}: mailbox error MB0={:#010x} MB1={:#010x} SCTL={:#010x}",
            label,
            mb0,
            mb1,
            rd32(bar0, NV_PGSP_BASE + FLCN_SCTL)
        ));
    }
    Ok(())
}

pub(in crate::nvgpu) fn run_hs_booter_on_sec2(
    bar0: u64,
    chip_boot0: u32,
    fw: &HsBooterImage,
    mbox0: u32,
    mbox1: u32,
    label: &str,
) -> Result<(), String> {
    falcon_full_reset(bar0, NV_PSEC_BASE, chip_boot0)?;
    mask32(bar0, NV_PSEC_BASE + FLCN_FBIF_CTL, 0x80, 0x80);
    wr32(bar0, NV_PSEC_BASE + FLCN_DMACTL, 0);

    if fw.nmem_size > 0 {
        let s = &fw.patched[0..fw.nmem_size as usize];
        falcon_pio_wr_imem(
            bar0,
            NV_PSEC_BASE,
            fw.nmem_base,
            s,
            (fw.nmem_base >> 8) as u16,
            false,
        );
    }
    if fw.imem_size > 0 {
        let s = &fw.patched[fw.imem_base_img as usize..(fw.imem_base_img + fw.imem_size) as usize];
        falcon_pio_wr_imem(
            bar0,
            NV_PSEC_BASE,
            fw.imem_base,
            s,
            (fw.imem_base >> 8) as u16,
            true,
        );
    }
    if fw.dmem_size > 0 {
        let s = &fw.patched[fw.dmem_base_img as usize..(fw.dmem_base_img + fw.dmem_size) as usize];
        falcon_pio_wr_dmem(bar0, NV_PSEC_BASE, 0, s);
    }

    fence(Ordering::SeqCst);
    wr32(bar0, NV_PSEC_BASE + FLCN_MAILBOX0, mbox0);
    wr32(bar0, NV_PSEC_BASE + FLCN_MAILBOX1, mbox1);
    wr32(bar0, NV_PSEC_BASE + FLCN_BOOTVEC, fw.boot_addr);
    wr32(bar0, NV_PSEC_BASE + FLCN_CPUCTL, 0x2);

    falcon_wait_halt(bar0, NV_PSEC_BASE, 4000)?;
    let out0 = rd32(bar0, NV_PSEC_BASE + FLCN_MAILBOX0);
    let out1 = rd32(bar0, NV_PSEC_BASE + FLCN_MAILBOX1);
    if out0 != 0 {
        return Err(format!(
            "{}: SEC2 error MB0={:#010x} MB1={:#010x} SCTL={:#010x} DBG={:#010x}",
            label,
            out0,
            out1,
            rd32(bar0, NV_PSEC_BASE + FLCN_SCTL),
            rd32(bar0, NV_PSEC_BASE + 0x408),
        ));
    }
    Ok(())
}
