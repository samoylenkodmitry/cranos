use alloc::format;
use alloc::string::String;
use core::ptr::write_volatile;
use core::sync::atomic::{Ordering, fence};

use crate::cpu;
use crate::mem;

use super::mmio::*;
use super::types::*;

pub(super) fn falcon_wait_scrub(bar0: u64, base: u32) -> Result<(), String> {
    let _ = mask32(bar0, base + FLCN_MAILBOX0, 0, 0);
    let start = cpu::now_nanos();
    while (rd32(bar0, base + FLCN_DMACTL) & 0x6) != 0 {
        if cpu::now_nanos().saturating_sub(start) > 100_000_000 {
            return Err(format!(
                "falcon {:#x} mem scrub timeout (DMACTL={:#010x})",
                base,
                rd32(bar0, base + FLCN_DMACTL)
            ));
        }
        cpu::busy_wait_us(5);
    }
    Ok(())
}

pub(super) fn falcon_reset_eng(bar0: u64, base: u32) -> Result<(), String> {
    mask32(bar0, base + FLCN_ENGCTL_RESET, 1, 1);
    cpu::busy_wait_us(20);
    mask32(bar0, base + FLCN_ENGCTL_RESET, 1, 0);
    falcon_wait_scrub(bar0, base)
}

pub(super) fn falcon_full_reset(bar0: u64, base: u32, chip_boot0: u32) -> Result<(), String> {
    mask32(bar0, base + FLCN_ITFEN, 0x3, 0);
    wr32(bar0, base + FLCN_IRQMCLR, 0xFFFF_FFFF);
    falcon_reset_eng(bar0, base)?;
    falcon_reset_eng(bar0, base)?;
    wr32(bar0, base + FLCN_RM, chip_boot0);
    Ok(())
}

pub(super) fn falcon_pio_wr_imem(
    bar0: u64,
    base: u32,
    dst: u32,
    src: &[u8],
    mut tag: u16,
    sec: bool,
) {
    let sec_bit = if sec { 1u32 << 28 } else { 0 };
    wr32(bar0, base + FLCN_IMEMC0, sec_bit | (1u32 << 24) | dst);
    for chunk in src.chunks(256) {
        wr32(bar0, base + FLCN_IMEMT0, tag as u32);
        tag = tag.wrapping_add(1);
        for w in chunk.as_chunks::<4>().0 {
            wr32(bar0, base + FLCN_IMEMD0, u32::from_le_bytes(*w));
        }
    }
}

pub(super) fn falcon_pio_wr_dmem(bar0: u64, base: u32, dst: u32, src: &[u8]) {
    wr32(bar0, base + FLCN_DMEMC0, (1u32 << 24) | dst);
    for w in src.as_chunks::<4>().0 {
        wr32(bar0, base + FLCN_DMEMD0, u32::from_le_bytes(*w));
    }
}

pub(super) fn falcon_start_cpu(bar0: u64, base: u32) {
    if (rd32(bar0, base + FLCN_CPUCTL) & 0x40) != 0 {
        wr32(bar0, base + FLCN_CPUCTL_ALIAS, 0x2);
    } else {
        wr32(bar0, base + FLCN_CPUCTL, 0x2);
    }
}

pub(super) fn falcon_wait_halt(bar0: u64, base: u32, timeout_ms: u64) -> Result<(), String> {
    let start = cpu::now_nanos();
    let limit = timeout_ms * 1_000_000;
    while (rd32(bar0, base + FLCN_CPUCTL) & 0x10) == 0 {
        if cpu::now_nanos().saturating_sub(start) > limit {
            return Err(format!(
                "falcon {:#x} halt timeout (CPUCTL={:#010x} SCTL={:#010x} MB0={:#010x} MB1={:#010x})",
                base,
                rd32(bar0, base + FLCN_CPUCTL),
                rd32(bar0, base + FLCN_SCTL),
                rd32(bar0, base + FLCN_MAILBOX0),
                rd32(bar0, base + FLCN_MAILBOX1),
            ));
        }
        cpu::busy_wait_us(50);
    }
    Ok(())
}

pub(super) fn gsp_riscv_active(bar0: u64) -> bool {
    (rd32(
        bar0,
        NV_PGSP_BASE + NV_PGSP_RISCV_OFFSET + NV_PGSP_RISCV_ACTIVE,
    ) & 1)
        != 0
}

pub(super) fn run_fwsec_on_gsp(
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

pub(super) fn run_hs_booter_on_sec2(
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

pub(super) fn build_radix3_for_image(img: &[u8]) -> Result<u64, String> {
    let img_pages = img.len().div_ceil(GSP_PAGE_SIZE);
    let lvl2_pages = (img_pages * 8).div_ceil(GSP_PAGE_SIZE);
    let lvl1_pages = 1usize;
    let lvl0_pages = 1usize;
    if lvl2_pages > 512 {
        return Err(format!(
            "GSP image too large for radix3 ({} pages)",
            img_pages
        ));
    }

    let total_pages = lvl0_pages + lvl1_pages + lvl2_pages + img_pages;
    let total_bytes = total_pages * GSP_PAGE_SIZE;
    let base_phys = mem::alloc_dma_zeroed(total_bytes, GSP_PAGE_SIZE).ok_or_else(|| {
        format!(
            "failed to alloc {} MiB DMA for GSP radix3",
            total_bytes >> 20
        )
    })?;

    let lvl0_phys = base_phys;
    let lvl1_phys = base_phys + GSP_PAGE_SIZE as u64;
    let lvl2_phys = base_phys + 2 * GSP_PAGE_SIZE as u64;
    let img_phys = base_phys + (2 + lvl2_pages) as u64 * GSP_PAGE_SIZE as u64;

    unsafe {
        *(lvl0_phys as *mut u64) = lvl1_phys;
        let l1 = core::slice::from_raw_parts_mut(lvl1_phys as *mut u64, lvl2_pages);
        for (i, slot) in l1.iter_mut().enumerate() {
            *slot = lvl2_phys + (i as u64) * GSP_PAGE_SIZE as u64;
        }
        let l2 = core::slice::from_raw_parts_mut(lvl2_phys as *mut u64, img_pages);
        for (i, slot) in l2.iter_mut().enumerate() {
            *slot = img_phys + (i as u64) * GSP_PAGE_SIZE as u64;
        }
        core::ptr::copy_nonoverlapping(img.as_ptr(), img_phys as *mut u8, img.len());
    }
    flush_dma_range(base_phys, total_bytes);
    Ok(lvl0_phys)
}

pub(super) fn compute_wpr_layout(bar0: u64, fb_size: u64, boot_sz: u64, elf_sz: u64) -> WprLayout {
    let vga_addr = vga_workspace_addr(bar0, fb_size);
    let vga_size = fb_size - vga_addr;
    let wpr2_end = align_down_u64(vga_addr, 0x2_0000);
    let frts_size = 0x10_0000u64;
    let frts_addr = wpr2_end - frts_size;
    let boot_addr = align_down_u64(frts_addr - boot_sz, 0x1000);
    let elf_addr = align_down_u64(boot_addr - elf_sz, 0x1_0000);

    let fb_gb = fb_size.div_ceil(1u64 << 30);
    let raw_heap = GSP_FW_HEAP_PARAM_OS_SIZE_LIBOS2
        + GSP_FW_HEAP_PARAM_BASE_RM_SIZE_TU10X
        + align_up_u64(GSP_FW_HEAP_PARAM_SIZE_PER_GB_FB * fb_gb, 1 << 20)
        + align_up_u64(GSP_FW_HEAP_PARAM_CLIENT_ALLOC_SIZE, 1 << 20);
    let want_heap = raw_heap.max(GSP_FW_HEAP_MIN_LIBOS2);
    let heap_addr = align_down_u64(elf_addr - want_heap, 0x10_0000);
    let heap_size = align_down_u64(elf_addr - heap_addr, 0x10_0000);

    let wpr2_addr = align_down_u64(
        heap_addr - core::mem::size_of::<GspFwWprMeta>() as u64,
        0x10_0000,
    );
    let non_wpr_size = 0x10_0000u64;
    let non_wpr_addr = wpr2_addr - non_wpr_size;

    WprLayout {
        fb_size,
        vga_addr,
        vga_size,
        frts_addr,
        frts_size,
        boot_addr,
        boot_size: boot_sz,
        elf_addr,
        elf_size: elf_sz,
        heap_addr,
        heap_size,
        wpr2_addr,
        wpr2_end,
        non_wpr_addr,
        non_wpr_size,
    }
}

pub(super) fn fill_libos_log_ptes(phys: u64, size: usize) {
    let pages = size / GSP_PAGE_SIZE;
    unsafe {
        write_volatile(phys as *mut u64, 0);
        let ptes = core::slice::from_raw_parts_mut((phys + 8) as *mut u64, pages);
        for (i, slot) in ptes.iter_mut().enumerate() {
            *slot = phys + (i as u64) * GSP_PAGE_SIZE as u64;
        }
    }
    flush_dma_range(phys, GSP_PAGE_SIZE);
}
