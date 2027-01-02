use alloc::format;
use alloc::string::String;

use crate::cpu;

use super::super::mmio::{mask32, rd32, wr32};
use super::super::types::{
    FLCN_CPUCTL, FLCN_CPUCTL_ALIAS, FLCN_DMACTL, FLCN_DMEMC0, FLCN_DMEMD0, FLCN_ENGCTL_RESET,
    FLCN_IMEMC0, FLCN_IMEMD0, FLCN_IMEMT0, FLCN_IRQMCLR, FLCN_ITFEN, FLCN_MAILBOX0, FLCN_MAILBOX1,
    FLCN_RM, FLCN_SCTL, NV_PGSP_BASE, NV_PGSP_RISCV_ACTIVE, NV_PGSP_RISCV_OFFSET,
};

fn falcon_wait_scrub(bar0: u64, base: u32) -> Result<(), String> {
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

pub(in crate::nvgpu) fn falcon_reset_eng(bar0: u64, base: u32) -> Result<(), String> {
    mask32(bar0, base + FLCN_ENGCTL_RESET, 1, 1);
    cpu::busy_wait_us(20);
    mask32(bar0, base + FLCN_ENGCTL_RESET, 1, 0);
    falcon_wait_scrub(bar0, base)
}

pub(in crate::nvgpu) fn falcon_full_reset(
    bar0: u64,
    base: u32,
    chip_boot0: u32,
) -> Result<(), String> {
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

pub(in crate::nvgpu) fn falcon_start_cpu(bar0: u64, base: u32) {
    if (rd32(bar0, base + FLCN_CPUCTL) & 0x40) != 0 {
        wr32(bar0, base + FLCN_CPUCTL_ALIAS, 0x2);
    } else {
        wr32(bar0, base + FLCN_CPUCTL, 0x2);
    }
}

pub(in crate::nvgpu) fn falcon_wait_halt(
    bar0: u64,
    base: u32,
    timeout_ms: u64,
) -> Result<(), String> {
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

pub(in crate::nvgpu) fn gsp_riscv_active(bar0: u64) -> bool {
    (rd32(
        bar0,
        NV_PGSP_BASE + NV_PGSP_RISCV_OFFSET + NV_PGSP_RISCV_ACTIVE,
    ) & 1)
        != 0
}
