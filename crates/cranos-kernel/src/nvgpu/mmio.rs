use alloc::format;
use alloc::string::String;
use core::arch::asm;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{Ordering, fence};

use crate::ring0::{self, GpuDeviceInfo};

use super::types::*;

#[inline]
pub(super) const fn align_up_u64(val: u64, align: u64) -> u64 {
    (val + align - 1) & !(align - 1)
}

#[inline]
pub(super) const fn align_up_usize(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}

#[inline]
pub(super) fn rd_u16_le(buf: &[u8], off: usize) -> Result<u16, String> {
    let s = buf
        .get(off..off + 2)
        .ok_or_else(|| format!("oob u16 read at {:#x} (len={:#x})", off, buf.len()))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
pub(super) fn rd_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let s = buf
        .get(off..off + 4)
        .ok_or_else(|| format!("oob u32 read at {:#x} (len={:#x})", off, buf.len()))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
pub(super) fn rd_u64_le(buf: &[u8], off: usize) -> Result<u64, String> {
    let s = buf
        .get(off..off + 8)
        .ok_or_else(|| format!("oob u64 read at {:#x} (len={:#x})", off, buf.len()))?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

#[inline]
pub(super) fn wr_u32_le(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

#[inline]
pub(super) fn wr_u64_le(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

#[inline]
pub(super) fn rd32(bar0: u64, reg: u32) -> u32 {
    unsafe { read_volatile((bar0 + reg as u64) as *const u32) }
}

#[inline]
pub(super) fn wr32(bar0: u64, reg: u32, val: u32) {
    unsafe { write_volatile((bar0 + reg as u64) as *mut u32, val) }
}

#[inline]
pub(super) fn mask32(bar0: u64, reg: u32, mask: u32, val: u32) -> u32 {
    let old = rd32(bar0, reg);
    wr32(bar0, reg, (old & !mask) | (val & mask));
    old
}

pub(super) fn flush_dma_range(phys: u64, len: usize) {
    if phys == 0 || len == 0 {
        return;
    }
    fence(Ordering::SeqCst);
    let start = phys & !63u64;
    let end = (phys + len as u64 + 63) & !63u64;
    let mut addr = start;
    while addr < end {
        unsafe {
            asm!("clflush [{}]", in(reg) addr, options(nostack, preserves_flags));
        }
        addr += 64;
    }
    unsafe {
        asm!("mfence", options(nostack, preserves_flags));
    }
}

pub(super) fn libos_id8(name: &str) -> u64 {
    let mut id = 0u64;
    for &b in name.as_bytes().iter().take(8) {
        id = (id << 8) | (b as u64);
    }
    id
}

pub(super) fn chip_id_from_boot0(boot0: u32) -> u32 {
    (boot0 >> 20) & 0x1FF
}

pub(super) fn vram_size_bytes(bar0: u64) -> u64 {
    let range = rd32(bar0, NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE);
    let lower_mag = (range >> 4) & 0x3F;
    let lower_scale = range & 0x0F;
    let bytes = (lower_mag as u64) << (lower_scale + 20);
    if (range & (1 << 30)) != 0 {
        bytes * 15 / 16
    } else {
        bytes
    }
}

pub(crate) fn vram_size_mib(bar0: u64) -> u64 {
    vram_size_bytes(bar0) >> 20
}

pub(super) fn vga_workspace_addr(bar0: u64, fb_size: u64) -> u64 {
    let base = fb_size - 0x10_0000;
    let reg = rd32(bar0, NV_PDISP_VGA_WORKSPACE_BASE);
    if (reg & 0x0000_0008) == 0 {
        return base;
    }
    let addr = ((reg & 0xFFFF_FF00) as u64) << 8;
    if addr < base {
        fb_size - 0x2_0000
    } else {
        addr
    }
}

pub(crate) fn sensor_c() -> Option<f32> {
    // The host has the registers of a card in the GPU service for the doorbell. A read changes nothing there.
    gpu_bar0()
        .or_else(crate::nvgpu_exec::shared_bar0)
        .and_then(|bar0| cranos_runtime::power_policy::card_sensor_c(rd32(bar0, NV_THERM_SENSOR)))
}

/// Reads an arbitrary slice from VRAM through the 1 MiB BAR0 PRAMIN window (`0x700000`).
pub fn pramin_read(bar0: u64, vram_off: u64, dst: &mut [u8]) {
    let saved = rd32(bar0, NV_PBUS_BAR0_WINDOW);
    let mut off = 0usize;
    while off < dst.len() {
        let cur = vram_off + off as u64;
        let win_base = cur & !0xFFFFu64;
        let win_off = (cur - win_base) as usize;
        let chunk = (dst.len() - off).min(NV_PRAMIN_SIZE - win_off);
        wr32(bar0, NV_PBUS_BAR0_WINDOW, (win_base >> 16) as u32);
        let _ = rd32(bar0, NV_PBUS_BAR0_WINDOW);
        let src = (bar0 + NV_PRAMIN_BASE as u64 + win_off as u64) as *const u8;
        for i in 0..chunk {
            dst[off + i] = unsafe { read_volatile(src.add(i)) };
        }
        off += chunk;
    }
    wr32(bar0, NV_PBUS_BAR0_WINDOW, saved);
}

/// Writes an arbitrary slice into VRAM through the 1 MiB BAR0 PRAMIN window (`0x700000`).
pub fn pramin_write(bar0: u64, vram_off: u64, src: &[u8]) {
    let saved = rd32(bar0, NV_PBUS_BAR0_WINDOW);
    let mut off = 0usize;
    while off < src.len() {
        let cur = vram_off + off as u64;
        let win_base = cur & !0xFFFFu64;
        let win_off = (cur - win_base) as usize;
        let chunk = (src.len() - off).min(NV_PRAMIN_SIZE - win_off);
        wr32(bar0, NV_PBUS_BAR0_WINDOW, (win_base >> 16) as u32);
        let _ = rd32(bar0, NV_PBUS_BAR0_WINDOW);
        let dst = (bar0 + NV_PRAMIN_BASE as u64 + win_off as u64) as *mut u8;
        let mut i = 0usize;
        while i + 4 <= chunk && ((win_off + i) & 3) == 0 {
            let w = u32::from_le_bytes([
                src[off + i],
                src[off + i + 1],
                src[off + i + 2],
                src[off + i + 3],
            ]);
            unsafe { write_volatile(dst.add(i) as *mut u32, w) };
            i += 4;
        }
        while i < chunk {
            unsafe { write_volatile(dst.add(i), src[off + i]) };
            i += 1;
        }
        off += chunk;
    }
    fence(Ordering::SeqCst);
    wr32(bar0, NV_PBUS_BAR0_WINDOW, saved);
}

pub(super) fn find_tu106m_pci() -> Result<GpuDeviceInfo, String> {
    let devs = ring0::gpu_devices();
    for d in &devs {
        if d.vendor == NVIDIA_VENDOR_ID && d.device == TU106M_DEVICE_ID {
            if !d.bar0_mapped_uc || d.bar0 == 0 {
                return Err(format!("TU106M BAR0 not mapped UC (bar0={:#x})", d.bar0));
            }
            return Ok(d.clone());
        }
    }
    Err(format!(
        "target GPU 10DE:1F14 (TU106M) not found ({} PCI display device(s) seen)",
        devs.len()
    ))
}

pub(crate) fn find_tu106m_pci_bar0() -> Option<u64> {
    let d = find_tu106m_pci().ok()?;
    let cmd = ring0::pci_read32(d.bus, d.dev, d.func, 0x04) & 0xFFFF;
    if (cmd & 0x0002) == 0 {
        return None;
    }
    Some(d.bar0)
}

pub(crate) fn probed_nv_arch() -> cranos_nv::NvArch {
    for d in ring0::gpu_devices() {
        if d.vendor == NVIDIA_VENDOR_ID {
            let arch = cranos_nv::NvArch::from_pci_device(d.device);
            if arch != cranos_nv::NvArch::Other {
                return arch;
            }
        }
    }
    cranos_nv::NvArch::TuringSm75
}

pub(super) fn find_tu106m() -> Result<GpuDeviceInfo, String> {
    let d = find_tu106m_pci()?;
    let boot0 = rd32(d.bar0, NV_PMC_BOOT_0);
    let cid = chip_id_from_boot0(boot0);
    if cid != TU106_CHIP_ID {
        let pci_cmd = ring0::pci_read32(d.bus, d.dev, d.func, 0x04) & 0xFFFF;
        return Err(format!(
            "expected chip_id {:#x}, got {:#x} (BOOT_0={:#010x} pci_cmd={:#06x})",
            TU106_CHIP_ID, cid, boot0, pci_cmd
        ));
    }
    Ok(d)
}

pub(crate) fn rd32_pub(bar0: u64, reg: u32) -> u32 {
    rd32(bar0, reg)
}

pub(crate) fn wr32_pub(bar0: u64, reg: u32, val: u32) {
    wr32(bar0, reg, val);
}

pub(crate) fn flush_dma_pub(phys: u64, len: usize) {
    flush_dma_range(phys, len);
}

pub(crate) fn gpu_bar0() -> Option<u64> {
    unsafe { (*core::ptr::addr_of!(GPU_STATE)).as_ref().map(|s| s.bar0) }
}

pub(crate) fn pci_gpu_bar0() -> Option<u64> {
    find_tu106m_pci().ok().map(|p| p.bar0)
}

pub(crate) fn gpu_bar1_phys() -> Option<u64> {
    unsafe {
        (*core::ptr::addr_of!(GPU_STATE))
            .as_ref()
            .map(|s| s.pci.bar1)
    }
}

pub(crate) fn gpu_temp_c() -> i32 {
    if let Some(gt) = crate::power::snapshot().gpu_temp_c {
        return gt as i32;
    }
    sensor_c().map_or(0, |c| c as i32)
}
