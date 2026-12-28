use core::ptr::{read_volatile, write_volatile};

use cranos_runtime::iommu_domain::{PCI_CMD_MEM_SPACE, PciFuncInfo};

use crate::pci::pci_read32;

use super::types::pci_read16;

const NV_VENDOR_ID: u16 = 0x10DE;
const NV_PBUS_BAR1_BLOCK: u64 = 0x0000_1704;
const NV_PBUS_BAR1_BLOCK_MODE_VIRTUAL: u32 = 1 << 31;

fn read_func0_bar0(func0: PciFuncInfo) -> Option<u64> {
    if pci_read16(func0.bus, func0.dev, func0.func, 0x00) != NV_VENDOR_ID {
        return None;
    }
    let lo0 = pci_read32(func0.bus, func0.dev, func0.func, 0x10);
    if (lo0 & 1) != 0 {
        return None;
    }
    let bar0_hi = if (lo0 & 0x6) == 0x4 {
        u64::from(pci_read32(func0.bus, func0.dev, func0.func, 0x14)) << 32
    } else {
        0
    };
    let bar0 = u64::from(lo0 & !0xFu32) | bar0_hi;
    (bar0 != 0).then_some(bar0)
}

/// Reads primary GPU function 0's configured BAR1 base address without modifying PCI config or
/// `PCI_COMMAND.MEM_SPACE`, returning `(bar1_base, max_possible_size)` based on natural alignment.
pub fn read_func0_bar1_base_and_max_size(func0: PciFuncInfo) -> Option<(u64, u64)> {
    let lo0 = pci_read32(func0.bus, func0.dev, func0.func, 0x10);
    let bar1_off: u8 = if (lo0 & 1) == 0 && (lo0 & 0x6) == 0x4 {
        0x18
    } else {
        0x14
    };
    let lo1 = pci_read32(func0.bus, func0.dev, func0.func, bar1_off);
    if (lo1 & 1) != 0 {
        return None;
    }
    let bar1_hi = if (lo1 & 0x6) == 0x4 {
        u64::from(pci_read32(func0.bus, func0.dev, func0.func, bar1_off + 4)) << 32
    } else {
        0
    };
    let bar1 = u64::from(lo1 & !0xFu32) | bar1_hi;
    if bar1 == 0 {
        return None;
    }
    let max_size = bar1.isolate_lowest_one();
    Some((bar1, max_size))
}

/// Captures the pre-passthrough physical `NV_PBUS_BAR1_BLOCK` value (e.g. `0x001fff00` from UEFI
/// GOP) scoped to one GPU handoff, returning `Some(val)` only when non-zero and non-virtual.
pub fn snapshot_host_bar1_block(func0: PciFuncInfo) -> Option<u32> {
    let cmd = pci_read16(func0.bus, func0.dev, func0.func, 0x04);
    if (cmd & PCI_CMD_MEM_SPACE) == 0 {
        return None;
    }
    let bar0 = read_func0_bar0(func0)?;
    let bar1_blk = unsafe { read_volatile((bar0 + NV_PBUS_BAR1_BLOCK) as *const u32) };
    (bar1_blk != 0 && (bar1_blk & NV_PBUS_BAR1_BLOCK_MODE_VIRTUAL) == 0).then_some(bar1_blk)
}

/// Verifies after FLR that primary GPU function 0 has `MEM_SPACE` enabled, its physical BAR1
/// matches `expected_bar1_base`, and (on NVIDIA GPUs) restores `expected_bar1_block` if FLR
/// cleared it, requiring exact readback equality to the handoff's captured valid block.
pub fn verify_and_restore_host_bar1_aperture(
    func0: PciFuncInfo,
    expected_bar1_base: u64,
    expected_bar1_block: Option<u32>,
) -> (bool, Option<u32>, Option<u32>) {
    let cmd = pci_read16(func0.bus, func0.dev, func0.func, 0x04);
    if (cmd & PCI_CMD_MEM_SPACE) == 0 {
        return (false, None, None);
    }
    let lo0 = pci_read32(func0.bus, func0.dev, func0.func, 0x10);
    let bar1_off: u8 = if (lo0 & 1) == 0 && (lo0 & 0x6) == 0x4 {
        0x18
    } else {
        0x14
    };
    let lo1 = pci_read32(func0.bus, func0.dev, func0.func, bar1_off);
    if (lo1 & 1) != 0 {
        return (false, None, None);
    }
    let bar1_hi = if (lo1 & 0x6) == 0x4 {
        u64::from(pci_read32(func0.bus, func0.dev, func0.func, bar1_off + 4)) << 32
    } else {
        0
    };
    let bar1 = u64::from(lo1 & !0xFu32) | bar1_hi;
    if bar1 != expected_bar1_base {
        return (false, None, None);
    }
    if pci_read16(func0.bus, func0.dev, func0.func, 0x00) == NV_VENDOR_ID {
        let Some(saved) = expected_bar1_block else {
            return (false, None, None);
        };
        if saved == 0 || (saved & NV_PBUS_BAR1_BLOCK_MODE_VIRTUAL) != 0 {
            return (false, None, None);
        }
        let Some(bar0) = read_func0_bar0(func0) else {
            return (false, None, None);
        };
        let (gfw_ok, gfw_ms, _, gfw_prog) = crate::nvgpu::wait_gfw_boot_ok(bar0);
        if !gfw_ok {
            crate::kprintln!(
                "[fb] post-FLR Turing GFW devinit timed out after {}ms (prog={:#010x})",
                gfw_ms,
                gfw_prog,
            );
            return (false, None, None);
        }
        let mut bar1_blk = unsafe { read_volatile((bar0 + NV_PBUS_BAR1_BLOCK) as *const u32) };
        let mut restored_from = None;
        if bar1_blk != saved {
            restored_from = Some(bar1_blk);
            unsafe { write_volatile((bar0 + NV_PBUS_BAR1_BLOCK) as *mut u32, saved) };
            bar1_blk = unsafe { read_volatile((bar0 + NV_PBUS_BAR1_BLOCK) as *const u32) };
        }
        let pdisp = crate::nvgpu_ui::probe_turing_head_on_bar0(bar0);
        crate::kprintln!(
            "[fb] post-FLR GFW devinit ok ({}ms) bar1_blk={:#010x} (from={:#010x}) pdisp_head={:?} vtotal={} pclk={}",
            gfw_ms,
            bar1_blk,
            restored_from.unwrap_or(bar1_blk),
            pdisp.map(|p| p.head),
            pdisp.map_or(0, |p| p.vtotal),
            pdisp.map_or(0, |p| p.pixel_clock_hz),
        );
        let ok = bar1_blk == saved;
        (ok, Some(bar1_blk), restored_from)
    } else {
        (true, None, None)
    }
}
