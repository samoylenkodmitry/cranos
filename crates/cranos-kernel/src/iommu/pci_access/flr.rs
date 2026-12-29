use alloc::string::String;

use cranos_runtime::stbridge_vfs_iommu_hotpath::write_pci_bdf_error_into;
use cranos_x86::iommu::{EDU_REG_DMA_CMD, FlrResult, PCI_CMD_INTX_DISABLE, quiesce_pci_command};
use cranos_x86::pci::{PCI_CAP_ID_PCIE, QEMU_EDU_DEVICE, QEMU_EDU_VENDOR};

use crate::cpu;
use crate::pci::{pci_read32, pci_write32};

use super::super::probes::wait_edu_dma_idle;
use super::cfg::{find_pci_cap, pci_read16, pci_write16};
use super::lease::{PciFunctionLease, set_pci_driver_mmio_only};

fn wait_trans_pending_clear(bus: u8, dev: u8, func: u8, pcie_cap: u8) -> bool {
    let tp_start = cpu::now_nanos();
    while cpu::now_nanos().saturating_sub(tp_start) < 100_000_000 {
        if (pci_read16(bus, dev, func, pcie_cap + 0x0A) & (1 << 5)) == 0 {
            return true;
        }
        cpu::busy_wait_us(500);
    }
    false
}

pub(in super::super) fn quiesce_pci_dma(bus: u8, dev: u8, func: u8) -> bool {
    let cur = pci_read16(bus, dev, func, 0x04);
    pci_write16(bus, dev, func, 0x04, quiesce_pci_command(cur));
    if let Some(cap) = find_pci_cap(bus, dev, func, PCI_CAP_ID_PCIE) {
        wait_trans_pending_clear(bus, dev, func, cap)
    } else {
        cpu::busy_wait_us(1_000);
        true
    }
}

/// Runs a bounded kernel-side DMA-idle probe for supported legacy non-PCIe devices after
/// disabling Bus Master (keeping MMIO decoding enabled only for the status read).
/// Returns `false` for unknown legacy devices or on timeout so callers fail closed to quarantine.
pub fn verify_legacy_pci_dma_idle(
    lease: &PciFunctionLease,
    bar0: Option<(u64, usize)>,
    timeout_ms: u64,
) -> bool {
    let t = lease.target();
    // Silence Bus Master while keeping BAR MMIO readable to sample hardware DMA-idle status.
    set_pci_driver_mmio_only(lease, true);
    if t.vendor == QEMU_EDU_VENDOR
        && t.device == QEMU_EDU_DEVICE
        && let Some((bar0_phys, len)) = bar0
        && len >= (EDU_REG_DMA_CMD as usize) + 8
    {
        wait_edu_dma_idle(bar0_phys, timeout_ms)
    } else {
        false
    }
}

pub(in super::super) fn pcie_flr_silenced(bus: u8, dev: u8, func: u8) -> Result<FlrResult, String> {
    let cap = find_pci_cap(bus, dev, func, PCI_CAP_ID_PCIE).ok_or_else(|| {
        let mut msg = String::new();
        write_pci_bdf_error_into("", (bus, dev, func), " has no PCIe capability", &mut msg);
        msg
    })?;
    let dev_cap = pci_read32(bus, dev, func, cap + 0x04);
    if (dev_cap & (1 << 28)) == 0 {
        let mut msg = String::new();
        write_pci_bdf_error_into(
            "",
            (bus, dev, func),
            " does not advertise FLReset+",
            &mut msg,
        );
        return Err(msg);
    }
    let t0 = cpu::now_nanos();
    let saved_cl_lat = pci_read32(bus, dev, func, 0x0C);
    let mut saved_bars = [0u32; 6];
    for (i, slot) in saved_bars.iter_mut().enumerate() {
        *slot = pci_read32(bus, dev, func, 0x10 + (i as u8) * 4);
    }
    let saved_rom = pci_read32(bus, dev, func, 0x30);
    let saved_int = pci_read32(bus, dev, func, 0x3C);
    let saved_dev_ctl = pci_read16(bus, dev, func, cap + 0x08);

    // Silence INTx, Bus Master, Memory, and I/O transactions before issuing InitiateFLR.
    pci_write16(bus, dev, func, 0x04, PCI_CMD_INTX_DISABLE);
    let trans_pending_cleared = wait_trans_pending_clear(bus, dev, func, cap);

    pci_write16(bus, dev, func, cap + 0x08, saved_dev_ctl | (1 << 15));
    cpu::busy_wait_us(105_000);

    let ready_start = cpu::now_nanos();
    let mut id = pci_read32(bus, dev, func, 0x00);
    while (id & 0xFFFF) == 0xFFFF && cpu::now_nanos().saturating_sub(ready_start) < 500_000_000 {
        cpu::busy_wait_us(1_000);
        id = pci_read32(bus, dev, func, 0x00);
    }
    let vendor = (id & 0xFFFF) as u16;
    let device = (id >> 16) as u16;
    if vendor == 0xFFFF || vendor == 0 {
        let mut msg = String::new();
        write_pci_bdf_error_into(
            "",
            (bus, dev, func),
            " did not return from PCIe FLR",
            &mut msg,
        );
        return Err(msg);
    }

    pci_write32(bus, dev, func, 0x0C, saved_cl_lat);
    for (i, &bar) in saved_bars.iter().enumerate() {
        pci_write32(bus, dev, func, 0x10 + (i as u8) * 4, bar);
    }
    pci_write32(bus, dev, func, 0x30, saved_rom);
    pci_write32(bus, dev, func, 0x3C, saved_int);
    pci_write16(bus, dev, func, cap + 0x08, saved_dev_ctl & !(1 << 15));
    // Leave PCI_COMMAND silenced (Bus Master disabled) until IOMMU passthrough restore finishes.
    pci_write16(bus, dev, func, 0x04, PCI_CMD_INTX_DISABLE);
    cpu::busy_wait_us(5_000);

    Ok(FlrResult {
        vendor,
        device,
        elapsed_ms: cpu::now_nanos().saturating_sub(t0) / 1_000_000,
        trans_pending_cleared,
    })
}

/// Executes a PCIe Base Spec §6.6.2 Function-Level Reset on `bus:dev.func`, saving and restoring
/// the type-0 BAR, command, interrupt, and PCIe `DevCtl` registers around the 105 ms recovery window.
pub fn pcie_flr(bus: u8, dev: u8, func: u8) -> Result<FlrResult, String> {
    let saved_cmd = pci_read16(bus, dev, func, 0x04);
    let res = pcie_flr_silenced(bus, dev, func)?;
    pci_write16(bus, dev, func, 0x04, saved_cmd);
    cpu::busy_wait_us(5_000);
    Ok(res)
}
