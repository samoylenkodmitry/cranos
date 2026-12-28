use alloc::string::String;
use alloc::vec::Vec;
use core::arch::asm;

use cranos_runtime::iommu_domain::{PCI_CMD_BUS_MASTER, PCI_CMD_INTX_DISABLE, PciFuncInfo};
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::parse_pci_interrupt_caps;
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    format_invalid_host_pci_bdf_err, format_invalid_pci_vendor_err,
};
use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::pci_passthrough::{BarKind, BarSpec, PassthroughFuncSpec, PciAddress};

use crate::pci::{pci_read32, pci_write32};

use super::types::{VIRTUAL_GPU_DEV, pci_read16, pci_write16};

/// Discovers physical PCI BAR sizes, Expansion ROM, MSI/MSI-X capabilities, and 256-byte config
/// snapshots for all functions on the quiesced host NVIDIA GPU slot (`funcs`).
///
/// Must only be called after host GSP/LLM state is unloaded and while no host thread writes to
/// GPU MMIO/GOP registers. Masks host interrupts across the brief BAR size-probe sequence and
/// leaves `BUS_MASTER = 0` and `INTX_DISABLE = 1` until AMD-Vi isolation is active.
pub fn discover_gpu_slot_specs(funcs: &[PciFuncInfo]) -> Result<Vec<PassthroughFuncSpec>, String> {
    if funcs.is_empty() {
        return Err(String::from(
            "no host GPU PCI functions available for passthrough",
        ));
    }
    let mut specs = Vec::with_capacity(funcs.len());
    for f in funcs {
        let host_addr = PciAddress::new(f.bus, f.dev, f.func)
            .ok_or_else(|| format_invalid_host_pci_bdf_err(f.bus, f.dev, f.func))?;
        let mut config_snapshot = [0u8; 256];
        for dword_idx in 0..64u8 {
            let off = dword_idx * 4;
            let val = pci_read32(f.bus, f.dev, f.func, off);
            config_snapshot[off as usize..off as usize + 4].copy_from_slice(&val.to_le_bytes());
        }
        let id = u32::from_le_bytes([
            config_snapshot[0],
            config_snapshot[1],
            config_snapshot[2],
            config_snapshot[3],
        ]);
        let vendor_id = (id & 0xFFFF) as u16;
        let device_id = (id >> 16) as u16;
        if vendor_id == 0xFFFF || vendor_id == 0 {
            return Err(format_invalid_pci_vendor_err(
                f.bus, f.dev, f.func, vendor_id,
            ));
        }

        let (bars, rom) = probe_bars_and_rom_quiesced(f.bus, f.dev, f.func);
        let caps = parse_pci_interrupt_caps(&config_snapshot);
        let (msi, msix) = (caps.msi, caps.msix);

        let subsys_vendor_id = u16::from_le_bytes([config_snapshot[0x2C], config_snapshot[0x2D]]);
        let subsys_id = u16::from_le_bytes([config_snapshot[0x2E], config_snapshot[0x2F]]);

        specs.push(PassthroughFuncSpec {
            guest_dev: VIRTUAL_GPU_DEV,
            guest_func: f.func,
            host_addr,
            vendor_id,
            device_id,
            revision_id: config_snapshot[0x08],
            prog_if: config_snapshot[0x09],
            subclass: config_snapshot[0x0A],
            class_code: config_snapshot[0x0B],
            subsys_vendor_id,
            subsys_id,
            interrupt_pin: config_snapshot[0x3D],
            bars,
            rom,
            msi,
            msix,
            config_snapshot,
        });
    }
    Ok(specs)
}

fn probe_bars_and_rom_quiesced(bus: u8, dev: u8, func: u8) -> (Vec<BarSpec>, Option<(u64, u64)>) {
    let mut bars = Vec::with_capacity(6);

    let saved_rflags: u64;
    unsafe {
        asm!("pushfq; pop {}; cli", out(reg) saved_rflags, options(nomem));
    }

    let orig_cmd = pci_read16(bus, dev, func, 0x04);
    pci_write16(bus, dev, func, 0x04, PCI_CMD_INTX_DISABLE);

    let mut idx = 0u8;
    while idx < 6 {
        let reg = 0x10 + idx * 4;
        let orig_lo = pci_read32(bus, dev, func, reg);
        pci_write32(bus, dev, func, reg, 0xFFFF_FFFF);
        let mask_lo = pci_read32(bus, dev, func, reg);
        pci_write32(bus, dev, func, reg, orig_lo);

        if mask_lo == 0 || mask_lo == 0xFFFF_FFFF {
            idx += 1;
            continue;
        }

        if (orig_lo & 1) != 0 {
            let masked = (mask_lo & 0xFFFF_FFFC)
                | if (mask_lo & 0xFFFF_0000) == 0 {
                    0xFFFF_0000
                } else {
                    0
                };
            let size = (!masked).wrapping_add(1) as u64;
            let host_base = (orig_lo & 0xFFFF_FFFC) as u64;
            if size != 0 && size.is_power_of_two() && host_base != 0 {
                bars.push(BarSpec {
                    index: idx,
                    kind: BarKind::Io,
                    host_base,
                    size,
                });
            }
            idx += 1;
        } else {
            let bar_type = (orig_lo >> 1) & 0x03;
            let prefetchable = (orig_lo & (1 << 3)) != 0;
            if bar_type == 2 && idx <= 4 {
                let reg_hi = reg + 4;
                let orig_hi = pci_read32(bus, dev, func, reg_hi);
                pci_write32(bus, dev, func, reg_hi, 0xFFFF_FFFF);
                let mask_hi = pci_read32(bus, dev, func, reg_hi);
                pci_write32(bus, dev, func, reg_hi, orig_hi);

                let mask64 = ((mask_hi as u64) << 32) | ((mask_lo & !0xF) as u64);
                let size = (!mask64).wrapping_add(1);
                let host_base = ((orig_hi as u64) << 32) | ((orig_lo & !0xF) as u64);
                if size >= PAGE_4K && size.is_power_of_two() && host_base != 0 {
                    bars.push(BarSpec {
                        index: idx,
                        kind: BarKind::Mem64 { prefetchable },
                        host_base,
                        size,
                    });
                }
                idx += 2;
            } else {
                let mask32 = mask_lo & !0xF;
                let size = (!mask32).wrapping_add(1) as u64;
                let host_base = (orig_lo & !0xF) as u64;
                if size >= PAGE_4K && size.is_power_of_two() && host_base != 0 {
                    bars.push(BarSpec {
                        index: idx,
                        kind: BarKind::Mem32 { prefetchable },
                        host_base,
                        size,
                    });
                }
                idx += 1;
            }
        }
    }

    let orig_rom = pci_read32(bus, dev, func, 0x30);
    pci_write32(bus, dev, func, 0x30, 0xFFFF_F800);
    let mask_rom = pci_read32(bus, dev, func, 0x30);
    pci_write32(bus, dev, func, 0x30, orig_rom);
    let rom_mask = mask_rom & 0xFFFF_F800;
    let rom_base = (orig_rom & 0xFFFF_F800) as u64;
    let rom = if rom_mask != 0 && rom_mask != 0xFFFF_F800 && rom_base != 0 {
        let rom_size = (!rom_mask).wrapping_add(1) as u64;
        (rom_size >= PAGE_4K && rom_size.is_power_of_two()).then_some((rom_base, rom_size))
    } else {
        None
    };

    // Restore Memory/IO decode while keeping Bus Master silenced until IOMMU attach activates it.
    pci_write16(
        bus,
        dev,
        func,
        0x04,
        (orig_cmd & !PCI_CMD_BUS_MASTER) | PCI_CMD_INTX_DISABLE,
    );

    if (saved_rflags & 0x200) != 0 {
        unsafe { asm!("sti", options(nomem, nostack)) };
    }

    (bars, rom)
}
