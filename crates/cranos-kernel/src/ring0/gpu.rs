use alloc::string::String;
use alloc::vec::Vec;
use std::sync::OnceLock;

use cranos_runtime::kernel_services_hotpath::{
    Ring0GpuReportEntry, Ring0NvidiaRegs, write_ring0_gpu_report_into,
};

use super::pci_mmio::read_pci_bar;
use super::state::map_mmio_uc;
use super::trap_io::safe_mmio_read32;
use crate::kprintln;

#[derive(Clone, Debug)]
pub struct GpuDeviceInfo {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub vendor: u16,
    pub device: u16,
    pub bar0: u64,
    pub bar1: u64,
    pub bar3: u64,
    pub bar0_mapped_uc: bool,
}

static GPU_DEVICES: OnceLock<Vec<GpuDeviceInfo>> = OnceLock::new();

pub(super) fn discover_gpus() {
    // Discover PCIe GPUs (class 0x03) and map BAR0 as UC for safe live register reads.
    let mut gpus = Vec::with_capacity(2);
    for d in crate::pci::devices() {
        if d.class == 0x03 {
            let bar0 = read_pci_bar(d.bus, d.dev, d.func, 0x10);
            let bar1 = read_pci_bar(d.bus, d.dev, d.func, 0x14);
            let bar3 = read_pci_bar(d.bus, d.dev, d.func, 0x1C);
            let mut mapped = false;
            // Only auto-map dedicated MMIO BAR0 (NVIDIA 0x10DE / AMD 0x1002); skip legacy
            // VGA BAR0s that alias the PAT-WC GOP linear framebuffer (e.g. QEMU 1234:1111).
            if matches!(d.vendor, 0x10DE | 0x1002) {
                let map_sz: u64 = if d.vendor == 0x10DE {
                    16 * 1024 * 1024
                } else {
                    256 * 1024
                };
                if map_mmio_uc(bar0, map_sz).is_ok() {
                    mapped = true;
                }
            }
            kprintln!(
                "[ring0] GPU {:02x}:{:02x}.{} {:04x}:{:04x} BAR0={:#x} BAR1={:#x} BAR3={:#x} uc={}",
                d.bus,
                d.dev,
                d.func,
                d.vendor,
                d.device,
                bar0,
                bar1,
                bar3,
                mapped
            );
            gpus.push(GpuDeviceInfo {
                bus: d.bus,
                dev: d.dev,
                func: d.func,
                vendor: d.vendor,
                device: d.device,
                bar0,
                bar1,
                bar3,
                bar0_mapped_uc: mapped,
            });
        }
    }
    let _ = GPU_DEVICES.set(gpus);
}

pub fn gpu_devices() -> Vec<GpuDeviceInfo> {
    GPU_DEVICES.get().cloned().unwrap_or_default()
}

pub fn primary_gpu_bars() -> Option<(u64, u64, u64)> {
    let gpus = GPU_DEVICES.get()?;
    let g = gpus
        .iter()
        .find(|g| g.vendor == 0x10DE)
        .or_else(|| gpus.first())?;
    Some((g.bar0, g.bar1, g.bar3))
}

pub fn gpu_report() -> String {
    let gpus = GPU_DEVICES.get().map_or(&[][..], Vec::as_slice);
    if gpus.is_empty() {
        return String::from("no PCI display/GPU devices detected");
    }
    let image = crate::svm::GRAPHICS_IMAGE;
    let mut fw_lists: Vec<Option<Vec<String>>> = Vec::with_capacity(gpus.len());
    let mut nv_regs: Vec<Option<Ring0NvidiaRegs>> = Vec::with_capacity(gpus.len());
    for g in gpus {
        if g.vendor == 0x10DE && g.bar0 != 0 && g.bar0_mapped_uc {
            let boot0 = safe_mmio_read32(g.bar0).ok();
            let pmc_en = safe_mmio_read32(g.bar0 + 0x0200).unwrap_or(0);
            let therm = safe_mmio_read32(g.bar0 + 0x0002_0400).ok();
            let pfb_cstatus = safe_mmio_read32(g.bar0 + 0x0010_020C).unwrap_or(0);
            let pfb_local = safe_mmio_read32(g.bar0 + 0x0010_0CE0).unwrap_or(0);
            let pmu_ctl = safe_mmio_read32(g.bar0 + 0x0010_A100).unwrap_or(0);
            let gsp_ctl = safe_mmio_read32(g.bar0 + 0x0011_0100).unwrap_or(0);
            let sec2_ctl = safe_mmio_read32(g.bar0 + 0x0084_0100).unwrap_or(0);
            let fecs_ctl = safe_mmio_read32(g.bar0 + 0x0040_9100).unwrap_or(0);
            nv_regs.push(Some(Ring0NvidiaRegs {
                boot0,
                pmc_en,
                therm,
                pfb_cstatus,
                pfb_local,
                pmu_ctl,
                gsp_ctl,
                sec2_ctl,
                fecs_ctl,
            }));
            fw_lists.push(crate::ext4::container_folder(
                image,
                "usr/lib/firmware/nvidia",
            ));
        } else {
            nv_regs.push(None);
            fw_lists.push(None);
        }
    }
    let mut entries = Vec::with_capacity(gpus.len());
    for ((g, nv), fw) in gpus.iter().zip(nv_regs.iter()).zip(fw_lists.iter()) {
        entries.push(Ring0GpuReportEntry {
            bus: g.bus,
            dev: g.dev,
            func: g.func,
            vendor: g.vendor,
            device: g.device,
            bar0: g.bar0,
            bar1: g.bar1,
            bar3: g.bar3,
            bar0_mapped_uc: g.bar0_mapped_uc,
            nvidia: *nv,
            firmware: fw.as_deref().map(|v| (image, v)),
        });
    }
    let mut out = String::with_capacity(128 + gpus.len() * 320);
    write_ring0_gpu_report_into(&entries, &mut out);
    out
}
