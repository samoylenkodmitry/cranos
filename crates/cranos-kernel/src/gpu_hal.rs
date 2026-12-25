//! Compact bare-metal GPU hardware abstraction layer (HAL) isolating Turing (`sm_75`)
//! channel/memory operations and encoding unified GSP-RM `570.144` class metadata for
//! Ampere (`sm_86`) and Ada Lovelace (`sm_89`) compute bring-up.
//!
//! Per `alesha-pro/llm.asm` `PORTING_SM89.md`, `sm_89` shares `sm_86` SASS encoding,
//! GPFIFO (`0xC56F`), DMA copy (`0xC7B5`), and `QMD v03_00` layout, differing only in
//! compute engine class (`0xC7C0` vs `0xC9C0`) and QMD DW51 `SASS_VERSION` (`0x86` vs `0x89`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::nvgpu;
use crate::nvgpu_exec;
use crate::nvgpu_kernels::NvKernelBlob;
use crate::ring0;

const NVIDIA_VENDOR_ID: u16 = 0x10DE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuArch {
    TuringSm75,
    AmpereSm86,
    AdaSm89,
    Other,
}

impl GpuArch {
    pub const fn name(self) -> &'static str {
        match self {
            Self::TuringSm75 => "sm_75",
            Self::AmpereSm86 => "sm_86",
            Self::AdaSm89 => "sm_89",
            Self::Other => "unknown",
        }
    }

    pub const fn sm_number(self) -> Option<u32> {
        match self {
            Self::TuringSm75 => Some(75),
            Self::AmpereSm86 => Some(86),
            Self::AdaSm89 => Some(89),
            Self::Other => None,
        }
    }

    pub const fn from_pci_device(device_id: u16) -> Self {
        match device_id {
            0x1E00..=0x21FF => Self::TuringSm75,
            0x2200..=0x25FF => Self::AmpereSm86,
            0x2600..=0x28FF => Self::AdaSm89,
            _ => Self::Other,
        }
    }

    pub const fn classes(self) -> Option<GpuClassIds> {
        match self {
            Self::TuringSm75 => Some(GpuClassIds {
                gpfifo: 0xC46F,
                dma_copy: 0xC5B5,
                compute: 0xC5C0,
                graphics_3d: 0xC597,
                qmd_major: 2,
                qmd_minor: 3,
                sass_version: 0x75,
            }),
            Self::AmpereSm86 => Some(GpuClassIds {
                gpfifo: 0xC56F,
                dma_copy: 0xC7B5,
                compute: 0xC7C0,
                graphics_3d: 0xC797,
                qmd_major: 3,
                qmd_minor: 0,
                sass_version: 0x86,
            }),
            Self::AdaSm89 => Some(GpuClassIds {
                gpfifo: 0xC56F,
                dma_copy: 0xC7B5,
                compute: 0xC9C0,
                graphics_3d: 0xC997,
                qmd_major: 3,
                qmd_minor: 0,
                sass_version: 0x89,
            }),
            Self::Other => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuClassIds {
    pub gpfifo: u32,
    pub dma_copy: u32,
    pub compute: u32,
    pub graphics_3d: u32,
    pub qmd_major: u8,
    pub qmd_minor: u8,
    pub sass_version: u8,
}

#[derive(Clone, Debug)]
pub struct GpuDeviceProbe {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub vendor_id: u16,
    pub device_id: u16,
    pub arch: GpuArch,
    pub classes: Option<GpuClassIds>,
    pub compute_driver_ready: bool,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct GpuAllocation {
    pub gpu_va: u64,
    pub phys_or_offset: u64,
    pub size: u64,
}

#[derive(Clone, Copy)]
pub struct GpuLaunchDesc<'a> {
    pub kernel: &'a NvKernelBlob,
    pub prog_va: u64,
    pub cbuf0_va: u64,
    pub grid: [u32; 3],
    pub block: [u32; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct GpuTelemetry {
    pub ready: bool,
    pub vram_used_mib: u64,
    pub vram_free_mib: u64,
    pub temp_c: i32,
    pub copy_idle: bool,
}

/// Narrow bare-metal GPU compute/DMA interface decoupling higher-level callers
/// (`nvgpu_ui`, LLM runners, and the `wgpu::custom` skeleton) from Turing internals.
#[allow(dead_code)]
pub trait GpuHal {
    fn probe(&self) -> Vec<GpuDeviceProbe>;
    fn init(&self) -> Result<String, String>;
    fn alloc(&self, size: u64, align: u64, zeroed: bool) -> Result<GpuAllocation, String>;
    fn dma_copy(&self, dst_va: u64, src_va: u64, len: usize) -> Result<(), String>;
    fn submit(&self, first_qmd_va: u64) -> Result<(u64, u32), String>;
    fn wait(&self, target: u32, timeout_ms: u64, label: &str) -> Result<(), String>;
    fn fill_launch(&self, desc: &GpuLaunchDesc<'_>, qmd_bytes: &mut [u8; 256]) -> Result<(), String>;
    fn telemetry(&self) -> GpuTelemetry;
}

/// Encodes baseline `QMD v03_00` header words for Ampere (`0x86`) and Ada (`0x89`) compute queues.
#[allow(dead_code)]
pub fn fill_qmd_v03_00_header(
    arch: GpuArch,
    desc: &GpuLaunchDesc<'_>,
    qmd_bytes: &mut [u8; 256],
) -> Result<(), String> {
    let classes = arch
        .classes()
        .filter(|c| c.qmd_major == 3)
        .ok_or_else(|| String::from("architecture does not use QMD v03_00"))?;
    let mut w = [0u32; 64];
    // DW12: CTA raster grid X, DW13: grid Y (low 16) | grid Z (high 16).
    w[12] = desc.grid[0].max(1);
    w[13] = (desc.grid[1].max(1) & 0xFFFF) | ((desc.grid[2].max(1) & 0xFFFF) << 16);
    // DW14: CTA thread dimensions X/Y, DW15: thread Z.
    w[14] = (desc.block[0].max(1) & 0xFFFF) | ((desc.block[1].max(1) & 0xFFFF) << 16);
    w[15] = desc.block[2].max(1) & 0xFFFF;
    // DW28..29: 64-bit program address; DW30: shared memory bytes.
    w[28] = desc.prog_va as u32;
    w[29] = (desc.prog_va >> 32) as u32;
    w[30] = desc.kernel.shmem;
    // DW51: SASS_VERSION (`0x86` Ampere, `0x89` Ada) + QMD major/minor metadata.
    w[51] = (classes.sass_version as u32)
        | ((classes.qmd_major as u32) << 24)
        | ((classes.qmd_minor as u32) << 16);
    for (i, word) in w.iter().enumerate() {
        qmd_bytes[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    Ok(())
}

fn scan_pci(mut visit: impl FnMut(u8, u8, u8, u16, u16)) {
    for bus in 0u8..=255 {
        for dev in 0u8..32 {
            let id0 = ring0::pci_read32(bus, dev, 0, 0x00);
            if id0 == 0xFFFF_FFFF {
                continue;
            }
            let hdr = (ring0::pci_read32(bus, dev, 0, 0x0C) >> 16) & 0xFF;
            let max_fn = if (hdr & 0x80) != 0 { 8 } else { 1 };
            for func in 0u8..max_fn {
                let id = ring0::pci_read32(bus, dev, func, 0x00);
                visit(
                    bus,
                    dev,
                    func,
                    (id & 0xFFFF) as u16,
                    ((id >> 16) & 0xFFFF) as u16,
                );
            }
        }
    }
}

/// Scans PCIe buses for QEMU/KVM `virtio-gpu-pci` (`0x1AF4:0x1050`) display devices.
pub fn pci_probe_virtio_gpu() -> Vec<(u8, u8, u8, u16)> {
    let mut out = Vec::new();
    scan_pci(|bus, dev, func, vendor, device| {
        if vendor == 0x1AF4 && device == 0x1050 {
            out.push((bus, dev, func, device));
        }
    });
    out
}

/// Scans PCIe buses for NVIDIA display/3D accelerators and reports GSP-RM `570.144` class tables.
pub fn pci_probe_nvidia() -> Vec<GpuDeviceProbe> {
    let mut found = Vec::new();
    scan_pci(|bus, dev, func, vendor_id, device_id| {
        if vendor_id != NVIDIA_VENDOR_ID {
            return;
        }
        let class_code = (ring0::pci_read32(bus, dev, func, 0x08) >> 24) & 0xFF;
        if class_code != 0x03 {
            return;
        }
        let arch = GpuArch::from_pci_device(device_id);
        found.push(GpuDeviceProbe {
            bus,
            dev,
            func,
            vendor_id,
            device_id,
            arch,
            classes: arch.classes(),
            compute_driver_ready: arch == GpuArch::TuringSm75,
        });
    });
    found
}

/// Returns the SM architecture number (e.g. `75`, `86`, `89`) of the first supported PCIe NVIDIA GPU.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn active_nvidia_sm() -> Option<u32> {
    pci_probe_nvidia().into_iter().find_map(|dev| dev.arch.sm_number())
}

/// Turing `sm_75` (`TU106M`) HAL backed by `nvgpu` + `nvgpu_exec`.
pub struct TuringGpuHal;

impl GpuHal for TuringGpuHal {
    fn probe(&self) -> Vec<GpuDeviceProbe> {
        pci_probe_nvidia()
    }

    fn init(&self) -> Result<String, String> {
        nvgpu::init_gsp()
    }

    fn alloc(&self, size: u64, align: u64, zeroed: bool) -> Result<GpuAllocation, String> {
        nvgpu_exec::with_compute(|st| {
            let (gpu_va, phys) = if zeroed {
                st.alloc_vram_zeroed_mapped(size, align)?
            } else {
                st.alloc_vram_mapped(size, align)?
            };
            st.flush_tlb();
            Ok(GpuAllocation {
                gpu_va,
                phys_or_offset: phys,
                size,
            })
        })
    }

    fn dma_copy(&self, dst_va: u64, src_va: u64, len: usize) -> Result<(), String> {
        nvgpu_exec::with_compute(|st| st.dma_copy_sync(dst_va, src_va, len))
    }

    fn submit(&self, first_qmd_va: u64) -> Result<(u64, u32), String> {
        nvgpu_exec::with_compute(|st| {
            let (sem_va, payload) = st.next_compute_sem();
            st.submit_qmd_chain_async(first_qmd_va)?;
            Ok((sem_va, payload))
        })
    }

    fn wait(&self, target: u32, timeout_ms: u64, label: &str) -> Result<(), String> {
        nvgpu_exec::with_compute(|st| st.wait_compute_sem(target, timeout_ms, label))
    }

    fn fill_launch(&self, desc: &GpuLaunchDesc<'_>, qmd_bytes: &mut [u8; 256]) -> Result<(), String> {
        let mut qmd = nvgpu_exec::QmdV203::build_kernel(
            desc.kernel,
            desc.prog_va,
            desc.cbuf0_va,
            desc.grid[0].max(1),
            desc.block[0].max(1),
        );
        qmd.set_bits(431, 416, desc.grid[1].max(1) as u64);
        qmd.set_bits(463, 448, desc.grid[2].max(1) as u64);
        qmd.set_bits(623, 608, desc.block[1].max(1) as u64);
        qmd.set_bits(639, 624, desc.block[2].max(1) as u64);
        qmd_bytes.copy_from_slice(&qmd.bytes);
        Ok(())
    }

    fn telemetry(&self) -> GpuTelemetry {
        if !nvgpu_exec::is_compute_ready() {
            return GpuTelemetry {
                ready: nvgpu::is_ready(),
                vram_used_mib: 0,
                vram_free_mib: 0,
                temp_c: nvgpu::gpu_temp_c(),
                copy_idle: true,
            };
        }
        nvgpu_exec::with_compute(|st| {
            Ok(GpuTelemetry {
                ready: true,
                vram_used_mib: st.vram_used_mib(),
                vram_free_mib: st.vram_free_mib(),
                temp_c: nvgpu::gpu_temp_c(),
                copy_idle: st.is_copy_idle(),
            })
        })
        .unwrap_or(GpuTelemetry {
            ready: false,
            vram_used_mib: 0,
            vram_free_mib: 0,
            temp_c: 0,
            copy_idle: true,
        })
    }
}

pub fn status_json() -> String {
    let hal = TuringGpuHal;
    let devices = hal.probe();
    let telem = hal.telemetry();
    let mut devs_json = String::from("[");
    for (i, d) in devices.iter().enumerate() {
        if i > 0 {
            devs_json.push(',');
        }
        let cls = match d.classes {
            Some(c) => format!(
                "{{\"gpfifo\":\"{:#06x}\",\"dma\":\"{:#06x}\",\"compute\":\"{:#06x}\",\"gfx3d\":\"{:#06x}\",\"qmd\":\"v{:02}_{:02}\",\"sass\":\"{:#04x}\"}}",
                c.gpfifo, c.dma_copy, c.compute, c.graphics_3d, c.qmd_major, c.qmd_minor, c.sass_version
            ),
            None => String::from("null"),
        };
        devs_json.push_str(&format!(
            "{{\"pci\":\"{:02x}:{:02x}.{}\",\"vendor\":\"{:#06x}\",\"device\":\"{:#06x}\",\"arch\":\"{}\",\"driver_ready\":{},\"classes\":{}}}",
            d.bus, d.dev, d.func, d.vendor_id, d.device_id, d.arch.name(), d.compute_driver_ready, cls
        ));
    }
    devs_json.push(']');
    let vgpus = pci_probe_virtio_gpu();
    format!(
        "{{\"gsp_rm\":\"570.144\",\"ready\":{},\"vram_used_mib\":{},\"vram_free_mib\":{},\"temp_c\":{},\"copy_idle\":{},\"supported_arches\":[\"sm_75\",\"sm_86\",\"sm_89\"],\"virtio_gpu_count\":{},\"devices\":{}}}\n",
        telem.ready,
        telem.vram_used_mib,
        telem.vram_free_mib,
        telem.temp_c,
        telem.copy_idle,
        vgpus.len(),
        devs_json
    )
}
