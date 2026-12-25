//! Compact bare-metal GPU hardware abstraction layer (HAL) isolating Turing (`sm_75`)
//! channel/memory operations while delegating GSP-RM `570.144` class metadata,
//! `QMD v03_00` (`sm_86`/`sm_89`), compute/DMA pushbuffers, and GPFIFO codecs to pure-safe
//! [`cranos_runtime::gpu_hal_arch`].

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

pub use cranos_runtime::gpu_hal_arch::{GpuArch, GpuClassIds};
use cranos_runtime::gpu_hal_arch::{
    ConstantBufferDesc, GSP_RM_VERSION, NVIDIA_VENDOR_ID, QmdV03_00, QmdV03_00Spec,
    VIRTIO_GPU_DEVICE_ID, VIRTIO_VENDOR_ID, all_arch_dispatch_plans, self_check as hal_self_check,
};

use crate::nvgpu;
use crate::nvgpu_exec;
use crate::nvgpu_kernels::NvKernelBlob;
use crate::ring0;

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

/// Encodes validated `QMD v03_00` descriptor bytes for Ampere (`0x86`) and Ada (`0x89`) compute queues.
#[allow(dead_code)]
pub fn fill_qmd_v03_00_header(
    arch: GpuArch,
    desc: &GpuLaunchDesc<'_>,
    qmd_bytes: &mut [u8; 256],
) -> Result<(), String> {
    let mut constant_buffers = [None; 8];
    if desc.cbuf0_va != 0 {
        constant_buffers[0] = Some(ConstantBufferDesc {
            gpu_va: desc.cbuf0_va,
            size_bytes: desc.kernel.cbuf0_size.max(0x180),
            invalidate: true,
        });
    }
    let spec = QmdV03_00Spec {
        arch,
        binary_sm: arch.sm_number(),
        prog_va: desc.prog_va,
        code_size_bytes: desc.kernel.code.len() as u32,
        grid: desc.grid,
        block: desc.block,
        shared_mem_bytes: desc.kernel.shmem,
        register_count: desc.kernel.nregs,
        local_mem_high_bytes: 0,
        barrier_count: 1,
        constant_buffers,
        release0: None,
        dependent_qmd: None,
    };
    let encoded = QmdV03_00::encode(&spec).map_err(|err| format!("{err}"))?;
    qmd_bytes.copy_from_slice(&encoded.bytes);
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
        if vendor == VIRTIO_VENDOR_ID && device == VIRTIO_GPU_DEVICE_ID {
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

    let mut matrix_json = String::from("[");
    for (i, plan) in all_arch_dispatch_plans().iter().enumerate() {
        if i > 0 {
            matrix_json.push(',');
        }
        let c = plan.classes;
        matrix_json.push_str(&format!(
            "{{\"arch\":\"{}\",\"sm\":{},\"gpfifo\":\"{:#06x}\",\"dma\":\"{:#06x}\",\"compute\":\"{:#06x}\",\"gfx3d\":\"{:#06x}\",\"qmd\":\"v{:02}_{:02}\",\"sass\":\"{:#04x}\",\"pcas_sig\":\"{:#06x}\",\"max_shmem\":{},\"live_silicon\":{}}}",
            plan.arch.name(),
            plan.arch.sm_number().unwrap_or(0),
            c.gpfifo,
            c.dma_copy,
            c.compute,
            c.graphics_3d,
            c.qmd_major,
            c.qmd_minor,
            c.sass_version,
            plan.pcas_signaling_method,
            plan.limits.max_shared_mem_bytes,
            plan.live_silicon_enabled,
        ));
    }
    matrix_json.push(']');

    let check_json = match hal_self_check() {
        Ok(r) => format!(
            "{{\"ok\":true,\"sm86_sass\":\"{:#04x}\",\"sm89_sass\":\"{:#04x}\",\"compute_dwords\":{},\"dma_dwords\":{}}}",
            r.sm86_sass_version,
            r.sm89_sass_version,
            r.compute_pushbuf_dwords,
            r.dma_pushbuf_dwords
        ),
        Err(e) => format!("{{\"ok\":false,\"error\":\"{}\"}}", e),
    };

    let vgpus = pci_probe_virtio_gpu();
    format!(
        "{{\"gsp_rm\":\"{}\",\"ready\":{},\"vram_used_mib\":{},\"vram_free_mib\":{},\"temp_c\":{},\"copy_idle\":{},\"supported_arches\":[\"sm_75\",\"sm_86\",\"sm_89\"],\"virtio_gpu_count\":{},\"arch_matrix\":{},\"hal_self_check\":{},\"devices\":{}}}\n",
        GSP_RM_VERSION,
        telem.ready,
        telem.vram_used_mib,
        telem.vram_free_mib,
        telem.temp_c,
        telem.copy_idle,
        vgpus.len(),
        matrix_json,
        check_json,
        devs_json
    )
}
