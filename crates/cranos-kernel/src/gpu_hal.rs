//! Compact bare-metal GPU hardware abstraction layer (HAL) isolating Turing (`sm_75`)
//! channel/memory operations while delegating GSP-RM `570.144` class metadata,
//! `QMD v03_00` (`sm_86`/`sm_89`), compute/DMA pushbuffers, and GPFIFO codecs to pure-safe
//! [`cranos_runtime::gpu_hal_arch`].

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;
use core::ops::ControlFlow;

pub use cranos_nv::arch::{GpuAllocation, GpuLaunchDesc, GpuTelemetry};
use cranos_runtime::gpu_hal_arch::{
    ConstantBufferDesc, GSP_RM_VERSION, NVIDIA_VENDOR_ID, QmdRelease0, QmdV03_00, QmdV03_00Spec,
    ReleaseMembar, SemaphoreSize, VIRTIO_GPU_DEVICE_ID, VIRTIO_VENDOR_ID, all_arch_dispatch_plans,
    self_check as hal_self_check,
};
pub use cranos_runtime::gpu_hal_arch::{GpuArch, GpuClassIds};
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    gpu_hal_pci_is_display_class, gpu_hal_pci_max_functions, gpu_hal_pci_vendor_device,
    write_gpu_hal_error_into,
};
use cranos_runtime::kernel_core_loop_hotpath::{
    GpuHalDeviceRow, GpuHalStatusSnapshot, write_gpu_hal_status_json_into,
};
use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::{
    GpuHalDeviceRowBuf, gpu_hal_cbuf0_size, gpu_hal_clamp_launch_dim,
};

use crate::nvgpu;
use crate::nvgpu_exec;
use crate::ring0;

#[allow(dead_code)]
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
    fn fill_launch(
        &self,
        desc: &GpuLaunchDesc<'_>,
        qmd_bytes: &mut [u8; 256],
    ) -> Result<(), String>;
    fn telemetry(&self) -> GpuTelemetry;
}

fn nv_arch_to_gpu_arch(arch: cranos_nv::NvArch) -> GpuArch {
    match arch {
        cranos_nv::NvArch::TuringSm75 => GpuArch::TuringSm75,
        cranos_nv::NvArch::AmpereSm86 => GpuArch::AmpereSm86,
        cranos_nv::NvArch::AdaSm89 => GpuArch::AdaSm89,
        cranos_nv::NvArch::Other => GpuArch::Other,
    }
}

/// Encodes validated `QMD v03_00` descriptor bytes with an optional completion semaphore release
/// for Ampere (`0x86`) and Ada (`0x89`) compute queues.
pub fn fill_qmd_v03_00_with_release(
    arch: cranos_nv::NvArch,
    desc: &GpuLaunchDesc<'_>,
    release_sem_va: u64,
    release_payload: u32,
    qmd_bytes: &mut [u8; 256],
) -> Result<(), String> {
    let gpu_arch = nv_arch_to_gpu_arch(arch);
    let mut constant_buffers = [None; 8];
    if desc.cbuf0_va != 0 {
        constant_buffers[0] = Some(ConstantBufferDesc {
            gpu_va: desc.cbuf0_va,
            size_bytes: gpu_hal_cbuf0_size(desc.kernel.cbuf0_size),
            invalidate: true,
        });
    }
    let release0 = (release_sem_va != 0).then_some(QmdRelease0 {
        address: release_sem_va,
        payload: release_payload as u64,
        structure_size: SemaphoreSize::OneWord,
        membar: ReleaseMembar::FeSysmembar,
    });
    let spec = QmdV03_00Spec {
        arch: gpu_arch,
        binary_sm: gpu_arch.sm_number(),
        prog_va: desc.prog_va,
        code_size_bytes: desc.kernel.code.len() as u32,
        grid: desc.grid,
        block: desc.block,
        shared_mem_bytes: desc.kernel.shmem,
        register_count: desc.kernel.nregs,
        local_mem_high_bytes: 0,
        barrier_count: 1,
        constant_buffers,
        release0,
        dependent_qmd: None,
    };
    let encoded = QmdV03_00::encode(&spec).map_err(|err| {
        let mut msg = String::with_capacity(96);
        write_gpu_hal_error_into(&mut msg, err);
        msg
    })?;
    qmd_bytes.copy_from_slice(&encoded.bytes);
    Ok(())
}

/// Encodes validated `QMD v03_00` descriptor bytes for Ampere (`0x86`) and Ada (`0x89`) compute queues.
#[allow(dead_code)]
pub fn fill_qmd_v03_00_header(
    arch: GpuArch,
    desc: &GpuLaunchDesc<'_>,
    qmd_bytes: &mut [u8; 256],
) -> Result<(), String> {
    let nv_arch = match arch {
        GpuArch::TuringSm75 => cranos_nv::NvArch::TuringSm75,
        GpuArch::AmpereSm86 => cranos_nv::NvArch::AmpereSm86,
        GpuArch::AdaSm89 => cranos_nv::NvArch::AdaSm89,
        GpuArch::Other => cranos_nv::NvArch::Other,
    };
    fill_qmd_v03_00_with_release(nv_arch, desc, 0, 0, qmd_bytes)
}

fn scan_pci(mut visit: impl FnMut(u8, u8, u8, u16, u16) -> ControlFlow<()>) {
    for bus in 0u8..=255 {
        for dev in 0u8..32 {
            let id0 = ring0::pci_read32(bus, dev, 0, 0x00);
            if id0 == 0xFFFF_FFFF {
                continue;
            }
            let max_fn = gpu_hal_pci_max_functions(ring0::pci_read32(bus, dev, 0, 0x0C));
            for func in 0u8..max_fn {
                let id = ring0::pci_read32(bus, dev, func, 0x00);
                let (vendor, device) = gpu_hal_pci_vendor_device(id);
                if visit(bus, dev, func, vendor, device).is_break() {
                    return;
                }
            }
        }
    }
}

/// Scans PCIe buses for QEMU/KVM `virtio-gpu-pci` (`0x1AF4:0x1050`) display devices.
pub fn pci_probe_virtio_gpu() -> Vec<(u8, u8, u8, u16)> {
    let mut out = Vec::with_capacity(1);
    scan_pci(|bus, dev, func, vendor, device| {
        if vendor == VIRTIO_VENDOR_ID && device == VIRTIO_GPU_DEVICE_ID {
            out.push((bus, dev, func, device));
        }
        ControlFlow::Continue(())
    });
    out
}

/// Scans PCIe buses for NVIDIA display/3D accelerators and reports GSP-RM `570.144` class tables.
pub fn pci_probe_nvidia() -> Vec<GpuDeviceProbe> {
    let mut found = Vec::with_capacity(2);
    scan_pci(|bus, dev, func, vendor_id, device_id| {
        if vendor_id != NVIDIA_VENDOR_ID {
            return ControlFlow::Continue(());
        }
        if !gpu_hal_pci_is_display_class(ring0::pci_read32(bus, dev, func, 0x08)) {
            return ControlFlow::Continue(());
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
        ControlFlow::Continue(())
    });
    found
}

/// Returns the SM architecture number (e.g. `75`, `86`, `89`) of the first supported PCIe NVIDIA GPU.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn active_nvidia_sm() -> Option<u32> {
    let mut found = None;
    scan_pci(|bus, dev, func, vendor_id, device_id| {
        if vendor_id != NVIDIA_VENDOR_ID {
            return ControlFlow::Continue(());
        }
        if !gpu_hal_pci_is_display_class(ring0::pci_read32(bus, dev, func, 0x08)) {
            return ControlFlow::Continue(());
        }
        if let Some(sm) = GpuArch::from_pci_device(device_id).sm_number() {
            found = Some(sm);
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    });
    found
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

    fn fill_launch(
        &self,
        desc: &GpuLaunchDesc<'_>,
        qmd_bytes: &mut [u8; 256],
    ) -> Result<(), String> {
        let mut qmd = nvgpu_exec::QmdV203::build_kernel(
            desc.kernel,
            desc.prog_va,
            desc.cbuf0_va,
            gpu_hal_clamp_launch_dim(desc.grid[0]),
            gpu_hal_clamp_launch_dim(desc.block[0]),
        );
        qmd.set_bits(431, 416, gpu_hal_clamp_launch_dim(desc.grid[1]) as u64);
        qmd.set_bits(463, 448, gpu_hal_clamp_launch_dim(desc.grid[2]) as u64);
        qmd.set_bits(623, 608, gpu_hal_clamp_launch_dim(desc.block[1]) as u64);
        qmd.set_bits(639, 624, gpu_hal_clamp_launch_dim(desc.block[2]) as u64);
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
    let telem = hal.telemetry();
    let plans = all_arch_dispatch_plans();
    let check_res = hal_self_check();
    let err_buf = check_res.as_ref().err().map(|err| {
        let mut buf = String::with_capacity(96);
        write_gpu_hal_error_into(&mut buf, *err);
        buf
    });
    let check_ref = match (&check_res, err_buf.as_deref()) {
        (Ok(report), _) => Ok(report),
        (Err(_), Some(msg)) => Err(msg),
        (Err(_), None) => Err(""),
    };
    let mut rows = GpuHalDeviceRowBuf::new();
    let mut virtio_gpu_count = 0usize;
    scan_pci(|bus, dev, func, vendor_id, device_id| {
        if vendor_id == VIRTIO_VENDOR_ID && device_id == VIRTIO_GPU_DEVICE_ID {
            virtio_gpu_count += 1;
            return ControlFlow::Continue(());
        }
        if vendor_id != NVIDIA_VENDOR_ID {
            return ControlFlow::Continue(());
        }
        if !gpu_hal_pci_is_display_class(ring0::pci_read32(bus, dev, func, 0x08)) {
            return ControlFlow::Continue(());
        }
        let arch = GpuArch::from_pci_device(device_id);
        rows.push(GpuHalDeviceRow {
            bus,
            dev,
            func,
            vendor_id,
            device_id,
            arch,
            classes: arch.classes(),
            compute_driver_ready: arch == GpuArch::TuringSm75,
        });
        ControlFlow::Continue(())
    });
    let rows_slice = rows.as_slice();
    let snap = GpuHalStatusSnapshot {
        ready: telem.ready,
        vram_used_mib: telem.vram_used_mib,
        vram_free_mib: telem.vram_free_mib,
        temp_c: telem.temp_c,
        copy_idle: telem.copy_idle,
        virtio_gpu_count,
    };
    let mut out = String::with_capacity(1280 + rows_slice.len() * 224);
    write_gpu_hal_status_json_into(
        &mut out,
        GSP_RM_VERSION,
        &snap,
        rows_slice,
        &plans,
        check_ref,
    );
    out
}

/// Runs the in-kernel multi-architecture NVIDIA GSP-RM `570.144` HAL self-test proving
/// Turing (`sm_75`), Ampere (`sm_86`), and Ada (`sm_89`) class tables, `PMC_BOOT_0` decoding,
/// GSP firmware profiles, `SPA` / `PCAS2_B` method binding, and `QMD v03_00` header encoding.
pub fn arch_selftest_json() -> String {
    let report = hal_self_check();
    let sample_kern = &cranos_nv::kernels::ALL_BASE_KERNELS[0];
    let sample_desc = GpuLaunchDesc {
        kernel: sample_kern,
        prog_va: 0x0000_0001_0000_0000,
        cbuf0_va: 0x0000_0001_0010_0000,
        grid: [16, 1, 1],
        block: [128, 1, 1],
    };
    let mut sm86_qmd = [0u8; 256];
    let mut sm89_qmd = [0u8; 256];
    let mut sm75_qmd = [0u8; 256];
    let sm86_qmd_ok = fill_qmd_v03_00_with_release(
        cranos_nv::NvArch::AmpereSm86,
        &sample_desc,
        0x0000_0002_0000_0000,
        7,
        &mut sm86_qmd,
    )
    .is_ok();
    let sm89_qmd_ok = fill_qmd_v03_00_with_release(
        cranos_nv::NvArch::AdaSm89,
        &sample_desc,
        0x0000_0002_0000_0000,
        9,
        &mut sm89_qmd,
    )
    .is_ok();
    let sm75_rejected_v3 = fill_qmd_v03_00_with_release(
        cranos_nv::NvArch::TuringSm75,
        &sample_desc,
        0,
        0,
        &mut sm75_qmd,
    )
    .is_err();

    let tu = cranos_nv::NvArch::TuringSm75.classes().unwrap();
    let am = cranos_nv::NvArch::AmpereSm86.classes().unwrap();
    let ad = cranos_nv::NvArch::AdaSm89.classes().unwrap();
    let boot0_ok = cranos_nv::NvArch::from_pmc_boot0(0x1660_00A1) == cranos_nv::NvArch::TuringSm75
        && cranos_nv::NvArch::from_pmc_boot0(0x1720_00A1) == cranos_nv::NvArch::AmpereSm86
        && cranos_nv::NvArch::from_pmc_boot0(0x1920_00A1) == cranos_nv::NvArch::AdaSm89;
    let fw_ok = cranos_nv::NvArch::TuringSm75
        .gsp_firmware_profile()
        .is_some_and(|p| p.gsp_sig_section == ".fwsignature_tu10x" && !p.uses_libos3)
        && cranos_nv::NvArch::AmpereSm86
            .gsp_firmware_profile()
            .is_some_and(|p| p.gsp_sig_section == ".fwsignature_ga10x" && p.uses_libos3)
        && cranos_nv::NvArch::AdaSm89
            .gsp_firmware_profile()
            .is_some_and(|p| p.gsp_sig_section == ".fwsignature_ad10x" && p.uses_libos3);
    let classes_ok = tu.gpfifo == 0xC46F
        && tu.compute == 0xC5C0
        && tu.dma_copy == 0xC5B5
        && tu.graphics_3d == 0xC597
        && tu.spa_version() == 0x0705
        && tu.pcas_signaling_method() == 0x02BC
        && am.gpfifo == 0xC56F
        && am.compute == 0xC7C0
        && am.dma_copy == 0xC7B5
        && am.graphics_3d == 0xC797
        && am.spa_version() == 0x0806
        && am.pcas_signaling_method() == 0x02C0
        && ad.gpfifo == 0xC56F
        && ad.compute == 0xC9C0
        && ad.dma_copy == 0xC7B5
        && ad.graphics_3d == 0xC997
        && ad.spa_version() == 0x0809
        && ad.pcas_signaling_method() == 0x02C0;

    let hal_ok = report.as_ref().is_ok_and(|r| r.ok);
    let all_ok =
        hal_ok && sm86_qmd_ok && sm89_qmd_ok && sm75_rejected_v3 && boot0_ok && fw_ok && classes_ok;
    let mut out = String::with_capacity(384);
    let _ = writeln!(
        out,
        "{{\"ok\":{},\"gsp_rm_version\":\"{}\",\"hal_self_check_ok\":{},\"boot0_decode_ok\":{},\"firmware_profiles_ok\":{},\"class_tables_ok\":{},\"sm86_qmd_v03_00_ok\":{},\"sm89_qmd_v03_00_ok\":{},\"sm75_rejected_v03_00\":{},\"sm75_compute\":\"0x{:04x}\",\"sm86_compute\":\"0x{:04x}\",\"sm89_compute\":\"0x{:04x}\",\"sm86_pcas_method\":\"0x{:04x}\",\"sm89_pcas_method\":\"0x{:04x}\"}}",
        all_ok,
        GSP_RM_VERSION,
        hal_ok,
        boot0_ok,
        fw_ok,
        classes_ok,
        sm86_qmd_ok,
        sm89_qmd_ok,
        sm75_rejected_v3,
        tu.compute,
        am.compute,
        ad.compute,
        am.pcas_signaling_method(),
        ad.pcas_signaling_method(),
    );
    out
}
