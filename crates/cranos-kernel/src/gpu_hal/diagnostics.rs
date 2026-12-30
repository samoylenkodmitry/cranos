use alloc::string::String;
use core::fmt::Write;
use core::ops::ControlFlow;

use cranos_nv::arch::GpuLaunchDesc;
use cranos_runtime::gpu_hal_arch::{
    GSP_RM_VERSION, GpuArch, NVIDIA_VENDOR_ID, VIRTIO_GPU_DEVICE_ID, VIRTIO_VENDOR_ID,
    all_arch_dispatch_plans, self_check as hal_self_check,
};
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    gpu_hal_pci_is_display_class, write_gpu_hal_error_into,
};
use cranos_runtime::kernel_core_loop_hotpath::{
    GpuHalDeviceRow, GpuHalStatusSnapshot, write_gpu_hal_status_json_into,
};
use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::GpuHalDeviceRowBuf;

use super::pci::scan_pci;
use super::qmd::fill_qmd_v03_00_with_release;
use super::turing::{GpuHal, TuringGpuHal};
use crate::ring0;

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
