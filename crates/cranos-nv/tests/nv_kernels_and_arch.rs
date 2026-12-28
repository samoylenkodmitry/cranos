// Host integration tests verifying every extracted NVIDIA Turing (`sm_75`) SASS compute kernel
// blob, every 3D graphics shader blob, and 1:1 architecture/class parity with
// `cranos_runtime::gpu_hal_arch`.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use cranos_nv::{
    ALL_3D_SHADERS, ALL_COMPUTE_KERNEL_GROUPS, ALL_SUPPORTED_ARCHES, GSP_RM_VERSION, GpuAllocation,
    GpuLaunchDesc, GpuTelemetry, NVIDIA_VENDOR_ID, NvArch, SUBCH_COMPUTE, SUBCH_DMA_COPY,
    VIRTIO_GPU_DEVICE_ID, VIRTIO_VENDOR_ID, kernels, qwen4_b_kernels, qwen4_v2_kernels, ui_kernels,
};
use cranos_runtime::gpu_hal_arch::{self, GpuArch};

#[test]
fn all_64_extracted_compute_sass_blobs_are_aligned_non_empty_and_unique() {
    let mut seen_names = BTreeSet::new();
    let mut total_kernels = 0usize;
    let mut total_bytes = 0usize;

    assert_eq!(kernels::ALL_BASE_KERNELS.len(), 11);
    assert_eq!(ui_kernels::ALL_UI_KERNELS.len(), 6);
    assert_eq!(qwen4_v2_kernels::ALL_QWEN4_V2_KERNELS.len(), 28);
    assert_eq!(qwen4_b_kernels::ALL_QWEN4_B_KERNELS.len(), 19);

    for &(group, list) in ALL_COMPUTE_KERNEL_GROUPS {
        assert!(!list.is_empty(), "empty kernel group {group}");
        for blob in list {
            assert!(!blob.name.is_empty(), "unnamed blob in group {group}");
            assert!(
                seen_names.insert(blob.name),
                "duplicate kernel name {} in group {group}",
                blob.name
            );
            assert!(
                blob.nregs > 0 && blob.nregs <= 255,
                "{}: invalid Turing register count {}",
                blob.name,
                blob.nregs
            );
            assert!(
                blob.code.len() >= 16 && blob.code.len().is_multiple_of(16),
                "{}: Turing sm_75 SASS must be non-empty 16-byte aligned (got {} B)",
                blob.name,
                blob.code.len()
            );
            assert_eq!(
                blob.param_off, 0x160,
                "{}: unexpected Turing cbuf0 param offset {:#x}",
                blob.name, blob.param_off
            );
            assert!(
                blob.cbuf0_size >= blob.param_off + blob.param_sz,
                "{}: cbuf0_size {} < param_off {} + param_sz {}",
                blob.name,
                blob.cbuf0_size,
                blob.param_off,
                blob.param_sz
            );
            assert!(
                blob.code.iter().any(|&b| b != 0),
                "{}: SASS payload is all zeroes",
                blob.name
            );
            total_kernels += 1;
            total_bytes += blob.code.len();
        }
    }

    assert_eq!(total_kernels, 64);
    assert!(
        total_bytes > 200_000,
        "expected >200 KiB total SASS across 64 compute kernels, got {total_bytes}"
    );

    // Exercise HAL value types with representative extracted blobs.
    let launch = GpuLaunchDesc {
        kernel: &qwen4_v2_kernels::K_MATMUL_BF16_B,
        prog_va: 0x0000_0001_0000_0000,
        cbuf0_va: 0x0000_0001_0010_0000,
        grid: [64, 1, 1],
        block: [128, 1, 1],
    };
    assert_eq!(launch.kernel.name, "matmul_bf16_b");
    let alloc = GpuAllocation {
        gpu_va: launch.prog_va,
        phys_or_offset: 0x0020_0000,
        size: launch.kernel.code.len() as u64,
    };
    assert_eq!(
        alloc.size as usize,
        qwen4_v2_kernels::K_MATMUL_BF16_B.code.len()
    );
    let telem = GpuTelemetry {
        ready: true,
        vram_used_mib: 1024,
        vram_free_mib: 7168,
        temp_c: 54,
        copy_idle: true,
    };
    assert!(telem.ready && telem.copy_idle);
}

#[test]
fn all_8_extracted_3d_shaders_have_valid_sph_and_16_byte_sass_alignment() {
    assert_eq!(ALL_3D_SHADERS.len(), 8);
    let mut seen = BTreeSet::new();
    for sh in ALL_3D_SHADERS {
        assert!(seen.insert(sh.name), "duplicate 3D shader {}", sh.name);
        assert_eq!(sh.sm, 75, "{}: expected sm_75", sh.name);
        assert!(
            sh.num_gprs > 0 && sh.num_gprs <= 255,
            "{}: invalid GPR count {}",
            sh.name,
            sh.num_gprs
        );
        assert_ne!(sh.hdr[0], 0, "{}: zero SPH v4 header word 0", sh.name);
        assert!(
            sh.code.len() >= 16 && sh.code.len().is_multiple_of(16),
            "{}: 3D shader SASS must be 16-byte aligned (got {} B)",
            sh.name,
            sh.code.len()
        );
        if let Some(instrs) = sh.num_instrs {
            assert_eq!(
                instrs as usize * 16,
                sh.code.len(),
                "{}: num_instrs {} * 16 != code.len() {}",
                sh.name,
                instrs,
                sh.code.len()
            );
        }
    }
}

#[test]
fn nv_arch_matrix_matches_gpu_hal_arch_and_passes_hal_self_check() {
    assert_eq!(GSP_RM_VERSION, gpu_hal_arch::GSP_RM_VERSION);
    assert_eq!(NVIDIA_VENDOR_ID, gpu_hal_arch::NVIDIA_VENDOR_ID);
    assert_eq!(VIRTIO_VENDOR_ID, gpu_hal_arch::VIRTIO_VENDOR_ID);
    assert_eq!(VIRTIO_GPU_DEVICE_ID, gpu_hal_arch::VIRTIO_GPU_DEVICE_ID);
    assert_eq!(SUBCH_COMPUTE, gpu_hal_arch::SUBCH_COMPUTE);
    assert_eq!(SUBCH_DMA_COPY, gpu_hal_arch::SUBCH_DMA_COPY);

    let pairs = [
        (NvArch::TuringSm75, GpuArch::TuringSm75, 0x1F15u16),
        (NvArch::AmpereSm86, GpuArch::AmpereSm86, 0x2204u16),
        (NvArch::AdaSm89, GpuArch::AdaSm89, 0x2684u16),
        (NvArch::Other, GpuArch::Other, 0x1234u16),
    ];
    assert_eq!(ALL_SUPPORTED_ARCHES.len(), 3);

    for (nv_arch, rt_arch, sample_pci_id) in pairs {
        assert_eq!(NvArch::from_pci_device(sample_pci_id), nv_arch);
        assert_eq!(GpuArch::from_pci_device(sample_pci_id), rt_arch);
        assert_eq!(nv_arch.name(), rt_arch.name());
        assert_eq!(nv_arch.sm_number(), rt_arch.sm_number());
        match (nv_arch.classes(), rt_arch.classes()) {
            (Some(a), Some(b)) => {
                assert_eq!(a.gpfifo, b.gpfifo);
                assert_eq!(a.dma_copy, b.dma_copy);
                assert_eq!(a.compute, b.compute);
                assert_eq!(a.graphics_3d, b.graphics_3d);
                assert_eq!(a.qmd_major, b.qmd_major);
                assert_eq!(a.qmd_minor, b.qmd_minor);
                assert_eq!(a.sass_version, b.sass_version);
            }
            (None, None) => {}
            other => panic!("class table mismatch for {nv_arch:?}: {other:?}"),
        }
    }

    // Confirm full multi-architecture HAL self-check (sm_75, sm_86, sm_89) passes cleanly.
    let report = gpu_hal_arch::self_check().expect("gpu_hal_arch self_check");
    assert!(report.ok);
    assert_eq!(report.sm86_sass_version, 0x86);
    assert_eq!(report.sm89_sass_version, 0x89);
    assert!(report.compute_pushbuf_dwords > 0 && report.dma_pushbuf_dwords > 0);
}

#[test]
fn pmc_boot0_gsp_firmware_profiles_spa_and_pcas_cover_turing_ampere_ada() {
    assert_eq!(NvArch::from_pmc_boot0(0x1660_00A1), NvArch::TuringSm75);
    assert_eq!(NvArch::from_pmc_boot0(0x1720_00A1), NvArch::AmpereSm86);
    assert_eq!(NvArch::from_pmc_boot0(0x1760_00A1), NvArch::AmpereSm86);
    assert_eq!(NvArch::from_pmc_boot0(0x1920_00A1), NvArch::AdaSm89);
    assert_eq!(NvArch::from_pmc_boot0(0x1940_00A1), NvArch::AdaSm89);
    assert_eq!(NvArch::from_pmc_boot0(0x1400_00A1), NvArch::Other);

    let tu = NvArch::TuringSm75.classes().unwrap();
    let am = NvArch::AmpereSm86.classes().unwrap();
    let ad = NvArch::AdaSm89.classes().unwrap();

    assert_eq!(tu.spa_version(), 0x0705);
    assert_eq!(am.spa_version(), 0x0806);
    assert_eq!(ad.spa_version(), 0x0809);

    assert_eq!(tu.pcas_signaling_method(), 0x02BC);
    assert_eq!(am.pcas_signaling_method(), 0x02C0);
    assert_eq!(ad.pcas_signaling_method(), 0x02C0);

    assert_eq!(NvArch::Other.active_classes_or_turing(), tu);
    assert_eq!(NvArch::AmpereSm86.active_classes_or_turing(), am);
    assert_eq!(NvArch::AdaSm89.active_classes_or_turing(), ad);

    let fw_tu = NvArch::TuringSm75.gsp_firmware_profile().unwrap();
    assert_eq!(fw_tu.family, "tu10x");
    assert_eq!(fw_tu.gsp_sig_section, ".fwsignature_tu10x");
    assert_eq!(fw_tu.max_sm_shared_mem_kib, 64);
    assert!(!fw_tu.uses_libos3);

    let fw_am = NvArch::AmpereSm86.gsp_firmware_profile().unwrap();
    assert_eq!(fw_am.family, "ga10x");
    assert_eq!(fw_am.gsp_sig_section, ".fwsignature_ga10x");
    assert_eq!(fw_am.max_sm_shared_mem_kib, 100);
    assert!(fw_am.uses_libos3);

    let fw_ad = NvArch::AdaSm89.gsp_firmware_profile().unwrap();
    assert_eq!(fw_ad.family, "ad10x");
    assert_eq!(fw_ad.gsp_sig_section, ".fwsignature_ad10x");
    assert_eq!(fw_ad.max_sm_shared_mem_kib, 100);
    assert!(fw_ad.uses_libos3);

    assert!(NvArch::Other.gsp_firmware_profile().is_none());
}
