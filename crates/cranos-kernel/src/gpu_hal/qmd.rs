use alloc::string::String;

use cranos_nv::arch::GpuLaunchDesc;
use cranos_runtime::gpu_hal_arch::{
    ConstantBufferDesc, GpuArch, QmdRelease0, QmdV03_00, QmdV03_00Spec, ReleaseMembar,
    SemaphoreSize,
};
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::write_gpu_hal_error_into;
use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::gpu_hal_cbuf0_size;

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
