use crate::kprintln;
use cranos_runtime::gpu_vas::{
    GpuClientId, GpuMapFlags, GpuMapRequest, GpuMemAperture, GpuPageSize, GpuPhysSpan, GpuVasId,
};

use super::super::super::state::with_vas_manager;

pub(super) struct NativeVasLayout {
    pub(super) root_paddr: u64,
    pub(super) scratch_qmd_va: u64,
    pub(super) scratch_qmd_pa: u64,
    pub(super) stage_sys_va: u64,
    pub(super) stage_sys_pa: u64,
    pub(super) stage_bytes: usize,
}

pub(super) fn register_native_vas(layout: NativeVasLayout) -> Option<GpuVasId> {
    with_vas_manager(|mgr| {
        match mgr.create_vas(GpuClientId(1), layout.root_paddr, "native-compute") {
            Ok(vas_id) => {
                if let Ok(qmd_phys) = GpuPhysSpan::new(
                    GpuMemAperture::SysmemCoherent,
                    layout.scratch_qmd_pa,
                    0x1000,
                ) {
                    let _ = mgr.map_fixed(
                        layout.scratch_qmd_va,
                        &GpuMapRequest {
                            vas_id,
                            phys: qmd_phys,
                            page_size: GpuPageSize::Page4K,
                            flags: GpuMapFlags::read_write_uncached(0),
                            allow_shared_ro: false,
                        },
                    );
                }
                if let Ok(stage_phys) = GpuPhysSpan::new(
                    GpuMemAperture::SysmemCoherent,
                    layout.stage_sys_pa,
                    layout.stage_bytes as u64,
                ) {
                    let _ = mgr.map_fixed(
                        layout.stage_sys_va,
                        &GpuMapRequest {
                            vas_id,
                            phys: stage_phys,
                            page_size: GpuPageSize::Page2M,
                            flags: GpuMapFlags::read_write_uncached(0),
                            allow_shared_ro: false,
                        },
                    );
                }
                Some(vas_id)
            }
            Err(err) => {
                kprintln!("[nvgpu] warn: native VAS registration skipped: {}", err);
                None
            }
        }
    })
}
