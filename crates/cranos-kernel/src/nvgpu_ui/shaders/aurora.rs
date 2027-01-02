use alloc::string::String;

use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::encode_ui_aurora_params;

use crate::cpu;
use crate::nvgpu_exec::{self, ComputeState};
use crate::nvgpu_ui::state::{UI_GPU, UiGpuState, is_ready};
use crate::nvgpu_ui_kernels;

use super::shadow::sync_gop_to_shadow;

pub(in super::super) fn launch_aurora(
    st: &mut ComputeState,
    ui: &UiGpuState,
    frame_idx: u32,
) -> Result<(), String> {
    let p = encode_ui_aurora_params(
        ui.gop_va,
        ui.width,
        ui.height,
        ui.stride_px,
        frame_idx,
        ui.is_bgrx,
    );
    let grid_x = ui.width.saturating_mul(ui.height).div_ceil(256);
    st.launch_single_sync(
        &nvgpu_ui_kernels::K_UI_AURORA_1080P,
        ui.aurora_prog,
        grid_x,
        256,
        &p,
    )?;
    st.fb_flush();
    Ok(())
}

/// Renders one `sm_75` procedural aurora frame directly in GDDR6 GOP VRAM.
/// If `sync_shadow` is true, downloads the rendered frame into `fb::shadow` for `/screen.bmp`.
pub fn render_aurora_frame(frame_idx: u32, sync_shadow: bool) -> Result<u64, String> {
    if !is_ready() {
        return Err(String::from(
            "RTX 2070 UI engine not attached (init GPU first)",
        ));
    }
    let ui = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }
        .ok_or_else(|| String::from("UI GPU state missing"))?;
    let t0 = cpu::now_nanos();
    nvgpu_exec::with_compute(|st| {
        launch_aurora(st, ui, frame_idx)?;
        if sync_shadow {
            sync_gop_to_shadow(st, ui)?;
        }
        Ok(())
    })?;
    Ok(cpu::now_nanos().saturating_sub(t0) / 1000)
}
