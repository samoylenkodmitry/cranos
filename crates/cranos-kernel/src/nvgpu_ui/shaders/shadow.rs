use alloc::string::String;

use crate::fb;
use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_ui::state::{READBACK_BUF, UiGpuState};

pub(super) fn sync_gop_to_shadow(st: &mut ComputeState, ui: &UiGpuState) -> Result<(), String> {
    let sp = ui.stride_px as usize;
    let w = ui.width as usize;
    let h = ui.height as usize;
    let strided_px = sp
        .checked_mul(h)
        .ok_or_else(|| String::from("GOP readback size overflow"))?;
    let mut readback = READBACK_BUF.lock();
    if readback.len() < strided_px {
        readback.resize(strided_px, 0);
    }
    let raw_bytes = unsafe {
        core::slice::from_raw_parts_mut(readback.as_mut_ptr() as *mut u8, strided_px * 4)
    };
    st.download_bytes_from_vram(ui.gop_va, raw_bytes)?;
    if !fb::write_shadow_pixels_strided(&readback[..strided_px], w, h, sp) {
        return Err(String::from("invalid GOP stride/width geometry"));
    }
    Ok(())
}
