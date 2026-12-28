use alloc::string::String;
use alloc::vec;

use cranos_runtime::gpu_audio_session_hotpath::{
    TuringClearPitchDesc, TuringPipelineDesc, encode_turing_clear_color_pitch_into,
    encode_turing_pipeline_state_into,
};

use crate::nvgpu_exec::{self, ComputeState};
use crate::vram_arbiter;

/// Issues a hardware `TURING_A` (`0xC597`) `CLEAR_SURFACE` on a pitch-linear `RGBA8` VRAM surface.
pub fn clear_color_target_pitch(
    st: &mut ComputeState,
    dst_va: u64,
    width: u32,
    height: u32,
    pitch_bytes: u32,
    rgba: [f32; 4],
    extra_setup: Option<&[u32]>,
) -> Result<u32, String> {
    st.ensure_turing_3d()?;
    let setup = extra_setup.unwrap_or(&[]);
    let desc = TuringClearPitchDesc {
        dst_va,
        width,
        height,
        pitch_bytes,
        rgba,
    };
    let mut stack_pb = [0u32; 128];
    if let Some(len) = encode_turing_clear_color_pitch_into(desc, setup, &mut stack_pb) {
        return st.submit_gr_sync(&stack_pb[..len], 2000, "turing_3d_clear");
    }
    let mut pb = vec![0u32; setup.len() + 28];
    let len = encode_turing_clear_color_pitch_into(desc, setup, &mut pb)
        .expect("heap clear pushbuffer fits exact length");
    st.submit_gr_sync(&pb[..len], 2000, "turing_3d_clear")
}

/// Full RGBA8 clear on a fixed driver allocation. Never send partial data
/// back to a VM, even if the graphics semaphore completed successfully.
pub fn clear_guest_texture(width: u32, height: u32, color: [u8; 4], pixels: &mut [u8]) -> bool {
    if !vram_arbiter::can_submit_ui_gpu()
        || !(16..=1024).contains(&width)
        || !width.is_multiple_of(16)
        || !(1..=1024).contains(&height)
        || pixels.len() != (width * height * 4) as usize
        || pixels.len() > cranos_runtime::render::MAX_BYTES
    {
        return false;
    }
    let result = nvgpu_exec::with_compute(|st| {
        if !st.is_copy_idle() {
            return Err(String::from("copy engine busy"));
        }
        let va = st.guest_target_va;
        let mut setup = [0u32; 32];
        let setup_len = encode_turing_pipeline_state_into(
            TuringPipelineDesc {
                width,
                height,
                alpha_blend: false,
                depth_test: false,
                depth_write: false,
                msaa_mode: 0,
            },
            &mut setup,
        )
        .expect("pipeline state fits in 32 words");
        let rgba = color.map(|v| f32::from(v) / 255.0);
        clear_color_target_pitch(
            st,
            va,
            width,
            height,
            width * 4,
            rgba,
            Some(&setup[..setup_len]),
        )?;
        st.download_bytes_from_vram(va, pixels)
    });
    result.is_ok() && pixels.as_chunks::<4>().0.iter().all(|p| *p == color)
}
