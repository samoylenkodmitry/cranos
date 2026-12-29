use cranos_runtime::shader_handles::{OpaqueShaderHandle, SurfaceScope};

use super::super::encoder::PassCmd;
use super::super::resources::TextureInner;
use super::super::shader_pack::authorize_shadow_fragment;

pub(in crate::wgpu_custom) fn execute_session_shader_shadow_pass(
    device_surface: SurfaceScope,
    rt: &TextureInner,
    cmds: &[PassCmd],
) {
    let mut cur_fs_handle: Option<OpaqueShaderHandle> = None;
    for cmd in cmds {
        match cmd {
            PassCmd::SetPipeline(p) => {
                cur_fs_handle = if p.owner_surface == device_surface {
                    p.fs_handle
                } else {
                    None
                };
            }
            PassCmd::Draw { .. } | PassCmd::DrawIndexed { .. } => {
                if let Some(fs_h) = cur_fs_handle
                    && let Some(frag) = authorize_shadow_fragment(fs_h, device_surface)
                    && let Ok(mut sh) = rt.shadow.lock()
                {
                    frag.render_rgba8(rt.width, rt.height, &mut sh, rt.pitch_bytes as usize);
                }
            }
            _ => {}
        }
    }
}
