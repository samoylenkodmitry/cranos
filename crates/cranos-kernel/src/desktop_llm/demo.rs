use alloc::string::String;

use crate::cranpose_host::CranposeHost;
use crate::demo_host;
use crate::desktop_host::repaint_full_cranpose;
use crate::fb;

#[allow(clippy::too_many_arguments)]
pub(crate) fn open_demo_session(
    width: u32,
    height: u32,
    ui_scale: f32,
    tab: Option<&str>,
    gpu: bool,
    hw_fb: &mut fb::Framebuffer,
    cursor_x: f32,
    cursor_y: f32,
    cursor_moved: bool,
) -> Result<demo_host::DemoSession, String> {
    let mut session = demo_host::DemoSession::open(width, height, ui_scale, tab, gpu)?;
    match session {
        demo_host::DemoSession::Cpu(ref mut demo_host) => {
            repaint_full_cranpose(demo_host, hw_fb, cursor_moved);
        }
        #[cfg(feature = "wgpu-custom")]
        demo_host::DemoSession::Gpu(_) => {
            if cursor_moved {
                hw_fb.draw_cursor_direct(cursor_x as u32, cursor_y as u32, true);
            }
        }
    }
    #[cfg(not(feature = "wgpu-custom"))]
    let _ = (cursor_x, cursor_y);
    Ok(session)
}

pub(crate) fn close_demo_session(
    demo_ui: &mut Option<demo_host::DemoSession>,
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    cursor_moved: bool,
) {
    *demo_ui = None;
    demo_host::stop_audio();
    #[cfg(feature = "wgpu-custom")]
    hw_fb.reset_cursor_drawn();
    repaint_full_cranpose(ui, hw_fb, cursor_moved);
}
