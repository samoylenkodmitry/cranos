use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_system_ui_vr_host_hotpath::format_debug_wrapped;
use cranvr_host_core::CaptureSource;
use cranvr_proto::message::{CaptureKind, ClientCaptureCommand, HostMsg};

use crate::vr_captures::{Then, encode_desktop_screenshot_png, save_capture};

use super::super::state::{SAVES_SCREENSHOT, VrHostState};

impl VrHostState {
    pub(in crate::vr_host) fn take_screenshot(&mut self, out_tcp: &mut Vec<u8>) {
        let Some(sess) = self.session.as_mut() else {
            return;
        };
        let screen_cap = sess.caps.as_ref().is_some_and(|c| c.screen_capture);
        // Only invoke Quest Android MediaProjection when explicitly chosen by the user;
        // `Auto` captures host-directly (matching macOS) with zero Quest system permission dialog.
        if sess.capture_source == CaptureSource::HeadsetScreenShare && screen_cap {
            sess.screen_share_capturing = true;
            sess.set_screenshot_note(true, None);
            let _ = sess.core.send_control(
                &HostMsg::ClientCapture(ClientCaptureCommand::TakeScreenshot {
                    width: 1920,
                    height: 1080,
                }),
                out_tcp,
            );
            let _ = sess
                .core
                .send_control(&HostMsg::Screenshot(sess.screenshot_state.clone()), out_tcp);
            return;
        }
        let Some(grant) = sess.desktop_grant_id else {
            sess.set_screenshot_note_str(false, "Desktop capture unavailable.");
            let _ = sess
                .core
                .send_control(&HostMsg::Screenshot(sess.screenshot_state.clone()), out_tcp);
            return;
        };
        let saves = match self.snapshot_display_into_scratch(grant, 0) {
            Ok(meta) => encode_desktop_screenshot_png(
                meta.width,
                meta.height,
                meta.stride_bytes as usize,
                meta.pixel_format,
                &self.capture_scratch[..meta.byte_len],
            )
            .and_then(|png| {
                let then = Then::Headset(CaptureKind::Screenshot, "Saved");
                save_capture(
                    "cranvr-screenshot",
                    "png",
                    "image/png",
                    "screenshot",
                    png,
                    then,
                )
            }),
            Err(status) => Err(format_debug_wrapped("Screenshot failed (", &status, ").")),
        };
        if let Some(sess) = self.session.as_mut() {
            let ok = saves.is_ok();
            let text = saves
                .err()
                .unwrap_or_else(|| String::from(SAVES_SCREENSHOT));
            sess.set_screenshot_note(ok, Some(text));
            let _ = sess
                .core
                .send_control(&HostMsg::Screenshot(sess.screenshot_state.clone()), out_tcp);
        }
    }
}
