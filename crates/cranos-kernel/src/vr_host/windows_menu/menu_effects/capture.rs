use alloc::string::String;
use alloc::vec::Vec;

use cranvr_host_core::CaptureSource;
use cranvr_proto::message::{ClientCaptureCommand, HostMsg};

use crate::vr_captures::{self, Then};
use crate::vr_host::state::{SAVES_SCREENSHOT, VrHostState};

impl VrHostState {
    pub(super) fn effect_toggle_recording(
        &mut self,
        now_ns: u64,
        out_tcp: &mut Vec<u8>,
    ) -> Option<String> {
        if self.session.as_ref().is_some_and(|s| s.core.is_running()) {
            self.toggle_recording(now_ns, out_tcp);
            self.session
                .as_ref()
                .and_then(|s| s.recording_state.note.clone())
                .or_else(|| {
                    Some(String::from(
                        if self
                            .session
                            .as_ref()
                            .is_some_and(|s| s.recording_state.running)
                        {
                            "Recording started."
                        } else {
                            "Recording stopped."
                        },
                    ))
                })
        } else {
            Some(String::from("Connect a Quest headset to record VR video."))
        }
    }

    pub(super) fn effect_take_screenshot(&mut self, out_tcp: &mut Vec<u8>) -> Option<String> {
        if self.session.as_ref().is_some_and(|s| s.core.is_running()) {
            self.take_screenshot(out_tcp);
            self.session
                .as_ref()
                .and_then(|s| s.screenshot_state.note.clone())
                .or_else(|| Some(String::from("Screenshot requested.")))
        } else {
            let then = Then::Toast("Saved");
            Some(
                match vr_captures::capture_desktop_screenshot("cranvr-screenshot", then) {
                    Ok(_) => String::from(SAVES_SCREENSHOT),
                    Err(err) => err,
                },
            )
        }
    }

    pub(super) fn effect_set_capture_config(
        &mut self,
        src: CaptureSource,
        sync: bool,
        out_tcp: &mut Vec<u8>,
    ) {
        if let Some(sess) = self.session.as_mut() {
            sess.capture_source = src;
            sess.sync_headset_captures = sync;
            if sess.caps.as_ref().is_some_and(|c| c.media_sync) {
                let _ = sess.core.send_control(
                    &HostMsg::ClientCapture(ClientCaptureCommand::SetAutoSync(sync)),
                    out_tcp,
                );
            }
        }
    }
}
