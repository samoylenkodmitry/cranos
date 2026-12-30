use alloc::string::String;

use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;
use cranvr_proto::message::{CaptureKind, ClientCaptureEvent, HostMsg};

use crate::vr_captures::{self, ClientCaptureNotice};

use super::super::state::{Ipv4Outbox, SAVES_RECORDING, SAVES_SCREENSHOT, VrHostState};

impl VrHostState {
    pub(in crate::vr_host) fn handle_client_capture_event(
        &mut self,
        ev: ClientCaptureEvent,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let Some(sess) = self.session.as_mut() else {
            self.reclaim_tcp_scratch(out_tcp);
            return;
        };
        let Some(notice) = sess.client_capture_rx.on_event(ev) else {
            self.reclaim_tcp_scratch(out_tcp);
            return;
        };
        match notice {
            ClientCaptureNotice::State {
                recording,
                capturing,
                finalizing,
            } => {
                sess.screen_share_recording = recording || finalizing;
                sess.screen_share_capturing = capturing;
                sess.recording_state.running =
                    sess.screen_share_recording || sess.active_recording.is_some();
                sess.screenshot_state.capturing = capturing;
                let _ = sess.core.send_control(
                    &HostMsg::Recording(sess.recording_state.clone()),
                    &mut out_tcp,
                );
                let _ = sess.core.send_control(
                    &HostMsg::Screenshot(sess.screenshot_state.clone()),
                    &mut out_tcp,
                );
            }
            ClientCaptureNotice::SyncStatus {
                enabled,
                permitted,
                blocked,
            } => {
                sess.sync_headset_captures = enabled;
                if enabled && (!permitted || blocked) {
                    sess.menu_notice = Some(String::from(
                        "Allow media access on the headset to sync Quest captures.",
                    ));
                }
            }
            ClientCaptureNotice::Error { kind, message } => match kind {
                CaptureKind::Screenshot => {
                    sess.screen_share_capturing = false;
                    sess.set_screenshot_note(false, Some(message));
                    let _ = sess.core.send_control(
                        &HostMsg::Screenshot(sess.screenshot_state.clone()),
                        &mut out_tcp,
                    );
                }
                CaptureKind::Video => {
                    sess.screen_share_recording = false;
                    sess.set_recording_note(sess.active_recording.is_some(), Some(message));
                    let _ = sess.core.send_control(
                        &HostMsg::Recording(sess.recording_state.clone()),
                        &mut out_tcp,
                    );
                }
            },
            ClientCaptureNotice::Received(CaptureKind::Screenshot) => {
                sess.screen_share_capturing = false;
                sess.set_screenshot_note_str(true, SAVES_SCREENSHOT);
                let _ = sess.core.send_control(
                    &HostMsg::Screenshot(sess.screenshot_state.clone()),
                    &mut out_tcp,
                );
            }
            ClientCaptureNotice::Received(CaptureKind::Video) => {
                sess.screen_share_recording = false;
                sess.set_recording_note_str(sess.active_recording.is_some(), SAVES_RECORDING);
                let _ = sess.core.send_control(
                    &HostMsg::Recording(sess.recording_state.clone()),
                    &mut out_tcp,
                );
            }
        }
        let transport = sess.transport;
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
    }

    pub(in crate::vr_host) fn send_capture_notes(&mut self, now_ns: u64, outbox: &mut Ipv4Outbox) {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        while let Some((kind, note)) = vr_captures::take_headset_note() {
            assign_str_reusing_capacity(self.local_notice.get_or_insert_with(String::new), &note);
            let Some(sess) = self.session.as_mut() else {
                continue;
            };
            assign_str_reusing_capacity(sess.menu_notice.get_or_insert_with(String::new), &note);
            let state = match kind {
                CaptureKind::Screenshot => {
                    sess.set_screenshot_note(sess.screen_share_capturing, Some(note));
                    HostMsg::Screenshot(sess.screenshot_state.clone())
                }
                CaptureKind::Video => {
                    let running = sess.screen_share_recording || sess.active_recording.is_some();
                    sess.set_recording_note(running, Some(note));
                    HostMsg::Recording(sess.recording_state.clone())
                }
            };
            out_tcp.clear();
            let _ = sess.core.send_control(&state, &mut out_tcp);
            let transport = sess.transport;
            self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        }
        self.reclaim_tcp_scratch(out_tcp);
    }
}
