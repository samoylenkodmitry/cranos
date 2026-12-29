use cranos_runtime::kernel_bridge_winagent_net_hotpath::with_reconnect_proofs_and_receipts;
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::WinLinkEntry;
use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    build_unmap_meta_v2, encode_heartbeat_ack_frame, encode_hello_ack_frame,
    encode_win_mapped_frame, write_launch_error_into,
};
use cranos_runtime::start_record::Step;
use cranos_runtime::surface::Binding;
use cranos_runtime::win_agent_proto::{
    AGENT_PROTO_VERSION, AgentFrame, CAP_FRAME_REQUEST, FIRST_PROOF_HOST_CAPS, GuestSessionState,
    LaunchOutcome, decode_frame_to_rgba8_into,
};
use cranos_runtime::win_lifecycle::{AgentGen, RequestId, RunId, SessionGen};
use cranos_runtime::window_protocol_v2::{
    MetaResultV2, PRESENT_FLAG_OPAQUE, PixelFormatV2, PresentV2, WM_V2_VERSION,
};

use crate::{kprintln, live_window};

use super::host::WinAgentHost;
use super::queue::QUEUE;

impl WinAgentHost {
    pub(super) fn handle_frame(
        &mut self,
        frame: &AgentFrame,
        binding: Option<Binding>,
        now_ns: u64,
    ) {
        match frame {
            AgentFrame::Hello {
                proto_ver,
                caps,
                win_session_id,
                user_sid_hash,
                live_windows,
                completed_receipts,
                ..
            } => {
                let (proto_ver, caps, win_session_id, user_sid_hash) =
                    (*proto_ver, *caps, *win_session_id, *user_sid_hash);
                if proto_ver != AGENT_PROTO_VERSION {
                    kprintln!("[win-agent] unsupported protocol version {proto_ver} — resetting");
                    self.tcp.force_reset();
                    self.handle_disconnect(binding);
                    return;
                }
                let sgen = if self.last_win_session == Some((win_session_id, user_sid_hash))
                    && let Some(existing) = self.active_session_gen
                {
                    existing
                } else {
                    self.session_gen_counter = self.session_gen_counter.saturating_add(1);
                    self.last_win_session = Some((win_session_id, user_sid_hash));
                    SessionGen(self.session_gen_counter)
                };
                self.agent_gen_counter = self.agent_gen_counter.saturating_add(1);
                let agen = AgentGen(self.agent_gen_counter);
                if self.ever_connected && self.active_session_gen != Some(sgen) {
                    // Match the controller's queue retirement on a user change.
                    QUEUE.lock().launches.clear();
                }
                self.active_session_gen = Some(sgen);
                self.active_agent_gen = Some(agen);
                let negotiated_caps = caps & FIRST_PROOF_HOST_CAPS;
                let numbered_resizes = (negotiated_caps & CAP_FRAME_REQUEST) != 0;
                self.active_negotiated_caps = negotiated_caps;

                if self.ever_connected {
                    let summary = with_reconnect_proofs_and_receipts(
                        live_windows,
                        completed_receipts,
                        |proofs, receipts| {
                            self.ctrl.on_agent_reconnected(sgen, agen, proofs, receipts)
                        },
                    );
                    if let Some(b) = binding {
                        for retired in &summary.retired_host_ids {
                            if let Some(link) = self.local_to_host.remove_first_by_host(*retired) {
                                let unmap = build_unmap_meta_v2(link.local_win_id, link.host_token);
                                let _ = live_window::handle_meta_v2_result(b, &unmap);
                            }
                        }
                    }
                    for survived in &summary.survived_host_ids {
                        if let Some(link) = self.local_to_host.find_by_host(*survived) {
                            if let Some(b) = binding {
                                live_window::set_v2_window_numbered_resizes(
                                    b,
                                    link.host_id,
                                    numbered_resizes,
                                );
                            }
                            let min_commit_seq = binding
                                .map_or(0, |b| live_window::v2_newest_commit_seq(b, link.host_id));
                            let mapped = encode_win_mapped_frame(
                                link.local_win_id,
                                link.host_id.0,
                                link.host_token,
                                min_commit_seq,
                            );
                            let _ = self.tcp.send_urgent(&mapped, now_ns);
                        }
                    }
                    kprintln!(
                        "[win-agent] reconnected gen={} session={} survived={} retired={} fresh={} caps={:#x}",
                        agen.0,
                        sgen.0,
                        summary.survived_host_ids.len(),
                        summary.retired_host_ids.len(),
                        summary.fresh_host_ids.len(),
                        negotiated_caps,
                    );
                } else {
                    self.ever_connected = true;
                    self.ctrl.on_agent_connected(sgen, agen);
                    kprintln!(
                        "[win-agent] connected gen={} session={} (win_session={} caps={:#x})",
                        agen.0,
                        sgen.0,
                        win_session_id,
                        negotiated_caps
                    );
                }
                let ack = encode_hello_ack_frame(agen.0, negotiated_caps);
                let _ = self.tcp.send_urgent(&ack, now_ns);
            }
            AgentFrame::SessionState {
                state,
                win_session_id,
                user_sid_hash,
            } => {
                let (Some(sgen), Some(agen)) = (self.active_session_gen, self.active_agent_gen)
                else {
                    return;
                };
                if self.last_win_session != Some((*win_session_id, *user_sid_hash)) {
                    self.ctrl.on_session_locked();
                    self.retire_all_open_resizes(binding);
                    return;
                }
                match state {
                    GuestSessionState::DesktopReadyUnlocked => {
                        if self.ctrl.on_desktop_ready(sgen, agen, true) {
                            kprintln!(
                                "[win-agent] DesktopReadyUnlocked (gen={} session={} owner={:?})",
                                agen.0,
                                sgen.0,
                                self.ctrl.input_owner()
                            );
                        }
                    }
                    GuestSessionState::Locked
                    | GuestSessionState::SigningOut
                    | GuestSessionState::AwaitingSignIn => {
                        self.ctrl.on_session_locked();
                        self.retire_all_open_resizes(binding);
                        kprintln!("[win-agent] session state -> {state:?} (locked/masked)");
                    }
                }
            }
            AgentFrame::WinMeta { meta, proof } => {
                let (Some(b), Some(sgen)) = (binding, self.active_session_gen) else {
                    return;
                };
                match live_window::handle_meta_v2_result(b, meta) {
                    MetaResultV2::Mapped {
                        host_id,
                        host_token,
                    } => {
                        self.start.mark(Step::Window, crate::cpu::now_nanos);
                        live_window::set_v2_window_numbered_resizes(
                            b,
                            host_id,
                            (self.active_negotiated_caps & CAP_FRAME_REQUEST) != 0,
                        );
                        self.ctrl.register_mapped_window(
                            host_id,
                            RunId(u64::from(meta.launch_id)),
                            sgen,
                            *proof,
                        );
                        self.local_to_host.insert_or_replace(WinLinkEntry {
                            local_win_id: meta.local_win_id,
                            host_id,
                            host_token,
                        });
                        let reply =
                            encode_win_mapped_frame(meta.local_win_id, host_id.0, host_token, 0);
                        let _ = self.tcp.send_urgent(&reply, now_ns);
                        kprintln!(
                            "[win-agent] mapped local={} host={} launch={} kind={} modal={} title='{}'",
                            meta.local_win_id,
                            host_id.0,
                            meta.launch_id,
                            meta.kind,
                            meta.modal_scope,
                            meta.title_str()
                        );
                    }
                    MetaResultV2::Unmapped(host_id) => {
                        self.local_to_host.remove_all_by_host(host_id);
                        self.ctrl.unmap_window(host_id);
                        kprintln!(
                            "[win-agent] unmapped local={} host={}",
                            meta.local_win_id,
                            host_id.0
                        );
                    }
                    MetaResultV2::Updated(_)
                    | MetaResultV2::StartMove(_)
                    | MetaResultV2::StartResize { .. }
                    | MetaResultV2::AckedConfigure { .. }
                    | MetaResultV2::Minimize(_)
                    | MetaResultV2::SetMaximized { .. }
                    | MetaResultV2::SetFullscreen { .. }
                    | MetaResultV2::Rejected => {}
                }
            }
            AgentFrame::WinFrame {
                local_win_id,
                host_token,
                commit_seq,
                width,
                height,
                encoding,
                request,
                data,
            } => {
                if self.ctrl.previews_masked() {
                    return;
                }
                let Some(b) = binding else {
                    return;
                };
                let (local_win_id, host_token, commit_seq, width, height, encoding, request) = (
                    *local_win_id,
                    *host_token,
                    *commit_seq,
                    *width,
                    *height,
                    *encoding,
                    *request,
                );
                if decode_frame_to_rgba8_into(
                    width,
                    height,
                    encoding,
                    data,
                    &mut self.frame_scratch,
                )
                .is_none()
                {
                    return;
                }
                let request = if (self.active_negotiated_caps & CAP_FRAME_REQUEST) != 0 {
                    request
                } else {
                    0
                };
                let desc = PresentV2 {
                    version: WM_V2_VERSION,
                    local_win_id,
                    host_token,
                    commit_seq,
                    pixels_gva: 1,
                    pixel_format: PixelFormatV2::Xrgb8888 as u32,
                    stride_bytes: width.saturating_mul(4),
                    raster_w: width,
                    raster_h: height,
                    logical_buffer_w: width,
                    logical_buffer_h: height,
                    geom_x: 0,
                    geom_y: 0,
                    geom_w: width,
                    geom_h: height,
                    opaque_flags: PRESENT_FLAG_OPAQUE,
                    request,
                };
                if live_window::present_v2(b, &desc, &mut self.frame_scratch) == 0 {
                    self.frames_decoded = self.frames_decoded.saturating_add(1);
                    let at = *self
                        .first_picture_ns
                        .get_or_insert_with(crate::cpu::now_nanos);
                    if self.start.mark(Step::Picture, || at) {
                        for line in self.start.lines() {
                            kprintln!("[start] {line}");
                        }
                    }
                }
            }
            AgentFrame::LaunchResult {
                req_id,
                run_id,
                outcome,
            } => {
                let (req_id, run_id) = (*req_id, *run_id);
                let failed = matches!(outcome, LaunchOutcome::Failed { .. });
                if !QUEUE
                    .lock()
                    .launches
                    .record_result(RequestId(req_id), RunId(run_id), failed)
                {
                    return;
                }
                match outcome {
                    LaunchOutcome::Started { pid } => {
                        self.start.mark(Step::Opened, crate::cpu::now_nanos);
                        self.launches_succeeded = self.launches_succeeded.saturating_add(1);
                        kprintln!("[win-agent] launch req={req_id} run={run_id} started pid={pid}");
                    }
                    LaunchOutcome::Adopted { existing_run_id } => {
                        self.launches_succeeded = self.launches_succeeded.saturating_add(1);
                        kprintln!(
                            "[win-agent] launch req={req_id} run={run_id} adopted into run={existing_run_id}"
                        );
                    }
                    LaunchOutcome::Failed { code, message } => {
                        self.launches_failed = self.launches_failed.saturating_add(1);
                        write_launch_error_into(&mut self.last_launch_error, *code, message);
                        kprintln!(
                            "[win-agent] launch req={req_id} run={run_id} failed code={code}: {message}"
                        );
                    }
                }
            }
            AgentFrame::RunExited { run_id, exit_code } => {
                kprintln!("[win-agent] run={run_id} exited code={exit_code}");
            }
            // The agent tells the clock of Windows when it opens a program.
            AgentFrame::Heartbeat { millis } => {
                let millis = *millis;
                self.clock_off_ms = match crate::local_time::guest_ns() / 1_000_000 {
                    0 => None,
                    right => Some(millis as i64 - right as i64),
                };
                let ack = encode_heartbeat_ack_frame(millis);
                let _ = self.tcp.send_urgent(&ack, now_ns);
            }
            AgentFrame::HelloAck { .. }
            | AgentFrame::WinMapped { .. }
            | AgentFrame::WinEvent { .. }
            | AgentFrame::LaunchApp { .. }
            | AgentFrame::HeartbeatAck { .. }
            | AgentFrame::Look { .. } => {}
        }
    }
}
