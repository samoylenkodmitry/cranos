use cranos_runtime::kernel_bridge_winagent_net_hotpath::with_reconnect_proofs_and_receipts;
use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    build_unmap_meta_v2, encode_heartbeat_ack_frame, encode_hello_ack_frame,
    encode_win_mapped_frame,
};
use cranos_runtime::surface::Binding;
use cranos_runtime::win_agent_proto::{
    AGENT_PROTO_VERSION, CAP_FRAME_REQUEST, FIRST_PROOF_HOST_CAPS, GuestSessionState,
};
use cranos_runtime::win_lifecycle::{AgentGen, SessionGen, WindowContinuityProof};

use crate::{kprintln, live_window};

use super::super::host::WinAgentHost;
use super::super::queue::QUEUE;

pub(super) struct HelloFrame<'a> {
    pub(super) proto_ver: u16,
    pub(super) caps: u32,
    pub(super) win_session_id: u32,
    pub(super) user_sid_hash: u64,
    pub(super) live_windows: &'a [(u64, WindowContinuityProof)],
    pub(super) completed_receipts: &'a [u64],
}

impl WinAgentHost {
    pub(super) fn handle_hello(
        &mut self,
        hello: HelloFrame<'_>,
        binding: Option<Binding>,
        now_ns: u64,
    ) {
        let HelloFrame {
            proto_ver,
            caps,
            win_session_id,
            user_sid_hash,
            live_windows,
            completed_receipts,
        } = hello;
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
                |proofs, receipts| self.ctrl.on_agent_reconnected(sgen, agen, proofs, receipts),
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
                    let min_commit_seq =
                        binding.map_or(0, |b| live_window::v2_newest_commit_seq(b, link.host_id));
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

    pub(super) fn handle_session_state(
        &mut self,
        state: GuestSessionState,
        win_session_id: u32,
        user_sid_hash: u64,
        binding: Option<Binding>,
    ) {
        let (Some(sgen), Some(agen)) = (self.active_session_gen, self.active_agent_gen) else {
            return;
        };
        if self.last_win_session != Some((win_session_id, user_sid_hash)) {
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

    // The agent tells the clock of Windows when it opens a program.
    pub(super) fn handle_heartbeat(&mut self, millis: u64, now_ns: u64) {
        self.clock_off_ms = match crate::local_time::guest_ns() / 1_000_000 {
            0 => None,
            right => Some(millis as i64 - right as i64),
        };
        let ack = encode_heartbeat_ack_frame(millis);
        let _ = self.tcp.send_urgent(&ack, now_ns);
    }
}
