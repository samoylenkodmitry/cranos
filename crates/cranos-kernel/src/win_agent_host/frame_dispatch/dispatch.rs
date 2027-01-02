use cranos_runtime::surface::Binding;
use cranos_runtime::win_agent_proto::AgentFrame;

use crate::kprintln;

use super::super::host::WinAgentHost;
use super::handshake::HelloFrame;
use super::window::WinFramePacket;

impl WinAgentHost {
    pub(in super::super) fn handle_frame(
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
            } => self.handle_hello(
                HelloFrame {
                    proto_ver: *proto_ver,
                    caps: *caps,
                    win_session_id: *win_session_id,
                    user_sid_hash: *user_sid_hash,
                    live_windows,
                    completed_receipts,
                },
                binding,
                now_ns,
            ),
            AgentFrame::SessionState {
                state,
                win_session_id,
                user_sid_hash,
            } => self.handle_session_state(*state, *win_session_id, *user_sid_hash, binding),
            AgentFrame::WinMeta { meta, proof } => {
                self.handle_win_meta(meta, *proof, binding, now_ns);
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
            } => self.handle_win_frame(
                WinFramePacket {
                    local_win_id: *local_win_id,
                    host_token: *host_token,
                    commit_seq: *commit_seq,
                    width: *width,
                    height: *height,
                    encoding: *encoding,
                    request: *request,
                    data,
                },
                binding,
            ),
            AgentFrame::LaunchResult {
                req_id,
                run_id,
                outcome,
            } => self.handle_launch_result(*req_id, *run_id, outcome),
            AgentFrame::RunExited { run_id, exit_code } => {
                kprintln!("[win-agent] run={run_id} exited code={exit_code}");
            }
            AgentFrame::Heartbeat { millis } => self.handle_heartbeat(*millis, now_ns),
            AgentFrame::HelloAck { .. }
            | AgentFrame::WinMapped { .. }
            | AgentFrame::WinEvent { .. }
            | AgentFrame::LaunchApp { .. }
            | AgentFrame::HeartbeatAck { .. }
            | AgentFrame::Look { .. } => {}
        }
    }
}
