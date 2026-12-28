use alloc::string::String;

use cranos_runtime::win_lifecycle::{EnvPhase, InputOwner};

use super::host::WinAgentHost;

/// Snapshot of Windows multi-window agent runtime health exposed via `GET /vm/uefi/status`.
#[derive(Clone, Debug, Default)]
pub struct WinAgentTelemetry {
    pub agent_mode: bool,
    pub agent_connected: bool,
    pub agent_phase: String,
    pub input_owner: String,
    pub host_file_grants_enabled: bool,
    pub agent_gen: u64,
    pub session_gen: u64,
    pub mapped_windows: usize,
    pub frames_decoded: u64,
    pub events_sent: u64,
    pub launches_sent: u64,
    pub launches_succeeded: u64,
    pub launches_failed: u64,
    /// The difference between the clock of Windows and the clock of CranOS at the start of a program.
    pub clock_off_ms: Option<i64>,
    pub forced_resets: u64,
    pub concurrent_syn_resets: u64,
    pub last_launch_error: String,
}

impl WinAgentHost {
    /// Captures live status telemetry for `GET /vm/uefi/status`.
    pub fn telemetry(&self) -> WinAgentTelemetry {
        let phase_str = match self.ctrl.phase() {
            EnvPhase::Stopped => "stopped",
            EnvPhase::Booting => "booting",
            EnvPhase::AwaitingSignIn => "awaiting_sign_in",
            EnvPhase::AgentConnectedAwaitingDesktop { .. } => "agent_connected_awaiting_desktop",
            EnvPhase::Ready { .. } => "ready",
            EnvPhase::Locked { .. } => "locked",
            EnvPhase::Degraded { .. } => "degraded",
            EnvPhase::ShuttingDownGraceful => "shutting_down",
        };
        let owner_str = match self.ctrl.input_owner() {
            InputOwner::None => "none",
            InputOwner::MultiWindowAgent(_) => "agent",
            InputOwner::RecoveryDesktop => "recovery_desktop",
        };
        let tcp_stats = self.tcp.stats();
        WinAgentTelemetry {
            agent_mode: self.enabled,
            agent_connected: self.tcp.is_connected() && self.active_agent_gen.is_some(),
            agent_phase: String::from(phase_str),
            input_owner: String::from(owner_str),
            host_file_grants_enabled: self.ctrl.host_file_grants_enabled(),
            agent_gen: self.active_agent_gen.map_or(0, |g| g.0),
            session_gen: self.active_session_gen.map_or(0, |s| s.0),
            mapped_windows: self.local_to_host.len(),
            frames_decoded: self.frames_decoded,
            events_sent: self.events_sent,
            launches_sent: self.launches_sent,
            launches_succeeded: self.launches_succeeded,
            launches_failed: self.launches_failed,
            clock_off_ms: self.clock_off_ms,
            forced_resets: tcp_stats.forced_resets,
            concurrent_syn_resets: tcp_stats.concurrent_syn_resets,
            last_launch_error: self.last_launch_error.clone(),
        }
    }
}
