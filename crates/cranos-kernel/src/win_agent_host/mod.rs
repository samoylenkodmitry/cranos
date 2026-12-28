//! Host-side bridge for the driverless interactive-user-session Windows 11 multi-window agent
//! (`cranos-win-agent.exe`) over the VM-private loopback TCP endpoint (`10.77.0.1:47701`).
//!
//! Responsibilities:
//! - Owns the per-VM `LocalTcpServer`, `AgentStreamDecoder`, and `WindowsEnvController`.
//! - Never opens a host OS/network listener and keeps host file grants disabled until agent
//!   identity and session handoff are independently verified.
//! - Gates app launches and multi-window input strictly on unlocked matching `DesktopReady`.
//! - Bridges `WinMeta` / `WinFrame` / `WinEvent` directly into CranOS's shared Wire ABI v2
//!   compositor (`live_window::handle_meta_v2_result`, `present_v2`, `poll_event_v2`).
//! - Coordinates explicit `RecoveryDesktop` switching without input duplication or stuck keys.

mod frame_dispatch;
mod host;
mod poll;
mod queue;
mod telemetry;

pub use host::WinAgentHost;
pub use queue::{
    app_label_for_launch, app_labels_for_binding, asked_ns, cancel_launch, clear_global_state,
    drop_waiting, enqueue_app_launch, has_work, is_waited_for, pending_launch_revision,
    pending_launches, recovery_desktop_active, recovery_desktop_binding, recovery_ui_rev,
    set_recovery_desktop, take_launch_failure_notice,
};
pub use telemetry::WinAgentTelemetry;
