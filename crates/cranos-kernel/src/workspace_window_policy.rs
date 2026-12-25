#![forbid(unsafe_code)]
//! Kernel diagnostics and deterministic selftest endpoints for CranOS multi-monitor virtual
//! workspace, window tiling/snapping, security z-order, and fullscreen direct-scanout policy.

use alloc::format;
use alloc::string::String;

use crate::sync::SpinMutex;
use cranos_runtime::workspace_window_policy::{
    LogicalRect, MonitorId, MonitorWorkArea, WorkAreaInsets, WorkspaceSelftestReport,
    WorkspaceWindowPolicy, run_selftest,
};

struct WorkspaceKernelState {
    policy: Option<WorkspaceWindowPolicy>,
    last_selftest: Option<WorkspaceSelftestReport>,
    selftest_runs: u64,
}

impl WorkspaceKernelState {
    const fn new() -> Self {
        Self {
            policy: None,
            last_selftest: None,
            selftest_runs: 0,
        }
    }

    fn policy_mut(&mut self) -> &mut WorkspaceWindowPolicy {
        self.policy.get_or_insert_with(|| {
            let mut p = WorkspaceWindowPolicy::new();
            let _ = p.add_or_reconnect_monitor(MonitorWorkArea {
                id: MonitorId(1),
                bounds: LogicalRect::new(0, 0, 1920, 1080),
                scale_pct: 100,
                insets: WorkAreaInsets::default(),
                is_primary: true,
            });
            p
        })
    }
}

static WORKSPACE_STATE: SpinMutex<WorkspaceKernelState> =
    SpinMutex::new(WorkspaceKernelState::new());

/// Returns read-only JSON status for the active multi-monitor workspace and window policy state.
pub fn status_json() -> String {
    let mut st = WORKSPACE_STATE.lock();
    let selftest_runs = st.selftest_runs;
    let last_selftest = st.last_selftest.clone();
    st.policy_mut()
        .status_json(selftest_runs, last_selftest.as_ref())
}

/// Runs the deterministic in-memory workspace/window policy selftest and returns its JSON report.
pub fn selftest_json() -> String {
    let report = run_selftest();
    let body = format!("{}\n", report.to_json_object());
    let mut st = WORKSPACE_STATE.lock();
    st.selftest_runs = st.selftest_runs.saturating_add(1);
    st.last_selftest = Some(report);
    body
}
