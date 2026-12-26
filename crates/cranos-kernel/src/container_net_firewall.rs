#![forbid(unsafe_code)]
//! Kernel diagnostics and deterministic self-test endpoints for CranOS's per-container
//! network firewall, host control-plane shield, RFC1918 LAN guard, and airgap kill-switch.

use alloc::format;
use alloc::string::String;

use crate::sync::SpinMutex;
use cranos_runtime::container_net_firewall::{
    ContainerNetFirewall, FirewallSelftestReport, run_selftest,
};

struct FirewallKernelState {
    firewall: Option<ContainerNetFirewall>,
    last_selftest: Option<FirewallSelftestReport>,
    selftest_runs: u64,
}

impl FirewallKernelState {
    const fn new() -> Self {
        Self {
            firewall: None,
            last_selftest: None,
            selftest_runs: 0,
        }
    }

    fn firewall_mut(&mut self) -> &mut ContainerNetFirewall {
        self.firewall.get_or_insert_with(ContainerNetFirewall::new)
    }
}

static FIREWALL_STATE: SpinMutex<FirewallKernelState> = SpinMutex::new(FirewallKernelState::new());

/// Returns read-only JSON status for the active container network firewall state.
pub fn status_json() -> String {
    let mut st = FIREWALL_STATE.lock();
    let selftest_runs = st.selftest_runs;
    let last_selftest = st.last_selftest.clone();
    st.firewall_mut()
        .status_json(selftest_runs, last_selftest.as_ref())
}

/// Runs the deterministic in-memory container firewall self-test and returns its JSON report.
pub fn selftest_json() -> String {
    let report = run_selftest();
    let body = format!("{}\n", report.to_json_object());
    let mut st = FIREWALL_STATE.lock();
    st.selftest_runs = st.selftest_runs.saturating_add(1);
    st.last_selftest = Some(report);
    body
}
