#![forbid(unsafe_code)]
//! Kernel diagnostics and deterministic self-test endpoints for CranOS's bare-metal native
//! service supervisor, parallel startup DAG, heartbeat watchdog, and circuit-breaker policy.

use alloc::string::String;

use crate::sync::SpinMutex;
use cranos_runtime::service_supervisor::{
    ServiceSupervisor, SupervisorSelftestReport, canonical_cranos_services, run_selftest,
};

struct SupervisorKernelState {
    supervisor: Option<ServiceSupervisor>,
    last_selftest: Option<SupervisorSelftestReport>,
    selftest_runs: u64,
}

impl SupervisorKernelState {
    const fn new() -> Self {
        Self {
            supervisor: None,
            last_selftest: None,
            selftest_runs: 0,
        }
    }
}

static SUPERVISOR_STATE: SpinMutex<SupervisorKernelState> =
    SpinMutex::new(SupervisorKernelState::new());

/// Returns read-only JSON status for the bare-metal native service supervisor state.
pub fn status_json() -> String {
    let mut st = SUPERVISOR_STATE.lock();
    let SupervisorKernelState {
        supervisor,
        last_selftest,
        selftest_runs,
    } = &mut *st;
    let supervisor = supervisor.get_or_insert_with(|| {
        ServiceSupervisor::from_specs(&canonical_cranos_services())
            .expect("canonical CranOS service DAG is valid")
    });
    supervisor.status_json(*selftest_runs, last_selftest.as_ref())
}

/// Runs the deterministic in-memory service supervisor self-test and returns its JSON report.
pub fn selftest_json() -> String {
    let report = run_selftest();
    let mut body = report.to_json_object();
    body.push('\n');
    let mut st = SUPERVISOR_STATE.lock();
    st.selftest_runs = st.selftest_runs.saturating_add(1);
    st.last_selftest = Some(report);
    body
}
