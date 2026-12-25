#![forbid(unsafe_code)]
//! Kernel diagnostics and deterministic self-test endpoints for CranOS's bare-metal
//! capability delegation tree, monotonic attenuation, and zero-allocation access broker.

use alloc::format;
use alloc::string::String;

use crate::sync::SpinMutex;
use cranos_runtime::capability_broker::{CapSelftestReport, CapabilityBroker, run_selftest};

struct CapabilityKernelState {
    broker: Option<CapabilityBroker>,
    last_selftest: Option<CapSelftestReport>,
    selftest_runs: u64,
}

impl CapabilityKernelState {
    const fn new() -> Self {
        Self {
            broker: None,
            last_selftest: None,
            selftest_runs: 0,
        }
    }

    fn broker_mut(&mut self) -> &mut CapabilityBroker {
        self.broker.get_or_insert_with(CapabilityBroker::new)
    }
}

static CAPABILITY_STATE: SpinMutex<CapabilityKernelState> =
    SpinMutex::new(CapabilityKernelState::new());

/// Returns read-only JSON status for the bare-metal capability broker state.
pub fn status_json() -> String {
    let mut st = CAPABILITY_STATE.lock();
    let selftest_runs = st.selftest_runs;
    let last_selftest = st.last_selftest.clone();
    st.broker_mut()
        .status_json(selftest_runs, last_selftest.as_ref())
}

/// Runs the deterministic in-memory capability broker self-test and returns its JSON report.
pub fn selftest_json() -> String {
    let report = run_selftest();
    let body = format!("{}\n", report.to_json_object());
    let mut st = CAPABILITY_STATE.lock();
    st.selftest_runs = st.selftest_runs.saturating_add(1);
    st.last_selftest = Some(report);
    body
}
