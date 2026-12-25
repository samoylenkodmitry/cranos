#![forbid(unsafe_code)]
//! Kernel diagnostics and deterministic self-test endpoints for CranOS's local-LLM indirect
//! prompt-injection taint shield, risk-tiered tool approval gate, and undo ledger.

use alloc::format;
use alloc::string::String;

use crate::sync::SpinMutex;
use cranos_runtime::llm_agent_sandbox::{
    AgentSandboxBroker, AgentSandboxPolicy, SandboxSelftestReport, SessionId, run_selftest,
};

struct SandboxKernelState {
    broker: Option<AgentSandboxBroker>,
    last_selftest: Option<SandboxSelftestReport>,
    selftest_runs: u64,
}

impl SandboxKernelState {
    const fn new() -> Self {
        Self {
            broker: None,
            last_selftest: None,
            selftest_runs: 0,
        }
    }

    fn broker_mut(&mut self) -> &mut AgentSandboxBroker {
        self.broker.get_or_insert_with(|| {
            AgentSandboxBroker::new(SessionId(1), AgentSandboxPolicy::default())
                .expect("default local-LLM sandbox policy is valid")
        })
    }
}

static SANDBOX_STATE: SpinMutex<SandboxKernelState> = SpinMutex::new(SandboxKernelState::new());

/// Returns read-only JSON status for the local-LLM tool execution sandbox state.
pub fn status_json() -> String {
    let mut st = SANDBOX_STATE.lock();
    let selftest_runs = st.selftest_runs;
    let last_selftest = st.last_selftest.clone();
    st.broker_mut()
        .status_json(selftest_runs, last_selftest.as_ref())
}

/// Runs the deterministic in-memory local-LLM sandbox self-test and returns its JSON report.
pub fn selftest_json() -> String {
    let report = run_selftest();
    let body = format!("{}\n", report.to_json_object());
    let mut st = SANDBOX_STATE.lock();
    st.selftest_runs = st.selftest_runs.saturating_add(1);
    st.last_selftest = Some(report);
    body
}
