#![forbid(unsafe_code)]
//! Track F Level 4 (`#173`): kernel diagnostics and selftest endpoints for independent Stage-0
//! seed auditing and Wheeler's Diverse Double-Compilation (DDC) verification.

use alloc::format;
use alloc::string::String;

use crate::sync::SpinMutex;
use cranos_runtime::ddc_bootstrap::{DdcCertificateLedger, DdcSelftestReport, run_selftest};

struct DdcBootstrapState {
    ledger: DdcCertificateLedger,
    last_selftest: Option<DdcSelftestReport>,
    selftest_runs: u64,
}

impl DdcBootstrapState {
    const fn new() -> Self {
        Self {
            ledger: DdcCertificateLedger::new(),
            last_selftest: None,
            selftest_runs: 0,
        }
    }
}

static DDC_STATE: SpinMutex<DdcBootstrapState> = SpinMutex::new(DdcBootstrapState::new());

/// Returns read-only JSON status for the `CRNDDC01` DDC proof certificate ledger and last selftest.
pub fn status_json() -> String {
    let st = DDC_STATE.lock();
    st.ledger
        .status_json(st.selftest_runs, st.last_selftest.as_ref())
}

/// Runs the deterministic in-memory Stage-0 seed, Wheeler DDC, Trusting-Trust trojan detection,
/// bootstrap chain, and `CRNDDC01` CRC32 selftest, updating live kernel status.
pub fn selftest_json() -> String {
    let report = run_selftest();
    let body = format!("{}\n", report.to_json_object());
    let mut st = DDC_STATE.lock();
    st.selftest_runs = st.selftest_runs.saturating_add(1);
    st.last_selftest = Some(report);
    body
}
