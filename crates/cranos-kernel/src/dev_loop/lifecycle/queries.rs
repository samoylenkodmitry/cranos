use alloc::string::String;

use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::{
    DevReceiptsJsonView, DevStatusJsonView, write_dev_receipts_json_into,
    write_dev_status_json_into,
};
use cranos_runtime::tools_script_mload_hotpath::{
    DevTestStatusView, write_dev_test_running_json_into, write_dev_test_status_json_into,
    write_dev_test_unknown_json_into,
};

use crate::process;

use super::super::state::{DEV_STATE, build_slot, test_slot};
use super::super::store::get_job;
use super::polling::flush_pending_driver_trial;

/// Formats status, chain validity, policy, and active job state as JSON (`GET /dev/status`).
pub fn status_json() -> String {
    let _ = flush_pending_driver_trial(true);
    let build_busy = build_slot().busy();
    let test_busy = test_slot().busy();
    let st = DEV_STATE.lock();
    let chain_valid = st.ledger.verify_chain().is_ok();
    let head = st.ledger.chain_head_hash();
    let mut out = String::with_capacity(640);
    write_dev_status_json_into(
        &mut out,
        &DevStatusJsonView {
            store_error: st.store_unavailable.as_deref(),
            chain_valid,
            chain_head_hash: &head,
            chain_anchor_id: st.ledger.chain_anchor_id(),
            generation: st.ledger.generation(),
            active_bank: st.active_bank,
            receipts_count: st.ledger.receipts().len(),
            snapshots_count: st.snapshots.len(),
            build_busy,
            test_busy,
            allocated_bytes: process::allocated(),
            policy: st.ledger.policy(),
        },
    );
    out
}

/// Formats the full hash-chained receipt ledger (`GET /dev/receipts`).
pub fn receipts_json() -> String {
    let _ = flush_pending_driver_trial(true);
    let st = DEV_STATE.lock();
    let chain_valid = st.ledger.verify_chain().is_ok();
    let head = st.ledger.chain_head_hash();
    let anchor = st.ledger.chain_anchor_hash();
    let receipts = st.ledger.receipts();
    let mut out = String::with_capacity(256 + receipts.len() * 512);
    write_dev_receipts_json_into(
        &mut out,
        &DevReceiptsJsonView {
            chain_valid,
            chain_anchor_id: st.ledger.chain_anchor_id(),
            chain_anchor_hash: &anchor,
            chain_head_hash: &head,
            generation: st.ledger.generation(),
            receipts,
        },
    );
    out
}

/// Returns status for a `test.run` job (`GET /dev/test?id=N`).
pub fn test_status_json(id: u64) -> String {
    let running = test_slot().running_id() == Some(id);
    if running {
        let mut out = String::with_capacity(80);
        write_dev_test_running_json_into(&mut out, id, process::allocated());
        return out;
    }
    let st = DEV_STATE.lock();
    let Some(rep) = get_job(&st.tests, id) else {
        let mut out = String::with_capacity(64);
        write_dev_test_unknown_json_into(&mut out, id);
        return out;
    };
    let mut out = String::with_capacity(
        320 + rep.stdout.len()
            + rep.stderr.len()
            + rep.error.as_deref().map_or(0, str::len)
            + rep.receipt_error.as_deref().map_or(0, str::len),
    );
    write_dev_test_status_json_into(
        &mut out,
        &DevTestStatusView {
            ok: rep.ok,
            test_id: rep.test_id,
            kind: rep.kind,
            exit_code: rep.exit_code,
            fault_vector: rep.fault_vector,
            artifact_sha256: &rep.artifact_sha256,
            receipt_id: rep.receipt_id,
            receipt_error: rep.receipt_error.as_deref(),
            stdout: &rep.stdout,
            stderr: &rep.stderr,
            error: rep.error.as_deref(),
            allocated_bytes: process::allocated(),
        },
    );
    out
}
