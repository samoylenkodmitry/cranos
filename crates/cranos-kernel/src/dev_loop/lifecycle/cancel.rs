use alloc::string::String;

use cranos_runtime::builder::BuildBackend;
use cranos_runtime::dev_loop::{DevCaller, DevOp, NewReceipt};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::write_dev_cancel_detail_into;
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    format_dev_id_mismatch_err, parse_dev_cancel_json,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    write_dev_cancel_ok_json_into, write_dev_side_effect_receipt_err_into,
};
use cranos_runtime::tools_script_mload_hotpath::{
    write_dev_cancel_idle_json_into, write_dev_subject_u64_into,
};

use crate::cpu;
use crate::process;

use super::super::state::{DEV_STATE, DevBuildReport, DevTestReport, build_slot, test_slot};
use super::super::store::{commit_new_receipt, upsert_bounded_job};

fn finish_cancel_reply(
    kind: &str,
    id: u64,
    detail: &str,
    commit_res: Result<u64, (u16, String)>,
) -> Result<String, (u16, String)> {
    match commit_res {
        Ok(receipt_id) => {
            let mut out = String::new();
            write_dev_cancel_ok_json_into(&mut out, kind, id, receipt_id, process::allocated());
            Ok(out)
        }
        Err((code, err)) => {
            let mut msg = String::new();
            write_dev_side_effect_receipt_err_into(&mut msg, detail, &err);
            Err((code, msg))
        }
    }
}

fn cancel_build(req_id: Option<u64>) -> Result<String, (u16, String)> {
    let (id, snap_id, src_sha, backend) = {
        let mut slot = build_slot();
        let Some(running_id) = slot.running_id() else {
            let mut out = String::with_capacity(80);
            write_dev_cancel_idle_json_into(&mut out, "build", process::allocated());
            return Ok(out);
        };
        if req_id.is_some_and(|want| want != running_id) {
            return Err((404, format_dev_id_mismatch_err("build", running_id)));
        }
        let info = DEV_STATE.lock().pending_build;
        let (sid, sha, bk) = info
            .map_or((0, [0; 32], BuildBackend::NativeProcess), |(_, s, h, b)| {
                (s, h, b)
            });
        let cancelled = slot.cancel(running_id, || DevBuildReport {
            build_id: running_id,
            snapshot_id: sid,
            source_sha256: sha,
            backend: bk,
            caller: DevCaller::User,
            parent_receipt_id: None,
            ok: false,
            artifact_name: None,
            artifact_sha256: None,
            receipt_id: None,
            receipt_error: None,
            metrics: String::new(),
            log: String::new(),
            error: Some(String::from("build cancelled")),
        });
        if !cancelled {
            let mut out = String::with_capacity(80);
            write_dev_cancel_idle_json_into(&mut out, "build", process::allocated());
            return Ok(out);
        }
        (running_id, sid, sha, bk)
    };
    let mut subj = String::with_capacity(28);
    write_dev_subject_u64_into(&mut subj, "build:", id);
    let mut detail = String::with_capacity(32);
    write_dev_cancel_detail_into(&mut detail, "build", id);
    let commit_res = commit_new_receipt(NewReceipt {
        timestamp_ns: cpu::now_nanos(),
        op: DevOp::BuildSubmit,
        caller: DevCaller::User,
        ok: false,
        policy_denied: false,
        subject: &subj,
        input_sha256: Some(src_sha),
        artifact_sha256: None,
        parent_receipt_id: None,
        detail: &detail,
    });
    let (receipt_id, receipt_error) = match &commit_res {
        Ok(rid) => (Some(*rid), None),
        Err((_, e)) => (None, Some(e.clone())),
    };
    let mut st = DEV_STATE.lock();
    st.pending_build = None;
    upsert_bounded_job(
        &mut st.builds,
        id,
        DevBuildReport {
            build_id: id,
            snapshot_id: snap_id,
            source_sha256: src_sha,
            backend,
            caller: DevCaller::User,
            parent_receipt_id: None,
            ok: false,
            artifact_name: None,
            artifact_sha256: None,
            receipt_id,
            receipt_error,
            metrics: String::new(),
            log: String::new(),
            error: Some(String::from("build cancelled")),
        },
    );
    drop(st);
    finish_cancel_reply("build", id, &detail, commit_res)
}

fn cancel_test(req_id: Option<u64>) -> Result<String, (u16, String)> {
    let (id, art_sha) = {
        let mut slot = test_slot();
        let Some(running_id) = slot.running_id() else {
            let mut out = String::with_capacity(80);
            write_dev_cancel_idle_json_into(&mut out, "test", process::allocated());
            return Ok(out);
        };
        if req_id.is_some_and(|want| want != running_id) {
            return Err((404, format_dev_id_mismatch_err("test", running_id)));
        }
        let sha = DEV_STATE.lock().pending_test.map_or([0; 32], |(_, h)| h);
        let cancelled = slot.cancel(running_id, || DevTestReport {
            test_id: running_id,
            kind: "worker",
            artifact_sha256: sha,
            caller: DevCaller::User,
            parent_receipt_id: None,
            ok: false,
            exit_code: -1,
            fault_vector: None,
            receipt_id: None,
            receipt_error: None,
            stdout: String::new(),
            stderr: String::new(),
            error: Some(String::from("test cancelled")),
        });
        if !cancelled {
            let mut out = String::with_capacity(80);
            write_dev_cancel_idle_json_into(&mut out, "test", process::allocated());
            return Ok(out);
        }
        (running_id, sha)
    };
    let mut subj = String::with_capacity(28);
    write_dev_subject_u64_into(&mut subj, "test:", id);
    let mut detail = String::with_capacity(32);
    write_dev_cancel_detail_into(&mut detail, "test", id);
    let commit_res = commit_new_receipt(NewReceipt {
        timestamp_ns: cpu::now_nanos(),
        op: DevOp::TestRun,
        caller: DevCaller::User,
        ok: false,
        policy_denied: false,
        subject: &subj,
        input_sha256: Some(art_sha),
        artifact_sha256: Some(art_sha),
        parent_receipt_id: None,
        detail: &detail,
    });
    let (receipt_id, receipt_error) = match &commit_res {
        Ok(rid) => (Some(*rid), None),
        Err((_, e)) => (None, Some(e.clone())),
    };
    let mut st = DEV_STATE.lock();
    st.pending_test = None;
    upsert_bounded_job(
        &mut st.tests,
        id,
        DevTestReport {
            test_id: id,
            kind: "worker",
            artifact_sha256: art_sha,
            caller: DevCaller::User,
            parent_receipt_id: None,
            ok: false,
            exit_code: -1,
            fault_vector: None,
            receipt_id,
            receipt_error,
            stdout: String::new(),
            stderr: String::new(),
            error: Some(String::from("test cancelled")),
        },
    );
    drop(st);
    finish_cancel_reply("test", id, &detail, commit_res)
}

/// Cancels an in-flight `build.submit` or `test.run` job (`POST /dev/cancel`), releasing 100% of
/// worker pages before returning and recording a chained receipt.
pub fn cancel_json(body: &str) -> Result<String, (u16, String)> {
    let mut scratch = String::new();
    let req = parse_dev_cancel_json(body, &mut scratch)?;
    match req.kind {
        "build" => cancel_build(req.id),
        "test" => cancel_test(req.id),
        other => Err((
            400,
            join3(
                "unsupported cancel kind '",
                other,
                "' (expected 'build' or 'test')",
            ),
        )),
    }
}
