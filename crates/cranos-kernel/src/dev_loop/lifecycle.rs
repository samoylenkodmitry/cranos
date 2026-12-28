use super::deploy::{handle_driver_install, handle_driver_rollback, handle_driver_trial};
use alloc::string::String;

use cranos_runtime::builder::BuildBackend;
use cranos_runtime::dev_loop::{DevCaller, DevOp, DevPersistError, NewReceipt, commit_ledger_to};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::{
    DevReceiptsJsonView, DevStatusJsonView, write_dev_cancel_detail_into,
    write_dev_receipts_json_into, write_dev_status_json_into,
};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    format_dev_id_mismatch_err, parse_autonomy_policy_patch_json, parse_dev_cancel_json,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{join2, join3};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    write_dev_build_detail_into, write_dev_cancel_ok_json_into, write_dev_policy_503_err_into,
    write_dev_policy_denial_err_into, write_dev_side_effect_receipt_err_into,
    write_dev_test_detail_into, write_driver_trial_rev_detail_into,
};
use cranos_runtime::tools_script_mload_hotpath::{
    DevTestStatusView, write_dev_cancel_idle_json_into, write_dev_policy_ok_json_into,
    write_dev_subject_u64_into, write_dev_test_running_json_into, write_dev_test_status_json_into,
    write_dev_test_unknown_json_into,
};

use crate::cpu;
use crate::driver_host;
use crate::kprintln;
use crate::process;

use super::state::*;
use super::store::*;

pub(super) fn flush_pending_driver_trial(force_retry: bool) -> Result<(), (u16, String)> {
    let job_id = {
        let st = DEV_STATE.lock();
        st.pending_driver_trial
            .as_ref()
            .filter(|p| force_retry || !p.commit_failed_once)
            .map(|p| p.job_id)
    };
    let Some(job_id) = job_id else {
        return Ok(());
    };
    let Some((passed, elf_sha256, detail)) = driver_host::completed_trial_summary(job_id) else {
        return Ok(());
    };
    let Some(link) = DEV_STATE
        .lock()
        .pending_driver_trial
        .as_ref()
        .filter(|p| p.job_id == job_id && (force_retry || !p.commit_failed_once))
        .cloned()
    else {
        return Ok(());
    };
    let mut rev_detail = String::new();
    write_driver_trial_rev_detail_into(&mut rev_detail, link.revision, &detail);
    match commit_new_receipt(NewReceipt {
        timestamp_ns: cpu::now_nanos(),
        op: DevOp::DriverTrial,
        caller: link.caller,
        ok: passed,
        policy_denied: false,
        subject: &link.name,
        input_sha256: link.source_sha256,
        artifact_sha256: Some(elf_sha256),
        parent_receipt_id: link.parent_receipt_id,
        detail: &rev_detail,
    }) {
        Ok(receipt_id) => {
            let mut st = DEV_STATE.lock();
            if st
                .pending_driver_trial
                .as_ref()
                .is_some_and(|p| p.job_id == link.job_id)
            {
                st.pending_driver_trial = None;
            }
            if passed {
                let key = (link.name, link.revision, elf_sha256, link.source_sha256);
                upsert_bounded_receipt(&mut st.verified_trial_receipts, key, receipt_id);
            } else {
                remove_trial_receipt(
                    &mut st.verified_trial_receipts,
                    &link.name,
                    link.revision,
                    elf_sha256,
                    link.source_sha256,
                );
            }
            Ok(())
        }
        Err((code, err)) => {
            {
                let mut st = DEV_STATE.lock();
                if let Some(p) = st.pending_driver_trial.as_mut()
                    && p.job_id == link.job_id
                {
                    p.commit_failed_once = true;
                }
            }
            kprintln!(
                "[dev] DriverTrial receipt commit failed for job {} (retaining for retry): {err}",
                link.job_id
            );
            Err((code, err))
        }
    }
}

/// Advances pending async `build.submit`, `test.run`, and `driver.trial` receipt tracking without
/// holding `DEV_STATE` across future polls or ESP I/O.
pub fn poll() -> bool {
    let mut busy = false;

    // 1. Poll async native/guest build slot.
    let finished_build = {
        let mut slot = build_slot();
        if slot.busy() {
            slot.tick(cpu::now_nanos);
            if slot.busy() {
                busy = true;
                None
            } else {
                let running_id = DEV_STATE.lock().pending_build.map(|p| p.0);
                running_id.and_then(|id| slot.lookup(id).and_then(|r| r.result()).cloned())
            }
        } else {
            None
        }
    };
    if let Some(mut rep) = finished_build {
        let mut detail = String::new();
        let art_or_err = if rep.ok {
            rep.artifact_name.as_deref().unwrap_or("-")
        } else {
            rep.error.as_deref().unwrap_or("unknown error")
        };
        write_dev_build_detail_into(
            &mut detail,
            rep.build_id,
            rep.ok,
            rep.backend.as_str(),
            art_or_err,
        );
        let mut subject = String::with_capacity(28);
        write_dev_subject_u64_into(&mut subject, "build:", rep.build_id);
        match commit_new_receipt(NewReceipt {
            timestamp_ns: cpu::now_nanos(),
            op: DevOp::BuildSubmit,
            caller: rep.caller,
            ok: rep.ok,
            policy_denied: false,
            subject: &subject,
            input_sha256: Some(rep.source_sha256),
            artifact_sha256: rep.artifact_sha256,
            parent_receipt_id: rep.parent_receipt_id,
            detail: &detail,
        }) {
            Ok(id) => {
                rep.receipt_id = Some(id);
                rep.receipt_error = None;
            }
            Err((_, err)) => {
                rep.receipt_id = None;
                rep.receipt_error = Some(err);
            }
        }
        let mut st = DEV_STATE.lock();
        st.pending_build = None;
        upsert_bounded_job(&mut st.builds, rep.build_id, rep);
    }

    // 2. Poll async isolated headless test worker slot.
    let finished_test = {
        let mut slot = test_slot();
        if slot.busy() {
            slot.tick(cpu::now_nanos);
            if slot.busy() {
                busy = true;
                None
            } else {
                let running_id = DEV_STATE.lock().pending_test.map(|p| p.0);
                running_id.and_then(|id| slot.lookup(id).and_then(|r| r.result()).cloned())
            }
        } else {
            None
        }
    };
    if let Some(mut rep) = finished_test {
        let mut detail = String::new();
        write_dev_test_detail_into(
            &mut detail,
            rep.test_id,
            rep.ok,
            rep.exit_code,
            rep.fault_vector,
            rep.error.as_deref().unwrap_or(""),
        );
        let mut subject = String::with_capacity(28);
        write_dev_subject_u64_into(&mut subject, "test:", rep.test_id);
        match commit_new_receipt(NewReceipt {
            timestamp_ns: cpu::now_nanos(),
            op: DevOp::TestRun,
            caller: rep.caller,
            ok: rep.ok,
            policy_denied: false,
            subject: &subject,
            input_sha256: Some(rep.artifact_sha256),
            artifact_sha256: Some(rep.artifact_sha256),
            parent_receipt_id: rep.parent_receipt_id,
            detail: &detail,
        }) {
            Ok(id) => {
                rep.receipt_id = Some(id);
                rep.receipt_error = None;
            }
            Err((_, err)) => {
                rep.receipt_id = None;
                rep.receipt_error = Some(err);
            }
        }
        let mut st = DEV_STATE.lock();
        st.pending_test = None;
        if rep.kind == "kernel_guest"
            && rep.ok
            && let Some(rid) = rep.receipt_id
        {
            upsert_bounded_receipt(
                &mut st.verified_kernel_guest_receipts,
                rep.artifact_sha256,
                rid,
            );
        } else if rep.kind == "worker"
            && rep.ok
            && let Some(rid) = rep.receipt_id
        {
            upsert_bounded_receipt(
                &mut st.verified_worker_test_receipts,
                rep.artifact_sha256,
                rid,
            );
        }
        upsert_bounded_job(&mut st.tests, rep.test_id, rep);
    }

    // 3. Record chained kernel receipt as soon as a tracked `driver.trial` finishes.
    let _ = flush_pending_driver_trial(false);

    busy
}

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

/// Updates the user-authorized autonomy policy (`POST /dev/policy`, strictly `DevCaller::User`).
pub fn set_policy_user_json(body: &str) -> Result<String, (u16, String)> {
    let patch = parse_autonomy_policy_patch_json(body)?;
    // Stage policy update strictly off-lock on a cloned DevLedger so an unverified policy is
    // never visible in RAM before commit + reconciliation succeeds.
    let _persist = persist_lock();
    let (mut staged, prev_gen, active_bank) = {
        let st = DEV_STATE.lock();
        if let Some(reason) = st.store_unavailable.as_deref() {
            return Err(dev_store_err(reason));
        }
        (st.ledger.clone(), st.ledger.generation(), st.active_bank)
    };
    let updated = staged
        .set_policy(DevCaller::User, patch)
        .map_err(|e| (403, String::from(e)))?;
    let io = Fat32DevStoreIo;
    match commit_ledger_to(&io, &staged, prev_gen, active_bank) {
        Ok((new_bank, new_gen)) => {
            staged.set_generation(new_gen);
            let mut st = DEV_STATE.lock();
            st.ledger = staged;
            st.active_bank = Some(new_bank);
            let mut out = String::with_capacity(264);
            write_dev_policy_ok_json_into(&mut out, updated);
            Ok(out)
        }
        Err(DevPersistError::AbortedClean(err)) => {
            Err((500, join2("failed to persist autonomy policy: ", &err)))
        }
        Err(DevPersistError::Ambiguous(err)) => {
            let ret = join2(
                "autonomy policy commit ambiguous; dev store unavailable: ",
                &err,
            );
            DEV_STATE.lock().store_unavailable = Some(err);
            Err((503, ret))
        }
    }
}

/// Cancels an in-flight `build.submit` or `test.run` job (`POST /dev/cancel`), releasing 100% of
/// worker pages before returning and recording a chained receipt.
pub fn cancel_json(body: &str) -> Result<String, (u16, String)> {
    let mut scratch = String::new();
    let req = parse_dev_cancel_json(body, &mut scratch)?;
    let kind = req.kind;
    let req_id = req.id;
    match kind {
        "build" => {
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
            match commit_res {
                Ok(receipt_id) => {
                    let mut out = String::new();
                    write_dev_cancel_ok_json_into(
                        &mut out,
                        "build",
                        id,
                        receipt_id,
                        process::allocated(),
                    );
                    Ok(out)
                }
                Err((code, err)) => {
                    let mut msg = String::new();
                    write_dev_side_effect_receipt_err_into(&mut msg, &detail, &err);
                    Err((code, msg))
                }
            }
        }
        "test" => {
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
            match commit_res {
                Ok(receipt_id) => {
                    let mut out = String::new();
                    write_dev_cancel_ok_json_into(
                        &mut out,
                        "test",
                        id,
                        receipt_id,
                        process::allocated(),
                    );
                    Ok(out)
                }
                Err((code, err)) => {
                    let mut msg = String::new();
                    write_dev_side_effect_receipt_err_into(&mut msg, &detail, &err);
                    Err((code, msg))
                }
            }
        }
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

pub(crate) fn authorize_llm_driver_action(action: &str, name: Option<&str>) -> Result<(), String> {
    let subject = name.unwrap_or("driver");
    match action {
        "trial" | "fault" => check_policy_or_record_denial(
            DevCaller::Llm,
            DevOp::DriverTrial,
            false,
            subject,
            None,
            None,
        )
        .map_err(|(_, e)| e),
        "install" => {
            let (is_pci, elf_sha, src_sha) = name
                .and_then(driver_host::pending_trial_info)
                .map_or((false, None, None), |(_, elf, src, pci)| {
                    (pci, Some(elf), src)
                });
            check_policy_or_record_denial(
                DevCaller::Llm,
                DevOp::DriverInstall,
                is_pci,
                subject,
                src_sha,
                elf_sha,
            )
            .map_err(|(_, e)| e)
        }
        "uninstall" => {
            let is_pci = name.is_some_and(driver_host::installed_driver_is_pci);
            check_policy_or_record_denial(
                DevCaller::Llm,
                DevOp::DriverInstall,
                is_pci,
                subject,
                None,
                None,
            )
            .map_err(|(_, e)| e)
        }
        "rollback" => check_policy_or_record_denial(
            DevCaller::Llm,
            DevOp::Rollback,
            false,
            subject,
            None,
            None,
        )
        .map_err(|(_, e)| e),
        _ => Ok(()),
    }
}

pub(crate) fn exec_llm_driver_tool(action: &str, json_payload: &str) -> Result<String, String> {
    let obj = parse_dev_op_object(json_payload).map_err(|(_, e)| e)?;
    let res = match action {
        "trial" => handle_driver_trial(DevCaller::Llm, &obj),
        "install" => handle_driver_install(DevCaller::Llm, &obj),
        "rollback" => handle_driver_rollback(DevCaller::Llm, &obj),
        _ => Err((400, String::from("unsupported LLM driver tool action"))),
    };
    res.map_err(|(_, e)| e)
}

pub(crate) fn authorize_llm_boot_slot_action(action: &str) -> Result<(), String> {
    match action {
        "arm_last" => check_policy_or_record_denial(
            DevCaller::Llm,
            DevOp::KernelTrial,
            false,
            "kernel:slot_b",
            None,
            None,
        )
        .map_err(|(_, e)| e),
        "promote" => check_policy_or_record_denial(
            DevCaller::Llm,
            DevOp::KernelPromote,
            false,
            "kernel:stable",
            None,
            None,
        )
        .map_err(|(_, e)| e),
        "clear" => check_policy_or_record_denial(
            DevCaller::Llm,
            DevOp::Rollback,
            false,
            "kernel:recovery",
            None,
            None,
        )
        .map_err(|(_, e)| e),
        _ => Ok(()),
    }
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

pub(super) fn check_policy_or_record_denial(
    caller: DevCaller,
    op: DevOp,
    is_pci_driver: bool,
    subject: &str,
    input_sha256: Option<[u8; 32]>,
    artifact_sha256: Option<[u8; 32]>,
) -> Result<(), (u16, String)> {
    let policy = {
        let st = DEV_STATE.lock();
        if let Some(reason) = st.store_unavailable.as_deref() {
            return Err(dev_store_err(reason));
        }
        st.ledger.policy()
    };
    if let Err(reason) = policy.authorize(caller, op, is_pci_driver) {
        return match commit_new_receipt(NewReceipt {
            timestamp_ns: cpu::now_nanos(),
            op,
            caller,
            ok: false,
            policy_denied: true,
            subject,
            input_sha256,
            artifact_sha256,
            parent_receipt_id: None,
            detail: reason,
        }) {
            Ok(receipt_id) => {
                let mut msg = String::new();
                write_dev_policy_denial_err_into(&mut msg, reason, Some(receipt_id), None);
                Err((403, msg))
            }
            Err((503, err)) => {
                let mut msg = String::new();
                write_dev_policy_503_err_into(&mut msg, reason, &err);
                Err((503, msg))
            }
            Err((_, err)) => {
                let mut msg = String::new();
                write_dev_policy_denial_err_into(&mut msg, reason, None, Some(&err));
                Err((403, msg))
            }
        };
    }
    Ok(())
}
