use alloc::string::String;

use cranos_runtime::dev_loop::{DevOp, NewReceipt};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    write_dev_build_detail_into, write_dev_test_detail_into, write_driver_trial_rev_detail_into,
};
use cranos_runtime::tools_script_mload_hotpath::write_dev_subject_u64_into;

use crate::cpu;
use crate::driver_host;
use crate::kprintln;

use super::super::state::{DEV_STATE, build_slot, test_slot};
use super::super::store::{
    commit_new_receipt, remove_trial_receipt, upsert_bounded_job, upsert_bounded_receipt,
};

pub(in crate::dev_loop) fn flush_pending_driver_trial(
    force_retry: bool,
) -> Result<(), (u16, String)> {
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
