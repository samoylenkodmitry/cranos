use alloc::borrow::Cow;
use alloc::string::String;

use cranos_boot_info::digest::sha256;
use cranos_runtime::dev_loop::{DevCaller, DevOp, NewReceipt, hex_decode_32};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::JsonObject;
use cranos_runtime::kernel_driver_build_intents_hotpath::format_no_passing_driver_trial_receipt_err;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    write_dev_err_receipt_unpersisted_into, write_dev_side_effect_receipt_err_into,
    write_kernel_trial_detail_into, write_rollback_detail_into,
};
use cranos_runtime::tool_json_hotpath::{extract_json_str_cow, extract_json_u64};

use crate::boot_slots;
use crate::build_service::{self};
use crate::cpu;
use crate::driver_host;

use super::lifecycle::*;
use super::state::*;
use super::store::*;

pub(super) fn handle_driver_trial(
    caller: DevCaller,
    obj: &JsonObject<'_>,
) -> Result<String, (u16, String)> {
    let name_cow = opt_str(obj, "name")?;
    let name = name_cow.as_deref().unwrap_or("driver");
    let revision =
        opt_u64_range(obj, "revision", 1, u64::from(u32::MAX))?.map_or(1u32, |n| n as u32);
    let build_id = opt_u64_id(obj, "build_id")?;
    let artifact = opt_str(obj, "artifact")?;
    let esp_elf = opt_str(obj, "elf")?;
    let declared_src = opt_hash32(obj, "source_sha256")?;
    check_policy_or_record_denial(caller, DevOp::DriverTrial, false, name, declared_src, None)?;
    flush_pending_driver_trial(true)?;

    // Derive authoritative source digest and build parent receipt strictly from the exact
    // `build_id` report + actual ELF artifact digest. An unrelated ESP binary must never acquire
    // the source lineage of a different build.
    let (authoritative_src, parent_receipt_id) = match (build_id, esp_elf.as_deref()) {
        (Some(_), Some(_)) => {
            return Err((
                400,
                String::from("driver.trial cannot specify both 'build_id' and 'elf'"),
            ));
        }
        (None, None) => {
            return Err((
                400,
                String::from("driver.trial requires 'build_id' or 'elf'"),
            ));
        }
        (Some(bid), None) => {
            let (_art_name, bytes) =
                build_service::build_output(Some(bid), artifact.as_deref(), false)
                    .map_err(|e| (422, e))?;
            let actual_elf_sha = sha256(&bytes);
            let maybe_rep = {
                let st = DEV_STATE.lock();
                get_job(&st.builds, bid).map(|rep| {
                    (
                        rep.ok,
                        rep.artifact_sha256,
                        rep.receipt_id,
                        rep.source_sha256,
                    )
                })
            };
            match maybe_rep {
                Some((rep_ok, rep_art_sha, rep_receipt_id, rep_src_sha)) => {
                    if !rep_ok || rep_art_sha != Some(actual_elf_sha) {
                        return Err((
                            422,
                            String::from(
                                "build artifact digest does not match authoritative build report",
                            ),
                        ));
                    }
                    let Some(build_rec_id) = rep_receipt_id else {
                        return Err((
                            422,
                            String::from(
                                "build receipt was not durably committed; refusing unverified lineage",
                            ),
                        ));
                    };
                    if let Some(decl) = declared_src
                        && decl != rep_src_sha
                    {
                        return Err((
                            422,
                            String::from(
                                "declared source_sha256 does not match authoritative build source digest",
                            ),
                        ));
                    }
                    (Some(rep_src_sha), Some(build_rec_id))
                }
                None => {
                    if declared_src.is_some() {
                        return Err((
                            422,
                            String::from(
                                "cannot attach unverified source_sha256 without an authoritative dev build report",
                            ),
                        ));
                    }
                    (None, None)
                }
            }
        }
        (None, Some(_)) => {
            if declared_src.is_some() {
                return Err((
                    422,
                    String::from(
                        "cannot attach source_sha256 to an external ESP binary without matching build_id",
                    ),
                ));
            }
            (None, None)
        }
    };

    let mut body = String::new();
    obj.write_with_source_sha256_into(authoritative_src.as_ref(), &mut body);
    let resp = match driver_host::trial_json(&body) {
        Ok(resp) => resp,
        Err(err) => {
            return match commit_new_receipt(NewReceipt {
                timestamp_ns: cpu::now_nanos(),
                op: DevOp::DriverTrial,
                caller,
                ok: false,
                policy_denied: false,
                subject: name,
                input_sha256: authoritative_src,
                artifact_sha256: None,
                parent_receipt_id,
                detail: &err,
            }) {
                Ok(_) => Err((422, err)),
                Err((503, pe)) => Err((503, pe)),
                Err((_, pe)) => {
                    let mut msg = String::new();
                    write_dev_err_receipt_unpersisted_into(&mut msg, &err, &pe);
                    Err((422, msg))
                }
            };
        }
    };
    if let Some(job_id) = extract_json_u64(&resp, "id") {
        let mut st = DEV_STATE.lock();
        // Starting a new trial supersedes any prior verified trial receipt for this driver name.
        st.verified_trial_receipts
            .retain(|((k_name, _, _, _), _)| k_name != name);
        st.pending_driver_trial = Some(PendingDriverTrialLink {
            job_id,
            name: String::from(name),
            revision,
            caller,
            source_sha256: authoritative_src,
            parent_receipt_id,
            commit_failed_once: false,
        });
    }
    Ok(resp)
}

pub(super) fn fail_driver_install_with_receipt(
    caller: DevCaller,
    name: &str,
    src_sha: Option<[u8; 32]>,
    elf_sha: Option<[u8; 32]>,
    parent_receipt_id: Option<u64>,
    err: String,
) -> Result<String, (u16, String)> {
    match commit_new_receipt(NewReceipt {
        timestamp_ns: cpu::now_nanos(),
        op: DevOp::DriverInstall,
        caller,
        ok: false,
        policy_denied: false,
        subject: name,
        input_sha256: src_sha,
        artifact_sha256: elf_sha,
        parent_receipt_id,
        detail: &err,
    }) {
        Ok(_) => Err((422, err)),
        Err((503, pe)) => Err((503, pe)),
        Err((_, pe)) => {
            let mut msg = String::new();
            write_dev_err_receipt_unpersisted_into(&mut msg, &err, &pe);
            Err((422, msg))
        }
    }
}

pub(super) fn handle_driver_install(
    caller: DevCaller,
    obj: &JsonObject<'_>,
) -> Result<String, (u16, String)> {
    let flush_res = flush_pending_driver_trial(true);
    let name_cow = opt_str(obj, "name")?.ok_or_else(|| {
        (
            400,
            String::from("driver.install requires string field 'name'"),
        )
    })?;
    let name = name_cow.as_ref();
    let rev_check = opt_u64_id(obj, "revision")?;
    let src_check = opt_hash32(obj, "source_sha256")?;
    let elf_check = opt_hash32(obj, "elf_sha256")?;
    let trial_receipt_check = opt_u64_id(obj, "trial_receipt_id")?;
    let test_receipt_check = opt_u64_id(obj, "test_receipt_id")?;
    let require_test_run = opt_bool(obj, "require_test_run")?.unwrap_or(false);

    // Query kernel-authoritative pending trial state so the caller cannot lie about PCI device
    // class or forge a passing trial receipt.
    let pending_info = driver_host::pending_trial_info(name);
    let (is_pci, elf_sha, src_sha) = match pending_info {
        Some((_rev, elf_sha, src_sha, is_pci)) => (is_pci, Some(elf_sha), src_sha),
        None => (false, None, None),
    };
    check_policy_or_record_denial(caller, DevOp::DriverInstall, is_pci, name, src_sha, elf_sha)?;
    // Fail closed if the completed trial receipt still could not be durably committed.
    flush_res?;

    // Tie the install receipt strictly to the exact durable passing trial identity (including
    // revision and digests) rather than scanning older revisions by digest alone, and reject any
    // forged `trial_receipt_id` or missing/forged `test.run` receipt fail-closed.
    let (parent_receipt_id, verified_key) = if let Some((pending_rev, sha, src, _)) = pending_info {
        let trial_rec_id = {
            let st = DEV_STATE.lock();
            find_trial_receipt(&st.verified_trial_receipts, name, pending_rev, sha, src)
        };
        let Some(trial_rec_id) = trial_rec_id else {
            return fail_driver_install_with_receipt(
                caller,
                name,
                src_sha,
                elf_sha,
                None,
                format_no_passing_driver_trial_receipt_err(name, pending_rev),
            );
        };
        if let Some(want_trial_id) = trial_receipt_check
            && want_trial_id != trial_rec_id
        {
            return fail_driver_install_with_receipt(
                caller,
                name,
                src_sha,
                elf_sha,
                Some(trial_rec_id),
                String::from(
                    "declared trial_receipt_id does not match verified kernel driver.trial receipt",
                ),
            );
        }
        if require_test_run || test_receipt_check.is_some() {
            let test_ok = {
                let st = DEV_STATE.lock();
                match test_receipt_check {
                    Some(want_tid) => {
                        st.ledger.passing_test_receipt(want_tid, sha)
                            || st
                                .verified_worker_test_receipts
                                .iter()
                                .any(|(h, rid)| *h == sha && *rid == want_tid)
                    }
                    None => {
                        st.ledger.latest_passing_test(sha).is_some()
                            || st
                                .verified_worker_test_receipts
                                .iter()
                                .any(|(h, _)| *h == sha)
                    }
                }
            };
            if !test_ok {
                let reason = if test_receipt_check.is_some() {
                    "declared test_receipt_id does not match a passing kernel test.run receipt for this driver ELF"
                } else {
                    "driver.install requires a passing kernel test.run receipt for this driver ELF"
                };
                return fail_driver_install_with_receipt(
                    caller,
                    name,
                    src_sha,
                    elf_sha,
                    Some(trial_rec_id),
                    String::from(reason),
                );
            }
        }
        (Some(trial_rec_id), Some((pending_rev, sha, src)))
    } else {
        (None, None)
    };
    match driver_host::install_from_dev_op(name, rev_check, elf_check, src_check) {
        Ok(resp) => {
            if let Some((pending_rev, sha, src)) = verified_key {
                remove_trial_receipt(
                    &mut DEV_STATE.lock().verified_trial_receipts,
                    name,
                    pending_rev,
                    sha,
                    src,
                );
            }
            match commit_new_receipt(NewReceipt {
                timestamp_ns: cpu::now_nanos(),
                op: DevOp::DriverInstall,
                caller,
                ok: true,
                policy_denied: false,
                subject: name,
                input_sha256: src_sha,
                artifact_sha256: elf_sha,
                parent_receipt_id,
                detail: "driver installed persistently from verified trial",
            }) {
                Ok(receipt_id) => Ok(inject_receipt_id_owned(resp, receipt_id)),
                Err((code, err)) => {
                    let action = join3("driver '", name, "' installed");
                    let mut msg = String::new();
                    write_dev_side_effect_receipt_err_into(&mut msg, &action, &err);
                    Err((code, msg))
                }
            }
        }
        Err(err) => {
            fail_driver_install_with_receipt(caller, name, src_sha, elf_sha, parent_receipt_id, err)
        }
    }
}

type KernelTrialOutcome = Result<(String, Option<[u8; 32]>, Option<u64>), String>;

pub(super) fn finish_kernel_trial_receipt(
    caller: DevCaller,
    tries: u32,
    res: KernelTrialOutcome,
) -> Result<String, (u16, String)> {
    match res {
        Ok((resp, digest, verified_guest)) => {
            let mut detail = String::new();
            write_kernel_trial_detail_into(&mut detail, tries, verified_guest.is_some());
            match commit_new_receipt(NewReceipt {
                timestamp_ns: cpu::now_nanos(),
                op: DevOp::KernelTrial,
                caller,
                ok: true,
                policy_denied: false,
                subject: "kernel:slot_b",
                input_sha256: digest,
                artifact_sha256: digest,
                parent_receipt_id: verified_guest,
                detail: &detail,
            }) {
                Ok(receipt_id) => Ok(inject_receipt_id_owned(resp, receipt_id)),
                Err((code, err)) => {
                    let mut msg = String::new();
                    write_dev_side_effect_receipt_err_into(&mut msg, "kernel slot_b armed", &err);
                    Err((code, msg))
                }
            }
        }
        Err(err) => match commit_new_receipt(NewReceipt {
            timestamp_ns: cpu::now_nanos(),
            op: DevOp::KernelTrial,
            caller,
            ok: false,
            policy_denied: false,
            subject: "kernel:slot_b",
            input_sha256: None,
            artifact_sha256: None,
            parent_receipt_id: None,
            detail: &err,
        }) {
            Ok(_) => Err((422, err)),
            Err((503, pe)) => Err((503, pe)),
            Err((_, pe)) => {
                let mut msg = String::new();
                write_dev_err_receipt_unpersisted_into(&mut msg, &err, &pe);
                Err((422, msg))
            }
        },
    }
}

pub(super) struct ParsedKernelTrial {
    tries: u32,
    build_id: Option<u64>,
    artifact: Option<String>,
    require_guest_test: bool,
}

pub(super) fn parse_kernel_trial(
    caller: DevCaller,
    obj: &JsonObject<'_>,
) -> Result<ParsedKernelTrial, (u16, String)> {
    check_policy_or_record_denial(
        caller,
        DevOp::KernelTrial,
        false,
        "kernel:slot_b",
        None,
        None,
    )?;
    let tries = opt_u64_range(obj, "tries", 1, 5)?.map_or(2u32, |n| n as u32);
    let build_id = opt_u64_id(obj, "build_id")?;
    let artifact = opt_str(obj, "artifact")?.map(Cow::into_owned);
    let arm_existing = opt_bool(obj, "arm_existing")?.unwrap_or(false);
    let require_guest_test = opt_bool(obj, "require_guest_test")?.unwrap_or(false);
    match (build_id, arm_existing) {
        (Some(_), true) => Err((
            400,
            String::from("kernel.trial cannot specify both 'build_id' and 'arm_existing': true"),
        )),
        (None, false) => Err((
            400,
            String::from("kernel.trial requires 'build_id' + 'artifact' (or 'arm_existing': true)"),
        )),
        _ => Ok(ParsedKernelTrial {
            tries,
            build_id,
            artifact,
            require_guest_test,
        }),
    }
}

pub(super) fn check_guest_verified(
    digest: [u8; 32],
    require_guest_test: bool,
) -> Result<Option<u64>, String> {
    let verified_guest = DEV_STATE
        .lock()
        .verified_kernel_guest_receipts
        .iter()
        .find(|(k, _)| *k == digest)
        .map(|(_, rid)| *rid);
    if require_guest_test && verified_guest.is_none() {
        Err(String::from(
            "kernel.trial requires a passing kernel_guest test.run receipt for this candidate SHA-256",
        ))
    } else {
        Ok(verified_guest)
    }
}

pub(super) async fn handle_kernel_trial_later(
    caller: DevCaller,
    obj: &JsonObject<'_>,
) -> Result<String, (u16, String)> {
    let req = parse_kernel_trial(caller, obj)?;
    let res = if let Some(bid) = req.build_id {
        let (_name, bytes) = build_service::build_output(Some(bid), req.artifact.as_deref(), true)
            .map_err(|e| (422, e))?;
        let digest = sha256(&bytes);
        match check_guest_verified(digest, req.require_guest_test) {
            Err(err) => Err(err),
            Ok(verified) => boot_slots::stage_and_arm_slot_b_later(bytes, req.tries)
                .await
                .map(|resp| (resp, Some(digest), verified)),
        }
    } else {
        match boot_slots::existing_slot_b_sha256_later().await {
            Err(err) => Err(err),
            Ok(digest) => match check_guest_verified(digest, req.require_guest_test) {
                Err(err) => Err(err),
                Ok(verified) => boot_slots::arm_slot_b_later(req.tries)
                    .await
                    .map(|resp| (resp, Some(digest), verified)),
            },
        }
    };
    finish_kernel_trial_receipt(caller, req.tries, res)
}

pub(super) fn handle_kernel_trial(
    caller: DevCaller,
    obj: &JsonObject<'_>,
) -> Result<String, (u16, String)> {
    let req = parse_kernel_trial(caller, obj)?;
    let res = if let Some(bid) = req.build_id {
        let (_name, bytes) = build_service::build_output(Some(bid), req.artifact.as_deref(), true)
            .map_err(|e| (422, e))?;
        let digest = sha256(&bytes);
        check_guest_verified(digest, req.require_guest_test).and_then(|verified| {
            boot_slots::stage_and_arm_slot_b(&bytes, req.tries)
                .map(|resp| (resp, Some(digest), verified))
        })
    } else {
        boot_slots::existing_slot_b_sha256().and_then(|digest| {
            check_guest_verified(digest, req.require_guest_test).and_then(|verified| {
                boot_slots::arm_slot_b(req.tries).map(|resp| (resp, Some(digest), verified))
            })
        })
    };
    finish_kernel_trial_receipt(caller, req.tries, res)
}

pub(super) fn finish_kernel_promote_receipt(
    caller: DevCaller,
    res: Result<String, String>,
) -> Result<String, (u16, String)> {
    match res {
        Ok(resp) => {
            let digest = extract_json_str_cow(&resp, "sha256").and_then(|s| hex_decode_32(&s).ok());
            match commit_new_receipt(NewReceipt {
                timestamp_ns: cpu::now_nanos(),
                op: DevOp::KernelPromote,
                caller,
                ok: true,
                policy_denied: false,
                subject: "kernel:stable",
                input_sha256: digest,
                artifact_sha256: digest,
                parent_receipt_id: None,
                detail: "promoted verified healthy trial kernel to Stable",
            }) {
                Ok(receipt_id) => Ok(inject_receipt_id_owned(resp, receipt_id)),
                Err((code, err)) => {
                    let mut msg = String::new();
                    write_dev_side_effect_receipt_err_into(
                        &mut msg,
                        "kernel promoted to Stable",
                        &err,
                    );
                    Err((code, msg))
                }
            }
        }
        Err(err) => match commit_new_receipt(NewReceipt {
            timestamp_ns: cpu::now_nanos(),
            op: DevOp::KernelPromote,
            caller,
            ok: false,
            policy_denied: false,
            subject: "kernel:stable",
            input_sha256: None,
            artifact_sha256: None,
            parent_receipt_id: None,
            detail: &err,
        }) {
            Ok(_) => Err((422, err)),
            Err((503, pe)) => Err((503, pe)),
            Err((_, pe)) => {
                let mut msg = String::new();
                write_dev_err_receipt_unpersisted_into(&mut msg, &err, &pe);
                Err((422, msg))
            }
        },
    }
}

pub(super) async fn handle_kernel_promote_later(
    caller: DevCaller,
) -> Result<String, (u16, String)> {
    check_policy_or_record_denial(
        caller,
        DevOp::KernelPromote,
        false,
        "kernel:stable",
        None,
        None,
    )?;
    let res = boot_slots::promote_slot_b_later().await;
    finish_kernel_promote_receipt(caller, res)
}

pub(super) fn handle_kernel_promote(caller: DevCaller) -> Result<String, (u16, String)> {
    check_policy_or_record_denial(
        caller,
        DevOp::KernelPromote,
        false,
        "kernel:stable",
        None,
        None,
    )?;
    finish_kernel_promote_receipt(caller, boot_slots::promote_slot_b())
}

pub(super) async fn handle_rollback_kernel_later(
    caller: DevCaller,
) -> Result<String, (u16, String)> {
    check_policy_or_record_denial(
        caller,
        DevOp::Rollback,
        false,
        "kernel:recovery",
        None,
        None,
    )?;
    let res = boot_slots::clear_slot_b_later().await;
    finish_rollback_receipt(caller, "kernel", "kernel:recovery", None, None, res)
}

pub(super) fn finish_rollback_receipt(
    caller: DevCaller,
    target: &str,
    subject: &str,
    from_sha: Option<[u8; 32]>,
    to_sha: Option<[u8; 32]>,
    res: Result<String, String>,
) -> Result<String, (u16, String)> {
    match res {
        Ok(resp) => {
            let mut detail = String::new();
            write_rollback_detail_into(&mut detail, target);
            match commit_new_receipt(NewReceipt {
                timestamp_ns: cpu::now_nanos(),
                op: DevOp::Rollback,
                caller,
                ok: true,
                policy_denied: false,
                subject,
                input_sha256: from_sha,
                artifact_sha256: to_sha,
                parent_receipt_id: None,
                detail: &detail,
            }) {
                Ok(receipt_id) => Ok(inject_receipt_id_owned(resp, receipt_id)),
                Err((code, err)) => {
                    let mut msg = String::new();
                    write_dev_side_effect_receipt_err_into(&mut msg, &detail, &err);
                    Err((code, msg))
                }
            }
        }
        Err(err) => match commit_new_receipt(NewReceipt {
            timestamp_ns: cpu::now_nanos(),
            op: DevOp::Rollback,
            caller,
            ok: false,
            policy_denied: false,
            subject,
            input_sha256: from_sha,
            artifact_sha256: None,
            parent_receipt_id: None,
            detail: &err,
        }) {
            Ok(_) => Err((422, err)),
            Err((503, pe)) => Err((503, pe)),
            Err((_, pe)) => {
                let mut msg = String::new();
                write_dev_err_receipt_unpersisted_into(&mut msg, &err, &pe);
                Err((422, msg))
            }
        },
    }
}

pub(super) fn handle_driver_rollback(
    caller: DevCaller,
    obj: &JsonObject<'_>,
) -> Result<String, (u16, String)> {
    let driver_name = opt_str(obj, "name")?.ok_or_else(|| {
        (
            400,
            String::from("driver rollback requires string field 'name'"),
        )
    })?;
    let subject = driver_name.as_ref();
    let from_sha = driver_host::installed_driver_sha256(subject);
    check_policy_or_record_denial(caller, DevOp::Rollback, false, subject, from_sha, None)?;
    let res = driver_host::rollback_by_name(subject);
    let to_sha = if res.is_ok() {
        driver_host::installed_driver_sha256(subject)
    } else {
        None
    };
    finish_rollback_receipt(caller, "driver", subject, from_sha, to_sha, res)
}

pub(super) fn handle_rollback(
    caller: DevCaller,
    obj: &JsonObject<'_>,
) -> Result<String, (u16, String)> {
    let target_cow = opt_str(obj, "target")?;
    let target = target_cow.as_deref().unwrap_or("driver");
    match target {
        "driver" => handle_driver_rollback(caller, obj),
        "kernel" => {
            check_policy_or_record_denial(
                caller,
                DevOp::Rollback,
                false,
                "kernel:recovery",
                None,
                None,
            )?;
            let res = boot_slots::clear_slot_b();
            finish_rollback_receipt(caller, "kernel", "kernel:recovery", None, None, res)
        }
        other => Err((
            400,
            join3(
                "unsupported rollback target '",
                other,
                "' (expected 'driver' or 'kernel')",
            ),
        )),
    }
}
