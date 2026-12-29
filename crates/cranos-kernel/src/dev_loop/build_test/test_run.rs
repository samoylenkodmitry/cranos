use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_boot_info::digest::sha256;
use cranos_runtime::dev_loop::{DevCaller, DevOp};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::{JsonArrayVisitError, JsonObject};
use cranos_runtime::kernel_driver_build_intents_hotpath::format_worker_exited_err;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    KernelGuestStderrView, write_dev_test_submit_json_into, write_esp_cranos_path_into,
    write_kernel_guest_stderr_into,
};
use cranos_runtime::worker::Workspace;

use crate::build_service;
use crate::fat32;
use crate::worker::{self, HeadlessProcess, WorkerConfig};

use super::super::lifecycle::{check_policy_or_record_denial, test_status_json};
use super::super::state::{DEV_STATE, DevTestReport, NEXT_TEST_ID, test_slot};
use super::super::store::{get_job, opt_hash32, opt_str, opt_u64_id, opt_u64_range};

fn failed_test_report(
    test_id: u64,
    kind: &'static str,
    artifact_sha256: [u8; 32],
    caller: DevCaller,
    parent_receipt_id: Option<u64>,
    err: String,
) -> DevTestReport {
    DevTestReport {
        test_id,
        kind,
        artifact_sha256,
        caller,
        parent_receipt_id,
        ok: false,
        exit_code: -1,
        fault_vector: None,
        receipt_id: None,
        receipt_error: None,
        stdout: String::new(),
        stderr: String::new(),
        error: Some(err),
    }
}

pub(in crate::dev_loop) fn handle_test_run(
    caller: DevCaller,
    obj: &JsonObject<'_>,
) -> Result<String, (u16, String)> {
    // Allow polling an existing test run by strict positive `test_id` without re-launching.
    if let Some(tid) = opt_u64_id(obj, "test_id")? {
        return Ok(test_status_json(tid));
    }
    check_policy_or_record_denial(caller, DevOp::TestRun, false, "test.run", None, None)?;

    let kind_cow = opt_str(obj, "kind")?;
    let kind = match kind_cow.as_deref().unwrap_or("worker") {
        "worker" => "worker",
        "kernel_guest" => "kernel_guest",
        other => {
            return Err((
                400,
                join3(
                    "unsupported test.run kind '",
                    other,
                    "' (expected 'worker' or 'kernel_guest')",
                ),
            ));
        }
    };
    let is_kernel_guest = kind == "kernel_guest";
    if is_kernel_guest && !crate::svm::is_supported() {
        return Err((
            501,
            String::from("disposable candidate-kernel test guest requires AMD SVM"),
        ));
    }

    let build_id = opt_u64_id(obj, "build_id")?;
    let artifact = opt_str(obj, "artifact")?;
    let esp_file = opt_str(obj, "elf")?;
    let expected_sha = opt_hash32(obj, "artifact_sha256")?;
    let max_elf_bytes = if is_kernel_guest {
        cranos_boot_info::slots::MAX_IMAGE
    } else {
        16 * 1024 * 1024
    };
    let (elf, parent_receipt_id) = match (build_id, esp_file.as_deref()) {
        (Some(_), Some(_)) => {
            return Err((
                400,
                String::from("test.run cannot specify both 'build_id' and 'elf'"),
            ));
        }
        (Some(bid), None) => {
            let (_name, bytes) =
                build_service::build_output(Some(bid), artifact.as_deref(), is_kernel_guest)
                    .map_err(|e| (422, e))?;
            let actual_sha = sha256(&bytes);
            let parent = {
                let st = DEV_STATE.lock();
                get_job(&st.builds, bid)
                    .filter(|rep| rep.ok && rep.artifact_sha256 == Some(actual_sha))
                    .and_then(|rep| rep.receipt_id)
            };
            (bytes, parent)
        }
        (None, Some(esp_name)) => {
            if !cranos_runtime::service::valid_filename(esp_name) {
                return Err((400, join3("invalid ESP test ELF name '", esp_name, "'")));
            }
            let mut path = String::new();
            write_esp_cranos_path_into(&mut path, esp_name);
            let bytes =
                fat32::read_complete(&path, max_elf_bytes).map_err(|e| (422, String::from(e)))?;
            (bytes, None)
        }
        (None, None) => {
            return Err((400, String::from("test.run requires 'build_id' or 'elf'")));
        }
    };
    let actual_sha = sha256(&elf);
    if let Some(exp) = expected_sha
        && actual_sha != exp
    {
        return Err((
            422,
            String::from("declared artifact_sha256 does not match test ELF digest"),
        ));
    }
    let timeout_ms = opt_u64_range(obj, "timeout_ms", 100, 30_000)?.unwrap_or(5_000);
    let max_exits = opt_u64_range(obj, "max_exits", 64, 500_000)?.unwrap_or(200_000) as u32;
    if is_kernel_guest {
        cranos_runtime::kernel_guest::plan_candidate_kernel(&elf)
            .map_err(|e| (422, String::from(e)))?;
    }
    let mut args: Vec<String> = Vec::new();
    let had_args = obj
        .visit_string_array("args", |s| args.push(s.into_owned()))
        .map_err(|err| match err {
            JsonArrayVisitError::NotAnArray => {
                (400, String::from("test.run 'args' must be an array"))
            }
            JsonArrayVisitError::NonStringElement => {
                (400, String::from("test.run 'args' entries must be strings"))
            }
        })?;
    if !had_args {
        args.push(String::from("test"));
    }

    let test_id = {
        let mut slot = test_slot();
        if slot.busy() {
            return Err((
                409,
                String::from("a dev test.run worker is already running"),
            ));
        }
        let receipt = slot
            .start(|| {
                let test_id = NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed);
                (test_id, async move {
                    if is_kernel_guest {
                        return match crate::svm::run_candidate_kernel_guest(
                            &elf, timeout_ms, max_exits,
                        )
                        .await
                        {
                            Ok(rep) => {
                                let mut stderr = String::new();
                                write_kernel_guest_stderr_into(
                                    &mut stderr,
                                    &KernelGuestStderrView {
                                        marker_seen: rep.marker_seen,
                                        mem_mib: rep.mem_mib,
                                        total_exits: u64::from(rep.total_exits),
                                        elapsed_ms: rep.elapsed_ms,
                                        guest_rax: rep.guest_rax,
                                        guest_rip: rep.guest_rip,
                                        arena_reclaimed: rep.arena_reclaimed,
                                    },
                                );
                                DevTestReport {
                                    test_id,
                                    kind: "kernel_guest",
                                    artifact_sha256: actual_sha,
                                    caller,
                                    parent_receipt_id,
                                    ok: rep.passed,
                                    exit_code: rep.exit_code as i32,
                                    fault_vector: (!rep.passed
                                        && (rep.exit_code
                                            == cranos_runtime::kernel_guest::VMEXIT_EXCP_DF
                                            || rep.exit_code
                                                == cranos_runtime::kernel_guest::VMEXIT_SHUTDOWN))
                                        .then_some(rep.exit_code),
                                    receipt_id: None,
                                    receipt_error: None,
                                    stdout: rep.serial,
                                    stderr,
                                    error: rep.failure_reason,
                                }
                            }
                            Err(err) => failed_test_report(
                                test_id,
                                "kernel_guest",
                                actual_sha,
                                caller,
                                parent_receipt_id,
                                err,
                            ),
                        };
                    }
                    let cfg = WorkerConfig {
                        args,
                        ..WorkerConfig::default()
                    };
                    match HeadlessProcess::load(&elf, cfg) {
                        Ok(proc) => match worker::run_loaded_worker(proc, Workspace::default())
                            .await
                        {
                            Ok((out, _ws)) => {
                                let ok = out.exit_code == 0 && out.fault_vector.is_none();
                                DevTestReport {
                                    test_id,
                                    kind: "worker",
                                    artifact_sha256: actual_sha,
                                    caller,
                                    parent_receipt_id,
                                    ok,
                                    exit_code: out.exit_code,
                                    fault_vector: out.fault_vector,
                                    receipt_id: None,
                                    receipt_error: None,
                                    stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
                                    stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
                                    error: (!ok).then(|| {
                                        format_worker_exited_err(out.exit_code, out.fault_vector)
                                    }),
                                }
                            }
                            Err(err) => failed_test_report(
                                test_id,
                                "worker",
                                actual_sha,
                                caller,
                                parent_receipt_id,
                                err,
                            ),
                        },
                        Err(err) => failed_test_report(
                            test_id,
                            "worker",
                            actual_sha,
                            caller,
                            parent_receipt_id,
                            err,
                        ),
                    }
                })
            })
            .map_err(|e| (409, String::from(e)))?;
        receipt.id
    };

    {
        let mut st = DEV_STATE.lock();
        st.pending_test = Some((test_id, actual_sha));
        st.last_test_id = Some(test_id);
    }

    let mut out = String::new();
    write_dev_test_submit_json_into(&mut out, kind, test_id, &actual_sha);
    Ok(out)
}
