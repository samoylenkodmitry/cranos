use alloc::borrow::Cow;
use alloc::string::String;

use cranos_runtime::dev_loop::{DevCaller, DevOp};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::JsonObject;
use cranos_runtime::kernel_driver_build_intents_hotpath::format_no_passing_driver_trial_receipt_err;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;

use crate::driver_host;

use super::super::lifecycle::{check_policy_or_record_denial, flush_pending_driver_trial};
use super::super::state::DEV_STATE;
use super::super::store::{
    find_trial_receipt, opt_bool, opt_hash32, opt_str, opt_u64_id, remove_trial_receipt,
};
use super::receipt::{Metadata, commit_failure, commit_success};

fn fail_install(
    caller: DevCaller,
    name: &str,
    src_sha: Option<[u8; 32]>,
    elf_sha: Option<[u8; 32]>,
    parent_receipt_id: Option<u64>,
    err: String,
) -> Result<String, (u16, String)> {
    commit_failure(
        Metadata {
            op: DevOp::DriverInstall,
            caller,
            subject: name,
            input_sha256: src_sha,
            artifact_sha256: elf_sha,
            parent_receipt_id,
        },
        err,
    )
}

pub(in crate::dev_loop) fn handle_driver_install(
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
            return fail_install(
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
            return fail_install(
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
                return fail_install(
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
            commit_success(
                Metadata {
                    op: DevOp::DriverInstall,
                    caller,
                    subject: name,
                    input_sha256: src_sha,
                    artifact_sha256: elf_sha,
                    parent_receipt_id,
                },
                resp,
                "driver installed persistently from verified trial",
                || Cow::Owned(join3("driver '", name, "' installed")),
            )
        }
        Err(err) => fail_install(caller, name, src_sha, elf_sha, parent_receipt_id, err),
    }
}
