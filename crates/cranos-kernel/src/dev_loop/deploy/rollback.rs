use alloc::borrow::Cow;
use alloc::string::String;

use cranos_runtime::dev_loop::{DevCaller, DevOp};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::JsonObject;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;
use cranos_runtime::kernel_tools_devloop_zim_hotpath::write_rollback_detail_into;

use crate::boot_slots;
use crate::driver_host;

use super::super::lifecycle::check_policy_or_record_denial;
use super::super::store::opt_str;
use super::receipt::{Metadata, commit_failure, commit_success};

fn finish_receipt(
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
            commit_success(
                Metadata {
                    op: DevOp::Rollback,
                    caller,
                    subject,
                    input_sha256: from_sha,
                    artifact_sha256: to_sha,
                    parent_receipt_id: None,
                },
                resp,
                &detail,
                || Cow::Borrowed(detail.as_str()),
            )
        }
        Err(err) => commit_failure(
            Metadata {
                op: DevOp::Rollback,
                caller,
                subject,
                input_sha256: from_sha,
                artifact_sha256: None,
                parent_receipt_id: None,
            },
            err,
        ),
    }
}

pub(in crate::dev_loop) async fn handle_rollback_kernel_later(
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
    finish_receipt(caller, "kernel", "kernel:recovery", None, None, res)
}

pub(in crate::dev_loop) fn handle_driver_rollback(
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
    finish_receipt(caller, "driver", subject, from_sha, to_sha, res)
}

pub(in crate::dev_loop) fn handle_rollback(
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
            finish_receipt(caller, "kernel", "kernel:recovery", None, None, res)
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
