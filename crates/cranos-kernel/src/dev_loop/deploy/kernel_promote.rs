use alloc::borrow::Cow;
use alloc::string::String;

use cranos_runtime::dev_loop::{DevCaller, DevOp, hex_decode_32};
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use crate::boot_slots;

use super::super::lifecycle::check_policy_or_record_denial;
use super::receipt::{Metadata, commit_failure, commit_success};

fn finish_receipt(caller: DevCaller, res: Result<String, String>) -> Result<String, (u16, String)> {
    match res {
        Ok(resp) => {
            let digest = extract_json_str_cow(&resp, "sha256").and_then(|s| hex_decode_32(&s).ok());
            commit_success(
                Metadata {
                    op: DevOp::KernelPromote,
                    caller,
                    subject: "kernel:stable",
                    input_sha256: digest,
                    artifact_sha256: digest,
                    parent_receipt_id: None,
                },
                resp,
                "promoted verified healthy trial kernel to Stable",
                || Cow::Borrowed("kernel promoted to Stable"),
            )
        }
        Err(err) => commit_failure(
            Metadata {
                op: DevOp::KernelPromote,
                caller,
                subject: "kernel:stable",
                input_sha256: None,
                artifact_sha256: None,
                parent_receipt_id: None,
            },
            err,
        ),
    }
}

pub(in crate::dev_loop) async fn handle_kernel_promote_later(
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
    finish_receipt(caller, res)
}

pub(in crate::dev_loop) fn handle_kernel_promote(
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
    finish_receipt(caller, boot_slots::promote_slot_b())
}
