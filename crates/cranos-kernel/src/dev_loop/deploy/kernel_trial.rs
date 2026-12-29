use alloc::borrow::Cow;
use alloc::string::String;

use cranos_boot_info::digest::sha256;
use cranos_runtime::dev_loop::{DevCaller, DevOp};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::JsonObject;
use cranos_runtime::kernel_tools_devloop_zim_hotpath::write_kernel_trial_detail_into;

use crate::boot_slots;
use crate::build_service;

use super::super::lifecycle::check_policy_or_record_denial;
use super::super::state::DEV_STATE;
use super::super::store::{opt_bool, opt_str, opt_u64_id, opt_u64_range};
use super::receipt::{Metadata, commit_failure, commit_success};

type Outcome = Result<(String, Option<[u8; 32]>, Option<u64>), String>;

struct ParsedRequest {
    tries: u32,
    build_id: Option<u64>,
    artifact: Option<String>,
    require_guest_test: bool,
}

fn finish_receipt(caller: DevCaller, tries: u32, res: Outcome) -> Result<String, (u16, String)> {
    match res {
        Ok((resp, digest, verified_guest)) => {
            let mut detail = String::new();
            write_kernel_trial_detail_into(&mut detail, tries, verified_guest.is_some());
            commit_success(
                Metadata {
                    op: DevOp::KernelTrial,
                    caller,
                    subject: "kernel:slot_b",
                    input_sha256: digest,
                    artifact_sha256: digest,
                    parent_receipt_id: verified_guest,
                },
                resp,
                &detail,
                || Cow::Borrowed("kernel slot_b armed"),
            )
        }
        Err(err) => commit_failure(
            Metadata {
                op: DevOp::KernelTrial,
                caller,
                subject: "kernel:slot_b",
                input_sha256: None,
                artifact_sha256: None,
                parent_receipt_id: None,
            },
            err,
        ),
    }
}

fn parse_request(caller: DevCaller, obj: &JsonObject<'_>) -> Result<ParsedRequest, (u16, String)> {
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
        _ => Ok(ParsedRequest {
            tries,
            build_id,
            artifact,
            require_guest_test,
        }),
    }
}

fn check_guest_verified(digest: [u8; 32], require_guest_test: bool) -> Result<Option<u64>, String> {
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

pub(in crate::dev_loop) async fn handle_kernel_trial_later(
    caller: DevCaller,
    obj: &JsonObject<'_>,
) -> Result<String, (u16, String)> {
    let req = parse_request(caller, obj)?;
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
    finish_receipt(caller, req.tries, res)
}

pub(in crate::dev_loop) fn handle_kernel_trial(
    caller: DevCaller,
    obj: &JsonObject<'_>,
) -> Result<String, (u16, String)> {
    let req = parse_request(caller, obj)?;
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
    finish_receipt(caller, req.tries, res)
}
