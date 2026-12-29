use alloc::string::String;

use cranos_boot_info::digest::sha256;
use cranos_runtime::dev_loop::{DevCaller, DevOp};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::JsonObject;
use cranos_runtime::tool_json_hotpath::extract_json_u64;

use crate::build_service;
use crate::driver_host;

use super::super::lifecycle::{check_policy_or_record_denial, flush_pending_driver_trial};
use super::super::state::{DEV_STATE, PendingDriverTrialLink};
use super::super::store::{get_job, opt_hash32, opt_str, opt_u64_id, opt_u64_range};
use super::receipt::{Metadata, commit_failure};

pub(in crate::dev_loop) fn handle_driver_trial(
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
            return commit_failure(
                Metadata {
                    op: DevOp::DriverTrial,
                    caller,
                    subject: name,
                    input_sha256: authoritative_src,
                    artifact_sha256: None,
                    parent_receipt_id,
                },
                err,
            );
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
