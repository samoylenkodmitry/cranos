use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_boot_info::digest::sha256;
use cranos_runtime::builder::{BuildBackend, NativeBuildSpec, NativeLayout};
use cranos_runtime::dev_loop::{DevCaller, DevOp};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::JsonObject;
use cranos_runtime::kernel_driver_build_intents_hotpath::format_unknown_build_id_err;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{join2, join3};
use cranos_runtime::tools_script_mload_hotpath::{
    DevBuildStatusView, write_dev_build_running_json_into, write_dev_build_status_json_into,
    write_dev_build_submit_json_into, write_dev_subject_u64_into,
};

use crate::build_service::{self, LinuxGuestConfig, WorkspaceRequest};
use crate::process;

use super::super::lifecycle::check_policy_or_record_denial;
use super::super::state::{DEV_STATE, DevBuildReport, build_slot};
use super::super::store::{get_job, opt_hash32, opt_str, opt_u64_id};

pub(in crate::dev_loop) fn handle_build_submit(
    caller: DevCaller,
    obj: &JsonObject<'_>,
) -> Result<String, (u16, String)> {
    let snapshot_id = opt_u64_id(obj, "snapshot_id")?;
    let expected_sha = opt_hash32(obj, "source_sha256")?;
    let (snap_id, src_sha, files_owned) = {
        let st = DEV_STATE.lock();
        let found = match (snapshot_id, expected_sha) {
            (Some(id), _) => st.snapshots.get(id),
            (None, Some(h)) => st.snapshots.get_by_sha256(h),
            (None, None) => st.snapshots.latest(),
        };
        let snap = found.ok_or_else(|| {
            (
                404,
                String::from("no matching immutable source snapshot found"),
            )
        })?;
        if let Some(exp) = expected_sha
            && snap.sha256 != exp
        {
            return Err((
                422,
                String::from("declared source_sha256 does not match immutable snapshot digest"),
            ));
        }
        let mut files_owned = Vec::with_capacity(snap.files.len());
        for (k, v) in &snap.files {
            files_owned.push((k.clone(), v.clone()));
        }
        (snap.id, snap.sha256, files_owned)
    };
    let mut subject = String::with_capacity(24);
    write_dev_subject_u64_into(&mut subject, "snap:", snap_id);
    check_policy_or_record_denial(
        caller,
        DevOp::BuildSubmit,
        false,
        &subject,
        Some(src_sha),
        None,
    )?;

    let backend_cow = opt_str(obj, "backend")?;
    let backend = match backend_cow.as_deref() {
        None | Some("native_process") => BuildBackend::NativeProcess,
        Some("linux_guest") => BuildBackend::LinuxGuest,
        Some(other) => {
            return Err((
                400,
                join3(
                    "unsupported build backend '",
                    other,
                    "' (expected 'native_process' or 'linux_guest')",
                ),
            ));
        }
    };
    let layout_cow = opt_str(obj, "layout")?;
    let layout = match layout_cow.as_deref() {
        None | Some("standalone") => NativeLayout::Standalone,
        Some("sandbox") => NativeLayout::Sandbox,
        Some("kernel") => NativeLayout::Kernel,
        Some(other) => {
            return Err((
                400,
                join3(
                    "unsupported build layout '",
                    other,
                    "' (expected 'standalone', 'sandbox', or 'kernel')",
                ),
            ));
        }
    };
    let compiler_build = opt_u64_id(obj, "compiler_build")?;
    let linker_build = opt_u64_id(obj, "linker_build")?;
    let native_spec = NativeBuildSpec {
        layout,
        exec: false,
        frozen: None,
        compiler_build,
        linker_build,
    };
    let kernel_output = opt_str(obj, "kernel_output")?.map(Cow::into_owned);
    let kernel_output = if backend == BuildBackend::NativeProcess {
        native_spec
            .resolve_kernel_output(kernel_output)
            .map_err(|msg| (400, msg))?
    } else {
        kernel_output
    };
    let parent_receipt_id = DEV_STATE
        .lock()
        .ledger
        .receipts()
        .iter()
        .rev()
        .find(|r| r.op == DevOp::SourcePatch && r.ok && r.artifact_sha256 == Some(src_sha))
        .map(|r| r.id);

    // Allocate build_id strictly INSIDE `Slot::start` so a rejected 409 duplicate submit never
    // calls `begin_build()` or invalidates a live build's active generation.
    let build_id = {
        let mut slot = build_slot();
        if slot.busy() {
            return Err((
                409,
                String::from("a dev build.submit job is already running"),
            ));
        }
        let receipt = slot
            .start(|| {
                let build_id = build_service::begin_build();
                (build_id, async move {
                    let mut refs = Vec::with_capacity(files_owned.len());
                    for (k, v) in &files_owned {
                        refs.push((k.as_str(), v.as_slice()));
                    }
                    let req = WorkspaceRequest {
                        backend,
                        files: &refs,
                        surface: None,
                        linux: LinuxGuestConfig::default(),
                        native: native_spec,
                    };
                    match build_service::run_workspace(req).await {
                        Ok(exec) => {
                            let is_kernel = kernel_output.is_some();
                            let publish_res = build_service::publish_build(
                                build_id,
                                exec.backend,
                                exec.out_files,
                                kernel_output.clone(),
                            );
                            let (ok, art_name, art_sha, error) = match publish_res {
                                Err(err) => (false, None, None, Some(String::from(err))),
                                Ok(()) => match build_service::build_output(
                                    Some(build_id),
                                    kernel_output.as_deref(),
                                    is_kernel,
                                ) {
                                    Ok((name, bytes)) if bytes.starts_with(b"\x7fELF") => {
                                        (true, Some(name), Some(sha256(&bytes)), None)
                                    }
                                    Ok(_) => (
                                        false,
                                        None,
                                        None,
                                        Some(String::from(
                                            "build produced no published ELF artifact",
                                        )),
                                    ),
                                    Err(err) => (
                                        false,
                                        None,
                                        None,
                                        Some(join2(
                                            "build produced no published ELF artifact: ",
                                            &err,
                                        )),
                                    ),
                                },
                            };
                            DevBuildReport {
                                build_id,
                                snapshot_id: snap_id,
                                source_sha256: src_sha,
                                backend: exec.backend,
                                caller,
                                parent_receipt_id,
                                ok,
                                artifact_name: art_name,
                                artifact_sha256: art_sha,
                                receipt_id: None,
                                receipt_error: None,
                                metrics: exec.metrics,
                                log: exec.fallback_log,
                                error,
                            }
                        }
                        Err(err) => DevBuildReport {
                            build_id,
                            snapshot_id: snap_id,
                            source_sha256: src_sha,
                            backend,
                            caller,
                            parent_receipt_id,
                            ok: false,
                            artifact_name: None,
                            artifact_sha256: None,
                            receipt_id: None,
                            receipt_error: None,
                            metrics: String::new(),
                            log: String::new(),
                            error: Some(err),
                        },
                    }
                })
            })
            .map_err(|e| (409, String::from(e)))?;
        receipt.id
    };

    {
        let mut st = DEV_STATE.lock();
        st.pending_build = Some((build_id, snap_id, src_sha, backend));
        st.last_build_id = Some(build_id);
    }

    let mut out = String::with_capacity(192);
    write_dev_build_submit_json_into(&mut out, build_id, snap_id, &src_sha, backend.as_str());
    Ok(out)
}

pub(in crate::dev_loop) fn handle_build_status(
    obj: &JsonObject<'_>,
) -> Result<String, (u16, String)> {
    let req_id = if obj.contains_key("build_id") {
        opt_u64_id(obj, "build_id")?
    } else {
        opt_u64_id(obj, "id")?
    };
    let id = match req_id {
        Some(v) => v,
        None => DEV_STATE
            .lock()
            .last_build_id
            .ok_or_else(|| (404, String::from("no build.submit job recorded")))?,
    };
    if build_slot().running_id() == Some(id) {
        let info = DEV_STATE.lock().pending_build;
        let (snap_id, sha_opt, backend) = match info {
            Some((_, sid, sha, b)) => (sid, Some(sha), b.as_str()),
            None => (0, None, "native_process"),
        };
        let mut out = String::with_capacity(224);
        write_dev_build_running_json_into(
            &mut out,
            id,
            snap_id,
            sha_opt.as_ref(),
            backend,
            process::allocated(),
        );
        return Ok(out);
    }
    let st = DEV_STATE.lock();
    let Some(rep) = get_job(&st.builds, id) else {
        return Err((404, format_unknown_build_id_err(id)));
    };
    let mut out = String::with_capacity(
        420 + rep.metrics.len()
            + rep.log.len()
            + rep.artifact_name.as_deref().map_or(0, str::len)
            + rep.error.as_deref().map_or(0, str::len)
            + rep.receipt_error.as_deref().map_or(0, str::len),
    );
    write_dev_build_status_json_into(
        &mut out,
        &DevBuildStatusView {
            ok: rep.ok,
            build_id: rep.build_id,
            snapshot_id: rep.snapshot_id,
            source_sha256: &rep.source_sha256,
            backend: rep.backend.as_str(),
            artifact_name: rep.artifact_name.as_deref(),
            artifact_sha256: rep.artifact_sha256.as_ref(),
            receipt_id: rep.receipt_id,
            receipt_error: rep.receipt_error.as_deref(),
            metrics: &rep.metrics,
            log: &rep.log,
            error: rep.error.as_deref(),
            allocated_bytes: process::allocated(),
        },
    );
    Ok(out)
}
