use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_boot_info::digest::sha256;
use cranos_runtime::builder::{BuildBackend, NativeBuildSpec, NativeLayout};
use cranos_runtime::dev_loop::{DevCaller, DevOp, NewReceipt};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::{
    DevDocHitView, DevHardwareInspectHeader, DevMediatedUsbView, DevPciDeviceView,
    DevSnapshotHitView, DevUsbDeviceView, JsonArrayVisitError, JsonObject, JsonPatchFilesError,
    write_dev_hardware_inspect_json_into, write_dev_source_patch_json_into,
    write_dev_source_search_json_into,
};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    format_unknown_build_id_err, format_worker_exited_err,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{join2, join3};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    KernelGuestStderrView, write_dev_test_submit_json_into, write_esp_cranos_path_into,
    write_kernel_guest_stderr_into,
};
use cranos_runtime::tools_script_mload_hotpath::{
    DevBuildStatusView, write_dev_build_running_json_into, write_dev_build_status_json_into,
    write_dev_build_submit_json_into, write_dev_subject_u64_into,
    write_hardware_inspect_detail_into, write_source_patch_detail_into,
    write_source_search_detail_into,
};
use cranos_runtime::worker::Workspace;

use crate::boot_slots;
use crate::build_service::{self, LinuxGuestConfig, WorkspaceRequest};
use crate::cpu;
use crate::driver_host;
use crate::fat32;
use crate::pci;
use crate::process;
use crate::worker::{self, HeadlessProcess, WorkerConfig};
use crate::xhci;
use crate::zim;

use super::lifecycle::*;
use super::state::*;
use super::store::*;

pub(super) fn handle_hardware_inspect(caller: DevCaller) -> Result<String, (u16, String)> {
    let pci_list = pci::devices();
    let usb_list = xhci::list_devices();
    let generic_list = xhci::generic_usb_devices();
    let iommu_hw = driver_host::iommu_hw_present();
    let iommu_iso = driver_host::iommu_pci_isolatable();
    let active_slot = boot_slots::active_slot_label();
    let mut detail = String::with_capacity(80 + active_slot.len());
    write_hardware_inspect_detail_into(
        &mut detail,
        pci_list.len(),
        usb_list.len(),
        generic_list.len(),
        iommu_iso,
        active_slot,
    );
    let receipt_id = commit_new_receipt(NewReceipt {
        timestamp_ns: cpu::now_nanos(),
        op: DevOp::HardwareInspect,
        caller,
        ok: true,
        policy_denied: false,
        subject: "hardware",
        input_sha256: None,
        artifact_sha256: None,
        parent_receipt_id: None,
        detail: &detail,
    })?;
    let mut out = String::new();
    write_dev_hardware_inspect_json_into(
        &mut out,
        &DevHardwareInspectHeader {
            receipt_id,
            iommu_hw_present: iommu_hw,
            iommu_pci_isolatable: iommu_iso,
            active_boot_slot: active_slot,
        },
        pci_list.iter().map(|d| DevPciDeviceView {
            bus: d.bus,
            dev: d.dev,
            func: d.func,
            vendor: d.vendor,
            device: d.device,
            class: d.class,
            subclass: d.subclass,
            prog_if: d.prog_if,
            class_name: d.class_name(),
        }),
        usb_list.iter().map(|u| DevUsbDeviceView {
            vendor: u.vendor,
            product: u.product,
            port: u.port,
            speed: u.speed,
            dev_class: u.dev_class,
            dev_subclass: u.dev_subclass,
            dev_proto: u.dev_proto,
        }),
        generic_list.iter().map(|g| DevMediatedUsbView {
            instance_id: g.instance_id,
            vendor_id: g.vendor_id,
            product_id: g.product_id,
            interface: g.interface,
            class: g.class,
            subclass: g.subclass,
            protocol: g.protocol,
        }),
    );
    Ok(out)
}

pub(super) fn handle_source_search(
    caller: DevCaller,
    obj: &JsonObject<'_>,
) -> Result<String, (u16, String)> {
    ensure_store_available()?;
    let query_cow = opt_str(obj, "query")?;
    let query = query_cow
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            (
                400,
                String::from("source.search requires non-empty 'query'"),
            )
        })?;
    let snapshot_id = opt_u64_id(obj, "snapshot_id")?;
    let limit = opt_u64_range(obj, "limit", 1, 25)?.map_or(10usize, |n| n as usize);

    let snap_hits = DEV_STATE.lock().snapshots.search(query, snapshot_id, limit);
    let zim_hits = if zim::archive_count() > 0 {
        zim::search(query, None, None, limit)
            .map(|(hits, _, _)| hits)
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let mut detail = String::with_capacity(48 + query.len());
    write_source_search_detail_into(&mut detail, query, snap_hits.len(), zim_hits.len());
    let receipt_id = commit_new_receipt(NewReceipt {
        timestamp_ns: cpu::now_nanos(),
        op: DevOp::SourceSearch,
        caller,
        ok: true,
        policy_denied: false,
        subject: query,
        input_sha256: None,
        artifact_sha256: None,
        parent_receipt_id: None,
        detail: &detail,
    })?;
    let mut out = String::new();
    write_dev_source_search_json_into(
        &mut out,
        receipt_id,
        query,
        snap_hits.iter().map(|h| DevSnapshotHitView {
            snapshot_id: h.snapshot_id,
            path: &h.path,
            line: h.line,
            excerpt: &h.excerpt,
        }),
        zim_hits.iter().map(|h| DevDocHitView {
            archive: &h.archive,
            title: &h.title,
            path: &h.path,
        }),
    );
    Ok(out)
}

pub(super) fn handle_source_patch(
    caller: DevCaller,
    obj: &JsonObject<'_>,
) -> Result<String, (u16, String)> {
    check_policy_or_record_denial(
        caller,
        DevOp::SourcePatch,
        false,
        "source.patch",
        None,
        None,
    )?;
    let parent_id = opt_u64_id(obj, "parent_id")?;
    let mut patches: Vec<(Cow<'_, str>, Option<Cow<'_, str>>)> = Vec::new();
    obj.visit_patch_files_object("files", |path, text| {
        patches.push((path, text));
    })
    .map_err(|err| match err {
        JsonPatchFilesError::NotAnObject => (
            400,
            String::from(
                "source.patch requires object field 'files' mapping paths to UTF-8 strings or null",
            ),
        ),
        JsonPatchFilesError::InvalidValue { key } => (
            400,
            join3(
                "source.patch file '",
                &key,
                "' value must be a string or null",
            ),
        ),
    })?;
    let mut borrowed = Vec::with_capacity(patches.len());
    for (p, t) in &patches {
        borrowed.push((p.as_ref(), t.as_deref().map(str::as_bytes)));
    }
    // Stage snapshot off-lock on a clone and publish it ONLY after durable receipt commit succeeds.
    let mut staged_snapshots = DEV_STATE.lock().snapshots.clone();
    let (snap_id, _snap_sha) = staged_snapshots
        .create_snapshot_borrowed_id(parent_id, &borrowed)
        .map_err(|e| (422, e))?;
    let snap = staged_snapshots.get(snap_id).expect("created snapshot");
    let mut detail = String::with_capacity(40);
    write_source_patch_detail_into(&mut detail, snap.id, snap.files.len());
    let mut subject = String::with_capacity(24);
    write_dev_subject_u64_into(&mut subject, "snap:", snap.id);
    let receipt_id = commit_new_receipt(NewReceipt {
        timestamp_ns: cpu::now_nanos(),
        op: DevOp::SourcePatch,
        caller,
        ok: true,
        policy_denied: false,
        subject: &subject,
        input_sha256: None,
        artifact_sha256: Some(snap.sha256),
        parent_receipt_id: None,
        detail: &detail,
    })?;
    let mut out = String::with_capacity(192);
    write_dev_source_patch_json_into(
        &mut out,
        receipt_id,
        snap.id,
        snap.parent_id,
        &snap.sha256,
        snap.files.keys().map(String::as_str),
    );
    DEV_STATE.lock().snapshots = staged_snapshots;
    Ok(out)
}

pub(super) fn handle_build_submit(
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

pub(super) fn handle_build_status(obj: &JsonObject<'_>) -> Result<String, (u16, String)> {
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

pub(super) fn handle_test_run(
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
                            Err(err) => DevTestReport {
                                test_id,
                                kind: "kernel_guest",
                                artifact_sha256: actual_sha,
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
                            },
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
                            Err(err) => DevTestReport {
                                test_id,
                                kind: "worker",
                                artifact_sha256: actual_sha,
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
                            },
                        },
                        Err(err) => DevTestReport {
                            test_id,
                            kind: "worker",
                            artifact_sha256: actual_sha,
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
                        },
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
