use alloc::{collections::VecDeque, string::String, vec, vec::Vec};
use core::sync::atomic::Ordering;

use cranos_boot_info::digest::sha256;
use cranos_runtime::driver_sdk::{
    DeviceMatch, DriverLaunchMode, DriverManifest, MAX_RECEIPT_DETAIL_BYTES, SimDevice,
    SimFaultMode, driver_elf_filename_buf, restore_registry_from, truncate_utf8_bytes,
};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    FaultRoundFailure, encode_hex32_lower_stack, format_boot_probe_fail_detail,
    format_fault_round_failure, format_fault_rounds_exceeded_err, format_path_status_err,
    format_prefixed_debug, format_trial_rev_mismatch_err, format_u32_dec, format_u32_range_err,
    parse_driver_trial_request, write_driver_trial_queued_json_from_sha_into,
};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::driver_boot_probe_passed;
use cranos_runtime::kernel_pass3_drv_script_tools_cfg_hotpath::truncate_utf8_prefix;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{join2, join3};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    format_fault_recovery_pass_detail, format_sanitized_log_line, parse_driver_fault_request,
    parse_driver_install_request, parse_named_driver_request,
};
use cranos_runtime::ui_apps_drvhost_hotpath::{
    DriverTrialDetailView, write_driver_cancel_json_into, write_driver_elf_path_from_sha_into,
    write_driver_esp_path_into, write_driver_fault_json_into, write_driver_install_json_into,
    write_driver_rollback_json_into, write_driver_trial_detail_into,
    write_driver_uninstall_json_into,
};
use cranos_runtime::worker::WORKER_IMAGE_LIMIT;

use crate::process::{self};
use crate::worker::DriverRunOutcome;
use crate::{build_service, cpu, fat32, kprintln};

use super::pci_binding::*;
use super::state::*;

/// Restores the persistent two-bank driver registry on boot and queues driver identities for lazy
/// post-frame launch (one-shot verification probes for `OneShot` manifests, persistent Ring-3
/// service daemons for `Service` manifests) without loading driver ELFs before the first frame.
pub fn restore() {
    let io = Fat32DriverStoreIo;
    let restored = restore_registry_from(&io);
    for warn in &restored.warnings {
        kprintln!("[driver] Store warning: {warn}");
    }
    let mut probe_targets: VecDeque<BootProbeTarget> = VecDeque::new();
    let mut service_targets: Vec<(String, u32, [u8; 32])> = Vec::new();
    for (cur, _) in restored.registry.iter_installed() {
        match cur.launch_mode {
            DriverLaunchMode::OneShot => probe_targets.push_back(BootProbeTarget {
                name: cur.name.clone(),
                revision: cur.revision,
                elf_sha256: cur.elf_sha256,
            }),
            DriverLaunchMode::Service => {
                service_targets.push((cur.name.clone(), cur.revision, cur.elf_sha256))
            }
        }
    }
    let total_installed = probe_targets.len() + service_targets.len();
    if let Some(bank) = restored.active_bank {
        kprintln!(
            "[driver] Restored {} installed driver(s) from bank {bank} gen={} ({} one-shot probe(s), {} persistent service(s) queued)",
            total_installed,
            restored.registry.generation(),
            probe_targets.len(),
            service_targets.len()
        );
    }
    crate::driver_service::queue_boot_services(service_targets);
    let mut host = HOST.lock();
    host.ensure_default_sim();
    host.registry = restored.registry;
    host.active_bank = restored.active_bank;
    host.boot_probe_queue = probe_targets;
    host.boot_restored.clear();
}

/// Polls the active driver trial/probe slot and persistent Ring-3 driver services lazily without
/// nesting `DRIVER_SLOT` and `SERVICES` locks.
pub fn poll() -> bool {
    let slot_busy = poll_trial_slot();
    let svc_busy = crate::driver_service::poll();
    slot_busy || svc_busy
}

pub(super) fn poll_trial_slot() -> bool {
    let mut slot = driver_slot();
    if slot.busy() {
        slot.tick(cpu::now_nanos);
        return true;
    }

    let current_manifest = loop {
        let mut host = HOST.lock();
        let Some(target) = host.boot_probe_queue.pop_front() else {
            return false;
        };
        match host.registry.installed(&target.name) {
            Some(cur) if cur.revision == target.revision && cur.elf_sha256 == target.elf_sha256 => {
                break cur.clone();
            }
            _ => {
                // Driver was uninstalled, upgraded, or rolled back before this probe started.
                continue;
            }
        }
    };

    let id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);
    let _ = slot.start(|| {
        (id, async move {
            let manifest = current_manifest;
            let iommu_ok = iommu_pci_isolatable();
            let elf_hex = hex_encode(&manifest.elf_sha256);
            let run_res: Result<DriverRunOutcome, String> = async {
                manifest
                    .validate(iommu_ok)
                    .map_err(|e| format_prefixed_debug("policy rejected at boot: ", &e))?;
                let mut elf_path = String::with_capacity(28);
                write_driver_elf_path_from_sha_into(&mut elf_path, &manifest.elf_sha256);
                let elf = fat32::read_complete(&elf_path, MAX_DRIVER_ELF_BYTES)
                    .map_err(|e| format_path_status_err("driver binary ", &elf_path, " unreadable: ", e))?;
                if sha256(&elf) != manifest.elf_sha256 {
                    return Err(join2("SHA-256 mismatch on ", &elf_path));
                }
                run_driver_once(
                    &manifest,
                    &elf,
                    vec![String::from("drvprobe"), String::from("autostart")],
                    DEFAULT_DRIVER_TIME_BUDGET_NS,
                    iommu_ok,
                )
                .await
            }
            .await;

            match run_res {
                Ok(out) => {
                    let ok = driver_boot_probe_passed(
                        out.worker.exit_code,
                        out.worker.fault_vector.is_some(),
                        out.active_grants_after,
                        out.leaked_bytes,
                        out.pci_teardown.evt_count,
                        out.pci_teardown.quarantined,
                        out.pci_teardown.had_iommu,
                        out.pci_teardown.ram_reusable,
                    );
                    let stdout_raw: String =
                        String::from_utf8_lossy(&out.worker.stdout).trim().into();
                    let stdout_brief =
                        truncate_utf8_bytes(&stdout_raw, MAX_RECEIPT_DETAIL_BYTES.saturating_sub(32));
                    let detail = if ok {
                        join3("one-shot boot probe ok (", &stdout_brief, ")")
                    } else {
                        format_boot_probe_fail_detail(
                            out.worker.exit_code,
                            out.worker.fault_vector,
                            out.leaked_bytes,
                        )
                    };
                    kprintln!(
                        "[driver] One-shot boot probe '{}' rev={} ok={} ops={} active_grants_after={} leaked={}",
                        manifest.name,
                        manifest.revision,
                        ok,
                        out.granted_ops,
                        out.active_grants_after,
                        out.leaked_bytes
                    );
                    let truncated =
                        String::from(truncate_utf8_prefix(&detail, MAX_RECEIPT_DETAIL_BYTES));
                    let mut host = HOST.lock();
                    host.registry.record_runtime_receipt(
                        "boot_restore",
                        &manifest,
                        ok,
                        out.worker.fault_vector,
                        detail,
                    );
                    host.boot_restored.push(BootProbeResult {
                        name: manifest.name.clone(),
                        revision: manifest.revision,
                        elf_sha256: manifest.elf_sha256,
                        ok,
                        exit_code: out.worker.exit_code,
                        fault_vector: out.worker.fault_vector,
                        granted_ops: out.granted_ops,
                        active_grants_after: out.active_grants_after,
                        detail: truncated,
                    });
                    DriverJobReport::from_outcome(manifest, elf_hex, ok, out, stdout_raw)
                }
                Err(err) => {
                    let mut host = HOST.lock();
                    host.registry.record_runtime_receipt(
                        "boot_restore",
                        &manifest,
                        false,
                        None,
                        err.clone(),
                    );
                    host.boot_restored
                        .push(BootProbeResult::failed(&manifest, &err));
                    DriverJobReport::failed(manifest.name, manifest.revision, elf_hex, err)
                }
            }
        })
    });
    slot.tick(cpu::now_nanos);
    true
}

pub(super) fn load_driver_elf_sync(
    elf_name: Option<&str>,
    build_id: Option<u64>,
    artifact: Option<&str>,
) -> Result<Vec<u8>, String> {
    if let Some(id) = build_id {
        let (_name, bytes) = build_service::build_output(Some(id), artifact, false)?;
        if bytes.len() > MAX_DRIVER_ELF_BYTES.min(WORKER_IMAGE_LIMIT) {
            return Err(String::from("driver ELF exceeds size limit"));
        }
        return Ok(bytes);
    }
    let name = elf_name.unwrap_or("DRVPROBE.ELF");
    if !cranos_runtime::service::valid_filename(name) {
        return Err(String::from("invalid driver ELF filename"));
    }
    let mut path = String::with_capacity(16 + name.len());
    write_driver_esp_path_into(&mut path, name);
    fat32::read_complete(&path, MAX_DRIVER_ELF_BYTES.min(WORKER_IMAGE_LIMIT))
        .map_err(|e| format_path_status_err("cannot read ", &path, ": ", e))
}

/// Starts an isolated Ring-3 driver trial (normal probe, 1,000-invalid-request audit, USB HID
/// mediation probe, or 100-fault detach/reset/restart recovery loop).
pub fn trial_json(body: &str) -> Result<String, String> {
    let parsed = parse_driver_trial_request(body, DEFAULT_DRIVER_TIME_BUDGET_NS)?;
    let elf = load_driver_elf_sync(
        parsed.elf.as_deref(),
        parsed.build_id,
        parsed.artifact.as_deref(),
    )?;
    let actual_elf_sha256 = sha256(&elf);
    if let Some(expected_hex) = parsed.elf_sha256.as_deref() {
        let expected = hex_decode_32(expected_hex)?;
        if expected != actual_elf_sha256 {
            return Err(String::from(
                "declared elf_sha256 does not match binary bytes",
            ));
        }
    }
    let source_sha256 = parsed
        .source_sha256
        .as_deref()
        .map(hex_decode_32)
        .transpose()?;
    let fault_rounds = parsed.fault_rounds;
    if fault_rounds > MAX_FAULT_ROUNDS {
        return Err(format_fault_rounds_exceeded_err(
            fault_rounds,
            MAX_FAULT_ROUNDS,
        ));
    }

    let manifest = DriverManifest {
        name: parsed.name,
        abi_version: parsed.abi_version,
        revision: parsed.revision,
        rollback_revision: parsed.rollback_revision,
        source_sha256,
        elf_sha256: actual_elf_sha256,
        device: parsed.device,
        capabilities: parsed.capabilities,
        dma_budget_bytes: parsed.dma_budget_bytes,
        launch_mode: parsed.launch_mode,
    };
    let iommu_ok = iommu_pci_isolatable();
    manifest
        .validate(iommu_ok)
        .map_err(|e| format_prefixed_debug("manifest policy rejected: ", &e))?;
    if fault_rounds > 0 && !matches!(manifest.device, DeviceMatch::Sim { .. }) {
        return Err(String::from(
            "fault_rounds recovery loop is only supported for simulated devices",
        ));
    }

    let mut slot = driver_slot();
    if slot.busy() {
        return Err(String::from("driver runner slot busy"));
    }
    let id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);
    let elf_sha_copy = manifest.elf_sha256;
    let manifest_rev = manifest.revision;
    let mut name_buf = [0u8; 64];
    let name_len = manifest.name.len().min(name_buf.len());
    name_buf[..name_len].copy_from_slice(&manifest.name.as_bytes()[..name_len]);
    let elf_hex = hex_encode(&elf_sha_copy);
    let explicit_args = parsed.args;
    let time_budget_ns = parsed.time_budget_ns;
    let receipt = slot
        .start(|| {
            (id, async move {
                if fault_rounds > 0 {
                    run_fault_recovery_trial(
                        manifest,
                        elf,
                        elf_hex,
                        fault_rounds,
                        explicit_args,
                        time_budget_ns,
                    )
                    .await
                } else {
                    let args = explicit_args.unwrap_or_else(|| {
                        vec![String::from("drvprobe"), String::from("autostart")]
                    });
                    run_single_trial(manifest, elf, elf_hex, args, time_budget_ns).await
                }
            })
        })
        .map_err(String::from)?;
    let mut sha_hex_stack = [0u8; 64];
    let sha_hex = encode_hex32_lower_stack(&elf_sha_copy, &mut sha_hex_stack);
    let logged_name = core::str::from_utf8(&name_buf[..name_len]).unwrap_or("");
    kprintln!(
        "[driver] trial queued id={} name={} rev={} elf_sha256={}",
        receipt.id,
        logged_name,
        manifest_rev,
        &sha_hex[..12]
    );
    let mut out = String::with_capacity(144);
    write_driver_trial_queued_json_from_sha_into(
        &mut out,
        receipt.id,
        &elf_sha_copy,
        process::allocated(),
    );
    Ok(out)
}

pub(super) async fn run_single_trial(
    manifest: DriverManifest,
    elf: Vec<u8>,
    elf_hex: String,
    args: Vec<String>,
    time_budget_ns: u64,
) -> DriverJobReport {
    let iommu_ok = iommu_pci_isolatable();
    match run_driver_once(&manifest, &elf, args, time_budget_ns, iommu_ok).await {
        Ok(mut out) => {
            let passed = out.worker.exit_code == 0
                && out.worker.fault_vector.is_none()
                && out.active_grants_after == 0
                && out.leaked_bytes == 0
                && out.pci_teardown.evt_count == 0
                && !out.pci_teardown.quarantined
                && (!out.pci_teardown.had_iommu || out.pci_teardown.ram_reusable);
            let stdout = bytes_into_utf8_string(core::mem::take(&mut out.worker.stdout));
            let mut detail = String::with_capacity(96);
            write_driver_trial_detail_into(
                &mut detail,
                &DriverTrialDetailView {
                    exit_code: out.worker.exit_code,
                    fault_vector: out.worker.fault_vector,
                    granted_ops: out.granted_ops,
                    unauthorized_attempts: out.unauthorized_attempts,
                    total_revoked: out.total_revoked,
                    leaked_bytes: out.leaked_bytes,
                    iommu_evts: out.pci_teardown.evt_count,
                },
            );
            let safe_out = format_sanitized_log_line(stdout.trim(), 160);
            kprintln!(
                "[driver] trial finished name={} rev={} passed={} exit={} fault={:?} ops={} active_grants_after={} leaked={} out={}",
                manifest.name,
                manifest.revision,
                passed,
                out.worker.exit_code,
                out.worker.fault_vector,
                out.granted_ops,
                out.active_grants_after,
                out.leaked_bytes,
                safe_out,
            );
            HOST.lock().record_trial_outcome(
                &manifest,
                elf,
                iommu_ok,
                passed,
                out.worker.fault_vector,
                detail,
            );
            DriverJobReport::from_outcome(manifest, elf_hex, passed, out, stdout)
        }
        Err(err) => {
            let safe_err = format_sanitized_log_line(&err, 160);
            kprintln!(
                "[driver] trial failed name={} rev={} err={}",
                manifest.name,
                manifest.revision,
                safe_err,
            );
            HOST.lock().record_trial_outcome(
                &manifest,
                Vec::new(),
                iommu_ok,
                false,
                None,
                err.clone(),
            );
            DriverJobReport::failed(manifest.name, manifest.revision, elf_hex, err)
        }
    }
}

pub(super) async fn run_fault_recovery_trial(
    manifest: DriverManifest,
    elf: Vec<u8>,
    elf_hex: String,
    fault_rounds: u32,
    custom_fault_args: Option<Vec<String>>,
    time_budget_ns: u64,
) -> DriverJobReport {
    let iommu_ok = iommu_pci_isolatable();
    let DeviceMatch::Sim { device_id } = manifest.device else {
        return DriverJobReport::failed(
            manifest.name,
            manifest.revision,
            elf_hex,
            String::from("fault loop requires Sim device"),
        );
    };

    let modes = [
        SimFaultMode::BusyTimeout,
        SimFaultMode::CorruptStatus,
        SimFaultMode::Disconnected,
    ];
    let mut granted_ops = 0u64;
    let mut unauthorized_attempts = 0u64;
    let mut total_revoked = 0u64;
    let mut leaked_bytes = 0usize;
    let mut cpu_ns = 0u64;
    let mut syscalls = 0u64;
    let mut peak_bytes = 0usize;
    let mut completed = 0u32;
    let mut crash_recoveries = 0u32;
    let mut failure: Option<String> = None;

    for round in 0..fault_rounds {
        let mode = modes[(round as usize) % modes.len()];
        let inject_crash = round % 10 == 9;
        // RAII guard ensures `SimDevice` resets even if this future is cancelled or exits early.
        let reset_guard = SimFaultResetGuard::inject(device_id, mode);

        // 1. Run Ring-3 driver against faulted device (or crash-faulting Ring-3 driver).
        let fault_args = if let Some(ref custom) = custom_fault_args {
            custom.clone()
        } else if inject_crash {
            vec![String::from("drvprobe"), String::from("fault_crash")]
        } else {
            vec![
                String::from("drvprobe"),
                String::from("sim_probe"),
                format_u32_dec(round),
            ]
        };
        let fault_out =
            match run_driver_once(&manifest, &elf, fault_args, time_budget_ns, iommu_ok).await {
                Ok(out) => out,
                Err(err) => {
                    failure = Some(format_fault_round_failure(FaultRoundFailure::RunFailed {
                        round,
                        phase: "fault",
                        err: &err,
                    }));
                    break;
                }
            };
        granted_ops = granted_ops.saturating_add(fault_out.granted_ops);
        unauthorized_attempts =
            unauthorized_attempts.saturating_add(fault_out.unauthorized_attempts);
        total_revoked = total_revoked.saturating_add(fault_out.total_revoked);
        leaked_bytes = leaked_bytes.saturating_add(fault_out.leaked_bytes);
        cpu_ns = cpu_ns.saturating_add(fault_out.worker.cpu_ns);
        syscalls = syscalls.saturating_add(fault_out.worker.syscalls);
        peak_bytes = peak_bytes.max(fault_out.worker.peak_bytes);

        if fault_out.active_grants_after != 0 || fault_out.leaked_bytes != 0 {
            failure = Some(format_fault_round_failure(FaultRoundFailure::DetachLeak {
                round,
                active_grants: fault_out.active_grants_after,
                leaked_bytes: fault_out.leaked_bytes,
            }));
            break;
        }
        if inject_crash {
            if fault_out.worker.fault_vector != Some(6) {
                failure = Some(format_fault_round_failure(
                    FaultRoundFailure::ExpectedUdCrash {
                        round,
                        got: fault_out.worker.fault_vector,
                    },
                ));
                break;
            }
            crash_recoveries += 1;
        } else if fault_out.worker.exit_code == 0 {
            failure = Some(format_fault_round_failure(
                FaultRoundFailure::FaultUndetected { round, mode },
            ));
            break;
        }

        // 2. Kernel resets the faulted device after detaching & revoking all grants.
        reset_guard.reset_now();

        // 3. Restart fresh Ring-3 driver instance with fresh capability grants and verify recovery.
        let rec_args = vec![
            String::from("drvprobe"),
            String::from("sim_probe"),
            format_u32_dec(round),
        ];
        let rec_out =
            match run_driver_once(&manifest, &elf, rec_args, time_budget_ns, iommu_ok).await {
                Ok(out) => out,
                Err(err) => {
                    failure = Some(format_fault_round_failure(FaultRoundFailure::RunFailed {
                        round,
                        phase: "restart",
                        err: &err,
                    }));
                    break;
                }
            };
        granted_ops = granted_ops.saturating_add(rec_out.granted_ops);
        unauthorized_attempts = unauthorized_attempts.saturating_add(rec_out.unauthorized_attempts);
        total_revoked = total_revoked.saturating_add(rec_out.total_revoked);
        leaked_bytes = leaked_bytes.saturating_add(rec_out.leaked_bytes);
        cpu_ns = cpu_ns.saturating_add(rec_out.worker.cpu_ns);
        syscalls = syscalls.saturating_add(rec_out.worker.syscalls);
        peak_bytes = peak_bytes.max(rec_out.worker.peak_bytes);

        if rec_out.worker.exit_code != 0
            || rec_out.worker.fault_vector.is_some()
            || rec_out.active_grants_after != 0
            || rec_out.leaked_bytes != 0
        {
            failure = Some(format_fault_round_failure(
                FaultRoundFailure::RestartInvariantFailed {
                    round,
                    rc: rec_out.worker.exit_code,
                    fault: rec_out.worker.fault_vector,
                    grants: rec_out.active_grants_after,
                    leaked_bytes: rec_out.leaked_bytes,
                },
            ));
            break;
        }
        completed += 1;
    }

    let sim_resets = {
        let host = HOST.lock();
        host.sim_devices.get(&device_id).map_or(0, |d| d.resets)
    };
    let passed = failure.is_none() && completed == fault_rounds && leaked_bytes == 0;
    let detail = if let Some(err) = failure.as_ref() {
        err.clone()
    } else {
        format_fault_recovery_pass_detail(
            completed,
            fault_rounds,
            crash_recoveries,
            sim_resets,
            total_revoked,
        )
    };
    HOST.lock()
        .record_trial_outcome(&manifest, elf, iommu_ok, passed, None, detail.clone());

    DriverJobReport {
        error: failure,
        name: manifest.name,
        revision: manifest.revision,
        elf_sha256: elf_hex,
        passed,
        exit_code: if passed { 0 } else { 1 },
        granted_ops,
        unauthorized_attempts,
        total_revoked,
        leaked_bytes,
        fault_rounds_completed: completed,
        crash_recoveries,
        sim_resets,
        stdout: detail,
        cpu_ns,
        syscalls,
        peak_bytes,
        ..DriverJobReport::default()
    }
}

pub fn cancel_json(id: u64) -> String {
    let mut slot = driver_slot();
    let cancelled = slot.cancel(id, DriverJobReport::cancelled);
    let mut out = String::with_capacity(80);
    write_driver_cancel_json_into(&mut out, id, cancelled, process::allocated());
    out
}

/// Promotes a trial-verified driver to persistent two-bank ESP storage atomically.
pub fn install_json(body: &str) -> Result<String, String> {
    let mut scratch = String::with_capacity(64);
    let req = parse_driver_install_request(body, &mut scratch)?;
    let expected_sha = req.expected_elf_sha256.map(hex_decode_32).transpose()?;
    let expected_source_sha = req.expected_source_sha256.map(hex_decode_32).transpose()?;
    install_checked(
        req.name,
        req.expected_rev,
        expected_sha,
        expected_source_sha,
    )
}

pub(crate) fn install_from_dev_op(
    name: &str,
    expected_rev: Option<u64>,
    expected_sha: Option<[u8; 32]>,
    expected_source_sha: Option<[u8; 32]>,
) -> Result<String, String> {
    let rev = match expected_rev {
        None => None,
        Some(n) => Some(u32::try_from(n).map_err(|_| format_u32_range_err("revision", n))?),
    };
    install_checked(name, rev, expected_sha, expected_source_sha)
}

pub(super) fn install_checked(
    name: &str,
    expected_rev: Option<u32>,
    expected_sha: Option<[u8; 32]>,
    expected_source_sha: Option<[u8; 32]>,
) -> Result<String, String> {
    let iommu_ok = iommu_pci_isolatable();
    let (pending, mut staged_registry) = {
        let host = HOST.lock();
        let Some(pending) = host.pending_trials.get(name) else {
            return Err(join3("driver '", name, "' has no passing trial receipt"));
        };
        if let Some(rev) = expected_rev
            && pending.manifest.revision != rev
        {
            return Err(format_trial_rev_mismatch_err(
                name,
                pending.manifest.revision,
                rev,
            ));
        }
        if let Some(sha) = expected_sha
            && pending.manifest.elf_sha256 != sha
        {
            return Err(join3("trial receipt elf_sha256 mismatch for '", name, "'"));
        }
        if let Some(src_sha) = expected_source_sha
            && pending.manifest.source_sha256 != Some(src_sha)
        {
            return Err(join3(
                "trial receipt source_sha256 mismatch for '",
                name,
                "'",
            ));
        }
        (pending.clone(), host.registry.clone())
    };

    staged_registry.install(pending.manifest.clone(), iommu_ok)?;

    // Persist verified driver ELF first so the registry never points at a missing binary.
    // Create ONLY when absent (`fat32::NOT_FOUND`); any other read error aborts fail-closed.
    let elf_name_buf = driver_elf_filename_buf(&pending.manifest.elf_sha256);
    let elf_name = core::str::from_utf8(&elf_name_buf).unwrap_or("00000000.DRV");
    let mut elf_path = String::with_capacity(28);
    write_driver_esp_path_into(&mut elf_path, elf_name);
    match fat32::read_complete(&elf_path, MAX_DRIVER_ELF_BYTES) {
        Ok(existing) => {
            if sha256(&existing) != pending.manifest.elf_sha256 {
                return Err(join3(
                    "driver ELF filename collision at ",
                    &elf_path,
                    " (refusing to overwrite)",
                ));
            }
        }
        Err(fat32::NOT_FOUND) => {
            fat32::replace_verified(&elf_path, &pending.elf, MAX_DRIVER_ELF_BYTES).map_err(
                |e| format_path_status_err("persist driver ELF ", &elf_path, " failed: ", e),
            )?;
        }
        Err(err) => {
            return Err(format_path_status_err(
                "read existing driver ELF ",
                &elf_path,
                " failed: ",
                err,
            ));
        }
    }
    persist_staged_registry(staged_registry, Some(name))?;
    // Stop any running persistent service for the old revision ONLY after ESP persistence commits.
    crate::driver_service::stop_for_lifecycle_change(name, "driver upgraded");
    let mut sha_hex_stack = [0u8; 64];
    let elf_hex = encode_hex32_lower_stack(&pending.manifest.elf_sha256, &mut sha_hex_stack);
    kprintln!(
        "[driver] installed name={} rev={} elf_file={} elf_sha256={}",
        pending.manifest.name,
        pending.manifest.revision,
        elf_name,
        &elf_hex[..12],
    );

    let mut out = String::with_capacity(160 + pending.manifest.name.len());
    write_driver_install_json_into(
        &mut out,
        &pending.manifest.name,
        pending.manifest.revision,
        elf_name,
        elf_hex,
    );
    Ok(out)
}

/// Rolls back an installed driver to its previous revision and persists the inactive bank.
pub fn rollback_json(body: &str) -> Result<String, String> {
    let mut scratch = String::with_capacity(64);
    let name = parse_named_driver_request(
        body,
        &mut scratch,
        "invalid rollback JSON",
        "rollback payload must be a JSON object",
    )?;
    rollback_by_name(name)
}

pub(crate) fn rollback_by_name(name: &str) -> Result<String, String> {
    let mut staged_registry = HOST.lock().registry.clone();
    let rev = staged_registry.rollback(name)?;
    let restored = staged_registry
        .installed(name)
        .ok_or_else(|| String::from("missing restored driver manifest"))?
        .clone();
    restored
        .validate(iommu_pci_isolatable())
        .map_err(|e| format_prefixed_debug("rollback manifest policy rejected: ", &e))?;
    let mut elf_path = String::with_capacity(28);
    write_driver_elf_path_from_sha_into(&mut elf_path, &restored.elf_sha256);
    let elf = fat32::read_complete(&elf_path, MAX_DRIVER_ELF_BYTES)
        .map_err(|e| format_path_status_err("rollback ELF ", &elf_path, " unreadable: ", e))?;
    if sha256(&elf) != restored.elf_sha256 {
        return Err(join3(
            "rollback ELF ",
            &elf_path,
            " failed SHA-256 verification",
        ));
    }

    persist_staged_registry(staged_registry, Some(name))?;
    crate::driver_service::stop_for_lifecycle_change(name, "driver rolled back");

    let mut out = String::with_capacity(128 + name.len());
    write_driver_rollback_json_into(&mut out, name, rev, &restored.elf_sha256);
    Ok(out)
}

/// Removes an installed driver from the persistent two-bank registry.
pub fn uninstall_json(body: &str) -> Result<String, String> {
    let mut scratch = String::with_capacity(64);
    let name = parse_named_driver_request(
        body,
        &mut scratch,
        "invalid uninstall JSON",
        "uninstall payload must be a JSON object",
    )?;

    let mut staged_registry = HOST.lock().registry.clone();
    let removed = staged_registry.uninstall(name)?;
    persist_staged_registry(staged_registry, Some(name))?;
    crate::driver_service::stop_for_lifecycle_change(name, "driver uninstalled");

    let mut out = String::with_capacity(64 + name.len());
    write_driver_uninstall_json_into(&mut out, name, removed.revision);
    Ok(out)
}

/// Injects or resets a fault on a simulated peripheral.
pub fn fault_json(body: &str) -> Result<String, String> {
    let mut scratch = String::with_capacity(64);
    let req = parse_driver_fault_request(body, &mut scratch)?;
    let device_id = req.device_id;
    let action = match req.fault_action {
        Some(a) => a,
        None => match req.action {
            Some(a @ ("inject" | "reset")) => a,
            Some("fault") | None => "inject",
            Some(other) => return Err(join3("unknown fault action '", other, "'")),
        },
    };
    let mode_str = req.mode;
    let mut host = HOST.lock();
    host.ensure_default_sim();
    let dev = host
        .sim_devices
        .entry(device_id)
        .or_insert_with(|| SimDevice::new(device_id));
    match action {
        "reset" => dev.reset(),
        "inject" => {
            let mode = match mode_str.unwrap_or("busy") {
                "none" => SimFaultMode::None,
                "busy" => SimFaultMode::BusyTimeout,
                "corrupt" => SimFaultMode::CorruptStatus,
                "disconnected" => SimFaultMode::Disconnected,
                other => return Err(join3("unknown fault mode '", other, "'")),
            };
            dev.inject_fault(mode);
        }
        other => return Err(join3("unknown fault action '", other, "'")),
    }
    let mut out = String::with_capacity(96);
    write_driver_fault_json_into(&mut out, device_id, dev.fault_mode(), dev.resets);
    Ok(out)
}
