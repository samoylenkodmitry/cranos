use alloc::{string::String, vec, vec::Vec};

use cranos_runtime::driver_sdk::{DeviceMatch, DriverManifest, SimDevice, SimFaultMode};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    FaultRoundFailure, format_fault_round_failure, format_u32_dec,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    format_fault_recovery_pass_detail, parse_driver_fault_request,
};
use cranos_runtime::ui_apps_drvhost_hotpath::write_driver_fault_json_into;

use super::super::pci_binding::*;
use super::super::state::*;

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
