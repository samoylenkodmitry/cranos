use alloc::{string::String, vec, vec::Vec};
use core::sync::atomic::Ordering;

use cranos_boot_info::digest::sha256;
use cranos_runtime::driver_sdk::{DeviceMatch, DriverManifest};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    encode_hex32_lower_stack, format_fault_rounds_exceeded_err, format_path_status_err,
    format_prefixed_debug, parse_driver_trial_request,
    write_driver_trial_queued_json_from_sha_into,
};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::format_sanitized_log_line;
use cranos_runtime::ui_apps_drvhost_hotpath::{
    DriverTrialDetailView, write_driver_cancel_json_into, write_driver_esp_path_into,
    write_driver_trial_detail_into,
};
use cranos_runtime::worker::WORKER_IMAGE_LIMIT;

use crate::process;
use crate::{build_service, fat32, kprintln};

use super::super::pci_binding::*;
use super::super::state::*;
use super::fault_loop::run_fault_recovery_trial;

fn load_driver_elf_sync(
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

async fn run_single_trial(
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

pub fn cancel_json(id: u64) -> String {
    let mut slot = driver_slot();
    let cancelled = slot.cancel(id, DriverJobReport::cancelled);
    let mut out = String::with_capacity(80);
    write_driver_cancel_json_into(&mut out, id, cancelled, process::allocated());
    out
}
