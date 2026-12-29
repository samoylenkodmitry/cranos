use alloc::{collections::VecDeque, string::String, vec, vec::Vec};
use core::sync::atomic::Ordering;

use cranos_boot_info::digest::sha256;
use cranos_runtime::driver_sdk::{
    DriverLaunchMode, MAX_RECEIPT_DETAIL_BYTES, restore_registry_from, truncate_utf8_bytes,
};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    format_boot_probe_fail_detail, format_path_status_err, format_prefixed_debug,
};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::driver_boot_probe_passed;
use cranos_runtime::kernel_pass3_drv_script_tools_cfg_hotpath::truncate_utf8_prefix;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{join2, join3};
use cranos_runtime::ui_apps_drvhost_hotpath::write_driver_elf_path_from_sha_into;

use crate::worker::DriverRunOutcome;
use crate::{cpu, fat32, kprintln};

use super::super::pci_binding::*;
use super::super::state::*;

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

fn poll_trial_slot() -> bool {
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
