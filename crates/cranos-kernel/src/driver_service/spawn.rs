use alloc::{string::String, vec, vec::Vec};
use core::sync::atomic::Ordering;

use cranos_boot_info::digest::sha256;
use cranos_runtime::driver_sdk::{DriverLaunchMode, DriverManifest, GrantTable};
use cranos_runtime::driver_service::{ServiceChannel, ServiceReply};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    format_path_status_err, format_prefixed_debug,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{join2, join3};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    format_driver_iommu_quarantine_detail, format_service_instance_detail,
};
use cranos_runtime::ui_apps_drvhost_hotpath::write_driver_elf_path_from_sha_into;
use cranos_runtime::worker::{DEFAULT_MEMORY_LIMIT, Workspace};

use crate::driver_host::{self, MAX_DRIVER_ELF_BYTES, PciDriverBinding, UsbInterfaceQuiesceGuard};
use crate::worker::{HeadlessProcess, WorkerConfig};
use crate::{cpu, fat32, kprintln, xhci};

use super::state::{
    ManagedService, NEXT_SERVICE_INSTANCE_ID, RunningService, ServiceSupervisor, supervisor,
};

pub(super) fn default_service_args(name: &str) -> Vec<String> {
    vec![String::from(name), String::from("service")]
}

pub(super) fn load_verified_service_elf(manifest: &DriverManifest) -> Result<Vec<u8>, String> {
    let iommu_ok = driver_host::iommu_pci_isolatable();
    manifest
        .validate(iommu_ok)
        .map_err(|e| format_prefixed_debug("service manifest policy rejected: ", &e))?;
    let mut elf_path = String::with_capacity(28);
    write_driver_elf_path_from_sha_into(&mut elf_path, &manifest.elf_sha256);
    let elf = fat32::read_complete(&elf_path, MAX_DRIVER_ELF_BYTES).map_err(|e| {
        format_path_status_err("service driver binary ", &elf_path, " unreadable: ", e)
    })?;
    if sha256(&elf) != manifest.elf_sha256 {
        return Err(join2("SHA-256 mismatch on ", &elf_path));
    }
    Ok(elf)
}

pub(super) fn load_verified_service_manifest_and_elf(
    name: &str,
    expected_identity: Option<(u32, [u8; 32])>,
) -> Result<(DriverManifest, Vec<u8>), String> {
    let manifest = driver_host::installed_manifest_for_service(name)
        .ok_or_else(|| join3("driver '", name, "' is not installed"))?;
    if manifest.launch_mode != DriverLaunchMode::Service {
        return Err(join3(
            "driver '",
            name,
            "' is not installed with launch_mode='service'",
        ));
    }
    if let Some((exp_rev, exp_sha)) = expected_identity
        && (manifest.revision != exp_rev || manifest.elf_sha256 != exp_sha)
    {
        return Err(join3(
            "installed identity for '",
            name,
            "' changed before service start",
        ));
    }
    let elf = load_verified_service_elf(&manifest)?;
    Ok((manifest, elf))
}

pub(super) fn spawn_service_process(
    sup: &ServiceSupervisor,
    manifest: &DriverManifest,
    elf: &[u8],
    args: Vec<String>,
) -> Result<RunningService, String> {
    let iommu_ok = driver_host::iommu_pci_isolatable();
    let grants = GrantTable::from_manifest_with_usb_resolver(
        manifest,
        iommu_ok,
        xhci::resolve_unique_generic_usb,
    )?;
    let pinned_usb = grants.pinned_usb_interfaces();
    if !pinned_usb.is_empty() {
        sup.check_usb_free(&pinned_usb, Some(&manifest.name))?;
        driver_host::check_trial_usb_free(&pinned_usb)?;
    }
    let pci_spec = grants.pci_grant_spec();
    let usb_quiesce = UsbInterfaceQuiesceGuard::new(pinned_usb.clone());
    let instance_id = NEXT_SERVICE_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
    let cfg = WorkerConfig {
        args,
        env: Vec::new(),
        stdin: Vec::new(),
        memory_limit: DEFAULT_MEMORY_LIMIT,
        stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
        time_budget_ns: 0,
        depth: 0,
    };
    let mut proc =
        HeadlessProcess::load_driver_service(elf, cfg, grants, ServiceChannel::new(instance_id))?;
    let pci_binding = PciDriverBinding::attach(manifest, pci_spec)?;
    proc.attach_pci_binding(pci_binding);
    Ok(RunningService {
        instance_id,
        proc,
        workspace: Workspace::default(),
        usb_quiesce,
        pinned_usb,
        idle_yielded: false,
        last_step_ns: cpu::now_nanos(),
        startup_slices: 0,
    })
}

pub(super) fn handle_iommu_fault_if_detected(
    svc: &mut ManagedService,
    now_ns: u64,
    teardown_scratch: &mut Vec<ServiceReply>,
) -> bool {
    if !svc
        .running
        .as_ref()
        .is_some_and(|run| run.proc.pci_has_iommu_fault())
    {
        return false;
    }
    let snap = svc
        .teardown_running(-1, Some(0xFE), 0, "hardware IOMMU fault", teardown_scratch)
        .unwrap_or_default();
    let _ = svc.policy.on_unexpected_exit(now_ns, true);
    svc.last_error = Some(String::from("hardware IOMMU fault quarantined service"));
    let name = svc.name.as_str();
    kprintln!(
        "[driver] service '{}' killed on hardware IOMMU fault (quarantined=true revoked={} leaked={})",
        name,
        snap.total_revoked,
        snap.leaked_bytes
    );
    if let Some(manifest) = driver_host::installed_manifest_for_service(name) {
        driver_host::record_service_receipt(
            "service_iommu_fault",
            &manifest,
            false,
            Some(0xFE),
            format_driver_iommu_quarantine_detail(
                snap.iommu_evt_count,
                snap.total_revoked,
                snap.leaked_bytes,
            ),
        );
    }
    true
}

pub(super) fn execute_automated_rollback(name: &str, watchdog_ns: u64) -> bool {
    let rb_res = driver_host::rollback_by_name(name);
    match rb_res {
        Ok(_) => {
            let Ok((manifest, elf)) = load_verified_service_manifest_and_elf(name, None) else {
                kprintln!(
                    "[driver] watchdog rolled back '{}' but restored revision could not load",
                    name
                );
                return false;
            };
            let args = default_service_args(name);
            let mut sup = supervisor();
            let Ok(run) = spawn_service_process(&sup, &manifest, &elf, args.clone()) else {
                kprintln!(
                    "[driver] watchdog rolled back '{}' rev={} but respawn failed",
                    name,
                    manifest.revision
                );
                return false;
            };
            let inst = run.instance_id;
            sup.prune_inactive_history(Some(&manifest.name));
            let entry = sup.get_or_insert_service_mut(&manifest);
            let _ = entry.policy.on_manual_start();
            entry.revision = manifest.revision;
            entry.elf_sha256 = manifest.elf_sha256;
            entry.args = args;
            entry.watchdog_ns = watchdog_ns;
            entry.auto_rollback = false;
            entry.in_flight_started = None;
            entry.last_instance_id = inst;
            entry.last_error = None;
            entry.running = Some(run);
            drop(sup);
            driver_host::record_service_receipt(
                "service_watchdog_rollback",
                &manifest,
                true,
                None,
                format_service_instance_detail("watchdog rolled back and restarted service", inst),
            );
            kprintln!(
                "[driver] watchdog rolled back '{}' -> rev={} and restarted (instance={})",
                name,
                manifest.revision,
                inst
            );
            true
        }
        Err(err) => {
            kprintln!("[driver] watchdog rollback for '{}' failed: {}", name, err);
            false
        }
    }
}
