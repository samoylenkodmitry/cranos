//! Persistent long-lived Ring-3 driver service daemon supervisor (Track F Stage 4h, extends #2
//! and #173).
//!
//! Supervises installed [`DriverLaunchMode::Service`] drivers as long-lived isolated Ring-3
//! [`HeadlessProcess`] daemons with bounded cooperative CPU slices, live kernel-mediated IPC
//! (`DRV_OP_SVC_POLL_REQ` / `DRV_OP_SVC_REPLY`), symmetric USB/PCI hardware exclusivity, hardware
//! IOMMU fault detection, and bounded crash-restart backoff.
//!
//! Safety invariants:
//! - Lock order is strictly `SERVICES -> HOST` (never reversed, never nested with `DRIVER_SLOT`).
//! - Every termination (stop, crash, IOMMU fault, upgrade, rollback, or uninstall) ALWAYS aborts
//!   waiting IPC callers, revokes every capability grant (`active_grants_after == 0`), tears down
//!   PCI/IOMMU/MSI and quiesces USB interfaces, and frees every Ring-3 page (`leaked_bytes == 0`)
//!   BEFORE scheduling any backoff restart or mutating persistent registry state.
//! - Hardware/IOMMU quarantine transitions the service permanently to
//!   [`ServiceRunState::Quarantined`] with zero automatic or manual restarts until reboot.

use alloc::{collections::VecDeque, string::String, sync::Arc, vec, vec::Vec};
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_boot_info::digest::sha256;
use cranos_runtime::driver_sdk::{
    DriverLaunchMode, DriverManifest, GrantTable, MAX_INSTALLED_DRIVERS, MAX_RECEIPT_DETAIL_BYTES,
    truncate_utf8_bytes,
};
use cranos_runtime::driver_service::{
    MAX_DRIVER_SERVICES, MAX_SERVICE_RESTARTS, SVC_MAX_COMPLETED_REPLIES, SVC_MAX_PAYLOAD_LEN,
    ServiceChannel, ServiceReply, ServiceRestartPolicy, ServiceRunState, decode_hex_bytes_into,
};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    format_driver_service_not_running_state, format_driver_service_restarted_detail,
    format_driver_service_terminated_reason, format_max_driver_services_err,
    format_path_status_err, format_prefixed_debug, format_usb_iface_claimed_err,
    parse_driver_service_start_request,
};
use cranos_runtime::kernel_pass3_build_drv_vr_dock_audio_hotpath::{
    find_retired_reply_shared, retire_replies_shared,
};
use cranos_runtime::kernel_services_hotpath::{
    DriverServiceStatusView, DriverServiceStopView, write_driver_service_call_ok_json,
    write_driver_service_cancel_ok_json, write_driver_service_pending_reply_json,
    write_driver_service_reply_json, write_driver_service_start_ok_json,
    write_driver_service_status_item_json, write_driver_service_stop_ok_json,
    write_driver_service_unknown_reply_json,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{join2, join3};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    format_driver_iommu_quarantine_detail, format_driver_service_fault_detail,
    format_driver_service_stop_detail, format_service_instance_detail,
    parse_driver_service_call_request, parse_driver_service_cancel_request,
    parse_named_driver_request,
};
use cranos_runtime::ui_apps_drvhost_hotpath::write_driver_elf_path_from_sha_into;
use cranos_runtime::worker::{DEFAULT_MEMORY_LIMIT, Workspace};

use crate::driver_host::{self, MAX_DRIVER_ELF_BYTES, PciDriverBinding, UsbInterfaceQuiesceGuard};
use crate::process;
use crate::worker::{DriverRunOutcome, HeadlessProcess, ServiceStepOutcome, WorkerConfig};
use crate::{cpu, fat32, kprintln, xhci};

const SERVICE_SLICE_MS: u64 = 1;
const SERVICE_IDLE_POLL_NS: u64 = 10_000_000; // 100 Hz background hardware poll when idle
const SERVICE_STARTUP_BURST_SLICES: u32 = 8;
const MAX_RETIRED_REPLIES: usize = 64;

#[derive(Clone, Debug)]
struct BootServiceTarget {
    name: String,
    revision: u32,
    elf_sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug, Default)]
struct ServiceTeardownSnapshot {
    exit_code: i32,
    fault_vector: Option<u64>,
    granted_ops: u64,
    unauthorized_attempts: u64,
    total_revoked: u64,
    active_grants_after: usize,
    leaked_bytes: usize,
    iommu_had_domain: bool,
    iommu_evt_count: u32,
    iommu_io_page_fault: bool,
    iommu_quarantined: bool,
    iommu_ram_reusable: bool,
    iommu_flr_attempted: usize,
    iommu_flr_ok: bool,
}

impl ServiceTeardownSnapshot {
    fn from_outcome(out: &DriverRunOutcome) -> Self {
        Self {
            exit_code: out.worker.exit_code,
            fault_vector: out.worker.fault_vector,
            granted_ops: out.granted_ops,
            unauthorized_attempts: out.unauthorized_attempts,
            total_revoked: out.total_revoked,
            active_grants_after: out.active_grants_after,
            leaked_bytes: out.leaked_bytes,
            iommu_had_domain: out.pci_teardown.had_iommu,
            iommu_evt_count: out.pci_teardown.evt_count,
            iommu_io_page_fault: out.pci_teardown.io_page_fault,
            iommu_quarantined: out.pci_teardown.quarantined,
            iommu_ram_reusable: out.pci_teardown.ram_reusable,
            iommu_flr_attempted: out.pci_teardown.flr_attempted,
            iommu_flr_ok: out.pci_teardown.flr_ok,
        }
    }

    fn hardware_quarantined(&self) -> bool {
        self.iommu_quarantined
            || self.iommu_io_page_fault
            || self.iommu_evt_count > 0
            || (self.iommu_had_domain && !self.iommu_ram_reusable)
    }
}

struct RunningService {
    instance_id: u64,
    proc: HeadlessProcess,
    workspace: Workspace,
    usb_quiesce: UsbInterfaceQuiesceGuard,
    pinned_usb: Vec<(u64, u8)>,
    idle_yielded: bool,
    last_step_ns: u64,
    startup_slices: u32,
}

struct ManagedService {
    name: String,
    revision: u32,
    elf_sha256: [u8; 32],
    args: Vec<String>,
    policy: ServiceRestartPolicy,
    running: Option<RunningService>,
    last_instance_id: u64,
    total_requests_handled: u64,
    last_error: Option<String>,
    last_teardown: ServiceTeardownSnapshot,
    archived_replies: VecDeque<ServiceReply>,
    watchdog_ns: u64,
    auto_rollback: bool,
    in_flight_started: Option<(u64, u64)>,
}

impl ManagedService {
    fn new(manifest: &DriverManifest, args: Vec<String>) -> Self {
        Self {
            name: manifest.name.clone(),
            revision: manifest.revision,
            elf_sha256: manifest.elf_sha256,
            args,
            policy: ServiceRestartPolicy::new(MAX_SERVICE_RESTARTS),
            running: None,
            last_instance_id: 0,
            total_requests_handled: 0,
            last_error: None,
            last_teardown: ServiceTeardownSnapshot::default(),
            archived_replies: VecDeque::new(),
            watchdog_ns: 0,
            auto_rollback: false,
            in_flight_started: None,
        }
    }

    fn push_archived_reply(&mut self, reply: ServiceReply) {
        while self.archived_replies.len() >= SVC_MAX_COMPLETED_REPLIES {
            let _ = self.archived_replies.pop_front();
        }
        self.archived_replies.push_back(reply);
    }

    fn find_reply(&self, req_id: u64) -> Option<&ServiceReply> {
        if let Some(ref run) = self.running
            && let Some(ch) = run.proc.service_ipc()
            && let Some(rep) = ch.peek_reply(req_id)
        {
            return Some(rep);
        }
        self.archived_replies
            .iter()
            .rev()
            .find(|r| r.req_id == req_id)
    }

    fn is_req_pending(&self, req_id: u64) -> bool {
        self.running
            .as_ref()
            .and_then(|r| r.proc.service_ipc())
            .is_some_and(|ch| ch.is_pending(req_id))
    }

    fn current_requests_handled(&self) -> u64 {
        let live = self
            .running
            .as_ref()
            .and_then(|r| r.proc.service_ipc())
            .map_or(0, ServiceChannel::requests_handled);
        self.total_requests_handled.saturating_add(live)
    }

    // Unconditionally aborts IPC callers, revokes every capability grant, tears down
    // PCI/IOMMU/MSI and quiesces USB interfaces, and frees every Ring-3 page before returning.
    fn teardown_running(
        &mut self,
        exit_code: i32,
        fault_vector: Option<u64>,
        fault_rip: u64,
        abort_reason: &str,
        scratch: &mut Vec<ServiceReply>,
    ) -> Option<ServiceTeardownSnapshot> {
        let mut run = self.running.take()?;
        let forced_mid_op = run
            .proc
            .service_ipc()
            .is_some_and(|ch| ch.in_flight_id().is_some());
        if let Some(ch) = run.proc.service_ipc_mut() {
            self.total_requests_handled = self
                .total_requests_handled
                .saturating_add(ch.requests_handled());
            scratch.clear();
            ch.abort_all_into(abort_reason, scratch);
            ch.drain_completed_into(scratch);
            for rep in scratch.drain(..) {
                self.push_archived_reply(rep);
            }
        }
        let effective_exit = if exit_code == 0 && fault_vector.is_none() && forced_mid_op {
            -1
        } else {
            exit_code
        };
        let outcome = run
            .proc
            .finish_driver_service(effective_exit, fault_vector, fault_rip);
        drop(run.usb_quiesce);
        let snap = ServiceTeardownSnapshot::from_outcome(&outcome);
        self.last_teardown = snap;
        Some(snap)
    }
}

fn validate_can_start(sup: &ServiceSupervisor, name: &str) -> Result<(), String> {
    if let Some(existing) = sup.get_service(name) {
        if existing.running.is_some() {
            return Err(join3("driver service '", name, "' is already running"));
        }
        if existing.policy.state == ServiceRunState::Quarantined {
            return Err(join3(
                "driver service '",
                name,
                "' is hardware-quarantined until reboot",
            ));
        }
    }
    if sup.active_or_reserved_count(Some(name)) >= MAX_DRIVER_SERVICES {
        return Err(format_max_driver_services_err(MAX_DRIVER_SERVICES));
    }
    Ok(())
}

fn handle_iommu_fault_if_detected(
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

struct ServiceSupervisor {
    services: Vec<ManagedService>,
    boot_queue: VecDeque<BootServiceTarget>,
    retired_replies: VecDeque<(Arc<str>, ServiceReply)>,
    hex_scratch: Vec<u8>,
    due_scratch: Vec<usize>,
    teardown_scratch: Vec<ServiceReply>,
    rr_cursor: usize,
}

impl ServiceSupervisor {
    const fn new() -> Self {
        Self {
            services: Vec::new(),
            boot_queue: VecDeque::new(),
            retired_replies: VecDeque::new(),
            hex_scratch: Vec::new(),
            due_scratch: Vec::new(),
            teardown_scratch: Vec::new(),
            rr_cursor: 0,
        }
    }

    fn find_service_idx(&self, name: &str) -> Result<usize, usize> {
        self.services
            .binary_search_by(|s| s.name.as_str().cmp(name))
    }

    fn get_service(&self, name: &str) -> Option<&ManagedService> {
        let idx = self.find_service_idx(name).ok()?;
        Some(&self.services[idx])
    }

    fn get_service_mut(&mut self, name: &str) -> Option<&mut ManagedService> {
        let idx = self.find_service_idx(name).ok()?;
        Some(&mut self.services[idx])
    }

    fn get_or_insert_service_mut(&mut self, manifest: &DriverManifest) -> &mut ManagedService {
        match self.find_service_idx(&manifest.name) {
            Ok(idx) => &mut self.services[idx],
            Err(pos) => {
                self.services
                    .insert(pos, ManagedService::new(manifest, Vec::new()));
                &mut self.services[pos]
            }
        }
    }

    fn retire_replies(&mut self, name: &str, replies: impl IntoIterator<Item = ServiceReply>) {
        retire_replies_shared(
            &mut self.retired_replies,
            MAX_RETIRED_REPLIES,
            name,
            replies,
        );
    }

    fn find_retired_reply(&self, name: &str, req_id: u64) -> Option<&ServiceReply> {
        find_retired_reply_shared(&self.retired_replies, name, |r| r.req_id == req_id)
    }

    fn prune_inactive_history(&mut self, preserve_name: Option<&str>) {
        while self.services.len() >= MAX_INSTALLED_DRIVERS {
            let evict_idx = self.services.iter().position(|s| {
                preserve_name != Some(s.name.as_str())
                    && s.running.is_none()
                    && matches!(
                        s.policy.state,
                        ServiceRunState::Stopped | ServiceRunState::Faulted
                    )
            });
            let Some(idx) = evict_idx else {
                break;
            };
            let old = self.services.remove(idx);
            self.retire_replies(&old.name, old.archived_replies);
        }
    }

    fn active_or_reserved_count(&self, exclude_name: Option<&str>) -> usize {
        self.services
            .iter()
            .filter(|s| {
                exclude_name != Some(s.name.as_str())
                    && (s.running.is_some() || s.policy.state == ServiceRunState::Backoff)
            })
            .count()
    }

    fn check_usb_free(
        &self,
        requested: &[(u64, u8)],
        exclude_service: Option<&str>,
    ) -> Result<(), String> {
        for svc in &self.services {
            if exclude_service == Some(svc.name.as_str()) {
                continue;
            }
            let Some(ref run) = svc.running else {
                continue;
            };
            for &(inst, iface) in requested {
                if run.pinned_usb.contains(&(inst, iface)) {
                    return Err(format_usb_iface_claimed_err(inst, iface, Some(&svc.name)));
                }
            }
        }
        Ok(())
    }

    fn running_count(&self) -> usize {
        self.services.iter().filter(|s| s.running.is_some()).count()
    }
}

static SERVICES: std::sync::Mutex<ServiceSupervisor> =
    std::sync::Mutex::new(ServiceSupervisor::new());
static NEXT_SERVICE_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_SERVICE_REQ_ID: AtomicU64 = AtomicU64::new(1);

fn supervisor() -> std::sync::MutexGuard<'static, ServiceSupervisor> {
    SERVICES.lock().unwrap_or_else(|e| e.into_inner())
}

fn default_service_args(name: &str) -> Vec<String> {
    vec![String::from(name), String::from("service")]
}

fn load_verified_service_elf(manifest: &DriverManifest) -> Result<Vec<u8>, String> {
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

fn load_verified_service_manifest_and_elf(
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

fn spawn_service_process(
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

// Checks whether any requested USB `(instance_id, interface)` pair is already owned by an active
// persistent Ring-3 driver service.
pub(crate) fn check_usb_interfaces_available(requested: &[(u64, u8)]) -> Result<(), String> {
    if requested.is_empty() {
        return Ok(());
    }
    supervisor().check_usb_free(requested, None)
}

// Queues persisted `launch_mode == Service` drivers for lazy post-frame boot autostart.
pub(crate) fn queue_boot_services(targets: Vec<(String, u32, [u8; 32])>) {
    let mut sup = supervisor();
    sup.boot_queue.clear();
    for (name, revision, elf_sha256) in targets {
        sup.boot_queue.push_back(BootServiceTarget {
            name,
            revision,
            elf_sha256,
        });
    }
}

// Stops and tears down any running or backoff-scheduled service for `name` BEFORE an upgrade,
// rollback, or uninstall mutates the persistent registry.
pub(crate) fn stop_for_lifecycle_change(name: &str, reason: &str) {
    let mut sup_guard = supervisor();
    let sup = &mut *sup_guard;
    sup.boot_queue.retain(|t| t.name != name);
    let Ok(idx) = sup.find_service_idx(name) else {
        return;
    };
    let snap = sup.services[idx].teardown_running(0, None, 0, reason, &mut sup.teardown_scratch);
    let hw_quarantined = snap
        .as_ref()
        .is_some_and(ServiceTeardownSnapshot::hardware_quarantined);
    sup.services[idx].policy.on_manual_stop(hw_quarantined);
    if let Some(ref s) = snap {
        kprintln!(
            "[driver] service '{}' stopped ({reason}) revoked={} active_grants_after={} leaked={}",
            name,
            s.total_revoked,
            s.active_grants_after,
            s.leaked_bytes
        );
    }
    if sup.services[idx].policy.state != ServiceRunState::Quarantined {
        let removed = sup.services.remove(idx);
        sup.retire_replies(name, removed.archived_replies);
    }
}

// Cooperatively ticks boot service autostart, due crash-restart backoffs, and active persistent
// Ring-3 driver services. Returns `true` ONLY when active work (boot queue, due restart, startup
// burst, or pending/in-flight IPC) needs immediate continuation without entering HLT idle.
pub(crate) fn poll() -> bool {
    let mut sup = supervisor();
    let now_ns = cpu::now_nanos();
    let mut busy = false;

    // 1. Lazy boot autostart: launch at most one persisted service per tick after first frame.
    if let Some(target) = sup.boot_queue.pop_front() {
        // Distinguish genuinely stale targets (uninstalled/upgraded/rolled back before dequeue)
        // from real boot failures on a verified current identity (slot cap, unreadable/corrupt
        // ELF, SHA-256 mismatch, policy rejection, or spawn failure).
        if let Some(manifest) = driver_host::installed_manifest_for_service(&target.name)
            && manifest.launch_mode == DriverLaunchMode::Service
            && manifest.revision == target.revision
            && manifest.elf_sha256 == target.elf_sha256
        {
            let launch_res = validate_can_start(&sup, &manifest.name)
                .and_then(|()| load_verified_service_elf(&manifest))
                .and_then(|elf| {
                    let args = default_service_args(&manifest.name);
                    let run = spawn_service_process(&sup, &manifest, &elf, args.clone())?;
                    Ok((args, run))
                });
            sup.prune_inactive_history(Some(&manifest.name));
            let entry = sup.get_or_insert_service_mut(&manifest);
            entry.revision = manifest.revision;
            entry.elf_sha256 = manifest.elf_sha256;
            match launch_res {
                Ok((args, run)) => {
                    entry.args = args;
                    let inst = run.instance_id;
                    if entry.policy.on_manual_start().is_ok() {
                        entry.last_instance_id = inst;
                        entry.last_error = None;
                        entry.running = Some(run);
                        kprintln!(
                            "[driver] Persistent service '{}' rev={} started (boot autostart, instance={})",
                            manifest.name,
                            manifest.revision,
                            inst
                        );
                        driver_host::record_service_receipt(
                            "boot_service_start",
                            &manifest,
                            true,
                            None,
                            format_service_instance_detail("persistent service started", inst),
                        );
                        busy = true;
                    }
                }
                Err(err) => {
                    if entry.policy.state != ServiceRunState::Quarantined {
                        entry.policy.state = ServiceRunState::Faulted;
                    }
                    kprintln!(
                        "[driver] Persistent service '{}' boot autostart failed: {}",
                        manifest.name,
                        err
                    );
                    driver_host::record_service_receipt(
                        "boot_service_start",
                        &manifest,
                        false,
                        None,
                        truncate_utf8_bytes(&err, MAX_RECEIPT_DETAIL_BYTES),
                    );
                    entry.last_error = Some(err);
                }
            }
        }
        if !sup.boot_queue.is_empty() {
            busy = true;
        }
    }

    // 2. Collect due backoff restarts by index (zero String clones per tick).
    let mut due_indices = core::mem::take(&mut sup.due_scratch);
    due_indices.clear();
    for (idx, s) in sup.services.iter().enumerate() {
        if s.running.is_none() && s.policy.restart_due(now_ns) {
            due_indices.push(idx);
        }
    }
    if !due_indices.is_empty() {
        for idx in due_indices.drain(..) {
            let Some(s) = sup.services.get(idx) else {
                continue;
            };
            let rev = s.revision;
            let sha = s.elf_sha256;
            let launch_res = load_verified_service_manifest_and_elf(&s.name, Some((rev, sha)))
                .and_then(|(manifest, elf)| {
                    let args = s.args.clone();
                    let run = spawn_service_process(&sup, &manifest, &elf, args)?;
                    Ok((manifest, run))
                });
            if let Some(svc) = sup.services.get_mut(idx) {
                match launch_res {
                    Ok((manifest, run)) => {
                        let inst = run.instance_id;
                        svc.policy.on_restart_launched();
                        svc.last_instance_id = inst;
                        svc.last_error = None;
                        svc.running = Some(run);
                        kprintln!(
                            "[driver] service '{}' restarted (attempt={}/{}, instance={})",
                            svc.name,
                            svc.policy.restarts,
                            svc.policy.max_restarts,
                            inst
                        );
                        driver_host::record_service_receipt(
                            "service_restart",
                            &manifest,
                            true,
                            None,
                            format_driver_service_restarted_detail(
                                svc.policy.restarts,
                                svc.policy.max_restarts,
                                inst,
                            ),
                        );
                        busy = true;
                    }
                    Err(err) => {
                        let dec = svc.policy.on_restart_failed(now_ns, false);
                        kprintln!(
                            "[driver] service '{}' restart failed: {} -> {:?}",
                            svc.name,
                            err,
                            dec
                        );
                        svc.last_error = Some(err);
                    }
                }
            }
        }
    }
    sup.due_scratch = due_indices;

    // 3. Round-robin step running services without allocating a key vector on every tick.
    let total = sup.services.len();
    if total == 0 {
        return busy;
    }
    let start_idx = sup.rr_cursor % total;
    sup.rr_cursor = sup.rr_cursor.wrapping_add(1);

    let sup_inner = &mut *sup;
    let teardown_scratch = &mut sup_inner.teardown_scratch;
    let mut pending_rollbacks: Vec<(String, u64)> = Vec::new();
    for svc in sup_inner.services[start_idx..].iter_mut() {
        step_one_service(
            svc,
            now_ns,
            &mut busy,
            teardown_scratch,
            &mut pending_rollbacks,
        );
    }
    for svc in sup_inner.services[..start_idx].iter_mut() {
        step_one_service(
            svc,
            now_ns,
            &mut busy,
            teardown_scratch,
            &mut pending_rollbacks,
        );
    }

    drop(sup);

    // Execute automated watchdog rollbacks strictly outside the `SERVICES` lock to preserve the
    // `SERVICES -> HOST` lock ordering and keep ESP FAT32 persistence lock-free.
    for (name, watchdog_ns) in pending_rollbacks {
        if execute_automated_rollback(&name, watchdog_ns) {
            busy = true;
        }
    }

    busy
}

fn execute_automated_rollback(name: &str, watchdog_ns: u64) -> bool {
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

fn step_one_service(
    svc: &mut ManagedService,
    now_ns: u64,
    busy: &mut bool,
    teardown_scratch: &mut Vec<ServiceReply>,
    pending_rollbacks: &mut Vec<(String, u64)>,
) {
    // Proactive kernel hardware-IOMMU fault check: kill a hostile persistent PCI driver even
    // if it never voluntarily exits after firing out-of-bounds DMA.
    if handle_iommu_fault_if_detected(svc, now_ns, teardown_scratch) {
        return;
    }
    let Some(run) = svc.running.as_mut() else {
        svc.in_flight_started = None;
        return;
    };

    // Automated watchdog enforcement for stalled/hung Ring-3 services with an in-flight IPC call.
    if svc.watchdog_ns > 0 {
        let in_flight = run
            .proc
            .service_ipc()
            .and_then(ServiceChannel::in_flight_id);
        match in_flight {
            Some(req_id) => {
                let started = match svc.in_flight_started {
                    Some((tracked_id, ts)) if tracked_id == req_id => ts,
                    _ => {
                        svc.in_flight_started = Some((req_id, now_ns));
                        now_ns
                    }
                };
                if now_ns.saturating_sub(started) >= svc.watchdog_ns {
                    svc.in_flight_started = None;
                    let snap = svc
                        .teardown_running(-1, None, 0, "watchdog timeout", teardown_scratch)
                        .unwrap_or_default();
                    let hw_quarantined = snap.hardware_quarantined();
                    let _ = svc.policy.on_unexpected_exit(now_ns, hw_quarantined);
                    let name = svc.name.as_str();
                    kprintln!(
                        "[driver] service '{}' killed by watchdog (revoked={} active_grants_after={} leaked={})",
                        name,
                        snap.total_revoked,
                        snap.active_grants_after,
                        snap.leaked_bytes
                    );
                    let can_rollback = svc.auto_rollback
                        && !hw_quarantined
                        && driver_host::installed_manifest_for_service(name)
                            .is_some_and(|m| m.rollback_revision.is_some());
                    if let Some(manifest) = driver_host::installed_manifest_for_service(name) {
                        driver_host::record_service_receipt(
                            "service_watchdog",
                            &manifest,
                            false,
                            None,
                            format_driver_service_fault_detail(
                                "watchdog timeout",
                                snap.total_revoked,
                                snap.active_grants_after,
                                snap.leaked_bytes,
                                svc.policy.state.as_str(),
                            ),
                        );
                    }
                    svc.last_error = Some(String::from("watchdog timeout"));
                    if can_rollback {
                        svc.policy.on_manual_stop(false);
                        pending_rollbacks.push((svc.name.clone(), svc.watchdog_ns));
                    }
                    return;
                }
            }
            None => svc.in_flight_started = None,
        }
    }

    let Some(run) = svc.running.as_mut() else {
        return;
    };

    let has_ipc = run.proc.service_ipc().is_some_and(ServiceChannel::has_work);
    let has_irq = run.proc.pci_has_pending_irq();
    let startup_burst = run.startup_slices < SERVICE_STARTUP_BURST_SLICES && !run.idle_yielded;
    let poll_due =
        !run.idle_yielded || now_ns.saturating_sub(run.last_step_ns) >= SERVICE_IDLE_POLL_NS;

    if !has_ipc && !has_irq && !startup_burst && !poll_due {
        return;
    }

    run.last_step_ns = now_ns;
    run.startup_slices = run.startup_slices.saturating_add(1);
    let step_res = run
        .proc
        .step_service_slice(&mut run.workspace, SERVICE_SLICE_MS);
    match step_res {
        Ok(ServiceStepOutcome::IdleYielded) => {
            run.idle_yielded = true;
            let _ = handle_iommu_fault_if_detected(svc, now_ns, teardown_scratch);
        }
        Ok(ServiceStepOutcome::Running) => {
            run.idle_yielded = false;
            let keep_busy = has_ipc || has_irq || run.startup_slices < SERVICE_STARTUP_BURST_SLICES;
            if handle_iommu_fault_if_detected(svc, now_ns, teardown_scratch) {
                return;
            }
            if keep_busy {
                *busy = true;
            }
        }
        Ok(ServiceStepOutcome::Exited {
            exit_code,
            fault_vector,
            fault_rip,
        }) => {
            svc.in_flight_started = None;
            let reason = format_driver_service_terminated_reason(exit_code, fault_vector);
            // CRITICAL: teardown_running revokes every grant, tears down PCI/IOMMU/MSI,
            // quiesces USB, and frees all Ring-3 pages BEFORE restart policy runs.
            let snap = svc
                .teardown_running(
                    exit_code,
                    fault_vector,
                    fault_rip,
                    &reason,
                    teardown_scratch,
                )
                .unwrap_or_default();
            let hw_quarantined = snap.hardware_quarantined();
            let dec = svc.policy.on_unexpected_exit(now_ns, hw_quarantined);
            let name = svc.name.as_str();
            kprintln!(
                "[driver] service '{}' terminated exit={} fault={:?} revoked={} active_grants_after={} leaked={} hw_quarantined={} -> {:?}",
                name,
                exit_code,
                fault_vector,
                snap.total_revoked,
                snap.active_grants_after,
                snap.leaked_bytes,
                hw_quarantined,
                dec
            );
            let can_rollback = svc.auto_rollback
                && !hw_quarantined
                && (fault_vector.is_some() || exit_code != 0)
                && driver_host::installed_manifest_for_service(name)
                    .is_some_and(|m| m.rollback_revision.is_some());
            if let Some(manifest) = driver_host::installed_manifest_for_service(name) {
                driver_host::record_service_receipt(
                    "service_fault",
                    &manifest,
                    false,
                    fault_vector,
                    format_driver_service_fault_detail(
                        &reason,
                        snap.total_revoked,
                        snap.active_grants_after,
                        snap.leaked_bytes,
                        svc.policy.state.as_str(),
                    ),
                );
            }
            svc.last_error = Some(reason);
            if can_rollback {
                svc.policy.on_manual_stop(false);
                pending_rollbacks.push((svc.name.clone(), svc.watchdog_ns));
            }
        }
        Err(err) => {
            svc.in_flight_started = None;
            let snap = svc
                .teardown_running(-1, None, 0, &err, teardown_scratch)
                .unwrap_or_default();
            let _ = svc
                .policy
                .on_unexpected_exit(now_ns, snap.hardware_quarantined());
            svc.last_error = Some(err);
        }
    }
}

/// Starts a persistent Ring-3 driver service for an installed `launch_mode == Service` driver.
pub fn start_json(body: &str) -> Result<String, String> {
    let mut scratch = String::new();
    let req = parse_driver_service_start_request(body, &mut scratch)?;
    let name = req.name;
    let args = req.args.unwrap_or_else(|| default_service_args(name));
    let watchdog_ms = cranos_runtime::tool_json_hotpath::extract_json_u64(body, "watchdog_ms")
        .map_or(0, |ms| ms.clamp(50, 30_000));
    let auto_rollback = cranos_runtime::tool_json_hotpath::extract_json_bool(body, "auto_rollback")
        .unwrap_or(false);

    validate_can_start(&supervisor(), name)?;
    let (manifest, elf) = load_verified_service_manifest_and_elf(name, None)?;
    let mut sup = supervisor();
    validate_can_start(&sup, name)?;

    let run = spawn_service_process(&sup, &manifest, &elf, args.clone())?;
    let instance_id = run.instance_id;
    let active_grants = run.proc.active_grant_count();
    sup.prune_inactive_history(Some(&manifest.name));
    let entry = sup.get_or_insert_service_mut(&manifest);
    entry.policy.on_manual_start()?;
    entry.revision = manifest.revision;
    entry.elf_sha256 = manifest.elf_sha256;
    entry.args = args;
    entry.watchdog_ns = watchdog_ms.saturating_mul(1_000_000);
    entry.auto_rollback = auto_rollback;
    entry.in_flight_started = None;
    entry.last_instance_id = instance_id;
    entry.last_error = None;
    entry.running = Some(run);
    sup.boot_queue.retain(|t| t.name != manifest.name);
    drop(sup);

    driver_host::record_service_receipt(
        "service_start",
        &manifest,
        true,
        None,
        format_service_instance_detail("started persistent service", instance_id),
    );
    kprintln!(
        "[driver] Persistent service '{}' rev={} started (instance={})",
        manifest.name,
        manifest.revision,
        instance_id
    );
    let mut out = String::with_capacity(128 + manifest.name.len());
    write_driver_service_start_ok_json(
        &manifest.name,
        manifest.revision,
        instance_id,
        active_grants,
        process::allocated(),
        &mut out,
    );
    Ok(out)
}

/// Stops a running or backoff-scheduled persistent Ring-3 driver service cleanly, revoking every
/// capability grant and releasing all hardware leases and Ring-3 pages immediately.
pub fn stop_json(body: &str) -> Result<String, String> {
    let mut scratch = String::new();
    let name = parse_named_driver_request(
        body,
        &mut scratch,
        "invalid service_stop JSON",
        "service_stop payload must be a JSON object",
    )?;

    let mut sup_guard = supervisor();
    let sup = &mut *sup_guard;
    let before_q = sup.boot_queue.len();
    sup.boot_queue.retain(|t| t.name != name);
    let cancelled_queued = sup.boot_queue.len() < before_q;
    let (was_running, snap, hw_quarantined, final_state, inst) =
        if let Ok(idx) = sup.find_service_idx(name) {
            let svc = &mut sup.services[idx];
            let was_running = svc.running.is_some();
            let snap = svc
                .teardown_running(0, None, 0, "service stopped", &mut sup.teardown_scratch)
                .unwrap_or_default();
            let hw_quarantined = snap.hardware_quarantined();
            svc.policy.on_manual_stop(hw_quarantined);
            (
                was_running,
                snap,
                hw_quarantined,
                svc.policy.state.as_str(),
                svc.last_instance_id,
            )
        } else if cancelled_queued {
            (
                false,
                ServiceTeardownSnapshot::default(),
                false,
                ServiceRunState::Stopped.as_str(),
                0,
            )
        } else {
            return Err(join3("driver service '", name, "' is not registered"));
        };
    drop(sup_guard);

    if let Some(manifest) = driver_host::installed_manifest_for_service(name) {
        driver_host::record_service_receipt(
            "service_stop",
            &manifest,
            true,
            None,
            format_driver_service_stop_detail(
                was_running,
                cancelled_queued,
                snap.total_revoked,
                snap.active_grants_after,
                snap.leaked_bytes,
                final_state,
            ),
        );
    }
    kprintln!(
        "[driver] service '{}' stopped (was_running={} cancelled_queued={} revoked={} active_grants_after={} leaked={} state={})",
        name,
        was_running,
        cancelled_queued,
        snap.total_revoked,
        snap.active_grants_after,
        snap.leaked_bytes,
        final_state
    );
    let mut out = String::with_capacity(256 + name.len());
    write_driver_service_stop_ok_json(
        &DriverServiceStopView {
            name,
            was_running,
            cancelled_queued,
            instance_id: inst,
            state: final_state,
            exit_code: snap.exit_code,
            total_revoked: snap.total_revoked,
            active_grants_after: snap.active_grants_after,
            leaked_bytes: snap.leaked_bytes,
            iommu_quarantined: hw_quarantined,
            flr_attempted: snap.iommu_flr_attempted,
            flr_ok: snap.iommu_flr_ok,
            allocated_bytes: process::allocated(),
        },
        &mut out,
    );
    Ok(out)
}

/// Enqueues a live IPC request into a running persistent Ring-3 driver service without respawning.
pub fn call_json(body: &str) -> Result<String, String> {
    let mut scratch = String::new();
    let req = parse_driver_service_call_request(body, &mut scratch)?;
    let name = req.name;
    let payload_text = req.payload;
    let payload_hex = req.payload_hex;

    let mut sup_guard = supervisor();
    let sup = &mut *sup_guard;
    let payload_slice: &[u8] = match (payload_text, payload_hex) {
        (Some(text), None) => text.as_bytes(),
        (None, Some(hex)) => {
            decode_hex_bytes_into(hex, SVC_MAX_PAYLOAD_LEN, &mut sup.hex_scratch)?;
            sup.hex_scratch.as_slice()
        }
        (Some(_), Some(_)) => {
            return Err(String::from(
                "specify either 'payload' or 'payload_hex', not both",
            ));
        }
        (None, None) => {
            return Err(String::from("'payload' or 'payload_hex' string required"));
        }
    };

    let Ok(idx) = sup.services.binary_search_by(|s| s.name.as_str().cmp(name)) else {
        return Err(join3("driver service '", name, "' is not running"));
    };
    let svc = &mut sup.services[idx];
    let Some(run) = svc.running.as_mut() else {
        return Err(format_driver_service_not_running_state(
            name,
            svc.policy.state.as_str(),
        ));
    };
    let req_id = NEXT_SERVICE_REQ_ID.fetch_add(1, Ordering::Relaxed);
    let ch = run
        .proc
        .service_ipc_mut()
        .ok_or_else(|| String::from("service IPC channel unavailable"))?;
    ch.enqueue_request_slice(req_id, payload_slice)
        .map_err(String::from)?;
    run.idle_yielded = false;
    let instance_id = run.instance_id;
    let mut out = String::with_capacity(80 + name.len());
    write_driver_service_call_ok_json(name, req_id, instance_id, &mut out);
    Ok(out)
}

fn format_completed_reply_json(name: &str, rep: &ServiceReply) -> String {
    let err_len = rep.error.as_deref().map_or(4, |e| e.len() + 2);
    let mut out = String::with_capacity(140 + name.len() + rep.payload.len() * 3 + err_len);
    write_driver_service_reply_json(name, rep, &mut out);
    out
}

/// Polls the status or completed reply for an IPC request previously submitted via `service_call`.
pub fn reply_json(name: &str, req_id: u64) -> String {
    let sup = supervisor();
    if let Some(svc) = sup.get_service(name) {
        if let Some(rep) = svc.find_reply(req_id) {
            return format_completed_reply_json(name, rep);
        }
        if svc.is_req_pending(req_id) {
            let inst = svc
                .running
                .as_ref()
                .map_or(svc.last_instance_id, |r| r.instance_id);
            let mut out = String::with_capacity(112 + name.len());
            write_driver_service_pending_reply_json(
                name,
                req_id,
                inst,
                svc.policy.state.as_str(),
                &mut out,
            );
            return out;
        }
    }
    if let Some(rep) = sup.find_retired_reply(name, req_id) {
        return format_completed_reply_json(name, rep);
    }
    let known = sup.find_service_idx(name).is_ok();
    let mut out = String::with_capacity(96 + name.len());
    write_driver_service_unknown_reply_json(name, req_id, known, &mut out);
    out
}

/// Cancels a queued or in-flight IPC request on a running persistent Ring-3 driver service.
pub fn cancel_call_json(body: &str) -> Result<String, String> {
    let mut scratch = String::new();
    let req = parse_driver_service_cancel_request(body, &mut scratch)?;
    let name = req.name;
    let req_id = req.req_id;
    let mut sup = supervisor();
    let cancelled = sup
        .get_service_mut(name)
        .and_then(|s| s.running.as_mut())
        .and_then(|r| r.proc.service_ipc_mut())
        .is_some_and(|ch| ch.cancel_request(req_id));
    let mut out = String::with_capacity(80 + name.len());
    write_driver_service_cancel_ok_json(name, req_id, cancelled, &mut out);
    Ok(out)
}

// Returns active running persistent driver service count without serializing telemetry JSON.
pub(crate) fn running_count_snapshot() -> usize {
    supervisor().running_count()
}

// Streams JSON telemetry array elements for all managed persistent Ring-3 driver services into
// `items_out` with zero per-service intermediate `String` or `Vec<String>` allocations.
// Called BEFORE acquiring `HOST` in `driver_host::status_json`.
pub(crate) fn status_snapshot_into(items_out: &mut String) -> (usize, usize) {
    let sup = supervisor();
    let autostart_pending = sup.boot_queue.len();
    let mut running_count = 0usize;
    items_out.reserve(sup.services.len() * 384);
    for (idx, s) in sup.services.iter().enumerate() {
        if idx > 0 {
            items_out.push(',');
        }
        let (
            running,
            instance_id,
            active_grants,
            granted_ops,
            denied,
            cpu_ns,
            slices,
            pending_reqs,
            iommu_active,
            proc_bytes,
        ) = match s.running.as_ref() {
            Some(r) => {
                running_count += 1;
                (
                    true,
                    r.instance_id,
                    r.proc.active_grant_count(),
                    r.proc.granted_ops(),
                    r.proc.unauthorized_attempts(),
                    r.proc.cpu_ns(),
                    r.proc.slices(),
                    r.proc.service_ipc().map_or(0, ServiceChannel::pending_len),
                    r.proc.pci_active_iommu(),
                    r.proc.bytes(),
                )
            }
            None => (
                false,
                s.last_instance_id,
                0,
                s.last_teardown.granted_ops,
                s.last_teardown.unauthorized_attempts,
                0,
                0,
                0,
                false,
                0,
            ),
        };
        write_driver_service_status_item_json(
            &DriverServiceStatusView {
                name: &s.name,
                revision: s.revision,
                state: s.policy.state.as_str(),
                running,
                instance_id,
                restarts: s.policy.restarts,
                max_restarts: s.policy.max_restarts,
                faults: s.policy.faults,
                requests_handled: s.current_requests_handled(),
                pending_requests: pending_reqs,
                active_grants,
                granted_ops,
                unauthorized_attempts: denied,
                iommu_active,
                process_bytes: proc_bytes,
                cpu_ns,
                slices,
                last_exit_code: s.last_teardown.exit_code,
                last_fault_vector: s.last_teardown.fault_vector,
                last_revoked: s.last_teardown.total_revoked,
                last_leaked_bytes: s.last_teardown.leaked_bytes,
                last_iommu_quarantined: s.last_teardown.hardware_quarantined(),
                last_flr_attempted: s.last_teardown.iommu_flr_attempted,
                last_flr_ok: s.last_teardown.iommu_flr_ok,
                last_error: s.last_error.as_deref(),
            },
            items_out,
        );
    }
    (running_count, autostart_pending)
}
