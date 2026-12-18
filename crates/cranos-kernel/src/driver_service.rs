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

use alloc::{
    collections::{BTreeMap, VecDeque},
    format,
    string::String,
    vec,
    vec::Vec,
};
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_boot_info::digest::sha256;
use cranos_runtime::driver_sdk::{
    DriverLaunchMode, DriverManifest, GrantTable, MAX_INSTALLED_DRIVERS, MAX_RECEIPT_DETAIL_BYTES,
    driver_elf_filename, truncate_utf8_bytes,
};
use cranos_runtime::driver_service::{
    MAX_DRIVER_SERVICES, MAX_SERVICE_RESTARTS, SVC_MAX_COMPLETED_REPLIES, SVC_MAX_PAYLOAD_LEN,
    ServiceChannel, ServiceReply, ServiceRestartPolicy, ServiceRunState, decode_hex_bytes,
    encode_hex_bytes,
};
use cranos_runtime::worker::{DEFAULT_MEMORY_LIMIT, Workspace};

use crate::driver_host::{
    self, MAX_DRIVER_ELF_BYTES, PciDriverBinding, UsbInterfaceQuiesceGuard,
};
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

#[derive(Clone, Debug, Default)]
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
        }
    }

    fn push_archived_reply(&mut self, reply: ServiceReply) {
        while self.archived_replies.len() >= SVC_MAX_COMPLETED_REPLIES {
            let _ = self.archived_replies.pop_front();
        }
        self.archived_replies.push_back(reply);
    }

    fn find_reply(&self, req_id: u64) -> Option<ServiceReply> {
        if let Some(ref run) = self.running
            && let Some(ch) = run.proc.service_ipc()
            && let Some(rep) = ch.peek_reply(req_id)
        {
            return Some(rep.clone());
        }
        self.archived_replies
            .iter()
            .rev()
            .find(|r| r.req_id == req_id)
            .cloned()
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

    /// Unconditionally aborts IPC callers, revokes every capability grant, tears down
    /// PCI/IOMMU/MSI and quiesces USB interfaces, and frees every Ring-3 page before returning.
    fn teardown_running(
        &mut self,
        exit_code: i32,
        fault_vector: Option<u64>,
        fault_rip: u64,
        abort_reason: &str,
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
            let _ = ch.abort_all(abort_reason);
            for rep in ch.drain_completed() {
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
        self.last_teardown = snap.clone();
        Some(snap)
    }
}

fn validate_can_start(sup: &ServiceSupervisor, name: &str) -> Result<(), String> {
    if let Some(existing) = sup.services.get(name) {
        if existing.running.is_some() {
            return Err(format!("driver service '{name}' is already running"));
        }
        if existing.policy.state == ServiceRunState::Quarantined {
            return Err(format!(
                "driver service '{name}' is hardware-quarantined until reboot"
            ));
        }
    }
    if sup.active_or_reserved_count(Some(name)) >= MAX_DRIVER_SERVICES {
        return Err(format!(
            "maximum persistent driver services ({MAX_DRIVER_SERVICES}) reached"
        ));
    }
    Ok(())
}

fn handle_iommu_fault_if_detected(svc: &mut ManagedService, name: &str, now_ns: u64) -> bool {
    if !svc
        .running
        .as_ref()
        .is_some_and(|run| run.proc.pci_has_iommu_fault())
    {
        return false;
    }
    let snap = svc
        .teardown_running(-1, Some(0xFE), 0, "hardware IOMMU fault")
        .unwrap_or_default();
    let _ = svc.policy.on_unexpected_exit(now_ns, true);
    svc.last_error = Some(String::from("hardware IOMMU fault quarantined service"));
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
            format!(
                "quarantined on hardware IOMMU fault (evts={} revoked={} leaked={})",
                snap.iommu_evt_count, snap.total_revoked, snap.leaked_bytes
            ),
        );
    }
    true
}

struct ServiceSupervisor {
    services: BTreeMap<String, ManagedService>,
    boot_queue: VecDeque<BootServiceTarget>,
    retired_replies: VecDeque<(String, ServiceReply)>,
    rr_cursor: usize,
}

impl ServiceSupervisor {
    const fn new() -> Self {
        Self {
            services: BTreeMap::new(),
            boot_queue: VecDeque::new(),
            retired_replies: VecDeque::new(),
            rr_cursor: 0,
        }
    }

    fn push_retired_reply(&mut self, name: &str, reply: ServiceReply) {
        while self.retired_replies.len() >= MAX_RETIRED_REPLIES {
            let _ = self.retired_replies.pop_front();
        }
        self.retired_replies
            .push_back((String::from(name), reply));
    }

    fn find_retired_reply(&self, name: &str, req_id: u64) -> Option<ServiceReply> {
        self.retired_replies
            .iter()
            .rev()
            .find(|(n, r)| n == name && r.req_id == req_id)
            .map(|(_, r)| r.clone())
    }

    fn prune_inactive_history(&mut self, preserve_name: Option<&str>) {
        while self.services.len() >= MAX_INSTALLED_DRIVERS {
            let evict_key = self
                .services
                .iter()
                .find(|(n, s)| {
                    preserve_name != Some(n.as_str())
                        && s.running.is_none()
                        && matches!(
                            s.policy.state,
                            ServiceRunState::Stopped | ServiceRunState::Faulted
                        )
                })
                .map(|(n, _)| n.clone());
            let Some(key) = evict_key else {
                break;
            };
            if let Some(old) = self.services.remove(&key) {
                for rep in old.archived_replies {
                    self.push_retired_reply(&key, rep);
                }
            }
        }
    }

    fn active_or_reserved_count(&self, exclude_name: Option<&str>) -> usize {
        self.services
            .iter()
            .filter(|(n, s)| {
                exclude_name != Some(n.as_str())
                    && (s.running.is_some() || s.policy.state == ServiceRunState::Backoff)
            })
            .count()
    }

    fn check_usb_free(
        &self,
        requested: &[(u64, u8)],
        exclude_service: Option<&str>,
    ) -> Result<(), String> {
        for (name, svc) in &self.services {
            if exclude_service == Some(name.as_str()) {
                continue;
            }
            let Some(ref run) = svc.running else {
                continue;
            };
            for &(inst, iface) in requested {
                if run.pinned_usb.contains(&(inst, iface)) {
                    return Err(format!(
                        "USB interface (instance={inst}, iface={iface}) already claimed by active driver service '{name}'"
                    ));
                }
            }
        }
        Ok(())
    }

    fn running_count(&self) -> usize {
        self.services.values().filter(|s| s.running.is_some()).count()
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
        .map_err(|e| format!("service manifest policy rejected: {e:?}"))?;
    let elf_path = format!(
        "/esp/EFI/cranos/{}",
        driver_elf_filename(&manifest.elf_sha256)
    );
    let elf = fat32::read_complete(&elf_path, MAX_DRIVER_ELF_BYTES)
        .map_err(|e| format!("service driver binary {elf_path} unreadable: {e}"))?;
    if sha256(&elf) != manifest.elf_sha256 {
        return Err(format!("SHA-256 mismatch on {elf_path}"));
    }
    Ok(elf)
}

fn load_verified_service_manifest_and_elf(
    name: &str,
    expected_identity: Option<(u32, [u8; 32])>,
) -> Result<(DriverManifest, Vec<u8>), String> {
    let manifest = driver_host::installed_manifest_for_service(name)
        .ok_or_else(|| format!("driver '{name}' is not installed"))?;
    if manifest.launch_mode != DriverLaunchMode::Service {
        return Err(format!(
            "driver '{name}' is not installed with launch_mode='service'"
        ));
    }
    if let Some((exp_rev, exp_sha)) = expected_identity
        && (manifest.revision != exp_rev || manifest.elf_sha256 != exp_sha)
    {
        return Err(format!(
            "installed identity for '{name}' changed before service start"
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

/// Checks whether any requested USB `(instance_id, interface)` pair is already owned by an active
/// persistent Ring-3 driver service.
pub(crate) fn check_usb_interfaces_available(requested: &[(u64, u8)]) -> Result<(), String> {
    if requested.is_empty() {
        return Ok(());
    }
    supervisor().check_usb_free(requested, None)
}

/// Queues persisted `launch_mode == Service` drivers for lazy post-frame boot autostart.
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

/// Stops and tears down any running or backoff-scheduled service for `name` BEFORE an upgrade,
/// rollback, or uninstall mutates the persistent registry.
pub(crate) fn stop_for_lifecycle_change(name: &str, reason: &str) {
    let mut sup = supervisor();
    sup.boot_queue.retain(|t| t.name != name);
    let Some(svc) = sup.services.get_mut(name) else {
        return;
    };
    let snap = svc.teardown_running(0, None, 0, reason);
    let hw_quarantined = snap
        .as_ref()
        .is_some_and(ServiceTeardownSnapshot::hardware_quarantined);
    svc.policy.on_manual_stop(hw_quarantined);
    if let Some(ref s) = snap {
        kprintln!(
            "[driver] service '{}' stopped ({reason}) revoked={} active_grants_after={} leaked={}",
            name,
            s.total_revoked,
            s.active_grants_after,
            s.leaked_bytes
        );
    }
    if svc.policy.state != ServiceRunState::Quarantined
        && let Some(removed) = sup.services.remove(name)
    {
        for rep in removed.archived_replies {
            sup.push_retired_reply(name, rep);
        }
    }
}

/// Cooperatively ticks boot service autostart, due crash-restart backoffs, and active persistent
/// Ring-3 driver services. Returns `true` ONLY when active work (boot queue, due restart, startup
/// burst, or pending/in-flight IPC) needs immediate continuation without entering HLT idle.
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
            let args = default_service_args(&manifest.name);
            let launch_res = validate_can_start(&sup, &manifest.name)
                .and_then(|()| load_verified_service_elf(&manifest))
                .and_then(|elf| spawn_service_process(&sup, &manifest, &elf, args.clone()));
            sup.prune_inactive_history(Some(&manifest.name));
            let entry = sup
                .services
                .entry(manifest.name.clone())
                .or_insert_with(|| ManagedService::new(&manifest, args.clone()));
            entry.revision = manifest.revision;
            entry.elf_sha256 = manifest.elf_sha256;
            entry.args = args;
            match launch_res {
                Ok(run) => {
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
                            format!("persistent service started (instance={inst})"),
                        );
                        busy = true;
                    }
                }
                Err(err) => {
                    entry.last_error = Some(err.clone());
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
                }
            }
        }
        if !sup.boot_queue.is_empty() {
            busy = true;
        }
    }

    // 2. Collect due backoff restarts.
    let due_names: Vec<String> = sup
        .services
        .iter()
        .filter(|(_, s)| s.running.is_none() && s.policy.restart_due(now_ns))
        .map(|(n, _)| n.clone())
        .collect();
    for name in due_names {
        let expected = sup
            .services
            .get(&name)
            .map(|s| (s.revision, s.elf_sha256, s.args.clone()));
        let Some((rev, sha, args)) = expected else {
            continue;
        };
        let launch_res = load_verified_service_manifest_and_elf(&name, Some((rev, sha)))
            .and_then(|(manifest, elf)| {
                let run = spawn_service_process(&sup, &manifest, &elf, args.clone())?;
                Ok((manifest, run))
            });
        if let Some(svc) = sup.services.get_mut(&name) {
            match launch_res {
                Ok((manifest, run)) => {
                    let inst = run.instance_id;
                    svc.policy.on_restart_launched();
                    svc.last_instance_id = inst;
                    svc.last_error = None;
                    svc.running = Some(run);
                    kprintln!(
                        "[driver] service '{}' restarted (attempt={}/{}, instance={})",
                        name,
                        svc.policy.restarts,
                        svc.policy.max_restarts,
                        inst
                    );
                    driver_host::record_service_receipt(
                        "service_restart",
                        &manifest,
                        true,
                        None,
                        format!(
                            "restarted attempt {}/{} (instance={inst})",
                            svc.policy.restarts, svc.policy.max_restarts
                        ),
                    );
                    busy = true;
                }
                Err(err) => {
                    svc.last_error = Some(err.clone());
                    let dec = svc.policy.on_restart_failed(now_ns, false);
                    kprintln!(
                        "[driver] service '{}' restart failed: {} -> {:?}",
                        name,
                        err,
                        dec
                    );
                }
            }
        }
    }

    // 3. Round-robin step running services that have IPC work, startup burst, pending MSI, or
    //    reached the 100 Hz background poll cadence.
    let names: Vec<String> = sup.services.keys().cloned().collect();
    let total = names.len();
    if total == 0 {
        return busy;
    }
    let start_idx = sup.rr_cursor % total;
    sup.rr_cursor = sup.rr_cursor.wrapping_add(1);

    for offset in 0..total {
        let name = &names[(start_idx + offset) % total];
        let Some(svc) = sup.services.get_mut(name) else {
            continue;
        };
        // Proactive kernel hardware-IOMMU fault check: kill a hostile persistent PCI driver even
        // if it never voluntarily exits after firing out-of-bounds DMA.
        if handle_iommu_fault_if_detected(svc, name, now_ns) {
            continue;
        }
        let Some(run) = svc.running.as_mut() else {
            continue;
        };

        let has_ipc = run.proc.service_ipc().is_some_and(ServiceChannel::has_work);
        let has_irq = run.proc.pci_has_pending_irq();
        let startup_burst = run.startup_slices < SERVICE_STARTUP_BURST_SLICES && !run.idle_yielded;
        let poll_due = !run.idle_yielded
            || now_ns.saturating_sub(run.last_step_ns) >= SERVICE_IDLE_POLL_NS;

        if !has_ipc && !has_irq && !startup_burst && !poll_due {
            continue;
        }

        run.last_step_ns = now_ns;
        run.startup_slices = run.startup_slices.saturating_add(1);
        let step_res = run
            .proc
            .step_service_slice(&mut run.workspace, SERVICE_SLICE_MS);
        match step_res {
            Ok(ServiceStepOutcome::IdleYielded) => {
                run.idle_yielded = true;
                let _ = handle_iommu_fault_if_detected(svc, name, now_ns);
            }
            Ok(ServiceStepOutcome::Running) => {
                run.idle_yielded = false;
                let keep_busy =
                    has_ipc || has_irq || run.startup_slices < SERVICE_STARTUP_BURST_SLICES;
                if handle_iommu_fault_if_detected(svc, name, now_ns) {
                    continue;
                }
                if keep_busy {
                    busy = true;
                }
            }
            Ok(ServiceStepOutcome::Exited {
                exit_code,
                fault_vector,
                fault_rip,
            }) => {
                let reason = match fault_vector {
                    Some(v) => format!("service crashed (fault vector {v})"),
                    None => format!("service exited (code {exit_code})"),
                };
                // CRITICAL: teardown_running revokes every grant, tears down PCI/IOMMU/MSI,
                // quiesces USB, and frees all Ring-3 pages BEFORE restart policy runs.
                let snap = svc
                    .teardown_running(exit_code, fault_vector, fault_rip, &reason)
                    .unwrap_or_default();
                let hw_quarantined = snap.hardware_quarantined();
                let dec = svc.policy.on_unexpected_exit(now_ns, hw_quarantined);
                svc.last_error = Some(reason.clone());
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
                if let Some(manifest) = driver_host::installed_manifest_for_service(name) {
                    driver_host::record_service_receipt(
                        "service_fault",
                        &manifest,
                        false,
                        fault_vector,
                        format!(
                            "{reason}; revoked={} active_grants={} leaked={} state={}",
                            snap.total_revoked,
                            snap.active_grants_after,
                            snap.leaked_bytes,
                            svc.policy.state.as_str()
                        ),
                    );
                }
            }
            Err(err) => {
                let snap = svc
                    .teardown_running(-1, None, 0, &err)
                    .unwrap_or_default();
                let _ = svc
                    .policy
                    .on_unexpected_exit(now_ns, snap.hardware_quarantined());
                svc.last_error = Some(err);
            }
        }
    }

    busy
}

/// Starts a persistent Ring-3 driver service for an installed `launch_mode == Service` driver.
pub fn start_json(body: &str) -> Result<String, String> {
    let parsed: serde_json::Value =
        serde_json::from_str(body).map_err(|_| String::from("invalid service_start JSON"))?;
    if !parsed.is_object() {
        return Err(String::from("service_start payload must be a JSON object"));
    }
    let name = driver_host::req_str(&parsed, "name")?;
    let explicit_args = driver_host::opt_string_array(&parsed, "args")?;
    let args = explicit_args.unwrap_or_else(|| default_service_args(name));

    validate_can_start(&supervisor(), name)?;
    let (manifest, elf) = load_verified_service_manifest_and_elf(name, None)?;
    let mut sup = supervisor();
    validate_can_start(&sup, name)?;

    let run = spawn_service_process(&sup, &manifest, &elf, args.clone())?;
    let instance_id = run.instance_id;
    let active_grants = run.proc.active_grant_count();
    sup.prune_inactive_history(Some(&manifest.name));
    let entry = sup
        .services
        .entry(manifest.name.clone())
        .or_insert_with(|| ManagedService::new(&manifest, args.clone()));
    entry.policy.on_manual_start()?;
    entry.revision = manifest.revision;
    entry.elf_sha256 = manifest.elf_sha256;
    entry.args = args;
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
        format!("started persistent service (instance={instance_id})"),
    );
    kprintln!(
        "[driver] Persistent service '{}' rev={} started (instance={})",
        manifest.name,
        manifest.revision,
        instance_id
    );
    let esc = crate::tools::json_escape;
    Ok(format!(
        "{{\"ok\":true,\"name\":\"{}\",\"revision\":{},\"instance_id\":{},\"active_grants\":{},\"allocated_bytes\":{}}}\n",
        esc(&manifest.name),
        manifest.revision,
        instance_id,
        active_grants,
        process::allocated()
    ))
}

/// Stops a running or backoff-scheduled persistent Ring-3 driver service cleanly, revoking every
/// capability grant and releasing all hardware leases and Ring-3 pages immediately.
pub fn stop_json(body: &str) -> Result<String, String> {
    let parsed: serde_json::Value =
        serde_json::from_str(body).map_err(|_| String::from("invalid service_stop JSON"))?;
    if !parsed.is_object() {
        return Err(String::from("service_stop payload must be a JSON object"));
    }
    let name = driver_host::req_str(&parsed, "name")?;

    let mut sup = supervisor();
    let before_q = sup.boot_queue.len();
    sup.boot_queue.retain(|t| t.name != name);
    let cancelled_queued = sup.boot_queue.len() < before_q;
    let (was_running, snap, hw_quarantined, final_state, inst) =
        if let Some(svc) = sup.services.get_mut(name) {
            let was_running = svc.running.is_some();
            let snap = svc
                .teardown_running(0, None, 0, "service stopped")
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
            return Err(format!("driver service '{name}' is not registered"));
        };
    drop(sup);

    if let Some(manifest) = driver_host::installed_manifest_for_service(name) {
        driver_host::record_service_receipt(
            "service_stop",
            &manifest,
            true,
            None,
            format!(
                "stopped (was_running={was_running} cancelled_queued={cancelled_queued} revoked={} active_grants={} leaked={} state={final_state})",
                snap.total_revoked, snap.active_grants_after, snap.leaked_bytes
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
    let esc = crate::tools::json_escape;
    Ok(format!(
        "{{\"ok\":true,\"name\":\"{}\",\"was_running\":{},\"cancelled_queued\":{},\"instance_id\":{},\"state\":\"{}\",\"exit_code\":{},\"total_revoked\":{},\"active_grants_after\":{},\"leaked_bytes\":{},\"iommu_quarantined\":{},\"flr_attempted\":{},\"flr_ok\":{},\"allocated_bytes\":{}}}\n",
        esc(name),
        was_running,
        cancelled_queued,
        inst,
        final_state,
        snap.exit_code,
        snap.total_revoked,
        snap.active_grants_after,
        snap.leaked_bytes,
        hw_quarantined,
        snap.iommu_flr_attempted,
        snap.iommu_flr_ok,
        process::allocated()
    ))
}

/// Enqueues a live IPC request into a running persistent Ring-3 driver service without respawning.
pub fn call_json(body: &str) -> Result<String, String> {
    let parsed: serde_json::Value =
        serde_json::from_str(body).map_err(|_| String::from("invalid service_call JSON"))?;
    if !parsed.is_object() {
        return Err(String::from("service_call payload must be a JSON object"));
    }
    let name = driver_host::req_str(&parsed, "name")?;
    let payload_text = driver_host::opt_str(&parsed, "payload")?;
    let payload_hex = driver_host::opt_str(&parsed, "payload_hex")?;
    let payload_bytes = match (payload_text, payload_hex) {
        (Some(text), None) => text.as_bytes().to_vec(),
        (None, Some(hex)) => decode_hex_bytes(hex, SVC_MAX_PAYLOAD_LEN)?,
        (Some(_), Some(_)) => {
            return Err(String::from(
                "specify either 'payload' or 'payload_hex', not both",
            ));
        }
        (None, None) => {
            return Err(String::from("'payload' or 'payload_hex' string required"));
        }
    };

    let mut sup = supervisor();
    let Some(svc) = sup.services.get_mut(name) else {
        return Err(format!("driver service '{name}' is not running"));
    };
    let Some(run) = svc.running.as_mut() else {
        return Err(format!(
            "driver service '{name}' is not running (state={})",
            svc.policy.state.as_str()
        ));
    };
    let req_id = NEXT_SERVICE_REQ_ID.fetch_add(1, Ordering::Relaxed);
    let ch = run
        .proc
        .service_ipc_mut()
        .ok_or_else(|| String::from("service IPC channel unavailable"))?;
    ch.enqueue_request(req_id, payload_bytes)
        .map_err(String::from)?;
    run.idle_yielded = false;
    let instance_id = run.instance_id;
    let esc = crate::tools::json_escape;
    Ok(format!(
        "{{\"ok\":true,\"name\":\"{}\",\"req_id\":{},\"instance_id\":{}}}\n",
        esc(name),
        req_id,
        instance_id
    ))
}

fn format_completed_reply_json(name: &str, rep: &ServiceReply) -> String {
    let esc = crate::tools::json_escape;
    let payload_str = String::from_utf8_lossy(&rep.payload);
    let payload_hex = encode_hex_bytes(&rep.payload);
    let err_json = match rep.error.as_deref() {
        Some(e) => format!("\"{}\"", esc(e)),
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":{},\"pending\":false,\"name\":\"{}\",\"req_id\":{},\"instance_id\":{},\"status\":{},\"payload\":\"{}\",\"payload_hex\":\"{}\",\"error\":{}}}\n",
        rep.ok,
        esc(name),
        rep.req_id,
        rep.instance_id,
        rep.status,
        esc(&payload_str),
        payload_hex,
        err_json
    )
}

/// Polls the status or completed reply for an IPC request previously submitted via `service_call`.
pub fn reply_json(name: &str, req_id: u64) -> String {
    let esc = crate::tools::json_escape;
    let sup = supervisor();
    if let Some(svc) = sup.services.get(name) {
        if let Some(rep) = svc.find_reply(req_id) {
            return format_completed_reply_json(name, &rep);
        }
        if svc.is_req_pending(req_id) {
            let inst = svc
                .running
                .as_ref()
                .map_or(svc.last_instance_id, |r| r.instance_id);
            return format!(
                "{{\"ok\":true,\"pending\":true,\"name\":\"{}\",\"req_id\":{},\"instance_id\":{},\"state\":\"{}\"}}\n",
                esc(name),
                req_id,
                inst,
                svc.policy.state.as_str()
            );
        }
    }
    if let Some(rep) = sup.find_retired_reply(name, req_id) {
        return format_completed_reply_json(name, &rep);
    }
    if !sup.services.contains_key(name) {
        return format!(
            "{{\"ok\":false,\"pending\":false,\"error\":\"unknown driver service '{}'\",\"req_id\":{}}}\n",
            esc(name),
            req_id
        );
    }
    format!(
        "{{\"ok\":false,\"pending\":false,\"error\":\"unknown request id\",\"name\":\"{}\",\"req_id\":{}}}\n",
        esc(name),
        req_id
    )
}

/// Cancels a queued or in-flight IPC request on a running persistent Ring-3 driver service.
pub fn cancel_call_json(body: &str) -> Result<String, String> {
    let parsed: serde_json::Value =
        serde_json::from_str(body).map_err(|_| String::from("invalid service_cancel_call JSON"))?;
    if !parsed.is_object() {
        return Err(String::from(
            "service_cancel_call payload must be a JSON object",
        ));
    }
    let name = driver_host::req_str(&parsed, "name")?;
    let req_id = driver_host::opt_u64_absent_only(&parsed, "id")?
        .or(driver_host::opt_u64_absent_only(&parsed, "req_id")?)
        .ok_or_else(|| String::from("'id' or 'req_id' required"))?;
    let mut sup = supervisor();
    let cancelled = sup
        .services
        .get_mut(name)
        .and_then(|s| s.running.as_mut())
        .and_then(|r| r.proc.service_ipc_mut())
        .is_some_and(|ch| ch.cancel_request(req_id));
    let esc = crate::tools::json_escape;
    Ok(format!(
        "{{\"ok\":true,\"name\":\"{}\",\"req_id\":{},\"cancelled\":{}}}\n",
        esc(name),
        req_id,
        cancelled
    ))
}

/// Formats JSON telemetry for all managed persistent Ring-3 driver services (called BEFORE
/// acquiring `HOST` in `driver_host::status_json`).
pub(crate) fn status_snapshot() -> (usize, usize, Vec<String>) {
    let esc = crate::tools::json_escape;
    let sup = supervisor();
    let autostart_pending = sup.boot_queue.len();
    let running_count = sup.running_count();
    let items: Vec<String> = sup
        .services
        .values()
        .map(|s| {
            let (running, instance_id, active_grants, granted_ops, denied, cpu_ns, slices, pending_reqs, iommu_active, proc_bytes) =
                match s.running.as_ref() {
                    Some(r) => (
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
                    ),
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
            let err_json = match s.last_error.as_deref() {
                Some(e) => format!("\"{}\"", esc(e)),
                None => String::from("null"),
            };
            let fault_json = s
                .last_teardown
                .fault_vector
                .map_or_else(|| String::from("null"), |v| format!("{v}"));
            format!(
                "{{\"name\":\"{}\",\"revision\":{},\"state\":\"{}\",\"running\":{},\"instance_id\":{},\"restarts\":{},\"max_restarts\":{},\"faults\":{},\"requests_handled\":{},\"pending_requests\":{},\"active_grants\":{},\"granted_ops\":{},\"unauthorized_attempts\":{},\"iommu_active\":{},\"process_bytes\":{},\"cpu_ns\":{},\"slices\":{},\"last_exit_code\":{},\"last_fault_vector\":{},\"last_revoked\":{},\"last_leaked_bytes\":{},\"last_iommu_quarantined\":{},\"last_flr_attempted\":{},\"last_flr_ok\":{},\"last_error\":{}}}",
                esc(&s.name),
                s.revision,
                s.policy.state.as_str(),
                running,
                instance_id,
                s.policy.restarts,
                s.policy.max_restarts,
                s.policy.faults,
                s.current_requests_handled(),
                pending_reqs,
                active_grants,
                granted_ops,
                denied,
                iommu_active,
                proc_bytes,
                cpu_ns,
                slices,
                s.last_teardown.exit_code,
                fault_json,
                s.last_teardown.total_revoked,
                s.last_teardown.leaked_bytes,
                s.last_teardown.hardware_quarantined(),
                s.last_teardown.iommu_flr_attempted,
                s.last_teardown.iommu_flr_ok,
                err_json
            )
        })
        .collect();
    (running_count, autostart_pending, items)
}
