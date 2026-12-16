//! Kernel Ring-3 driver host, capability mediation, fault recovery, and persistent registry
//! (Track F Stage 4, extends #2).
//!
//! Drivers execute inside isolated Ring-3 `HeadlessProcess` address spaces with private PML4 page
//! tables and LAPIC preemption. Device authority is mediated exclusively through `INT 0x81`
//! `SYS_DRV_OP` against a kernel-owned [`GrantTable`], unconditionally revoked on exit, fault,
//! timeout, or cancellation. PCI DMA capabilities fail closed unless an active per-driver hardware
//! IOMMU isolation domain exists.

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
    DRIVER_ABI_VERSION, DRIVER_STORE_BACKUP_PATH, DRIVER_STORE_PATH, DRV_OP_DMA_REQUEST,
    DRV_OP_HID_POLL, DRV_OP_INFO, DRV_OP_IRQ_POLL, DRV_OP_REG_READ, DRV_OP_REG_WRITE, DeviceMatch,
    DriverCapability, DriverManifest, DriverRegistry, GrantHandle, GrantTable, HID_REPORT_WIRE_LEN,
    HidQueue, HidReport, MAX_DRIVER_STORE_BYTES, SIM_REG_COUNT, SimDevice, SimFaultMode,
    driver_elf_filename,
};
use cranos_runtime::worker::{
    DEFAULT_MEMORY_LIMIT, EACCES, EFAULT, EINVAL, ENOENT, ENOSPC, WORKER_IMAGE_LIMIT, Workspace,
};

use crate::process::{self, Space};
use crate::sync::SpinMutex;
use crate::worker::{DriverRunOutcome, HeadlessProcess, WorkerConfig};
use crate::{build_service, cpu, fat32, iommu, kprintln, xhci};

const MAX_DRIVER_ELF_BYTES: usize = 16 << 20;
const DEFAULT_DRIVER_TIME_BUDGET_NS: u64 = 15_000_000_000;
const MAX_FAULT_ROUNDS: u32 = 200;

#[derive(Clone, Debug)]
struct PendingTrial {
    manifest: DriverManifest,
    elf: Vec<u8>,
}

#[derive(Clone, Debug)]
struct BootRestored {
    name: String,
    revision: u32,
    elf_sha256: String,
    ok: bool,
    exit_code: i32,
    fault_vector: Option<u64>,
    granted_ops: u64,
    active_grants_after: usize,
    detail: String,
}

impl BootRestored {
    fn failed(manifest: &DriverManifest, elf_sha256: String, detail: String) -> Self {
        Self {
            name: manifest.name.clone(),
            revision: manifest.revision,
            elf_sha256,
            ok: false,
            exit_code: -1,
            fault_vector: None,
            granted_ops: 0,
            active_grants_after: 0,
            detail,
        }
    }
}

fn record_boot_failure(
    registry: &mut DriverRegistry,
    failed: &mut Vec<BootRestored>,
    manifest: &DriverManifest,
    detail: String,
) {
    registry.record_runtime_receipt("boot_restore", manifest, false, None, detail.clone());
    failed.push(BootRestored::failed(
        manifest,
        hex_encode(&manifest.elf_sha256),
        detail,
    ));
}

struct DriverHostState {
    sim_devices: BTreeMap<u32, SimDevice>,
    hid_queue: HidQueue,
    registry: DriverRegistry,
    pending_trials: BTreeMap<String, PendingTrial>,
    boot_restored: Vec<BootRestored>,
    autostart_queue: VecDeque<(DriverManifest, Vec<u8>)>,
    sim_initialized: bool,
}

impl DriverHostState {
    const fn new() -> Self {
        Self {
            sim_devices: BTreeMap::new(),
            hid_queue: HidQueue::new(),
            registry: DriverRegistry::new(),
            pending_trials: BTreeMap::new(),
            boot_restored: Vec::new(),
            autostart_queue: VecDeque::new(),
            sim_initialized: false,
        }
    }

    fn ensure_default_sim(&mut self) {
        if !self.sim_initialized {
            self.sim_initialized = true;
            self.sim_devices
                .entry(1)
                .or_insert_with(|| SimDevice::new(1));
        }
    }
}

#[derive(Default)]
struct DriverJobReport {
    cancelled: bool,
    error: Option<String>,
    name: String,
    revision: u32,
    elf_sha256: String,
    passed: bool,
    exit_code: i32,
    fault_vector: Option<u64>,
    fault_rip: u64,
    granted_ops: u64,
    unauthorized_attempts: u64,
    total_revoked: u64,
    active_grants_after: usize,
    fault_rounds_completed: u32,
    crash_recoveries: u32,
    sim_resets: u64,
    stdout: String,
    stderr: String,
    cpu_ns: u64,
    syscalls: u64,
    peak_bytes: usize,
}

impl DriverJobReport {
    fn cancelled() -> Self {
        Self {
            cancelled: true,
            exit_code: -1,
            ..Self::default()
        }
    }

    fn failed(name: String, revision: u32, elf_sha256: String, error: String) -> Self {
        Self {
            error: Some(error),
            name,
            revision,
            elf_sha256,
            exit_code: -1,
            ..Self::default()
        }
    }

    fn from_outcome(
        manifest: DriverManifest,
        elf_sha256: String,
        passed: bool,
        out: DriverRunOutcome,
        stdout: String,
    ) -> Self {
        Self {
            name: manifest.name,
            revision: manifest.revision,
            elf_sha256,
            passed,
            exit_code: out.worker.exit_code,
            fault_vector: out.worker.fault_vector,
            fault_rip: out.worker.fault_rip,
            granted_ops: out.granted_ops,
            unauthorized_attempts: out.unauthorized_attempts,
            total_revoked: out.total_revoked,
            active_grants_after: out.active_grants_after,
            stdout,
            stderr: String::from_utf8_lossy(&out.worker.stderr).into_owned(),
            cpu_ns: out.worker.cpu_ns,
            syscalls: out.worker.syscalls,
            peak_bytes: out.worker.peak_bytes,
            ..Self::default()
        }
    }
}

async fn run_driver_once(
    manifest: &DriverManifest,
    elf: &[u8],
    args: Vec<String>,
    time_budget_ns: u64,
    iommu_ok: bool,
) -> Result<DriverRunOutcome, String> {
    let grants = GrantTable::from_manifest(manifest, iommu_ok)
        .map_err(|e| format!("manifest policy rejected: {e:?}"))?;
    let cfg = WorkerConfig {
        args,
        env: Vec::new(),
        stdin: Vec::new(),
        memory_limit: DEFAULT_MEMORY_LIMIT,
        time_budget_ns,
        depth: 0,
    };
    let proc = HeadlessProcess::load_with_grants(elf, cfg, grants)?;
    crate::worker::run_loaded_driver(proc, Workspace::default()).await
}

static HOST: SpinMutex<DriverHostState> = SpinMutex::new(DriverHostState::new());
static DRIVER_SLOT: std::sync::Mutex<crate::build_job::Slot<DriverJobReport>> =
    std::sync::Mutex::new(crate::build_job::Slot::new());
static NEXT_JOB_ID: AtomicU64 = AtomicU64::new(1);

fn driver_slot() -> std::sync::MutexGuard<'static, crate::build_job::Slot<DriverJobReport>> {
    DRIVER_SLOT.lock().unwrap_or_else(|e| e.into_inner())
}

/// Returns whether ACPI AMD-Vi IOMMU hardware is present and not quarantined.
pub fn iommu_hw_present() -> bool {
    !iommu::is_quarantined() && iommu::probe_ivrs().is_ok()
}

/// Returns whether a dedicated per-driver hardware IOMMU DMA isolation domain is active.
/// Always fails closed (`false`) until per-driver PCI IOMMU domain isolation is attached.
pub fn iommu_driver_domain_active() -> bool {
    false
}

/// Enqueues a mediated nonessential USB HID report from kernel xHCI without exposing raw MMIO/DMA.
pub fn push_hid_report(report: HidReport) {
    HOST.lock().hid_queue.push(report);
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use core::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn hex_decode_32(text: &str) -> Result<[u8; 32], String> {
    let trimmed = text.trim();
    if trimmed.len() != 64 {
        return Err(String::from("expected 64-character hex SHA-256 digest"));
    }
    let mut out = [0u8; 32];
    let raw = trimmed.as_bytes();
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(raw[i * 2])?;
        let lo = hex_nibble(raw[i * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, String> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(String::from("invalid hex digit in SHA-256 digest")),
    }
}

/// Handles `INT 0x81` `SYS_DRV_OP` for an isolated Ring-3 driver process.
pub fn handle_syscall(
    grants: &mut GrantTable,
    space: &mut Space,
    handle_raw: u64,
    op: u64,
    arg0: u64,
    arg1: u64,
) -> i64 {
    match op {
        DRV_OP_INFO => {
            if handle_raw != 0 {
                grants.record_unauthorized();
                return EACCES;
            }
            let encoded = grants.encode_active_grants();
            crate::worker::write_sized_reply(space, &encoded, arg0, arg1)
        }
        DRV_OP_REG_READ => {
            let Ok(reg) = u16::try_from(arg0) else {
                grants.record_unauthorized();
                return EACCES;
            };
            let dev_id = match grants.authorize_sim_read(GrantHandle(handle_raw), reg) {
                Ok(id) => id,
                Err(e) => return e,
            };
            let mut host = HOST.lock();
            host.ensure_default_sim();
            match host.sim_devices.get_mut(&dev_id) {
                Some(dev) => match dev.read_reg(reg) {
                    Ok(v) => i64::from(v),
                    Err(e) => e,
                },
                None => ENOENT,
            }
        }
        DRV_OP_REG_WRITE => {
            let (Ok(reg), Ok(val)) = (u16::try_from(arg0), u32::try_from(arg1)) else {
                grants.record_unauthorized();
                return EACCES;
            };
            let dev_id = match grants.authorize_sim_write(GrantHandle(handle_raw), reg) {
                Ok(id) => id,
                Err(e) => return e,
            };
            let mut host = HOST.lock();
            host.ensure_default_sim();
            match host.sim_devices.get_mut(&dev_id) {
                Some(dev) => match dev.write_reg(reg, val) {
                    Ok(()) => 0,
                    Err(e) => e,
                },
                None => ENOENT,
            }
        }
        DRV_OP_IRQ_POLL => {
            let dev_id = match grants.authorize_irq_poll(GrantHandle(handle_raw)) {
                Ok(id) => id,
                Err(e) => return e,
            };
            let mut host = HOST.lock();
            host.ensure_default_sim();
            match host.sim_devices.get_mut(&dev_id) {
                Some(dev) => i64::from(dev.poll_irq()),
                None => ENOENT,
            }
        }
        DRV_OP_DMA_REQUEST => {
            let Ok(bytes) = usize::try_from(arg0) else {
                grants.record_unauthorized();
                return EACCES;
            };
            match grants.authorize_dma(GrantHandle(handle_raw), bytes, iommu_driver_domain_active())
            {
                Ok(()) => 0,
                Err(e) => e,
            }
        }
        DRV_OP_HID_POLL => {
            let (vid, pid, iface) = match grants.authorize_hid_poll(GrantHandle(handle_raw)) {
                Ok(v) => v,
                Err(e) => return e,
            };
            let Ok(cap) = usize::try_from(arg1) else {
                grants.record_unauthorized();
                return EINVAL;
            };
            if cap < HID_REPORT_WIRE_LEN {
                return ENOSPC;
            }
            // Peek first so a faulting user pointer never drops a hardware report.
            let peeked = {
                let host = HOST.lock();
                host.hid_queue.peek_matching(vid, pid, iface)
            };
            let Some(rep) = peeked else {
                return 0;
            };
            if !space.write_user(arg0, &rep.encode()) {
                grants.record_unauthorized();
                return EFAULT;
            }
            let _ = HOST.lock().hid_queue.pop_matching(vid, pid, iface);
            HID_REPORT_WIRE_LEN as i64
        }
        _ => {
            grants.record_unauthorized();
            EACCES
        }
    }
}

/// Restores persisted installed drivers from `/esp/CRANDRV.DAT` (falling back to `.BAK`) on boot
/// and queues SHA-256-verified drivers for automatic Ring-3 startup without needing the LLM.
pub fn restore() {
    let mut host = HOST.lock();
    host.ensure_default_sim();
    let decoded = match fat32::read_complete(DRIVER_STORE_PATH, MAX_DRIVER_STORE_BYTES) {
        Ok(raw) => match DriverRegistry::decode(&raw) {
            Ok(reg) => Some((reg, "primary")),
            Err(err) => {
                kprintln!("[driver] Primary {DRIVER_STORE_PATH} invalid ({err}); trying backup");
                None
            }
        },
        Err(_) => None,
    }
    .or_else(|| {
        fat32::read_complete(DRIVER_STORE_BACKUP_PATH, MAX_DRIVER_STORE_BYTES)
            .ok()
            .and_then(|raw| DriverRegistry::decode(&raw).ok().map(|reg| (reg, "backup")))
    });

    let Some((mut registry, source)) = decoded else {
        return;
    };

    let iommu_ok = iommu_driver_domain_active();
    let installed: Vec<DriverManifest> = registry
        .installed_entries()
        .into_iter()
        .map(|(cur, _)| cur.clone())
        .collect();
    let mut queued = VecDeque::new();
    let mut failed = Vec::new();

    for manifest in &installed {
        if let Err(err) = manifest.validate(iommu_ok) {
            record_boot_failure(
                &mut registry,
                &mut failed,
                manifest,
                format!("policy rejected at boot: {err:?}"),
            );
            continue;
        }
        let elf_path = format!(
            "/esp/EFI/cranos/{}",
            driver_elf_filename(&manifest.elf_sha256)
        );
        match fat32::read_complete(&elf_path, MAX_DRIVER_ELF_BYTES) {
            Ok(elf) if sha256(&elf) != manifest.elf_sha256 => {
                record_boot_failure(
                    &mut registry,
                    &mut failed,
                    manifest,
                    format!("SHA-256 mismatch on {elf_path}"),
                );
            }
            Ok(elf) => queued.push_back((manifest.clone(), elf)),
            Err(err) => {
                record_boot_failure(
                    &mut registry,
                    &mut failed,
                    manifest,
                    format!("missing driver binary {elf_path}: {err}"),
                );
            }
        }
    }

    kprintln!(
        "[driver] Restored {} installed driver(s) from {source} store ({} queued for boot start, {} failed)",
        installed.len(),
        queued.len(),
        failed.len()
    );
    host.registry = registry;
    host.autostart_queue = queued;
    host.boot_restored = failed;
}

/// Polls the active driver slot and drains boot-restored installed drivers asynchronously so cold
/// boot and desktop responsiveness stay unaffected.
pub fn poll() -> bool {
    let mut slot = driver_slot();
    if slot.busy() {
        slot.tick(cpu::now_nanos);
        return true;
    }
    let next_auto = HOST.lock().autostart_queue.pop_front();
    let Some((manifest, elf)) = next_auto else {
        return false;
    };
    let id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);
    let _ = slot.start(|| {
        (id, async move {
            let iommu_ok = iommu_driver_domain_active();
            let elf_hex = hex_encode(&manifest.elf_sha256);
            let run_res = run_driver_once(
                &manifest,
                &elf,
                vec![String::from("drvprobe"), String::from("autostart")],
                DEFAULT_DRIVER_TIME_BUDGET_NS,
                iommu_ok,
            )
            .await;

            match run_res {
                Ok(out) => {
                    let ok = out.worker.exit_code == 0
                        && out.worker.fault_vector.is_none()
                        && out.active_grants_after == 0;
                    let stdout: String = String::from_utf8_lossy(&out.worker.stdout).trim().into();
                    let detail = if ok {
                        format!("boot autostart ok ({stdout})")
                    } else {
                        format!(
                            "boot autostart exit={} fault={:?}",
                            out.worker.exit_code, out.worker.fault_vector
                        )
                    };
                    kprintln!(
                        "[driver] Boot autostart '{}' rev={} ok={} ops={} active_grants_after={}",
                        manifest.name,
                        manifest.revision,
                        ok,
                        out.granted_ops,
                        out.active_grants_after
                    );
                    let mut host = HOST.lock();
                    host.registry.record_runtime_receipt(
                        "boot_restore",
                        &manifest,
                        ok,
                        out.worker.fault_vector,
                        detail.clone(),
                    );
                    host.boot_restored.push(BootRestored {
                        name: manifest.name.clone(),
                        revision: manifest.revision,
                        elf_sha256: elf_hex.clone(),
                        ok,
                        exit_code: out.worker.exit_code,
                        fault_vector: out.worker.fault_vector,
                        granted_ops: out.granted_ops,
                        active_grants_after: out.active_grants_after,
                        detail,
                    });
                    DriverJobReport::from_outcome(manifest, elf_hex, ok, out, stdout)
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
                    host.boot_restored.push(BootRestored::failed(
                        &manifest,
                        elf_hex.clone(),
                        err.clone(),
                    ));
                    DriverJobReport::failed(manifest.name, manifest.revision, elf_hex, err)
                }
            }
        })
    });
    slot.tick(cpu::now_nanos);
    true
}

fn parse_device_match(val: &serde_json::Value) -> Result<DeviceMatch, String> {
    let kind = val
        .get("kind")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| String::from("device.kind required ('sim', 'usb_hid', or 'pci')"))?;
    match kind {
        "sim" => Ok(DeviceMatch::Sim {
            device_id: val
                .get("device_id")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(1) as u32,
        }),
        "usb_hid" => {
            let vendor_id = val
                .get("vendor_id")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| String::from("device.vendor_id required"))?
                as u16;
            let product_id = val
                .get("product_id")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| String::from("device.product_id required"))?
                as u16;
            let interface = val
                .get("interface")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0) as u8;
            Ok(DeviceMatch::UsbHid {
                vendor_id,
                product_id,
                interface,
            })
        }
        "pci" => {
            let vendor_id = val
                .get("vendor_id")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| String::from("device.vendor_id required"))?
                as u16;
            let device_id = val
                .get("device_id")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| String::from("device.device_id required"))?
                as u16;
            Ok(DeviceMatch::Pci {
                vendor_id,
                device_id,
            })
        }
        _ => Err(format!("unsupported device.kind '{kind}'")),
    }
}

fn parse_capability(val: &serde_json::Value) -> Result<DriverCapability, String> {
    let kind = val
        .get("kind")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| String::from("capability.kind required"))?;
    match kind {
        "sim_device" => Ok(DriverCapability::SimDevice {
            device_id: val
                .get("device_id")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(1) as u32,
            max_regs: val
                .get("max_regs")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(u64::from(SIM_REG_COUNT)) as u16,
            allow_write: val
                .get("allow_write")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true),
        }),
        "usb_hid" => {
            let vendor_id = val
                .get("vendor_id")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| String::from("usb_hid capability requires vendor_id"))?
                as u16;
            let product_id = val
                .get("product_id")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| String::from("usb_hid capability requires product_id"))?
                as u16;
            let interface = val
                .get("interface")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0) as u8;
            Ok(DriverCapability::UsbHid {
                vendor_id,
                product_id,
                interface,
            })
        }
        "pci_dma" => Ok(DriverCapability::PciDma {
            bus: val
                .get("bus")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0) as u8,
            dev: val
                .get("dev")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0) as u8,
            func: val
                .get("func")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0) as u8,
            max_dma_bytes: val
                .get("max_dma_bytes")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(4096) as usize,
            iommu_required: val
                .get("iommu_required")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true),
        }),
        "irq_notify" => Ok(DriverCapability::IrqNotify {
            device_id: val
                .get("device_id")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(1) as u32,
        }),
        _ => Err(format!("unsupported capability.kind '{kind}'")),
    }
}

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
    let path = format!("/esp/EFI/cranos/{name}");
    fat32::read_complete(&path, MAX_DRIVER_ELF_BYTES.min(WORKER_IMAGE_LIMIT))
        .map_err(|e| format!("cannot read {path}: {e}"))
}

/// Starts an isolated Ring-3 driver trial (normal probe, 1,000-invalid-request audit, USB HID
/// mediation probe, or 100-fault detach/reset/restart recovery loop).
pub fn trial_json(body: &str) -> Result<String, String> {
    let parsed: serde_json::Value =
        serde_json::from_str(body).map_err(|_| String::from("invalid driver trial JSON"))?;
    let name = parsed
        .get("name")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| String::from("driver name required"))?;
    let abi_version = parsed
        .get("abi_version")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(DRIVER_ABI_VERSION);
    let revision = parsed
        .get("revision")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(1) as u32;
    let rollback_revision = parsed
        .get("rollback_revision")
        .and_then(serde_json::Value::as_u64)
        .map(|v| v as u32);
    let device_val = parsed
        .get("device")
        .ok_or_else(|| String::from("device object required"))?;
    let device = parse_device_match(device_val)?;
    let caps_arr = parsed
        .get("capabilities")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| String::from("capabilities array required"))?;
    let mut capabilities = Vec::with_capacity(caps_arr.len());
    for item in caps_arr {
        capabilities.push(parse_capability(item)?);
    }
    let dma_budget_bytes = parsed
        .get("dma_budget_bytes")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0) as usize;
    let elf_name = parsed.get("elf").and_then(serde_json::Value::as_str);
    let build_id = parsed.get("build_id").and_then(serde_json::Value::as_u64);
    let artifact = parsed.get("artifact").and_then(serde_json::Value::as_str);
    let elf = load_driver_elf_sync(elf_name, build_id, artifact)?;
    let actual_elf_sha256 = sha256(&elf);
    if let Some(expected_hex) = parsed.get("elf_sha256").and_then(serde_json::Value::as_str) {
        let expected = hex_decode_32(expected_hex)?;
        if expected != actual_elf_sha256 {
            return Err(String::from(
                "declared elf_sha256 does not match binary bytes",
            ));
        }
    }
    let source_sha256 = match parsed
        .get("source_sha256")
        .and_then(serde_json::Value::as_str)
    {
        Some(hex) => hex_decode_32(hex)?,
        None => actual_elf_sha256,
    };
    let args: Vec<String> = parsed
        .get("args")
        .and_then(serde_json::Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(serde_json::Value::as_str)
                .map(String::from)
                .collect()
        })
        .unwrap_or_else(|| vec![String::from("drvprobe"), String::from("autostart")]);
    let fault_rounds = parsed
        .get("fault_rounds")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0)
        .min(u64::from(MAX_FAULT_ROUNDS)) as u32;
    let time_budget_ns = parsed
        .get("time_budget_ms")
        .and_then(serde_json::Value::as_u64)
        .map_or(DEFAULT_DRIVER_TIME_BUDGET_NS, |ms| {
            ms.clamp(50, 60_000) * 1_000_000
        });

    let manifest = DriverManifest {
        name: String::from(name),
        abi_version,
        revision,
        rollback_revision,
        source_sha256,
        elf_sha256: actual_elf_sha256,
        device,
        capabilities,
        dma_budget_bytes,
    };
    let iommu_ok = iommu_driver_domain_active();
    manifest
        .validate(iommu_ok)
        .map_err(|e| format!("manifest policy rejected: {e:?}"))?;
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
    let elf_hex = hex_encode(&manifest.elf_sha256);
    let elf_hex_resp = elf_hex.clone();
    let receipt = slot
        .start(|| {
            (id, async move {
                if fault_rounds > 0 {
                    run_fault_recovery_trial(manifest, elf, elf_hex, fault_rounds, time_budget_ns)
                        .await
                } else {
                    run_single_trial(manifest, elf, elf_hex, args, time_budget_ns).await
                }
            })
        })
        .map_err(String::from)?;
    Ok(format!(
        "{{\"ok\":true,\"id\":{},\"elf_sha256\":\"{}\",\"allocated_bytes\":{}}}\n",
        receipt.id,
        elf_hex_resp,
        process::allocated()
    ))
}

async fn run_single_trial(
    manifest: DriverManifest,
    elf: Vec<u8>,
    elf_hex: String,
    args: Vec<String>,
    time_budget_ns: u64,
) -> DriverJobReport {
    let iommu_ok = iommu_driver_domain_active();
    match run_driver_once(&manifest, &elf, args, time_budget_ns, iommu_ok).await {
        Ok(out) => {
            let passed = out.worker.exit_code == 0
                && out.worker.fault_vector.is_none()
                && out.active_grants_after == 0;
            let stdout = String::from_utf8_lossy(&out.worker.stdout).into_owned();
            let detail = format!(
                "exit={} fault={:?} ops={} denied={} revoked={}",
                out.worker.exit_code,
                out.worker.fault_vector,
                out.granted_ops,
                out.unauthorized_attempts,
                out.total_revoked
            );
            {
                let mut host = HOST.lock();
                let _ = host.registry.record_trial(
                    &manifest,
                    iommu_ok,
                    passed,
                    out.worker.fault_vector,
                    detail,
                );
                if passed {
                    host.pending_trials.insert(
                        manifest.name.clone(),
                        PendingTrial {
                            manifest: manifest.clone(),
                            elf,
                        },
                    );
                } else {
                    host.pending_trials.remove(&manifest.name);
                }
            }
            DriverJobReport::from_outcome(manifest, elf_hex, passed, out, stdout)
        }
        Err(err) => {
            let mut host = HOST.lock();
            let _ = host
                .registry
                .record_trial(&manifest, iommu_ok, false, None, err.clone());
            host.pending_trials.remove(&manifest.name);
            DriverJobReport::failed(manifest.name, manifest.revision, elf_hex, err)
        }
    }
}

async fn run_fault_recovery_trial(
    manifest: DriverManifest,
    elf: Vec<u8>,
    elf_hex: String,
    fault_rounds: u32,
    time_budget_ns: u64,
) -> DriverJobReport {
    let iommu_ok = iommu_driver_domain_active();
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
    let mut cpu_ns = 0u64;
    let mut syscalls = 0u64;
    let mut peak_bytes = 0usize;
    let mut completed = 0u32;
    let mut crash_recoveries = 0u32;
    let mut failure: Option<String> = None;

    for round in 0..fault_rounds {
        let mode = modes[(round as usize) % modes.len()];
        let inject_crash = round % 10 == 9;
        {
            let mut host = HOST.lock();
            host.ensure_default_sim();
            host.sim_devices
                .entry(device_id)
                .or_insert_with(|| SimDevice::new(device_id))
                .inject_fault(mode);
        }

        // 1. Run Ring-3 driver against faulted device (or crash-faulting Ring-3 driver).
        let fault_args = if inject_crash {
            vec![String::from("drvprobe"), String::from("fault_crash")]
        } else {
            vec![
                String::from("drvprobe"),
                String::from("sim_probe"),
                format!("{round}"),
            ]
        };
        let fault_out =
            match run_driver_once(&manifest, &elf, fault_args, time_budget_ns, iommu_ok).await {
                Ok(out) => out,
                Err(err) => {
                    failure = Some(format!("round {round} fault run failed: {err}"));
                    break;
                }
            };
        granted_ops = granted_ops.saturating_add(fault_out.granted_ops);
        unauthorized_attempts =
            unauthorized_attempts.saturating_add(fault_out.unauthorized_attempts);
        total_revoked = total_revoked.saturating_add(fault_out.total_revoked);
        cpu_ns = cpu_ns.saturating_add(fault_out.worker.cpu_ns);
        syscalls = syscalls.saturating_add(fault_out.worker.syscalls);
        peak_bytes = peak_bytes.max(fault_out.worker.peak_bytes);

        if fault_out.active_grants_after != 0 || process::allocated() != 0 {
            failure = Some(format!(
                "round {round} detach leak: grants={} bytes={}",
                fault_out.active_grants_after,
                process::allocated()
            ));
            break;
        }
        if inject_crash {
            if fault_out.worker.fault_vector != Some(6) {
                failure = Some(format!(
                    "round {round} expected #UD (6) crash, got {:?}",
                    fault_out.worker.fault_vector
                ));
                break;
            }
            crash_recoveries += 1;
        } else if fault_out.worker.exit_code == 0 {
            failure = Some(format!(
                "round {round} ({mode:?}) driver did not detect injected device fault"
            ));
            break;
        }

        // 2. Kernel resets the faulted device after detaching & revoking all grants.
        {
            let mut host = HOST.lock();
            if let Some(dev) = host.sim_devices.get_mut(&device_id) {
                dev.reset();
            }
        }

        // 3. Restart fresh Ring-3 driver instance with fresh capability grants and verify recovery.
        let rec_args = vec![
            String::from("drvprobe"),
            String::from("sim_probe"),
            format!("{round}"),
        ];
        let rec_out =
            match run_driver_once(&manifest, &elf, rec_args, time_budget_ns, iommu_ok).await {
                Ok(out) => out,
                Err(err) => {
                    failure = Some(format!("round {round} restart run failed: {err}"));
                    break;
                }
            };
        granted_ops = granted_ops.saturating_add(rec_out.granted_ops);
        unauthorized_attempts = unauthorized_attempts.saturating_add(rec_out.unauthorized_attempts);
        total_revoked = total_revoked.saturating_add(rec_out.total_revoked);
        cpu_ns = cpu_ns.saturating_add(rec_out.worker.cpu_ns);
        syscalls = syscalls.saturating_add(rec_out.worker.syscalls);
        peak_bytes = peak_bytes.max(rec_out.worker.peak_bytes);

        if rec_out.worker.exit_code != 0
            || rec_out.worker.fault_vector.is_some()
            || rec_out.active_grants_after != 0
            || process::allocated() != 0
        {
            failure = Some(format!(
                "round {round} restart failed: rc={} fault={:?} grants={} bytes={}",
                rec_out.worker.exit_code,
                rec_out.worker.fault_vector,
                rec_out.active_grants_after,
                process::allocated()
            ));
            break;
        }
        completed += 1;
    }

    let sim_resets = {
        let host = HOST.lock();
        host.sim_devices.get(&device_id).map_or(0, |d| d.resets)
    };
    let passed = failure.is_none() && completed == fault_rounds;
    let detail = if let Some(err) = failure.as_ref() {
        err.clone()
    } else {
        format!(
            "recovered {completed}/{fault_rounds} faults ({crash_recoveries} Ring-3 #UD crashes), resets={sim_resets}, revoked={total_revoked}"
        )
    };
    {
        let mut host = HOST.lock();
        let _ = host
            .registry
            .record_trial(&manifest, iommu_ok, passed, None, detail.clone());
        if passed {
            host.pending_trials.insert(
                manifest.name.clone(),
                PendingTrial {
                    manifest: manifest.clone(),
                    elf,
                },
            );
        } else {
            host.pending_trials.remove(&manifest.name);
        }
    }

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
    format!(
        "{{\"ok\":true,\"id\":{},\"cancelled\":{},\"allocated_bytes\":{}}}\n",
        id,
        cancelled,
        process::allocated()
    )
}

/// Promotes a trial-verified driver to persistent ESP storage atomically.
pub fn install_json(body: &str) -> Result<String, String> {
    let parsed: serde_json::Value =
        serde_json::from_str(body).map_err(|_| String::from("invalid install JSON"))?;
    let name = parsed
        .get("name")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| String::from("driver name required"))?;
    let expected_rev = parsed
        .get("revision")
        .and_then(serde_json::Value::as_u64)
        .map(|v| v as u32);
    let expected_sha = parsed
        .get("elf_sha256")
        .and_then(serde_json::Value::as_str)
        .map(hex_decode_32)
        .transpose()?;

    let iommu_ok = iommu_driver_domain_active();
    let (pending, mut staged_registry) = {
        let host = HOST.lock();
        let Some(pending) = host.pending_trials.get(name).cloned() else {
            return Err(format!("driver '{name}' has no passing trial receipt"));
        };
        (pending, host.registry.clone())
    };
    if let Some(rev) = expected_rev
        && pending.manifest.revision != rev
    {
        return Err(format!(
            "trial receipt revision mismatch for '{name}': passed rev {}, requested rev {rev}",
            pending.manifest.revision
        ));
    }
    if let Some(sha) = expected_sha
        && pending.manifest.elf_sha256 != sha
    {
        return Err(format!("trial receipt elf_sha256 mismatch for '{name}'"));
    }

    staged_registry.install(pending.manifest.clone(), iommu_ok)?;
    let encoded_registry = staged_registry.encode().map_err(String::from)?;

    // Persist verified driver ELF first so the registry never points at a missing binary.
    let elf_name = driver_elf_filename(&pending.manifest.elf_sha256);
    let elf_path = format!("/esp/EFI/cranos/{elf_name}");
    match fat32::read_complete(&elf_path, MAX_DRIVER_ELF_BYTES) {
        Ok(existing) => {
            if sha256(&existing) != pending.manifest.elf_sha256 {
                return Err(format!(
                    "driver ELF filename collision at {elf_path} (refusing to overwrite)"
                ));
            }
        }
        Err(_) => {
            fat32::replace_verified(&elf_path, &pending.elf, MAX_DRIVER_ELF_BYTES)
                .map_err(|e| format!("persist driver ELF {elf_path} failed: {e}"))?;
        }
    }
    fat32::write_file_safe(DRIVER_STORE_PATH, &encoded_registry)
        .map_err(|e| format!("persist {DRIVER_STORE_PATH} failed: {e}"))?;

    {
        let mut host = HOST.lock();
        host.registry = staged_registry;
        host.pending_trials.remove(name);
    }

    let esc = crate::tools::json_escape;
    Ok(format!(
        "{{\"ok\":true,\"name\":\"{}\",\"revision\":{},\"elf_file\":\"{}\",\"elf_sha256\":\"{}\"}}\n",
        esc(&pending.manifest.name),
        pending.manifest.revision,
        esc(&elf_name),
        hex_encode(&pending.manifest.elf_sha256)
    ))
}

/// Rolls back an installed driver to its previous revision and persists the registry atomically.
pub fn rollback_json(body: &str) -> Result<String, String> {
    let parsed: serde_json::Value =
        serde_json::from_str(body).map_err(|_| String::from("invalid rollback JSON"))?;
    let name = parsed
        .get("name")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| String::from("driver name required"))?;

    let mut staged_registry = HOST.lock().registry.clone();
    let rev = staged_registry.rollback(name)?;
    let restored = staged_registry
        .installed(name)
        .ok_or_else(|| String::from("missing restored driver manifest"))?
        .clone();
    restored
        .validate(iommu_driver_domain_active())
        .map_err(|e| format!("rollback manifest policy rejected: {e:?}"))?;
    let elf_path = format!(
        "/esp/EFI/cranos/{}",
        driver_elf_filename(&restored.elf_sha256)
    );
    let elf = fat32::read_complete(&elf_path, MAX_DRIVER_ELF_BYTES)
        .map_err(|e| format!("rollback ELF {elf_path} unreadable: {e}"))?;
    if sha256(&elf) != restored.elf_sha256 {
        return Err(format!(
            "rollback ELF {elf_path} failed SHA-256 verification"
        ));
    }

    let encoded_registry = staged_registry.encode().map_err(String::from)?;
    fat32::write_file_safe(DRIVER_STORE_PATH, &encoded_registry)
        .map_err(|e| format!("persist {DRIVER_STORE_PATH} failed: {e}"))?;

    {
        let mut host = HOST.lock();
        host.registry = staged_registry;
        host.pending_trials.remove(name);
    }

    let esc = crate::tools::json_escape;
    Ok(format!(
        "{{\"ok\":true,\"name\":\"{}\",\"revision\":{},\"elf_sha256\":\"{}\"}}\n",
        esc(name),
        rev,
        hex_encode(&restored.elf_sha256)
    ))
}

/// Removes an installed driver from the persistent registry.
pub fn uninstall_json(body: &str) -> Result<String, String> {
    let parsed: serde_json::Value =
        serde_json::from_str(body).map_err(|_| String::from("invalid uninstall JSON"))?;
    let name = parsed
        .get("name")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| String::from("driver name required"))?;

    let mut staged_registry = HOST.lock().registry.clone();
    let removed = staged_registry.uninstall(name)?;
    let encoded_registry = staged_registry.encode().map_err(String::from)?;
    fat32::write_file_safe(DRIVER_STORE_PATH, &encoded_registry)
        .map_err(|e| format!("persist {DRIVER_STORE_PATH} failed: {e}"))?;
    {
        let mut host = HOST.lock();
        host.registry = staged_registry;
        host.pending_trials.remove(name);
    }
    let esc = crate::tools::json_escape;
    Ok(format!(
        "{{\"ok\":true,\"name\":\"{}\",\"removed_revision\":{}}}\n",
        esc(name),
        removed.revision
    ))
}

/// Injects or resets a fault on a simulated peripheral.
pub fn fault_json(body: &str) -> Result<String, String> {
    let parsed: serde_json::Value =
        serde_json::from_str(body).map_err(|_| String::from("invalid fault JSON"))?;
    let device_id = parsed
        .get("device_id")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(1) as u32;
    let action = parsed
        .get("fault_action")
        .and_then(serde_json::Value::as_str)
        .or_else(|| {
            parsed
                .get("action")
                .and_then(serde_json::Value::as_str)
                .filter(|s| matches!(*s, "inject" | "reset"))
        })
        .unwrap_or("inject");
    let mut host = HOST.lock();
    host.ensure_default_sim();
    let dev = host
        .sim_devices
        .entry(device_id)
        .or_insert_with(|| SimDevice::new(device_id));
    match action {
        "reset" => dev.reset(),
        "inject" => {
            let mode = match parsed
                .get("mode")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("busy")
            {
                "none" => SimFaultMode::None,
                "busy" => SimFaultMode::BusyTimeout,
                "corrupt" => SimFaultMode::CorruptStatus,
                "disconnected" => SimFaultMode::Disconnected,
                other => return Err(format!("unknown fault mode '{other}'")),
            };
            dev.inject_fault(mode);
        }
        other => return Err(format!("unknown fault action '{other}'")),
    }
    Ok(format!(
        "{{\"ok\":true,\"device_id\":{},\"fault_mode\":\"{:?}\",\"resets\":{}}}\n",
        device_id,
        dev.fault_mode(),
        dev.resets
    ))
}

pub fn job_status_json(id: u64) -> String {
    let slot = driver_slot();
    let Some(ticket) = slot.lookup(id) else {
        return format!(
            "{{\"ok\":false,\"error\":\"unknown driver job id\",\"allocated_bytes\":{}}}\n",
            process::allocated()
        );
    };
    let Some(report) = ticket.result() else {
        return format!(
            "{{\"ok\":true,\"id\":{},\"running\":true,\"polls\":{},\"longest_us\":{},\"allocated_bytes\":{}}}\n",
            id,
            slot.polls,
            slot.longest_ns / 1000,
            process::allocated()
        );
    };
    let esc = crate::tools::json_escape;
    let err_json = match report.error.as_deref() {
        Some(e) => format!("\"{}\"", esc(e)),
        None => String::from("null"),
    };
    let fault_json = report
        .fault_vector
        .map_or_else(|| String::from("null"), |v| format!("{v}"));
    format!(
        "{{\"ok\":{},\"id\":{},\"running\":false,\"cancelled\":{},\"passed\":{},\"name\":\"{}\",\"revision\":{},\"elf_sha256\":\"{}\",\"exit_code\":{},\"fault_vector\":{},\"fault_rip\":{},\"granted_ops\":{},\"unauthorized_attempts\":{},\"total_revoked\":{},\"active_grants_after\":{},\"fault_rounds_completed\":{},\"crash_recoveries\":{},\"sim_resets\":{},\"stdout\":\"{}\",\"stderr\":\"{}\",\"error\":{},\"cpu_ns\":{},\"syscalls\":{},\"peak_bytes\":{},\"allocated_bytes\":{}}}\n",
        report.error.is_none(),
        id,
        report.cancelled,
        report.passed,
        esc(&report.name),
        report.revision,
        esc(&report.elf_sha256),
        report.exit_code,
        fault_json,
        report.fault_rip,
        report.granted_ops,
        report.unauthorized_attempts,
        report.total_revoked,
        report.active_grants_after,
        report.fault_rounds_completed,
        report.crash_recoveries,
        report.sim_resets,
        esc(&report.stdout),
        esc(&report.stderr),
        err_json,
        report.cpu_ns,
        report.syscalls,
        report.peak_bytes,
        process::allocated()
    )
}

pub fn receipts_json() -> String {
    let esc = crate::tools::json_escape;
    let host = HOST.lock();
    let items: Vec<String> = host
        .registry
        .receipts()
        .iter()
        .map(|r| {
            let fv = r
                .fault_vector
                .map_or_else(|| String::from("null"), |v| format!("{v}"));
            format!(
                "{{\"action\":\"{}\",\"driver\":\"{}\",\"revision\":{},\"elf_sha256\":\"{}\",\"ok\":{},\"fault_vector\":{},\"detail\":\"{}\"}}",
                esc(&r.action),
                esc(&r.driver),
                r.revision,
                hex_encode(&r.elf_sha256),
                r.ok,
                fv,
                esc(&r.detail)
            )
        })
        .collect();
    format!("{{\"ok\":true,\"receipts\":[{}]}}\n", items.join(","))
}

pub fn status_json() -> String {
    let esc = crate::tools::json_escape;
    let slot = driver_slot();
    let busy = slot.busy();
    let running_id = slot
        .running_id()
        .map_or_else(|| String::from("null"), |id| format!("{id}"));
    drop(slot);

    let usb_hids: Vec<String> = xhci::generic_hid_devices()
        .into_iter()
        .map(|(vid, pid, iface, events)| {
            format!(
                "{{\"vendor_id\":{vid},\"product_id\":{pid},\"vid_hex\":\"{vid:04x}\",\"pid_hex\":\"{pid:04x}\",\"interface\":{iface},\"events\":{events}}}"
            )
        })
        .collect();

    let mut host = HOST.lock();
    host.ensure_default_sim();
    let sims: Vec<String> = host
        .sim_devices
        .values()
        .map(|d| {
            format!(
                "{{\"device_id\":{},\"fault_mode\":\"{:?}\",\"resets\":{},\"reads\":{},\"writes\":{}}}",
                d.device_id,
                d.fault_mode(),
                d.resets,
                d.reads,
                d.writes
            )
        })
        .collect();
    let installed: Vec<String> = host
        .registry
        .installed_entries()
        .into_iter()
        .map(|(cur, prev)| {
            let prev_rev = prev.map_or_else(|| String::from("null"), |p| format!("{}", p.revision));
            let dev_kind = match cur.device {
                DeviceMatch::Sim { device_id } => format!("sim:{device_id}"),
                DeviceMatch::UsbHid {
                    vendor_id,
                    product_id,
                    interface,
                } => format!("usb_hid:{vendor_id:04x}:{product_id:04x}:{interface}"),
                DeviceMatch::Pci {
                    vendor_id,
                    device_id,
                } => format!("pci:{vendor_id:04x}:{device_id:04x}"),
            };
            format!(
                "{{\"name\":\"{}\",\"revision\":{},\"previous_revision\":{},\"device\":\"{}\",\"elf_file\":\"{}\",\"elf_sha256\":\"{}\"}}",
                esc(&cur.name),
                cur.revision,
                prev_rev,
                esc(&dev_kind),
                esc(&driver_elf_filename(&cur.elf_sha256)),
                hex_encode(&cur.elf_sha256)
            )
        })
        .collect();
    let boot_restored: Vec<String> = host
        .boot_restored
        .iter()
        .map(|b| {
            let fv = b
                .fault_vector
                .map_or_else(|| String::from("null"), |v| format!("{v}"));
            format!(
                "{{\"name\":\"{}\",\"revision\":{},\"elf_sha256\":\"{}\",\"ok\":{},\"exit_code\":{},\"fault_vector\":{},\"granted_ops\":{},\"active_grants_after\":{},\"detail\":\"{}\"}}",
                esc(&b.name),
                b.revision,
                esc(&b.elf_sha256),
                b.ok,
                b.exit_code,
                fv,
                b.granted_ops,
                b.active_grants_after,
                esc(&b.detail)
            )
        })
        .collect();
    let hid_queue_len = host.hid_queue.len();
    let hid_queue_dropped = host.hid_queue.dropped;
    let autostart_pending = host.autostart_queue.len();
    let receipts_count = host.registry.receipts().len();
    drop(host);

    format!(
        "{{\"ok\":true,\"abi_version\":{},\"iommu_hw_present\":{},\"iommu_driver_domain_active\":{},\"busy\":{},\"running_id\":{},\"autostart_pending\":{},\"allocated_bytes\":{},\"hid_queue_len\":{},\"hid_queue_dropped\":{},\"sim_devices\":[{}],\"usb_hid_devices\":[{}],\"installed\":[{}],\"boot_restored\":[{}],\"receipts_count\":{}}}\n",
        DRIVER_ABI_VERSION,
        iommu_hw_present(),
        iommu_driver_domain_active(),
        busy,
        running_id,
        autostart_pending,
        process::allocated(),
        hid_queue_len,
        hid_queue_dropped,
        sims.join(","),
        usb_hids.join(","),
        installed.join(","),
        boot_restored.join(","),
        receipts_count
    )
}
