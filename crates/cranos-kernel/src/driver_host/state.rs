use alloc::sync::Arc;
use alloc::{
    collections::{BTreeMap, VecDeque},
    string::String,
    vec::Vec,
};
use core::sync::atomic::AtomicU64;

use cranos_runtime::driver_sdk::{
    DeviceMatch, DriverManifest, DriverRegistry, DriverStoreIo, HidQueue, HidReport,
    MAX_RECEIPT_DETAIL_BYTES, SimDevice, SimFaultMode, hex_decode_into, persist_registry_to,
    truncate_utf8_bytes,
};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::hex_encode_lower;
use cranos_runtime::ui_apps_drvhost_hotpath::{
    CompletedTrialSummaryView, write_completed_trial_summary_into,
};

use crate::sync::SpinMutex;
use crate::worker::DriverRunOutcome;
use crate::{fat32, iommu};

pub(crate) const MAX_DRIVER_ELF_BYTES: usize = 16 << 20;
pub(super) const MAX_PENDING_TRIALS: usize = 8;
pub(super) const MAX_PENDING_TRIAL_BYTES: usize = 32 << 20;
pub(super) const DEFAULT_DRIVER_TIME_BUDGET_NS: u64 = 15_000_000_000;
pub(super) const MAX_FAULT_ROUNDS: u32 = 200;

#[derive(Clone, Debug)]
pub(super) struct PendingTrial {
    pub(super) manifest: DriverManifest,
    pub(super) elf: Arc<[u8]>,
}

#[derive(Clone, Debug)]
pub(super) struct BootProbeTarget {
    pub(super) name: String,
    pub(super) revision: u32,
    pub(super) elf_sha256: [u8; 32],
}

#[derive(Clone, Debug)]
pub(super) struct BootProbeResult {
    pub(super) name: String,
    pub(super) revision: u32,
    pub(super) elf_sha256: [u8; 32],
    pub(super) ok: bool,
    pub(super) exit_code: i32,
    pub(super) fault_vector: Option<u64>,
    pub(super) granted_ops: u64,
    pub(super) active_grants_after: usize,
    pub(super) detail: String,
}

impl BootProbeResult {
    pub(super) fn failed(manifest: &DriverManifest, detail: &str) -> Self {
        Self {
            name: manifest.name.clone(),
            revision: manifest.revision,
            elf_sha256: manifest.elf_sha256,
            ok: false,
            exit_code: -1,
            fault_vector: None,
            granted_ops: 0,
            active_grants_after: 0,
            detail: truncate_utf8_bytes(detail, MAX_RECEIPT_DETAIL_BYTES),
        }
    }
}

pub(super) fn bytes_into_utf8_string(bytes: Vec<u8>) -> String {
    String::from_utf8(bytes)
        .unwrap_or_else(|err| String::from_utf8_lossy(err.as_bytes()).into_owned())
}

pub(super) const MAX_SYSCALL_RX_SCRATCH_CAP: usize = 64 * 1024;
pub(super) static SYSCALL_RX_SCRATCH: SpinMutex<Vec<u8>> = SpinMutex::new(Vec::new());

pub(super) struct SyscallRxScratch(pub(super) Vec<u8>);

impl SyscallRxScratch {
    pub(super) fn take() -> Self {
        let mut buf = core::mem::take(&mut *SYSCALL_RX_SCRATCH.lock());
        buf.clear();
        Self(buf)
    }
}

impl Drop for SyscallRxScratch {
    fn drop(&mut self) {
        self.0.clear();
        if self.0.capacity() > MAX_SYSCALL_RX_SCRATCH_CAP {
            self.0.shrink_to(MAX_SYSCALL_RX_SCRATCH_CAP);
        }
        let buf = core::mem::take(&mut self.0);
        let mut slot = SYSCALL_RX_SCRATCH.lock();
        if slot.capacity() < buf.capacity() {
            *slot = buf;
        }
    }
}

pub(super) struct Fat32DriverStoreIo;

impl DriverStoreIo for Fat32DriverStoreIo {
    fn read_bank(&self, path: &str, max_bytes: usize) -> Result<Option<Vec<u8>>, String> {
        match fat32::read_complete(path, max_bytes) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(fat32::NOT_FOUND) => Ok(None),
            Err(err) => Err(String::from(err)),
        }
    }

    fn write_bank(&mut self, path: &str, data: &[u8]) -> Result<(), String> {
        fat32::write_file_safe(path, data)
            .map(|_| ())
            .map_err(String::from)
    }
}

pub(super) struct SimFaultResetGuard {
    pub(super) device_id: u32,
    pub(super) armed: bool,
}

impl SimFaultResetGuard {
    pub(super) fn inject(device_id: u32, mode: SimFaultMode) -> Self {
        let mut host = HOST.lock();
        host.ensure_default_sim();
        host.sim_devices
            .entry(device_id)
            .or_insert_with(|| SimDevice::new(device_id))
            .inject_fault(mode);
        Self {
            device_id,
            armed: true,
        }
    }

    pub(super) fn reset_now(mut self) {
        self.do_reset();
    }

    pub(super) fn do_reset(&mut self) {
        if self.armed {
            self.armed = false;
            let mut host = HOST.lock();
            if let Some(dev) = host.sim_devices.get_mut(&self.device_id) {
                dev.reset();
            }
        }
    }
}

impl Drop for SimFaultResetGuard {
    fn drop(&mut self) {
        self.do_reset();
    }
}

pub(super) struct DriverHostState {
    pub(super) sim_devices: BTreeMap<u32, SimDevice>,
    pub(super) hid_queue: HidQueue,
    pub(super) registry: DriverRegistry,
    pub(super) active_bank: Option<usize>,
    pub(super) pending_trials: BTreeMap<String, PendingTrial>,
    pub(super) pending_trial_order: VecDeque<String>,
    pub(super) pending_trial_bytes: usize,
    pub(super) boot_restored: Vec<BootProbeResult>,
    pub(super) boot_probe_queue: VecDeque<BootProbeTarget>,
    pub(super) active_trial_usb: Vec<(u64, u8)>,
    pub(super) sim_initialized: bool,
}

impl DriverHostState {
    const fn new() -> Self {
        Self {
            sim_devices: BTreeMap::new(),
            hid_queue: HidQueue::new(),
            registry: DriverRegistry::new(),
            active_bank: None,
            pending_trials: BTreeMap::new(),
            pending_trial_order: VecDeque::new(),
            pending_trial_bytes: 0,
            boot_restored: Vec::new(),
            boot_probe_queue: VecDeque::new(),
            active_trial_usb: Vec::new(),
            sim_initialized: false,
        }
    }

    pub(super) fn ensure_default_sim(&mut self) {
        if !self.sim_initialized {
            self.sim_initialized = true;
            self.sim_devices
                .entry(1)
                .or_insert_with(|| SimDevice::new(1));
        }
    }

    pub(super) fn remove_pending_trial(&mut self, name: &str) {
        if let Some(old) = self.pending_trials.remove(name) {
            self.pending_trial_bytes = self.pending_trial_bytes.saturating_sub(old.elf.len());
        }
        self.pending_trial_order.retain(|n| n != name);
        self.registry.clear_trial(name);
    }

    pub(super) fn record_trial_outcome(
        &mut self,
        manifest: &DriverManifest,
        elf: Vec<u8>,
        iommu_ok: bool,
        passed: bool,
        fault_vector: Option<u64>,
        detail: String,
    ) {
        self.remove_pending_trial(&manifest.name);
        let accepted = self
            .registry
            .record_trial(manifest, iommu_ok, passed, fault_vector, detail)
            .is_ok()
            && passed
            && fault_vector.is_none();
        if !accepted {
            return;
        }
        if elf.len() > MAX_PENDING_TRIAL_BYTES {
            self.registry.clear_trial(&manifest.name);
            return;
        }
        while self.pending_trials.len() >= MAX_PENDING_TRIALS
            || self.pending_trial_bytes.saturating_add(elf.len()) > MAX_PENDING_TRIAL_BYTES
        {
            let Some(evicted) = self.pending_trial_order.pop_front() else {
                break;
            };
            self.remove_pending_trial(&evicted);
        }
        self.pending_trial_bytes = self.pending_trial_bytes.saturating_add(elf.len());
        self.pending_trial_order.push_back(manifest.name.clone());
        self.pending_trials.insert(
            manifest.name.clone(),
            PendingTrial {
                manifest: manifest.clone(),
                elf: Arc::from(elf),
            },
        );
    }
}

#[derive(Default)]
pub(super) struct DriverJobReport {
    pub(super) cancelled: bool,
    pub(super) error: Option<String>,
    pub(super) name: String,
    pub(super) revision: u32,
    pub(super) elf_sha256: String,
    pub(super) passed: bool,
    pub(super) exit_code: i32,
    pub(super) fault_vector: Option<u64>,
    pub(super) fault_rip: u64,
    pub(super) granted_ops: u64,
    pub(super) unauthorized_attempts: u64,
    pub(super) total_revoked: u64,
    pub(super) active_grants_after: usize,
    pub(super) leaked_bytes: usize,
    pub(super) fault_rounds_completed: u32,
    pub(super) crash_recoveries: u32,
    pub(super) sim_resets: u64,
    pub(super) stdout: String,
    pub(super) stderr: String,
    pub(super) cpu_ns: u64,
    pub(super) syscalls: u64,
    pub(super) peak_bytes: usize,
    pub(super) iommu_had_domain: bool,
    pub(super) iommu_evt_count: u32,
    pub(super) iommu_io_page_fault: bool,
    pub(super) iommu_quarantined: bool,
    pub(super) iommu_ram_reusable: bool,
    pub(super) iommu_cmd_restored: bool,
    pub(super) iommu_flr_attempted: usize,
    pub(super) iommu_flr_ok: bool,
}

impl DriverJobReport {
    pub(super) fn cancelled() -> Self {
        Self {
            cancelled: true,
            exit_code: -1,
            ..Self::default()
        }
    }

    pub(super) fn failed(name: String, revision: u32, elf_sha256: String, error: String) -> Self {
        Self {
            error: Some(error),
            name,
            revision,
            elf_sha256,
            exit_code: -1,
            ..Self::default()
        }
    }

    pub(super) fn from_outcome(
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
            leaked_bytes: out.leaked_bytes,
            stdout,
            stderr: bytes_into_utf8_string(out.worker.stderr),
            cpu_ns: out.worker.cpu_ns,
            syscalls: out.worker.syscalls,
            peak_bytes: out.worker.peak_bytes,
            iommu_had_domain: out.pci_teardown.had_iommu,
            iommu_evt_count: out.pci_teardown.evt_count,
            iommu_io_page_fault: out.pci_teardown.io_page_fault,
            iommu_quarantined: out.pci_teardown.quarantined,
            iommu_ram_reusable: out.pci_teardown.ram_reusable,
            iommu_cmd_restored: out.pci_teardown.cmd_restored,
            iommu_flr_attempted: out.pci_teardown.flr_attempted,
            iommu_flr_ok: out.pci_teardown.flr_ok,
            ..Self::default()
        }
    }
}

pub(super) static HOST: SpinMutex<DriverHostState> = SpinMutex::new(DriverHostState::new());
pub(super) static DRIVER_SLOT: std::sync::Mutex<crate::build_job::Slot<DriverJobReport>> =
    std::sync::Mutex::new(crate::build_job::Slot::new());
pub(super) static NEXT_JOB_ID: AtomicU64 = AtomicU64::new(1);

pub(super) fn driver_slot()
-> std::sync::MutexGuard<'static, crate::build_job::Slot<DriverJobReport>> {
    DRIVER_SLOT.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) type PendingTrialInfo = (u32, [u8; 32], Option<[u8; 32]>, bool);

pub(crate) fn pending_trial_info(name: &str) -> Option<PendingTrialInfo> {
    let host = HOST.lock();
    let pending = host.pending_trials.get(name)?;
    let is_pci = matches!(pending.manifest.device, DeviceMatch::Pci { .. });
    Some((
        pending.manifest.revision,
        pending.manifest.elf_sha256,
        pending.manifest.source_sha256,
        is_pci,
    ))
}

pub(crate) fn installed_driver_is_pci(name: &str) -> bool {
    let host = HOST.lock();
    host.registry
        .installed(name)
        .is_some_and(|m| matches!(m.device, DeviceMatch::Pci { .. }))
}

pub(crate) fn installed_driver_sha256(name: &str) -> Option<[u8; 32]> {
    let host = HOST.lock();
    host.registry.installed(name).map(|m| m.elf_sha256)
}

pub(crate) fn completed_trial_summary(id: u64) -> Option<(bool, [u8; 32], String)> {
    let slot = driver_slot();
    if slot.running_id() == Some(id) {
        return None;
    }
    let receipt = slot.lookup(id)?;
    let rep = receipt.result()?;
    let sha = hex_decode_32(&rep.elf_sha256).unwrap_or([0; 32]);
    let mut detail = String::with_capacity(64);
    write_completed_trial_summary_into(
        &mut detail,
        &CompletedTrialSummaryView {
            id,
            passed: rep.passed,
            exit_code: rep.exit_code,
            fault_vector: rep.fault_vector,
            granted_ops: rep.granted_ops,
            leaked_bytes: rep.leaked_bytes,
            error: rep.error.as_deref(),
        },
    );
    Some((rep.passed, sha, detail))
}

/// Returns whether ACPI AMD-Vi or Intel VT-d IOMMU hardware is present and not quarantined.
pub fn iommu_hw_present() -> bool {
    iommu::hw_present()
}

/// Returns whether this host can attach a live 4 KiB per-driver hardware IOMMU isolation domain.
pub fn iommu_pci_isolatable() -> bool {
    iommu::pci_isolatable()
}

/// Returns whether a dedicated per-driver hardware IOMMU DMA isolation domain is currently active.
pub fn iommu_driver_domain_active() -> bool {
    iommu::active_driver_domain_bdf().is_some()
}

/// Enqueues a mediated nonessential USB HID report from kernel xHCI without exposing raw MMIO/DMA.
pub fn push_hid_report(report: HidReport) {
    HOST.lock().hid_queue.push(report);
}

pub(super) fn hex_encode(bytes: &[u8]) -> String {
    hex_encode_lower(bytes)
}

pub(super) fn hex_decode_32(text: &str) -> Result<[u8; 32], String> {
    let trimmed = text.trim();
    if trimmed.len() != 64 {
        return Err(String::from("expected 64-character hex SHA-256 digest"));
    }
    let mut out = [0u8; 32];
    match hex_decode_into(trimmed, &mut out) {
        Some(32) => Ok(out),
        _ => Err(String::from("invalid hex digit in SHA-256 digest")),
    }
}

pub(super) fn persist_staged_registry(
    mut staged_registry: DriverRegistry,
    clear_pending_for: Option<&str>,
) -> Result<(), String> {
    let active_bank = HOST.lock().active_bank;
    let mut io = Fat32DriverStoreIo;
    let new_bank = persist_registry_to(&mut io, active_bank, &mut staged_registry)?;
    let mut host = HOST.lock();
    host.registry = staged_registry;
    host.active_bank = Some(new_bank);
    if let Some(name) = clear_pending_for {
        host.remove_pending_trial(name);
    }
    Ok(())
}
