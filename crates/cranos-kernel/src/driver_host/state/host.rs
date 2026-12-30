use alloc::sync::Arc;
use alloc::{
    collections::{BTreeMap, VecDeque},
    string::String,
    vec::Vec,
};

use cranos_runtime::driver_sdk::{
    DriverManifest, DriverRegistry, HidQueue, MAX_RECEIPT_DETAIL_BYTES, SimDevice, SimFaultMode,
    truncate_utf8_bytes,
};

use crate::sync::SpinMutex;

pub(crate) const MAX_DRIVER_ELF_BYTES: usize = 16 << 20;
const MAX_PENDING_TRIALS: usize = 8;
const MAX_PENDING_TRIAL_BYTES: usize = 32 << 20;
pub(in super::super) const DEFAULT_DRIVER_TIME_BUDGET_NS: u64 = 15_000_000_000;
pub(in super::super) const MAX_FAULT_ROUNDS: u32 = 200;

#[derive(Clone, Debug)]
pub(in super::super) struct PendingTrial {
    pub(in super::super) manifest: DriverManifest,
    pub(in super::super) elf: Arc<[u8]>,
}

#[derive(Clone, Debug)]
pub(in super::super) struct BootProbeTarget {
    pub(in super::super) name: String,
    pub(in super::super) revision: u32,
    pub(in super::super) elf_sha256: [u8; 32],
}

#[derive(Clone, Debug)]
pub(in super::super) struct BootProbeResult {
    pub(in super::super) name: String,
    pub(in super::super) revision: u32,
    pub(in super::super) elf_sha256: [u8; 32],
    pub(in super::super) ok: bool,
    pub(in super::super) exit_code: i32,
    pub(in super::super) fault_vector: Option<u64>,
    pub(in super::super) granted_ops: u64,
    pub(in super::super) active_grants_after: usize,
    pub(in super::super) detail: String,
}

impl BootProbeResult {
    pub(in super::super) fn failed(manifest: &DriverManifest, detail: &str) -> Self {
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

pub(in super::super) struct SimFaultResetGuard {
    pub(in super::super) device_id: u32,
    pub(in super::super) armed: bool,
}

impl SimFaultResetGuard {
    pub(in super::super) fn inject(device_id: u32, mode: SimFaultMode) -> Self {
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

    pub(in super::super) fn reset_now(mut self) {
        self.do_reset();
    }

    pub(in super::super) fn do_reset(&mut self) {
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

pub(in super::super) struct DriverHostState {
    pub(in super::super) sim_devices: BTreeMap<u32, SimDevice>,
    pub(in super::super) hid_queue: HidQueue,
    pub(in super::super) registry: DriverRegistry,
    pub(in super::super) active_bank: Option<usize>,
    pub(in super::super) pending_trials: BTreeMap<String, PendingTrial>,
    pub(in super::super) pending_trial_order: VecDeque<String>,
    pub(in super::super) pending_trial_bytes: usize,
    pub(in super::super) boot_restored: Vec<BootProbeResult>,
    pub(in super::super) boot_probe_queue: VecDeque<BootProbeTarget>,
    pub(in super::super) active_trial_usb: Vec<(u64, u8)>,
    pub(in super::super) sim_initialized: bool,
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

    pub(in super::super) fn ensure_default_sim(&mut self) {
        if !self.sim_initialized {
            self.sim_initialized = true;
            self.sim_devices
                .entry(1)
                .or_insert_with(|| SimDevice::new(1));
        }
    }

    pub(in super::super) fn remove_pending_trial(&mut self, name: &str) {
        if let Some(old) = self.pending_trials.remove(name) {
            self.pending_trial_bytes = self.pending_trial_bytes.saturating_sub(old.elf.len());
        }
        self.pending_trial_order.retain(|n| n != name);
        self.registry.clear_trial(name);
    }

    pub(in super::super) fn record_trial_outcome(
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

pub(in super::super) static HOST: SpinMutex<DriverHostState> =
    SpinMutex::new(DriverHostState::new());
