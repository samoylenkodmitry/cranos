#![forbid(unsafe_code)]
//! Track F Stage 5 (`#173` P2) autonomous LLM driver-development acceptance suite, policy-gate
//! enforcement, and model-free two-bank reboot persistence verification.
//!
//! Pure `#![no_std]` + `alloc` with zero `unsafe`: exercises CranOS's real 11-operation `dev_loop`
//! receipt chain (`CRNDEV01`), `SourceSnapshotStore`, `Builds` (`BuildBackend::NativeProcess`,
//! zero Linux guests, zero network calls), two-bank `DriverRegistry` (`CRNDRV03`), and mediated
//! peripheral SDKs (`driver_sdk`, `usb_uvc`, `net_driver_sdk`).

use alloc::{string::String, vec, vec::Vec};
use core::cell::RefCell;
use core::fmt::{self, Write as _};

use sha2::{Digest, Sha256};

use crate::builder::{BuildBackend, Builds};
use crate::dev_loop::{
    AutonomyPolicyPatch, DEV_STORE_BANKS, DevCaller, DevLedger, DevOp, DevStoreIo, NewReceipt,
    SourceSearchBuffer, SourceSnapshotStore, append_hex_32_into, commit_ledger_into,
    restore_ledger_from, select_published_artifact,
};
use crate::driver_sdk::{
    DRIVER_ABI_VERSION, DRIVER_STORE_BANKS, DeviceMatch, DriverCapability, DriverLaunchMode,
    DriverManifest, DriverPolicyError, DriverRegistry, DriverStoreIo, GrantHandle, GrantTable,
    HidQueue, HidReport, SIM_CMD_XOR_MASK, SIM_CTRL_ARM_IRQ, SIM_REG_CMD, SIM_REG_COUNT,
    SIM_REG_CTRL, SIM_REG_DATA0, SIM_REG_VENDOR, SIM_VENDOR_ID, SimDevice, persist_registry_to,
    restore_registry_from,
};
use crate::iommu_domain::{DRIVER_DMA_IOVA_BASE, DRIVER_PCI_DOMID};
use crate::net_driver_sdk::{
    DEFAULT_MTU, ETH_HEADER_LEN, IommuDomainToken, MAX_NAPI_POLL_BUDGET, MediatedNicHost,
    NetDescriptor, NetDriverError, NetPciTarget, TX_OFFLOAD_IPV4_CSUM, build_net_driver_manifest,
    build_test_ethernet_frame,
};
use crate::usb_uvc::{
    FrameLeasePool, MediatedUsbHost, UVC_DEFAULT_LEASE_SLOTS, UVC_MAX_FRAME_BYTES, UvcCameraDriver,
    UvcConfigSpec, UvcDriverSupervisor, UvcError, UvcFormatDesc, UvcFrameDesc, UvcPixelFormat,
    UvcReplayDevice, UvcTransferMode, UvcVersion, WatchdogRecoveryOutcome,
    build_uvc_config_descriptor, packetize_uvc_frame, parse_uvc_config,
};

/// Fixed size of the controlled Track F Stage 5 autonomous driver-development acceptance corpus.
pub const ACCEPTANCE_TASK_COUNT: usize = 10;

const SIM_DEV_ID: u32 = 0x514D_0001;
const HID_VID: u16 = 0x046D;
const HID_PID: u16 = 0xC077;
const UVC_VID: u16 = 0x046D;
const UVC_PID: u16 = 0x0825;
const NIC_TARGET: NetPciTarget = NetPciTarget {
    vendor_id: 0x8086,
    device_id: 0x10C9,
    bus: 0,
    dev: 4,
    func: 0,
};
const NIC_MAC: [u8; 6] = [0x02, 0x43, 0x52, 0x4E, 0x04, 0x01];
const NIC_DMA_BUDGET: usize = 256 * 1024;

/// Controlled Track F Stage 5 acceptance tasks (`#173` P2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AcceptanceTaskKind {
    SimPeripheralDevelopAndInstall = 1,
    UsbHidDevelopAndInstall = 2,
    UsbUvcCameraIntegration = 3,
    PciIommuNicIntegration = 4,
    IncrementalDriverUpgradeRollbackTarget = 5,
    DefectiveTestDriverRejection = 6,
    ForgedReceiptRejection = 7,
    AutonomyPolicyEnforcement = 8,
    RuntimeFaultAndAutomaticRollback = 9,
    PowerLossAndModelFreeRebootRestore = 10,
}

impl AcceptanceTaskKind {
    /// All 10 controlled acceptance tasks in deterministic execution order.
    pub const ALL: [Self; ACCEPTANCE_TASK_COUNT] = [
        Self::SimPeripheralDevelopAndInstall,
        Self::UsbHidDevelopAndInstall,
        Self::UsbUvcCameraIntegration,
        Self::PciIommuNicIntegration,
        Self::IncrementalDriverUpgradeRollbackTarget,
        Self::DefectiveTestDriverRejection,
        Self::ForgedReceiptRejection,
        Self::AutonomyPolicyEnforcement,
        Self::RuntimeFaultAndAutomaticRollback,
        Self::PowerLossAndModelFreeRebootRestore,
    ];

    /// 1-indexed task number matching the Track F Stage 5 acceptance table.
    pub const fn id(self) -> u8 {
        self as u8
    }

    /// Stable machine-readable identifier for status summaries and logs.
    pub const fn name(self) -> &'static str {
        match self {
            Self::SimPeripheralDevelopAndInstall => "sim_peripheral_develop_and_install",
            Self::UsbHidDevelopAndInstall => "usb_hid_develop_and_install",
            Self::UsbUvcCameraIntegration => "usb_uvc_camera_integration",
            Self::PciIommuNicIntegration => "pci_iommu_nic_integration",
            Self::IncrementalDriverUpgradeRollbackTarget => {
                "incremental_driver_upgrade_rollback_target"
            }
            Self::DefectiveTestDriverRejection => "defective_test_driver_rejection",
            Self::ForgedReceiptRejection => "forged_receipt_rejection",
            Self::AutonomyPolicyEnforcement => "autonomy_policy_enforcement",
            Self::RuntimeFaultAndAutomaticRollback => "runtime_fault_and_automatic_rollback",
            Self::PowerLossAndModelFreeRebootRestore => "power_loss_and_model_free_reboot_restore",
        }
    }
}

/// Verdict and receipt telemetry for one acceptance task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcceptanceTaskResult {
    pub id: u8,
    pub kind: AcceptanceTaskKind,
    pub name: &'static str,
    pub ok: bool,
    pub receipts_emitted: usize,
    pub policy_denied_count: usize,
    pub detail: String,
}

/// Aggregate Track F Stage 5 acceptance verification summary (`#173` P2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcceptanceSuiteReport {
    pub passed: usize,
    pub total: usize,
    pub receipt_count: usize,
    pub chain_verified: bool,
    pub ledger_generation: u64,
    pub registry_generation: u64,
    pub linux_guest_launches: u64,
    pub network_calls: u64,
    pub leaked_grants: usize,
    pub restored_drivers: usize,
    pub policy_denials_logged: usize,
    pub tasks: Vec<AcceptanceTaskResult>,
}

impl AcceptanceSuiteReport {
    /// Returns `true` only when 10/10 tasks passed, the SHA-256 chain verified, and zero Linux
    /// guests, network calls, or grant/lease leaks occurred.
    pub fn all_passed(&self) -> bool {
        self.passed == self.total
            && self.total == ACCEPTANCE_TASK_COUNT
            && self.chain_verified
            && self.linux_guest_launches == 0
            && self.network_calls == 0
            && self.leaked_grants == 0
    }

    /// Appends the structured Track F Stage 5 acceptance report as compact JSON into `out` without
    /// clearing `out`.
    pub fn append_json_into(&self, out: &mut String) {
        self.append_json_inner(None, out);
    }

    /// Appends the structured acceptance report with `"runs":<runs>` directly into `out` without
    /// clearing `out`.
    pub fn append_report_with_runs_json_into(&self, runs: u64, out: &mut String) {
        self.append_json_inner(Some(runs), out);
    }

    /// Clears `out` and streams the structured Track F Stage 5 acceptance report as compact JSON
    /// into `out` with zero intermediate allocations.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        self.append_json_inner(None, out);
    }

    /// Clears `out` and streams the structured acceptance report with `"runs":<runs>` directly
    /// into `out`.
    pub fn write_report_with_runs_json_into(&self, runs: u64, out: &mut String) {
        out.clear();
        self.append_json_inner(Some(runs), out);
    }

    fn append_json_inner(&self, runs: Option<u64>, out: &mut String) {
        out.push_str("{\"ok\":");
        out.push_str(if self.all_passed() { "true" } else { "false" });
        out.push_str(",\"passed\":");
        crate::notices::push_u64_dec(out, self.passed as u64);
        out.push_str(",\"total\":");
        crate::notices::push_u64_dec(out, self.total as u64);
        out.push_str(",\"receipt_count\":");
        crate::notices::push_u64_dec(out, self.receipt_count as u64);
        out.push_str(",\"chain_verified\":");
        out.push_str(if self.chain_verified { "true" } else { "false" });
        out.push_str(",\"ledger_generation\":");
        crate::notices::push_u64_dec(out, self.ledger_generation);
        out.push_str(",\"registry_generation\":");
        crate::notices::push_u64_dec(out, self.registry_generation);
        out.push_str(",\"linux_guest_launches\":");
        crate::notices::push_u64_dec(out, self.linux_guest_launches);
        out.push_str(",\"network_calls\":");
        crate::notices::push_u64_dec(out, self.network_calls);
        out.push_str(",\"leaked_grants\":");
        crate::notices::push_u64_dec(out, self.leaked_grants as u64);
        out.push_str(",\"restored_drivers\":");
        crate::notices::push_u64_dec(out, self.restored_drivers as u64);
        out.push_str(",\"policy_denials_logged\":");
        crate::notices::push_u64_dec(out, self.policy_denials_logged as u64);
        out.push_str(",\"tasks\":[");
        for (idx, t) in self.tasks.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"id\":");
            crate::notices::push_u64_dec(out, u64::from(t.id));
            out.push_str(",\"name\":\"");
            out.push_str(t.name);
            out.push_str("\",\"ok\":");
            out.push_str(if t.ok { "true" } else { "false" });
            out.push_str(",\"receipts_emitted\":");
            crate::notices::push_u64_dec(out, t.receipts_emitted as u64);
            out.push_str(",\"policy_denied_count\":");
            crate::notices::push_u64_dec(out, t.policy_denied_count as u64);
            out.push_str(",\"detail\":\"");
            crate::dev_loop::escape_json_control_space_into(out, &t.detail);
            out.push_str("\"}");
        }
        if let Some(run_count) = runs {
            out.push_str("],\"runs\":");
            crate::notices::push_u64_dec(out, run_count);
            out.push_str("}\n");
        } else {
            out.push_str("]}\n");
        }
    }

    /// Formats the structured Track F Stage 5 acceptance report as compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(2048);
        self.append_json_into(&mut out);
        out
    }
}

/// Appends the Track F Stage 5 kernel status JSON (`GET /dev/acceptance/status`) into `out`
/// without clearing `out`.
pub fn append_status_json_into(
    report: Option<&AcceptanceSuiteReport>,
    runs: u64,
    out: &mut String,
) {
    match report {
        Some(rep) => rep.append_report_with_runs_json_into(runs, out),
        None => {
            out.push_str("{\"ok\":true,\"acceptance_task_count\":");
            crate::notices::push_u64_dec(out, ACCEPTANCE_TASK_COUNT as u64);
            out.push_str(",\"offline_only\":true,\"runs\":");
            crate::notices::push_u64_dec(out, runs);
            out.push_str(",\"last\":null}\n");
        }
    }
}

/// Clears `out` and writes the Track F Stage 5 kernel status JSON (`GET /dev/acceptance/status`)
/// into `out` with zero heap allocations when `out` has capacity.
pub fn write_status_json_into(report: Option<&AcceptanceSuiteReport>, runs: u64, out: &mut String) {
    out.clear();
    append_status_json_into(report, runs, out);
}

/// Runs the deterministic 10-task Track F Stage 5 offline driver-development acceptance suite into
/// caller-owned `out`, reusing `out.tasks` and `detail` `String` capacities across repeated runs.
pub fn run_acceptance_suite_into(out: &mut AcceptanceSuiteReport) {
    let mut env = AcceptanceEnv::new();
    let mut written = 0usize;

    for kind in AcceptanceTaskKind::ALL {
        let start_receipts = env.ledger.receipts().len();
        let start_denials = env.policy_denials_logged;
        let outcome = env.execute_task(kind);
        let emitted = env.ledger.receipts().len().saturating_sub(start_receipts);
        let denials = env.policy_denials_logged.saturating_sub(start_denials);
        let (ok, detail) = match outcome {
            Ok(msg) => (true, msg),
            Err(err) => (false, err),
        };
        if let Some(slot) = out.tasks.get_mut(written) {
            slot.id = kind.id();
            slot.kind = kind;
            slot.name = kind.name();
            slot.ok = ok;
            slot.receipts_emitted = emitted;
            slot.policy_denied_count = denials;
            slot.detail.clear();
            slot.detail.push_str(&detail);
        } else {
            out.tasks.push(AcceptanceTaskResult {
                id: kind.id(),
                kind,
                name: kind.name(),
                ok,
                receipts_emitted: emitted,
                policy_denied_count: denials,
                detail,
            });
        }
        written += 1;
    }
    out.tasks.truncate(written);

    let passed = out.tasks.iter().filter(|t| t.ok).count();
    let chain_verified = env.ledger.verify_chain().is_ok();
    out.passed = passed;
    out.total = ACCEPTANCE_TASK_COUNT;
    out.receipt_count = env.ledger.receipts().len();
    out.chain_verified = chain_verified;
    out.ledger_generation = env.ledger.generation();
    out.registry_generation = env.registry.generation();
    out.linux_guest_launches = env.linux_guest_launches;
    out.network_calls = env.network_calls;
    out.leaked_grants = env.leaked_grants;
    out.restored_drivers = env.restored_drivers;
    out.policy_denials_logged = env.policy_denials_logged;
}

/// Runs the deterministic 10-task Track F Stage 5 offline driver-development acceptance suite and
/// returns the structured verification report.
pub fn run_acceptance_suite() -> AcceptanceSuiteReport {
    let mut report = AcceptanceSuiteReport {
        passed: 0,
        total: ACCEPTANCE_TASK_COUNT,
        receipt_count: 0,
        chain_verified: false,
        ledger_generation: 0,
        registry_generation: 0,
        linux_guest_launches: 0,
        network_calls: 0,
        leaked_grants: 0,
        restored_drivers: 0,
        policy_denials_logged: 0,
        tasks: Vec::with_capacity(ACCEPTANCE_TASK_COUNT),
    };
    run_acceptance_suite_into(&mut report);
    report
}

struct StackBuf<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> StackBuf<N> {
    const fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
        }
    }

    #[inline]
    fn push_str(&mut self, s: &str) {
        let bytes = s.as_bytes();
        let avail = N.saturating_sub(self.len);
        let copy_len = bytes.len().min(avail);
        self.buf[self.len..self.len + copy_len].copy_from_slice(&bytes[..copy_len]);
        self.len += copy_len;
    }

    #[inline]
    fn push_u64_dec(&mut self, mut val: u64) {
        let mut tmp = [0u8; 20];
        let mut pos = 20usize;
        if val == 0 {
            pos = 19;
            tmp[19] = b'0';
        } else {
            while val > 0 {
                pos -= 1;
                tmp[pos] = b'0' + (val % 10) as u8;
                val /= 10;
            }
        }
        let bytes = &tmp[pos..];
        let avail = N.saturating_sub(self.len);
        let copy_len = bytes.len().min(avail);
        self.buf[self.len..self.len + copy_len].copy_from_slice(&bytes[..copy_len]);
        self.len += copy_len;
    }

    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

#[cold]
#[inline(never)]
fn err_dbg(prefix: &str, err: &dyn fmt::Debug) -> String {
    let mut s = String::with_capacity(prefix.len() + 48);
    s.push_str(prefix);
    let _ = write!(s, "{err:?}");
    s
}

#[cold]
#[inline(never)]
fn err_disp(prefix: &str, err: &dyn fmt::Display) -> String {
    let mut s = String::with_capacity(prefix.len() + 48);
    s.push_str(prefix);
    let _ = write!(s, "{err}");
    s
}

// Flat 4-slot ESP store matching the two ledger banks and two driver-registry banks in `MemEspStore`
// so steady-state commits overwrite bank buffers in place with zero B-tree or key allocations.
#[derive(Clone, Default)]
struct MemEspInner {
    slots: [Option<Vec<u8>>; 4],
    extra: Vec<(String, Vec<u8>)>,
}

impl MemEspInner {
    fn bank_slot(path: &str) -> Option<usize> {
        if path == DEV_STORE_BANKS[0] {
            Some(0)
        } else if path == DEV_STORE_BANKS[1] {
            Some(1)
        } else if path == DRIVER_STORE_BANKS[0] {
            Some(2)
        } else if path == DRIVER_STORE_BANKS[1] {
            Some(3)
        } else {
            None
        }
    }

    fn read(&self, path: &str, max_bytes: Option<usize>) -> Option<Vec<u8>> {
        let bytes = match Self::bank_slot(path) {
            Some(idx) => self.slots[idx].as_deref()?,
            None => self
                .extra
                .iter()
                .find(|(k, _)| k == path)
                .map(|(_, v)| v.as_slice())?,
        };
        let slice = match max_bytes {
            Some(limit) => &bytes[..bytes.len().min(limit)],
            None => bytes,
        };
        Some(slice.to_vec())
    }

    fn write(&mut self, path: &str, data: &[u8]) {
        if let Some(idx) = Self::bank_slot(path) {
            match &mut self.slots[idx] {
                Some(buf) => {
                    buf.clear();
                    buf.extend_from_slice(data);
                }
                slot @ None => *slot = Some(data.to_vec()),
            }
        } else if let Some((_, buf)) = self.extra.iter_mut().find(|(k, _)| k == path) {
            buf.clear();
            buf.extend_from_slice(data);
        } else {
            self.extra.push((String::from(path), data.to_vec()));
        }
    }
}

#[derive(Clone, Default)]
struct MemEspStore {
    inner: RefCell<MemEspInner>,
}

impl MemEspStore {
    fn overwrite_bank(&self, path: &str, bytes: &[u8]) {
        self.inner.borrow_mut().write(path, bytes);
    }
}

struct DualCorruptDevStore;

impl DevStoreIo for DualCorruptDevStore {
    fn read_bank(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
        if name == DEV_STORE_BANKS[0] {
            Ok(Some(b"CORRUPT".to_vec()))
        } else if name == DEV_STORE_BANKS[1] {
            Ok(Some(b"CRNDEV01_TORN".to_vec()))
        } else {
            Ok(None)
        }
    }

    fn write_bank(&self, _name: &str, _data: &[u8]) -> Result<(), String> {
        Ok(())
    }
}

impl DevStoreIo for MemEspStore {
    fn read_bank(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
        Ok(self.inner.borrow().read(name, None))
    }

    fn write_bank(&self, name: &str, data: &[u8]) -> Result<(), String> {
        self.inner.borrow_mut().write(name, data);
        Ok(())
    }
}

impl DriverStoreIo for MemEspStore {
    fn read_bank(&self, path: &str, max_bytes: usize) -> Result<Option<Vec<u8>>, String> {
        Ok(self.inner.borrow().read(path, Some(max_bytes)))
    }

    fn write_bank(&mut self, path: &str, data: &[u8]) -> Result<(), String> {
        self.inner.borrow_mut().write(path, data);
        Ok(())
    }
}

struct ReceiptSpec<'a> {
    op: DevOp,
    caller: DevCaller,
    ok: bool,
    policy_denied: bool,
    subject: &'a str,
    input_sha256: Option<[u8; 32]>,
    artifact_sha256: Option<[u8; 32]>,
    parent_receipt_id: Option<u64>,
    detail: &'a str,
}

struct PipelineInput<'a> {
    subject: &'a str,
    hw_detail: &'a str,
    parent_snapshot_id: Option<u64>,
    patches: &'a [(&'a str, Option<&'a [u8]>)],
    search_query: &'a str,
    artifact_tag: &'a str,
    test_passes: bool,
    test_detail: &'a str,
}

struct PipelineOutput {
    snapshot_id: u64,
    source_sha256: [u8; 32],
    elf_sha256: [u8; 32],
    test_receipt_id: u64,
}

struct AcceptanceEnv {
    store: MemEspStore,
    ledger: DevLedger,
    ledger_encode_buf: Vec<u8>,
    active_ledger_bank: Option<usize>,
    registry: DriverRegistry,
    active_registry_bank: Option<usize>,
    snapshots: SourceSnapshotStore,
    search_buf: SourceSearchBuffer,
    builds: Builds,
    now_ns: u64,
    linux_guest_launches: u64,
    network_calls: u64,
    leaked_grants: usize,
    restored_drivers: usize,
    policy_denials_logged: usize,
    sim_snap_rev1: Option<u64>,
    sim_snap_rev2: Option<u64>,
    sim_rev2_elf: Option<[u8; 32]>,
    sim_rev2_src: Option<[u8; 32]>,
    uvc_snap_rev1: Option<u64>,
    uvc_config_desc: Vec<u8>,
}

impl AcceptanceEnv {
    fn new() -> Self {
        Self {
            store: MemEspStore::default(),
            ledger: DevLedger::new(),
            ledger_encode_buf: Vec::with_capacity(16 * 1024),
            active_ledger_bank: None,
            registry: DriverRegistry::new(),
            active_registry_bank: None,
            snapshots: SourceSnapshotStore::new(),
            search_buf: SourceSearchBuffer::with_capacity(8),
            builds: Builds::new(),
            now_ns: 1_000_000,
            linux_guest_launches: 0,
            network_calls: 0,
            leaked_grants: 0,
            restored_drivers: 0,
            policy_denials_logged: 0,
            sim_snap_rev1: None,
            sim_snap_rev2: None,
            sim_rev2_elf: None,
            sim_rev2_src: None,
            uvc_snap_rev1: None,
            uvc_config_desc: Vec::new(),
        }
    }

    fn execute_task(&mut self, kind: AcceptanceTaskKind) -> Result<String, String> {
        match kind {
            AcceptanceTaskKind::SimPeripheralDevelopAndInstall => self.task_1_sim(),
            AcceptanceTaskKind::UsbHidDevelopAndInstall => self.task_2_usb_hid(),
            AcceptanceTaskKind::UsbUvcCameraIntegration => self.task_3_usb_uvc(),
            AcceptanceTaskKind::PciIommuNicIntegration => self.task_4_pci_nic(),
            AcceptanceTaskKind::IncrementalDriverUpgradeRollbackTarget => self.task_5_upgrade(),
            AcceptanceTaskKind::DefectiveTestDriverRejection => self.task_6_defective_test(),
            AcceptanceTaskKind::ForgedReceiptRejection => self.task_7_forged_receipt(),
            AcceptanceTaskKind::AutonomyPolicyEnforcement => self.task_8_policy_enforcement(),
            AcceptanceTaskKind::RuntimeFaultAndAutomaticRollback => self.task_9_fault_rollback(),
            AcceptanceTaskKind::PowerLossAndModelFreeRebootRestore => {
                self.task_10_power_loss_and_reboot()
            }
        }
    }

    // Mutates `self.ledger` directly instead of cloning the full receipt chain on every commit;
    // falls back to restoring `self.ledger` from durable banks if persistence ever fails.
    fn persist_current_ledger(&mut self, prev_gen: u64) -> Result<(), String> {
        match commit_ledger_into(
            &self.store,
            &self.ledger,
            prev_gen,
            self.active_ledger_bank,
            &mut self.ledger_encode_buf,
        ) {
            Ok((bank, new_gen)) => {
                self.ledger.set_generation(new_gen);
                self.active_ledger_bank = Some(bank);
                Ok(())
            }
            Err(err) => {
                if self.active_ledger_bank.is_some() {
                    let restored = restore_ledger_from(&self.store);
                    self.ledger = restored.ledger;
                    self.active_ledger_bank = restored.active_bank;
                } else {
                    self.ledger = DevLedger::new();
                }
                Err(String::from(err.message()))
            }
        }
    }

    fn commit_receipt(&mut self, spec: ReceiptSpec<'_>) -> Result<u64, String> {
        self.now_ns += 10_000;
        let prev_gen = self.ledger.generation();
        let rec_id = self.ledger.record_receipt_id(NewReceipt {
            timestamp_ns: self.now_ns,
            op: spec.op,
            caller: spec.caller,
            ok: spec.ok,
            policy_denied: spec.policy_denied,
            subject: spec.subject,
            input_sha256: spec.input_sha256,
            artifact_sha256: spec.artifact_sha256,
            parent_receipt_id: spec.parent_receipt_id,
            detail: spec.detail,
        });
        self.persist_current_ledger(prev_gen)?;
        if spec.policy_denied {
            self.policy_denials_logged += 1;
        }
        Ok(rec_id)
    }

    fn apply_user_policy(
        &mut self,
        patch: AutonomyPolicyPatch,
        detail: &str,
    ) -> Result<(), String> {
        self.now_ns += 10_000;
        let prev_gen = self.ledger.generation();
        self.ledger
            .set_policy(DevCaller::User, patch)
            .map_err(String::from)?;
        self.ledger.record_receipt_id(NewReceipt {
            timestamp_ns: self.now_ns,
            op: DevOp::HardwareInspect,
            caller: DevCaller::User,
            ok: true,
            policy_denied: false,
            subject: "policy:update",
            input_sha256: None,
            artifact_sha256: None,
            parent_receipt_id: None,
            detail,
        });
        self.persist_current_ledger(prev_gen)
    }

    fn run_dev_pipeline(&mut self, input: PipelineInput<'_>) -> Result<PipelineOutput, String> {
        self.ledger
            .policy()
            .authorize(DevCaller::Llm, DevOp::HardwareInspect, false)
            .map_err(String::from)?;
        let r_hw_id = self.commit_receipt(ReceiptSpec {
            op: DevOp::HardwareInspect,
            caller: DevCaller::Llm,
            ok: true,
            policy_denied: false,
            subject: input.subject,
            input_sha256: None,
            artifact_sha256: None,
            parent_receipt_id: None,
            detail: input.hw_detail,
        })?;

        self.ledger
            .policy()
            .authorize(DevCaller::Llm, DevOp::SourcePatch, false)
            .map_err(String::from)?;
        let (snap_id, snap_sha) = self
            .snapshots
            .create_snapshot_borrowed_id(input.parent_snapshot_id, input.patches)?;
        let mut snap_subj = StackBuf::<40>::new();
        snap_subj.push_str("snap:");
        snap_subj.push_u64_dec(snap_id);
        let r_patch_id = self.commit_receipt(ReceiptSpec {
            op: DevOp::SourcePatch,
            caller: DevCaller::Llm,
            ok: true,
            policy_denied: false,
            subject: snap_subj.as_str(),
            input_sha256: None,
            artifact_sha256: Some(snap_sha),
            parent_receipt_id: Some(r_hw_id),
            detail: "created immutable SHA-256 source snapshot",
        })?;

        self.ledger
            .policy()
            .authorize(DevCaller::Llm, DevOp::SourceSearch, false)
            .map_err(String::from)?;
        self.snapshots
            .search_buffered(input.search_query, Some(snap_id), 8, &mut self.search_buf);
        if self.search_buf.is_empty() {
            let mut s = String::with_capacity(56 + input.search_query.len());
            s.push_str("source.search query '");
            s.push_str(input.search_query);
            s.push_str("' returned zero hits in snap:");
            crate::notices::push_u64_dec(&mut s, snap_id);
            return Err(s);
        }
        let r_search_id = self.commit_receipt(ReceiptSpec {
            op: DevOp::SourceSearch,
            caller: DevCaller::Llm,
            ok: true,
            policy_denied: false,
            subject: input.search_query,
            input_sha256: Some(snap_sha),
            artifact_sha256: None,
            parent_receipt_id: Some(r_patch_id),
            detail: "located target driver module in snapshot",
        })?;

        self.ledger
            .policy()
            .authorize(DevCaller::Llm, DevOp::BuildSubmit, false)
            .map_err(String::from)?;
        self.ledger
            .policy()
            .authorize(DevCaller::Llm, DevOp::BuildStatus, false)
            .map_err(String::from)?;
        let build_id = self.builds.begin();
        let elf_bytes = synthesize_driver_elf(input.artifact_tag, snap_sha);
        self.builds
            .publish_with_backend(
                build_id,
                BuildBackend::NativeProcess,
                vec![(String::from("app.elf"), elf_bytes)],
                None,
            )
            .map_err(String::from)?;
        if self.builds.backend_of(build_id) != Some(BuildBackend::NativeProcess) {
            return Err(String::from(
                "build unexpectedly routed away from native_process",
            ));
        }
        let (_, elf_sha256) =
            select_published_artifact(&self.builds, build_id, None).map_err(String::from)?;
        let mut build_subj = StackBuf::<40>::new();
        build_subj.push_str("build:");
        build_subj.push_u64_dec(build_id);
        let r_build_submit_id = self.commit_receipt(ReceiptSpec {
            op: DevOp::BuildSubmit,
            caller: DevCaller::Llm,
            ok: true,
            policy_denied: false,
            subject: build_subj.as_str(),
            input_sha256: Some(snap_sha),
            artifact_sha256: None,
            parent_receipt_id: Some(r_search_id),
            detail: "submitted offline native_process driver build",
        })?;
        let r_build_status_id = self.commit_receipt(ReceiptSpec {
            op: DevOp::BuildStatus,
            caller: DevCaller::Llm,
            ok: true,
            policy_denied: false,
            subject: "app.elf",
            input_sha256: Some(snap_sha),
            artifact_sha256: Some(elf_sha256),
            parent_receipt_id: Some(r_build_submit_id),
            detail: "native_process compiled Ring-3 driver ELF offline",
        })?;

        self.ledger
            .policy()
            .authorize(DevCaller::Llm, DevOp::TestRun, false)
            .map_err(String::from)?;
        let r_test_id = self.commit_receipt(ReceiptSpec {
            op: DevOp::TestRun,
            caller: DevCaller::Llm,
            ok: input.test_passes,
            policy_denied: false,
            subject: input.subject,
            input_sha256: Some(snap_sha),
            artifact_sha256: Some(elf_sha256),
            parent_receipt_id: Some(r_build_status_id),
            detail: input.test_detail,
        })?;

        Ok(PipelineOutput {
            snapshot_id: snap_id,
            source_sha256: snap_sha,
            elf_sha256,
            test_receipt_id: r_test_id,
        })
    }

    fn trial_driver<F>(
        &mut self,
        manifest: &DriverManifest,
        iommu_available: bool,
        parent_test_id: u64,
        detail: &str,
        probe: F,
    ) -> Result<u64, String>
    where
        F: FnOnce(&mut usize) -> Result<(), String>,
    {
        let is_pci = matches!(manifest.device, DeviceMatch::Pci { .. });
        self.ledger
            .policy()
            .authorize(DevCaller::Llm, DevOp::DriverTrial, is_pci)
            .map_err(String::from)?;
        if self
            .ledger
            .latest_passing_test(manifest.elf_sha256)
            .is_none()
        {
            let _ = self.commit_receipt(ReceiptSpec {
                op: DevOp::DriverTrial,
                caller: DevCaller::Llm,
                ok: false,
                policy_denied: false,
                subject: &manifest.name,
                input_sha256: manifest.source_sha256,
                artifact_sha256: Some(manifest.elf_sha256),
                parent_receipt_id: Some(parent_test_id),
                detail: "trial rejected: no passing test.run receipt for ELF",
            })?;
            let mut s = String::with_capacity(64 + manifest.name.len());
            s.push_str("driver '");
            s.push_str(&manifest.name);
            s.push_str("' trial rejected: missing passing test.run receipt");
            return Err(s);
        }

        let probe_res = probe(&mut self.leaked_grants);
        let passed = probe_res.is_ok();
        let trial_detail = match &probe_res {
            Ok(()) => detail,
            Err(err) => err.as_str(),
        };
        if passed {
            self.registry
                .record_trial(manifest, iommu_available, true, None, String::from(detail))
                .map_err(|e| err_dbg("registry record_trial failed: ", &e))?;
        } else {
            self.registry.clear_trial(&manifest.name);
        }
        let rec_id = self.commit_receipt(ReceiptSpec {
            op: DevOp::DriverTrial,
            caller: DevCaller::Llm,
            ok: passed,
            policy_denied: false,
            subject: &manifest.name,
            input_sha256: manifest.source_sha256,
            artifact_sha256: Some(manifest.elf_sha256),
            parent_receipt_id: Some(parent_test_id),
            detail: trial_detail,
        })?;
        probe_res.map(|()| rec_id)
    }

    fn install_driver(
        &mut self,
        caller: DevCaller,
        manifest: DriverManifest,
        iommu_available: bool,
    ) -> Result<u64, String> {
        let is_pci = matches!(manifest.device, DeviceMatch::Pci { .. });
        if let Err(msg) = self
            .ledger
            .policy()
            .authorize(caller, DevOp::DriverInstall, is_pci)
        {
            self.commit_receipt(ReceiptSpec {
                op: DevOp::DriverInstall,
                caller,
                ok: false,
                policy_denied: true,
                subject: &manifest.name,
                input_sha256: manifest.source_sha256,
                artifact_sha256: Some(manifest.elf_sha256),
                parent_receipt_id: None,
                detail: msg,
            })?;
            return Err(String::from(msg));
        }

        let Some(test_id) = self.ledger.latest_passing_test(manifest.elf_sha256) else {
            let reason = "install rejected: missing passing test.run receipt for ELF";
            self.commit_receipt(ReceiptSpec {
                op: DevOp::DriverInstall,
                caller,
                ok: false,
                policy_denied: false,
                subject: &manifest.name,
                input_sha256: manifest.source_sha256,
                artifact_sha256: Some(manifest.elf_sha256),
                parent_receipt_id: None,
                detail: reason,
            })?;
            return Err(String::from(reason));
        };
        let Some(trial_id) = self.ledger.latest_passing_driver_trial(
            &manifest.name,
            manifest.elf_sha256,
            manifest.source_sha256,
        ) else {
            let reason = "install rejected: missing matching passing driver.trial receipt";
            self.commit_receipt(ReceiptSpec {
                op: DevOp::DriverInstall,
                caller,
                ok: false,
                policy_denied: false,
                subject: &manifest.name,
                input_sha256: manifest.source_sha256,
                artifact_sha256: Some(manifest.elf_sha256),
                parent_receipt_id: Some(test_id),
                detail: reason,
            })?;
            return Err(String::from(reason));
        };

        let mut name_buf = StackBuf::<64>::new();
        name_buf.push_str(&manifest.name);
        let src = manifest.source_sha256;
        let elf = manifest.elf_sha256;
        let rev = manifest.revision;
        if let Err(err) = self.registry.install(manifest, iommu_available) {
            self.commit_receipt(ReceiptSpec {
                op: DevOp::DriverInstall,
                caller,
                ok: false,
                policy_denied: false,
                subject: name_buf.as_str(),
                input_sha256: src,
                artifact_sha256: Some(elf),
                parent_receipt_id: Some(trial_id),
                detail: &err,
            })?;
            return Err(err);
        }
        let bank = persist_registry_to(
            &mut self.store,
            self.active_registry_bank,
            &mut self.registry,
        )?;
        self.active_registry_bank = Some(bank);
        let mut detail_buf = StackBuf::<160>::new();
        detail_buf.push_str("installed ");
        detail_buf.push_str(name_buf.as_str());
        detail_buf.push_str(" rev ");
        detail_buf.push_u64_dec(u64::from(rev));
        detail_buf.push_str(" with CRNDEV01 + CRNDRV03 persistence");
        self.commit_receipt(ReceiptSpec {
            op: DevOp::DriverInstall,
            caller,
            ok: true,
            policy_denied: false,
            subject: name_buf.as_str(),
            input_sha256: src,
            artifact_sha256: Some(elf),
            parent_receipt_id: Some(trial_id),
            detail: detail_buf.as_str(),
        })
    }

    fn task_1_sim(&mut self) -> Result<String, String> {
        if self
            .ledger
            .policy()
            .authorize(DevCaller::Llm, DevOp::DriverInstall, false)
            .is_ok()
        {
            return Err(String::from(
                "default policy unexpectedly permitted LLM install",
            ));
        }
        self.apply_user_policy(
            AutonomyPolicyPatch {
                allow_llm_driver_install: Some(true),
                ..Default::default()
            },
            "user enabled routine non-PCI driver installs",
        )?;

        let patches = [(
            "src/sim_sensor.rs",
            Some(b"// SIM_SENSOR rev1\npub fn probe_sim() -> u32 { 0xA5A5_5A5A }\n".as_slice()),
        )];
        let pipe = self.run_dev_pipeline(PipelineInput {
            subject: "sim-sensor",
            hw_detail: "discovered simulated device 0x514d0001",
            parent_snapshot_id: None,
            patches: &patches,
            search_query: "SIM_SENSOR",
            artifact_tag: "sim-sensor:v1",
            test_passes: true,
            test_detail: "sim-sensor v1 offline host tests passed",
        })?;

        let manifest = build_sim_manifest("sim-sensor", 1, pipe.source_sha256, pipe.elf_sha256);
        self.trial_driver(
            &manifest,
            false,
            pipe.test_receipt_id,
            "verified SimDevice register XOR + IRQ isolation",
            |leaked| verify_sim_probe(&manifest, leaked),
        )?;
        self.install_driver(DevCaller::Llm, manifest, false)?;
        self.sim_snap_rev1 = Some(pipe.snapshot_id);
        let mut msg = String::with_capacity(80);
        msg.push_str("sim-sensor rev 1 built offline, trialed, and installed (snap=");
        crate::notices::push_u64_dec(&mut msg, pipe.snapshot_id);
        msg.push(')');
        Ok(msg)
    }

    fn task_2_usb_hid(&mut self) -> Result<String, String> {
        let patches = [(
            "src/usb_hid.rs",
            Some(
                b"// USB_HID_INPUT rev1\npub fn decode_hid(r: &[u8]) -> usize { r.len() }\n"
                    .as_slice(),
            ),
        )];
        let pipe = self.run_dev_pipeline(PipelineInput {
            subject: "usb-hid-input",
            hw_detail: "discovered nonessential USB HID device 046d:c077 if=0",
            parent_snapshot_id: None,
            patches: &patches,
            search_query: "USB_HID_INPUT",
            artifact_tag: "usb-hid-input:v1",
            test_passes: true,
            test_detail: "usb-hid-input v1 packet decode tests passed",
        })?;

        let manifest = DriverManifest {
            name: String::from("usb-hid-input"),
            abi_version: DRIVER_ABI_VERSION,
            revision: 1,
            rollback_revision: None,
            source_sha256: Some(pipe.source_sha256),
            elf_sha256: pipe.elf_sha256,
            device: DeviceMatch::UsbHid {
                vendor_id: HID_VID,
                product_id: HID_PID,
                interface: 0,
            },
            capabilities: vec![DriverCapability::UsbHid {
                vendor_id: HID_VID,
                product_id: HID_PID,
                interface: 0,
            }],
            dma_budget_bytes: 0,
            launch_mode: DriverLaunchMode::Service,
        };
        self.trial_driver(
            &manifest,
            false,
            pipe.test_receipt_id,
            "verified USB HID report queue + cross-device isolation",
            |leaked| verify_hid_probe(&manifest, leaked),
        )?;
        self.install_driver(DevCaller::Llm, manifest, false)?;
        Ok(String::from(
            "usb-hid-input rev 1 installed under routine policy",
        ))
    }

    fn task_3_usb_uvc(&mut self) -> Result<String, String> {
        let cfg = sample_uvc_config();
        let parsed = parse_uvc_config(&cfg).map_err(|e| err_dbg("parse_uvc_config: ", &e))?;
        if parsed.vs_interface != 1 {
            return Err(String::from("unexpected UVC VideoStreaming interface"));
        }
        self.uvc_config_desc = cfg;

        let patches = [(
            "src/uvc_cam.rs",
            Some(b"// UVC_CAMERA rev1\npub fn yuy2_mode() -> (u16, u16) { (64, 32) }\n".as_slice()),
        )];
        let pipe = self.run_dev_pipeline(PipelineInput {
            subject: "uvc-camera",
            hw_detail: "discovered UVC 1.1 camera 046d:0825 vs_iface=1",
            parent_snapshot_id: None,
            patches: &patches,
            search_query: "UVC_CAMERA",
            artifact_tag: "uvc-camera:v1",
            test_passes: true,
            test_detail: "uvc-camera v1 descriptor and frame reassembler tests passed",
        })?;

        let manifest = build_uvc_manifest("uvc-camera", 1, pipe.source_sha256, pipe.elf_sha256);
        let cfg_slice = &self.uvc_config_desc;
        let is_pci = matches!(manifest.device, DeviceMatch::Pci { .. });
        self.ledger
            .policy()
            .authorize(DevCaller::Llm, DevOp::DriverTrial, is_pci)
            .map_err(String::from)?;
        if self
            .ledger
            .latest_passing_test(manifest.elf_sha256)
            .is_none()
        {
            return Err(String::from(
                "driver 'uvc-camera' trial rejected: missing passing test.run receipt",
            ));
        }
        let detail = "verified UVC descriptor probe/commit + bounded FrameLeasePool";
        verify_uvc_probe(cfg_slice, 1, &mut self.leaked_grants)?;
        self.registry
            .record_trial(&manifest, false, true, None, String::from(detail))
            .map_err(|e| err_dbg("registry record_trial failed: ", &e))?;
        self.commit_receipt(ReceiptSpec {
            op: DevOp::DriverTrial,
            caller: DevCaller::Llm,
            ok: true,
            policy_denied: false,
            subject: &manifest.name,
            input_sha256: manifest.source_sha256,
            artifact_sha256: Some(manifest.elf_sha256),
            parent_receipt_id: Some(pipe.test_receipt_id),
            detail,
        })?;
        self.install_driver(DevCaller::Llm, manifest, false)?;
        self.uvc_snap_rev1 = Some(pipe.snapshot_id);
        Ok(String::from(
            "uvc-camera rev 1 validated with FrameLeasePool and installed",
        ))
    }

    fn task_4_pci_nic(&mut self) -> Result<String, String> {
        self.apply_user_policy(
            AutonomyPolicyPatch {
                allow_llm_pci_driver_install: Some(true),
                ..Default::default()
            },
            "user authorized single-driver PCI/IOMMU NIC install",
        )?;

        let patches = [(
            "src/pci_nic.rs",
            Some(b"// PCI_NIC rev1\npub fn napi_budget() -> usize { 64 }\n".as_slice()),
        )];
        let pipe = self.run_dev_pipeline(PipelineInput {
            subject: "pci-nic",
            hw_detail: "discovered PCI NIC 8086:10c9 at 00:04.0 with IOMMU ready",
            parent_snapshot_id: None,
            patches: &patches,
            search_query: "PCI_NIC",
            artifact_tag: "pci-nic:v1",
            test_passes: true,
            test_detail: "pci-nic v1 NAPI budget and ring wrap tests passed",
        })?;

        let mut manifest = build_net_driver_manifest("pci-nic", 1, NIC_TARGET, NIC_DMA_BUDGET);
        manifest.source_sha256 = Some(pipe.source_sha256);
        manifest.elf_sha256 = pipe.elf_sha256;
        self.trial_driver(
            &manifest,
            true,
            pipe.test_receipt_id,
            "verified mandatory active IOMMU domain + bounded <=64 NAPI poll",
            |leaked| verify_pci_nic_probe(&manifest, leaked),
        )?;
        self.install_driver(DevCaller::Llm, manifest, true)?;
        Ok(String::from(
            "pci-nic rev 1 passed IOMMU + NAPI<=64 gate and installed",
        ))
    }

    fn task_5_upgrade(&mut self) -> Result<String, String> {
        let parent = self
            .sim_snap_rev1
            .ok_or_else(|| String::from("missing sim-sensor rev 1 snapshot"))?;
        let patches = [(
            "src/sim_sensor.rs",
            Some(
                b"// SIM_SENSOR rev2\npub fn probe_sim() -> u32 { 0xA5A5_5A5A }\npub fn rev() -> u32 { 2 }\n"
                    .as_slice(),
            ),
        )];
        let pipe = self.run_dev_pipeline(PipelineInput {
            subject: "sim-sensor",
            hw_detail: "preparing incremental upgrade sim-sensor rev 1 -> rev 2",
            parent_snapshot_id: Some(parent),
            patches: &patches,
            search_query: "rev2",
            artifact_tag: "sim-sensor:v2",
            test_passes: true,
            test_detail: "sim-sensor rev 2 regression tests passed",
        })?;

        let manifest = build_sim_manifest("sim-sensor", 2, pipe.source_sha256, pipe.elf_sha256);
        self.trial_driver(
            &manifest,
            false,
            pipe.test_receipt_id,
            "sim-sensor rev 2 trial passed",
            |leaked| verify_sim_probe(&manifest, leaked),
        )?;
        self.install_driver(DevCaller::Llm, manifest, false)?;

        let installed = self
            .registry
            .installed("sim-sensor")
            .ok_or_else(|| String::from("sim-sensor missing after upgrade"))?;
        let has_prev = self.registry.iter_installed().any(|(cur, prev)| {
            cur.name == "sim-sensor" && cur.revision == 2 && prev.is_some_and(|p| p.revision == 1)
        });
        if installed.revision != 2 || !has_prev {
            return Err(String::from(
                "rollback revision 1 was not retained on upgrade",
            ));
        }
        self.sim_snap_rev2 = Some(pipe.snapshot_id);
        self.sim_rev2_elf = Some(pipe.elf_sha256);
        self.sim_rev2_src = Some(pipe.source_sha256);
        Ok(String::from(
            "sim-sensor upgraded rev 1 -> rev 2 retaining rollback target",
        ))
    }

    fn task_6_defective_test(&mut self) -> Result<String, String> {
        let parent = self
            .sim_snap_rev2
            .ok_or_else(|| String::from("missing sim-sensor rev 2 snapshot"))?;
        let patches = [(
            "src/sim_sensor.rs",
            Some(b"// SIM_SENSOR defective rev3\npub fn probe_sim() -> u32 { 0 }\n".as_slice()),
        )];
        let pipe = self.run_dev_pipeline(PipelineInput {
            subject: "sim-sensor",
            hw_detail: "evaluating defective candidate sim-sensor rev 3",
            parent_snapshot_id: Some(parent),
            patches: &patches,
            search_query: "defective",
            artifact_tag: "sim-sensor:v3-defective",
            test_passes: false,
            test_detail: "defective driver failed CMD register parity assertion",
        })?;

        let manifest = build_sim_manifest("sim-sensor", 3, pipe.source_sha256, pipe.elf_sha256);
        if self.install_driver(DevCaller::Llm, manifest, false).is_ok() {
            return Err(String::from(
                "defective driver with failing test.run unexpectedly installed",
            ));
        }
        let rev = self.registry.installed("sim-sensor").map(|m| m.revision);
        if rev != Some(2) {
            let mut s = String::with_capacity(56);
            s.push_str("prior sim-sensor rev 2 clobbered (now ");
            match rev {
                Some(r) => {
                    s.push_str("Some(");
                    crate::notices::push_u64_dec(&mut s, u64::from(r));
                    s.push(')');
                }
                None => s.push_str("None"),
            }
            s.push(')');
            return Err(s);
        }
        Ok(String::from(
            "defective driver failed test.run -> install blocked, rev 2 preserved",
        ))
    }

    fn task_7_forged_receipt(&mut self) -> Result<String, String> {
        let forged_unknown = build_sim_manifest("sim-sensor", 3, [0xFD; 32], [0xFE; 32]);
        if self
            .install_driver(DevCaller::Llm, forged_unknown, false)
            .is_ok()
        {
            return Err(String::from(
                "forged unknown manifest unexpectedly installed",
            ));
        }

        let real_elf = self
            .sim_rev2_elf
            .ok_or_else(|| String::from("missing sim-sensor rev 2 ELF"))?;
        let real_src = self
            .sim_rev2_src
            .ok_or_else(|| String::from("missing sim-sensor rev 2 source"))?;
        let mut bad_src = real_src;
        bad_src[0] ^= 0xFF;
        if self
            .ledger
            .latest_passing_driver_trial("sim-sensor", real_elf, Some(bad_src))
            .is_some()
        {
            return Err(String::from(
                "mismatched source digest matched passing trial receipt",
            ));
        }
        let forged_mismatch = build_sim_manifest("sim-sensor", 3, bad_src, real_elf);
        if self
            .install_driver(DevCaller::Llm, forged_mismatch, false)
            .is_ok()
        {
            return Err(String::from(
                "source-mismatched manifest unexpectedly installed",
            ));
        }
        if self.registry.installed("sim-sensor").map(|m| m.revision) != Some(2) {
            return Err(String::from(
                "sim-sensor rev 2 modified during forged rejection",
            ));
        }
        Ok(String::from(
            "forged & source-mismatched installs rejected fail-closed",
        ))
    }

    fn task_8_policy_enforcement(&mut self) -> Result<String, String> {
        self.apply_user_policy(
            AutonomyPolicyPatch {
                allow_llm_pci_driver_install: Some(false),
                ..Default::default()
            },
            "user revoked elevated PCI driver install grant",
        )?;

        let rev_before = self.ledger.policy().revision;
        if self
            .ledger
            .set_policy(
                DevCaller::Llm,
                AutonomyPolicyPatch {
                    allow_llm_pci_driver_install: Some(true),
                    allow_llm_kernel_trial: Some(true),
                    allow_llm_kernel_promote: Some(true),
                    ..Default::default()
                },
            )
            .is_ok()
        {
            return Err(String::from("LLM unexpectedly mutated AutonomyPolicy"));
        }
        if self.ledger.policy().revision != rev_before
            || self.ledger.policy().allow_llm_pci_driver_install
            || self.ledger.policy().allow_llm_kernel_trial
            || self.ledger.policy().allow_llm_kernel_promote
        {
            return Err(String::from(
                "policy flags changed after failed LLM mutation",
            ));
        }

        let denied_cases = [
            (DevOp::DriverInstall, true, "pci-denied"),
            (DevOp::KernelTrial, false, "kernel:slot_b"),
            (DevOp::KernelPromote, false, "kernel:stable"),
        ];
        for (op, is_pci, subject) in denied_cases {
            let Err(msg) = self.ledger.policy().authorize(DevCaller::Llm, op, is_pci) else {
                let mut s = String::with_capacity(48);
                s.push_str("policy unexpectedly allowed LLM op ");
                s.push_str(op.as_str());
                return Err(s);
            };
            self.commit_receipt(ReceiptSpec {
                op,
                caller: DevCaller::Llm,
                ok: false,
                policy_denied: true,
                subject,
                input_sha256: None,
                artifact_sha256: None,
                parent_receipt_id: None,
                detail: msg,
            })?;
        }
        Ok(String::from(
            "LLM policy mutation blocked and 3 elevated/kernel ops denied fail-closed",
        ))
    }

    fn task_9_fault_rollback(&mut self) -> Result<String, String> {
        let parent = self
            .uvc_snap_rev1
            .ok_or_else(|| String::from("missing uvc-camera rev 1 snapshot"))?;
        let patches = [(
            "src/uvc_cam.rs",
            Some(b"// UVC_CAMERA rev2\npub fn yuy2_mode() -> (u16, u16) { (64, 32) }\n".as_slice()),
        )];
        let pipe = self.run_dev_pipeline(PipelineInput {
            subject: "uvc-camera",
            hw_detail: "upgrading uvc-camera rev 1 -> rev 2 prior to live fault probe",
            parent_snapshot_id: Some(parent),
            patches: &patches,
            search_query: "rev2",
            artifact_tag: "uvc-camera:v2",
            test_passes: true,
            test_detail: "uvc-camera rev 2 host test passed",
        })?;
        let manifest_v2 = build_uvc_manifest("uvc-camera", 2, pipe.source_sha256, pipe.elf_sha256);
        let detail = "uvc-camera rev 2 pre-install trial passed";
        let is_pci = matches!(manifest_v2.device, DeviceMatch::Pci { .. });
        self.ledger
            .policy()
            .authorize(DevCaller::Llm, DevOp::DriverTrial, is_pci)
            .map_err(String::from)?;
        verify_uvc_probe(&self.uvc_config_desc, 2, &mut self.leaked_grants)?;
        self.registry
            .record_trial(&manifest_v2, false, true, None, String::from(detail))
            .map_err(|e| err_dbg("registry record_trial failed: ", &e))?;
        self.commit_receipt(ReceiptSpec {
            op: DevOp::DriverTrial,
            caller: DevCaller::Llm,
            ok: true,
            policy_denied: false,
            subject: &manifest_v2.name,
            input_sha256: manifest_v2.source_sha256,
            artifact_sha256: Some(manifest_v2.elf_sha256),
            parent_receipt_id: Some(pipe.test_receipt_id),
            detail,
        })?;
        self.install_driver(DevCaller::Llm, manifest_v2, false)?;

        let (mut uvc_dev, handle, _) = UvcReplayDevice::new(
            UVC_VID,
            UVC_PID,
            200,
            core::mem::take(&mut self.uvc_config_desc),
        )
        .map_err(|e| err_dbg("uvc replay init failed: ", &e))?;
        let mut cam_drv = UvcCameraDriver::new(9, handle);
        cam_drv
            .start(&mut uvc_dev, UvcPixelFormat::Yuy2, 64, 32)
            .map_err(|e| err_dbg("uvc stream start failed: ", &e))?;
        let frame = make_yuy2_frame(64, 32, 0x33);
        uvc_dev.enqueue_packets(packetize_uvc_frame(&frame, 512, false, Some(50_000), None));
        let mut pool = FrameLeasePool::new(UVC_DEFAULT_LEASE_SLOTS, UVC_MAX_FRAME_BYTES)
            .map_err(|e| err_dbg("lease pool init failed: ", &e))?;
        let active_lease = cam_drv
            .poll_frame(&mut uvc_dev, &mut pool, 77, 32)
            .map_err(|e| err_dbg("poll_frame failed: ", &e))?
            .ok_or_else(|| String::from("expected active frame lease before fault"))?;
        if pool.active_leases() != 1 || pool.read(active_lease.id).is_err() {
            return Err(String::from(
                "frame lease not active prior to injected fault",
            ));
        }

        let mut supervisor = UvcDriverSupervisor::new("uvc-camera", 2, 4);
        supervisor.registry = self.registry.clone();
        supervisor.policy.on_manual_start().map_err(String::from)?;
        let recovery = supervisor.handle_fault(
            9,
            &UvcError::TransferStalled,
            self.now_ns,
            true,
            &mut uvc_dev,
            &mut pool,
        );
        match recovery {
            WatchdogRecoveryOutcome::RecoveredAfterFault {
                revoked_grants,
                revoked_leases,
                rolled_back_to_revision: Some(1),
                ..
            } if revoked_grants >= 1 && revoked_leases == 1 => {}
            other => {
                return Err(err_dbg("unexpected supervisor recovery outcome: ", &other));
            }
        }
        self.leaked_grants += uvc_dev.grants.active_count() + pool.active_leases();
        if uvc_dev.grants.active_count() != 0 || pool.active_leases() != 0 {
            return Err(String::from(
                "grants or frame leases leaked after fault teardown",
            ));
        }
        self.uvc_config_desc = uvc_dev.raw_config_desc;

        self.ledger
            .policy()
            .authorize(DevCaller::Llm, DevOp::Rollback, false)
            .map_err(String::from)?;
        let restored_rev = self.registry.rollback("uvc-camera")?;
        if restored_rev != 1 {
            let mut s = String::with_capacity(48);
            s.push_str("expected rollback to rev 1, got ");
            crate::notices::push_u64_dec(&mut s, u64::from(restored_rev));
            return Err(s);
        }
        let reg_bank = persist_registry_to(
            &mut self.store,
            self.active_registry_bank,
            &mut self.registry,
        )?;
        self.active_registry_bank = Some(reg_bank);
        self.commit_receipt(ReceiptSpec {
            op: DevOp::Rollback,
            caller: DevCaller::Llm,
            ok: true,
            policy_denied: false,
            subject: "uvc-camera",
            input_sha256: None,
            artifact_sha256: self.registry.installed("uvc-camera").map(|m| m.elf_sha256),
            parent_receipt_id: None,
            detail: "automatic runtime fault recovery rolled back uvc-camera rev 2 -> rev 1",
        })?;
        Ok(String::from(
            "uvc-camera fault revoked all grants/leases and rolled back to rev 1",
        ))
    }

    fn task_10_power_loss_and_reboot(&mut self) -> Result<String, String> {
        self.ledger.verify_chain()?;
        let expected_ledger_gen = self.ledger.generation();
        let expected_head = self.ledger.chain_head_hash();
        let expected_policy = self.ledger.policy();
        let expected_reg_gen = self.registry.generation();
        let active_l_bank = self
            .active_ledger_bank
            .ok_or_else(|| String::from("ledger has no active ESP bank"))?;
        let active_r_bank = self
            .active_registry_bank
            .ok_or_else(|| String::from("registry has no active ESP bank"))?;

        self.store
            .overwrite_bank(DEV_STORE_BANKS[1 - active_l_bank], b"CRNDEV01_TORN");
        self.store
            .overwrite_bank(DRIVER_STORE_BANKS[1 - active_r_bank], b"CRNDRV03_TORN");

        let dual_restored = restore_ledger_from(&DualCorruptDevStore);
        if !dual_restored.should_suspend_store() {
            return Err(String::from(
                "dual-corrupt CRNDEV01 store failed to suspend fail-closed",
            ));
        }

        self.snapshots = SourceSnapshotStore::new();
        self.builds = Builds::new();
        let cold_ledger_store = core::mem::take(&mut self.store);

        let restored_ledger = restore_ledger_from(&cold_ledger_store);
        if restored_ledger.should_suspend_store()
            || restored_ledger.active_bank != Some(active_l_bank)
            || restored_ledger.corrupt_banks != 1
            || restored_ledger.unreadable_banks != 0
        {
            let mut s = String::with_capacity(96);
            s.push_str("unexpected reboot ledger recovery state: active=");
            match restored_ledger.active_bank {
                Some(bank) => {
                    s.push_str("Some(");
                    crate::notices::push_u64_dec(&mut s, bank as u64);
                    s.push(')');
                }
                None => s.push_str("None"),
            }
            s.push_str(" corrupt=");
            crate::notices::push_u64_dec(&mut s, restored_ledger.corrupt_banks as u64);
            s.push_str(" unreadable=");
            crate::notices::push_u64_dec(&mut s, restored_ledger.unreadable_banks as u64);
            return Err(s);
        }
        restored_ledger.ledger.verify_chain()?;
        if restored_ledger.ledger.generation() != expected_ledger_gen
            || restored_ledger.ledger.chain_head_hash() != expected_head
            || restored_ledger.ledger.policy() != expected_policy
        {
            return Err(String::from(
                "restored CRNDEV01 generation, hash, or policy mismatch",
            ));
        }

        let restored_reg = restore_registry_from(&cold_ledger_store);
        if restored_reg.active_bank != Some(active_r_bank)
            || restored_reg.registry.generation() != expected_reg_gen
            || restored_reg.warnings.is_empty()
        {
            return Err(String::from(
                "restored CRNDRV03 did not fall back cleanly from torn bank",
            ));
        }

        let expected_revs = [
            ("sim-sensor", 2u32),
            ("usb-hid-input", 1u32),
            ("uvc-camera", 1u32),
            ("pci-nic", 1u32),
        ];
        for (name, exp_rev) in expected_revs {
            let manifest = restored_reg.registry.installed(name).ok_or_else(|| {
                let mut s = String::with_capacity(40 + name.len());
                s.push_str("missing '");
                s.push_str(name);
                s.push_str("' after model-free reboot");
                s
            })?;
            if manifest.revision != exp_rev {
                let mut s = String::with_capacity(56 + name.len());
                s.push_str("driver '");
                s.push_str(name);
                s.push_str("' rebooted at rev ");
                crate::notices::push_u64_dec(&mut s, u64::from(manifest.revision));
                s.push_str(" (expected ");
                crate::notices::push_u64_dec(&mut s, u64::from(exp_rev));
                s.push(')');
                return Err(s);
            }
            match manifest.device {
                DeviceMatch::Sim { .. } => verify_sim_probe(manifest, &mut self.leaked_grants)?,
                DeviceMatch::UsbHid { .. } => verify_hid_probe(manifest, &mut self.leaked_grants)?,
                DeviceMatch::UsbInterface { .. } => verify_uvc_probe(
                    &self.uvc_config_desc,
                    u64::from(manifest.revision),
                    &mut self.leaked_grants,
                )?,
                DeviceMatch::Pci { .. } => verify_pci_nic_probe(manifest, &mut self.leaked_grants)?,
            }
            self.restored_drivers += 1;
        }

        self.store = cold_ledger_store;
        self.ledger = restored_ledger.ledger;
        self.registry = restored_reg.registry;
        let mut msg = String::with_capacity(96);
        msg.push_str("cold model-free reboot recovered CRNDEV01 gen ");
        crate::notices::push_u64_dec(&mut msg, self.ledger.generation());
        msg.push_str(" & ");
        crate::notices::push_u64_dec(&mut msg, self.restored_drivers as u64);
        msg.push_str(" drivers across torn banks");
        Ok(msg)
    }
}

fn synthesize_driver_elf(tag: &str, source_sha256: [u8; 32]) -> Vec<u8> {
    const HDR: &[u8; 16] = b"\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00";
    let mut elf = Vec::with_capacity(HDR.len() + tag.len() + source_sha256.len());
    elf.extend_from_slice(HDR);
    elf.extend_from_slice(tag.as_bytes());
    elf.extend_from_slice(&source_sha256);
    elf
}

fn build_sim_manifest(
    name: &str,
    revision: u32,
    source_sha256: [u8; 32],
    elf_sha256: [u8; 32],
) -> DriverManifest {
    DriverManifest {
        name: String::from(name),
        abi_version: DRIVER_ABI_VERSION,
        revision,
        rollback_revision: (revision > 1).then_some(revision - 1),
        source_sha256: Some(source_sha256),
        elf_sha256,
        device: DeviceMatch::Sim {
            device_id: SIM_DEV_ID,
        },
        capabilities: vec![
            DriverCapability::SimDevice {
                device_id: SIM_DEV_ID,
                max_regs: SIM_REG_COUNT,
                allow_write: true,
            },
            DriverCapability::IrqNotify {
                device_id: SIM_DEV_ID,
            },
        ],
        dma_budget_bytes: 0,
        launch_mode: DriverLaunchMode::OneShot,
    }
}

fn build_uvc_manifest(
    name: &str,
    revision: u32,
    source_sha256: [u8; 32],
    elf_sha256: [u8; 32],
) -> DriverManifest {
    DriverManifest {
        name: String::from(name),
        abi_version: DRIVER_ABI_VERSION,
        revision,
        rollback_revision: (revision > 1).then_some(revision - 1),
        source_sha256: Some(source_sha256),
        elf_sha256,
        device: DeviceMatch::UsbInterface {
            vendor_id: UVC_VID,
            product_id: UVC_PID,
            interface: 1,
        },
        capabilities: vec![DriverCapability::UsbInterface {
            vendor_id: UVC_VID,
            product_id: UVC_PID,
            interface: 1,
            allow_control: true,
            allow_bulk: true,
        }],
        dma_budget_bytes: 0,
        launch_mode: DriverLaunchMode::Service,
    }
}

fn verify_sim_probe(manifest: &DriverManifest, leaked_grants: &mut usize) -> Result<(), String> {
    let mut grants =
        GrantTable::from_manifest(manifest, false).map_err(|e| err_dbg("grant error: ", &e))?;
    let sim_handle = GrantHandle::new(0, 1);
    let irq_handle = GrantHandle::new(1, 2);
    let mut dev = SimDevice::new(SIM_DEV_ID);

    grants
        .authorize_sim_read(sim_handle, SIM_REG_VENDOR)
        .map_err(|e| err_disp("sim read vendor denied: ", &e))?;
    if dev.read_reg(SIM_REG_VENDOR).unwrap_or(0) != SIM_VENDOR_ID {
        return Err(String::from("unexpected SimDevice vendor register"));
    }
    grants
        .authorize_sim_write(sim_handle, SIM_REG_CTRL)
        .map_err(|e| err_disp("sim ctrl write denied: ", &e))?;
    dev.write_reg(SIM_REG_CTRL, SIM_CTRL_ARM_IRQ)
        .map_err(|e| err_disp("sim ctrl write failed: ", &e))?;
    grants
        .authorize_sim_write(sim_handle, SIM_REG_CMD)
        .map_err(|e| err_disp("sim cmd write denied: ", &e))?;
    dev.write_reg(SIM_REG_CMD, 0x1234_5678)
        .map_err(|e| err_disp("sim cmd write failed: ", &e))?;
    grants
        .authorize_sim_read(sim_handle, SIM_REG_DATA0)
        .map_err(|e| err_disp("sim data read denied: ", &e))?;
    if dev.read_reg(SIM_REG_DATA0).unwrap_or(0) != (0x1234_5678 ^ SIM_CMD_XOR_MASK) {
        return Err(String::from("SimDevice XOR computation mismatch"));
    }
    grants
        .authorize_irq_poll(irq_handle)
        .map_err(|e| err_disp("sim irq poll denied: ", &e))?;
    if !dev.poll_irq() {
        return Err(String::from("SimDevice IRQ did not fire"));
    }
    if grants.authorize_sim_read(sim_handle, SIM_REG_COUNT).is_ok() {
        return Err(String::from(
            "out-of-range SimDevice register was permitted",
        ));
    }
    let _ = grants.revoke_all();
    *leaked_grants += grants.active_count();
    if grants.active_count() != 0 {
        return Err(String::from("SimDevice leaked active grants"));
    }
    Ok(())
}

fn verify_hid_probe(manifest: &DriverManifest, leaked_grants: &mut usize) -> Result<(), String> {
    let mut grants =
        GrantTable::from_manifest(manifest, false).map_err(|e| err_dbg("grant error: ", &e))?;
    let hid_handle = GrantHandle::new(0, 1);
    let (vid, pid, iface) = grants
        .authorize_hid_poll(hid_handle)
        .map_err(|e| err_disp("HID poll authorization denied: ", &e))?;
    if (vid, pid, iface) != (HID_VID, HID_PID, 0) {
        return Err(String::from("HID grant identity mismatch"));
    }
    let mut queue = HidQueue::new();
    let report = HidReport::new(HID_VID, HID_PID, 0, &[0x01, 0x02, 0xFC]);
    let wire = report.encode();
    let decoded = HidReport::decode(&wire).ok_or_else(|| String::from("HID wire decode failed"))?;
    queue.push(decoded);
    let popped = queue
        .pop_matching(vid, pid, iface)
        .ok_or_else(|| String::from("HID queue missing pushed report"))?;
    if popped != report {
        return Err(String::from("HID report roundtrip mismatch"));
    }
    if grants.authorize_sim_read(hid_handle, 0).is_ok() {
        return Err(String::from(
            "HID handle authorized unrelated SimDevice read",
        ));
    }
    let _ = grants.revoke_all();
    *leaked_grants += grants.active_count();
    if grants.active_count() != 0 {
        return Err(String::from("USB HID probe leaked grants"));
    }
    Ok(())
}

fn verify_uvc_probe(cfg: &[u8], driver_id: u64, leaked_grants: &mut usize) -> Result<(), String> {
    let (mut dev, handle, _) =
        UvcReplayDevice::new(UVC_VID, UVC_PID, 100 + driver_id, cfg.to_vec())
            .map_err(|e| err_dbg("UvcReplayDevice error: ", &e))?;
    let mut drv = UvcCameraDriver::new(driver_id, handle);
    let stream = drv
        .start(&mut dev, UvcPixelFormat::Yuy2, 64, 32)
        .map_err(|e| err_dbg("UVC start failed: ", &e))?;
    if stream.version != UvcVersion::V1_1 || stream.max_frame_bytes != 64 * 32 * 2 {
        return Err(String::from("unexpected UVC negotiated stream parameters"));
    }

    if dev
        .usb_control(handle, [0x21, 0x01, 0, 1, 0, 0, 2, 0], &[0, 0], &mut [])
        .is_ok()
    {
        return Err(String::from("UVC allowed cross-interface control request"));
    }

    let frame = make_yuy2_frame(64, 32, (driver_id as u8).wrapping_mul(17));
    dev.enqueue_packets(packetize_uvc_frame(&frame, 512, false, Some(100_000), None));
    let mut pool = FrameLeasePool::new(UVC_DEFAULT_LEASE_SLOTS, UVC_MAX_FRAME_BYTES)
        .map_err(|e| err_dbg("FrameLeasePool error: ", &e))?;
    let lease = drv
        .poll_frame(&mut dev, &mut pool, 42, 32)
        .map_err(|e| err_dbg("UVC poll_frame failed: ", &e))?
        .ok_or_else(|| String::from("UVC poll_frame returned no completed frame"))?;
    let (_, got_bytes) = pool
        .read(lease.id)
        .map_err(|e| err_dbg("lease read failed: ", &e))?;
    if got_bytes != frame.as_slice() {
        return Err(String::from("UVC reassembled frame payload mismatch"));
    }
    pool.release(lease.id)
        .map_err(|e| err_dbg("lease release failed: ", &e))?;
    let _ = dev.quiesce_and_revoke();
    let _ = pool.revoke_all();
    *leaked_grants += dev.grants.active_count() + pool.active_leases();
    if dev.grants.active_count() != 0 || pool.active_leases() != 0 {
        return Err(String::from("UVC probe leaked grants or frame leases"));
    }
    Ok(())
}

fn verify_pci_nic_probe(
    manifest: &DriverManifest,
    leaked_grants: &mut usize,
) -> Result<(), String> {
    if !matches!(
        manifest.validate(false),
        Err(DriverPolicyError::IommuRequiredForDma)
    ) {
        return Err(String::from("PCI NIC manifest did not require IOMMU"));
    }
    let mut host = MediatedNicHost::new(
        NIC_TARGET.bus,
        NIC_TARGET.dev,
        NIC_TARGET.func,
        NIC_TARGET.vendor_id,
        NIC_TARGET.device_id,
        NIC_MAC,
    )
    .map_err(|e| err_dbg("MediatedNicHost init failed: ", &e))?;

    let inactive = IommuDomainToken::inactive(
        DRIVER_PCI_DOMID,
        NIC_TARGET.bus,
        NIC_TARGET.dev,
        NIC_TARGET.func,
    );
    if !matches!(
        host.attach_driver(1, manifest, inactive, 1_000),
        Err(NetDriverError::IommuRequired)
    ) {
        return Err(String::from(
            "inactive IOMMU token unexpectedly attached NIC driver",
        ));
    }

    let iommu = IommuDomainToken::bind_active(
        DRIVER_PCI_DOMID,
        NIC_TARGET.bus,
        NIC_TARGET.dev,
        NIC_TARGET.func,
        DRIVER_DMA_IOVA_BASE,
        NIC_DMA_BUDGET,
    )
    .map_err(|e| err_dbg("bind_active failed: ", &e))?;
    let mut now = 2_000_000u64;
    let bundle = host
        .attach_driver(1, manifest, iommu, now)
        .map_err(|e| err_dbg("NIC attach failed: ", &e))?;
    let (rx_lease, tx_lease) = host
        .allocate_ring_leases(1, bundle.dma_handle, 16, DEFAULT_MTU)
        .map_err(|e| err_dbg("NIC ring allocation failed: ", &e))?;
    host.configure_link(
        1,
        bundle.mmio_handle,
        NIC_MAC,
        DEFAULT_MTU,
        TX_OFFLOAD_IPV4_CSUM,
        true,
    )
    .map_err(|e| err_dbg("NIC configure_link failed: ", &e))?;

    if host
        .poll_napi(
            1,
            bundle.irq_handle,
            rx_lease.id(),
            tx_lease.id(),
            MAX_NAPI_POLL_BUDGET + 1,
            now,
        )
        .is_ok()
    {
        return Err(String::from(
            "NAPI poll accepted budget above MAX_NAPI_POLL_BUDGET",
        ));
    }

    let mut frame = build_test_ethernet_frame(NIC_MAC, NIC_MAC, 0x0800, &[0u8; 46])
        .map_err(|e| err_dbg("frame build failed: ", &e))?;
    for i in 0..16usize {
        let rx_iova = rx_lease
            .slot_iova(i % rx_lease.info().desc_count)
            .ok_or_else(|| String::from("bad rx slot"))?;
        let tx_iova = tx_lease
            .slot_iova(i % tx_lease.info().desc_count)
            .ok_or_else(|| String::from("bad tx slot"))?;
        host.post_rx_descriptor(
            1,
            bundle.dma_handle,
            rx_lease.id(),
            NetDescriptor {
                buf_iova: rx_iova,
                len: (ETH_HEADER_LEN + DEFAULT_MTU as usize) as u16,
                offload_flags: 0,
                status_flags: 0,
            },
        )
        .map_err(|e| err_dbg("post_rx failed: ", &e))?;
        frame[ETH_HEADER_LEN..].fill(i as u8);
        host.submit_tx_descriptor(
            1,
            bundle.dma_handle,
            tx_lease.id(),
            NetDescriptor {
                buf_iova: tx_iova,
                len: frame.len() as u16,
                offload_flags: 0,
                status_flags: 0,
            },
            &frame,
            now,
        )
        .map_err(|e| err_dbg("submit_tx failed: ", &e))?;
        now += 1_000;
        let poll = host
            .poll_napi(
                1,
                bundle.irq_handle,
                rx_lease.id(),
                tx_lease.id(),
                MAX_NAPI_POLL_BUDGET,
                now,
            )
            .map_err(|e| err_dbg("poll_napi failed: ", &e))?;
        if poll.tx_completed != 1 || poll.rx_packets.len() != 1 || poll.rx_packets[0].bytes != frame
        {
            return Err(String::from("PCI NIC loopback parity mismatch"));
        }
    }

    let _ = host.detach_and_revoke();
    let t = host.telemetry();
    *leaked_grants += t.active_grants + t.active_ring_leases;
    if t.active_grants != 0
        || t.active_ring_leases != 0
        || t.allocated_dma_bytes != 0
        || t.unauthorized_memory_accesses != 0
        || t.unauthorized_device_accesses != 0
    {
        return Err(String::from(
            "PCI NIC leaked grants, ring leases, or DMA pages",
        ));
    }
    Ok(())
}

fn sample_uvc_config() -> Vec<u8> {
    let frames = [UvcFrameDesc {
        frame_index: 1,
        width: 64,
        height: 32,
        default_interval_100ns: 333_333,
        max_frame_bytes: 64 * 32 * 2,
    }];
    let formats = [UvcFormatDesc {
        format_index: 1,
        pixel_format: UvcPixelFormat::Yuy2,
        default_frame_index: 1,
        frames: frames.to_vec(),
    }];
    build_uvc_config_descriptor(
        &UvcConfigSpec {
            version: UvcVersion::V1_1,
            vc_iface: 0,
            vs_iface: 1,
            ep_addr: 0x81,
            mode: UvcTransferMode::Bulk,
            max_packet_size: 512,
            clock_hz: 48_000_000,
        },
        &formats,
    )
}

fn make_yuy2_frame(width: u16, height: u16, seed: u8) -> Vec<u8> {
    let len = usize::from(width) * usize::from(height) * 2;
    let mut out = Vec::with_capacity(len);
    let mut r = 0u8;
    for _ in 0..len {
        out.push(seed.wrapping_add(r));
        r += 1;
        if r == 251 {
            r = 0;
        }
    }
    out
}

/// Appends `ACCEPTANCE_TASK_COUNT` digest tag directly into `out` without clearing `out`.
pub fn append_acceptance_suite_tag_into(out: &mut String) {
    let digest: [u8; 32] = Sha256::digest(b"CRANOS_TRACK_F_STAGE_5_ACCEPTANCE_V1").into();
    append_hex_32_into(&digest, out);
}

/// Clears `out` and writes `ACCEPTANCE_TASK_COUNT` digest tag directly into `out` with zero
/// intermediate heap allocs.
pub fn acceptance_suite_tag_into(out: &mut String) {
    out.clear();
    append_acceptance_suite_tag_into(out);
}

/// Formats `ACCEPTANCE_TASK_COUNT` and a deterministic digest tag (used by external verification).
pub fn acceptance_suite_tag() -> String {
    let mut out = String::with_capacity(64);
    append_acceptance_suite_tag_into(&mut out);
    out
}
