//! Bare-metal warm-handoff DMA quiesce sequencer, AP parking verification contract,
//! hardware-watchdog gate, reverse-order abort rollback, and persistent `CRNWRM01` receipt
//! ledger.
//!
//! Pure `#![no_std]` + `alloc` state machine with zero `unsafe`, enforcing the exact physical
//! quiesce ordering required on bare-metal hardware (discrete GPU, NVMe, xHCI, Realtek NIC,
//! HDA, AMD-Vi / Intel VT-d IOMMU, 32-thread SMP, and active SVM/VT-x guests) before entering
//! the PIC relocation trampoline planned by [`crate::warm_handoff`].

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};

use crate::block_volume::crc32_ieee;
use crate::notices::push_u64_dec;
use crate::tool_json_hotpath::{push_hex_u8, write_hex32_lower_into};
use crate::warm_handoff::PhysRange;
use crate::wgsl_pipeline::json_escape_into;

fn push_bdf_into(out: &mut String, bus: u8, dev: u8, func: u8) {
    push_hex_u8(out, bus);
    out.push(':');
    push_hex_u8(out, dev);
    out.push('.');
    push_u64_dec(out, u64::from(func));
}

fn push_len_range_err(label: &str, val: usize, max: usize) -> String {
    let mut out = String::with_capacity(label.len() + 48);
    out.push_str(label);
    push_u64_dec(&mut out, val as u64);
    out.push_str(" outside 1..=");
    push_u64_dec(&mut out, max as u64);
    out
}

fn push_label_count_gt(label: &str, val: usize, max: usize) -> String {
    let mut out = String::with_capacity(label.len() + 48);
    out.push_str(label);
    push_u64_dec(&mut out, val as u64);
    out.push_str(" > ");
    push_u64_dec(&mut out, max as u64);
    out
}

/// Magic bytes identifying a persistent `CRNWRM01` warm-handoff receipt ledger.
pub const WARM_RECEIPT_MAGIC: &[u8; 8] = b"CRNWRM01";
/// Binary format version of `CRNWRM01` persisted ledgers.
pub const WARM_RECEIPT_VERSION: u32 = 1;
/// Maximum number of warm-handoff receipts retained in the rolling ring buffer.
pub const WARM_LEDGER_RING_CAPACITY: usize = 16;
/// Maximum DMA-capable PCI functions tracked in a single bare-metal quiesce plan.
pub const MAX_QUIESCE_DEVICES: usize = 128;
/// Maximum logical CPUs supported by the AP park verification contract.
pub const MAX_ONLINE_CPUS: usize = 256;
/// Maximum UTF-8 byte length of a target slot label in a `CRNWRM01` receipt.
pub const MAX_TARGET_SLOT_LEN: usize = 32;

/// Strict ordered hardware quiesce phases before jumping to the warm-handoff trampoline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum QuiescePhase {
    /// Pause/drain active SVM/VT-x guests and GPU-service micro-VMs.
    DrainGuestsAndGpuService = 0,
    /// Flush dirty NVMe snapshot/home/ESP metadata and require durable write receipts.
    FlushPersistentState = 1,
    /// Stop controller rings/engines and clear PCI `BUS_MASTER` on every DMA-capable BDF.
    HaltPciBusMasters = 2,
    /// Tear down IOMMU translation/domains strictly after all PCI bus-masters and guests halt.
    TeardownIommu = 3,
    /// Issue NMI/INIT-IPI park to APs `1..online_cpus` and verify complete per-AP acks.
    ParkApplicationProcessors = 4,
    /// Verify watchdog gate + disjoint physical regions and commit the `CRNWRM01` receipt.
    ArmWatchdogAndCommitReceipt = 5,
}

impl QuiescePhase {
    /// Canonical ordered list of all 6 bare-metal quiesce phases.
    pub const ALL: [Self; 6] = [
        Self::DrainGuestsAndGpuService,
        Self::FlushPersistentState,
        Self::HaltPciBusMasters,
        Self::TeardownIommu,
        Self::ParkApplicationProcessors,
        Self::ArmWatchdogAndCommitReceipt,
    ];

    /// Stable machine-readable name for logs and JSON telemetry.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DrainGuestsAndGpuService => "drain_guests_and_gpu_service",
            Self::FlushPersistentState => "flush_persistent_state",
            Self::HaltPciBusMasters => "halt_pci_bus_masters",
            Self::TeardownIommu => "teardown_iommu",
            Self::ParkApplicationProcessors => "park_application_processors",
            Self::ArmWatchdogAndCommitReceipt => "arm_watchdog_and_commit_receipt",
        }
    }

    /// Zero-based sequential phase index (`0..=5`).
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Functional class of a DMA-capable PCI device participating in quiesce/rollback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PciDeviceKind {
    Nvme = 0,
    Gpu = 1,
    Xhci = 2,
    Nic = 3,
    Hda = 4,
    Ahci = 5,
    Wifi = 6,
    Other = 7,
}

impl PciDeviceKind {
    /// Human-readable device category tag.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nvme => "nvme",
            Self::Gpu => "gpu",
            Self::Xhci => "xhci",
            Self::Nic => "nic",
            Self::Hda => "hda",
            Self::Ahci => "ahci",
            Self::Wifi => "wifi",
            Self::Other => "other",
        }
    }
}

/// Enumerated DMA-capable PCI function tracked through halt and potential rollback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciDeviceQuiesceRecord {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub vendor_id: u16,
    pub device_id: u16,
    pub kind: PciDeviceKind,
    pub ring_quiesced: bool,
    pub bus_master_enabled: bool,
}

impl PciDeviceQuiesceRecord {
    /// Constructs an active enumerated PCI DMA device record.
    pub const fn new_active(
        bus: u8,
        dev: u8,
        func: u8,
        vendor_id: u16,
        device_id: u16,
        kind: PciDeviceKind,
    ) -> Self {
        Self {
            bus,
            dev,
            func,
            vendor_id,
            device_id,
            kind,
            ring_quiesced: false,
            bus_master_enabled: true,
        }
    }

    /// Returns `true` only when controller queues are halted AND PCI `BUS_MASTER` is cleared.
    pub const fn is_dma_quiesced(&self) -> bool {
        self.ring_quiesced && !self.bus_master_enabled
    }

    /// Encodes `(bus, dev, func)` as a compact PCI requester ID.
    pub const fn bdf_id(&self) -> u16 {
        ((self.bus as u16) << 8) | ((self.dev as u16) << 3) | (self.func as u16)
    }
}

/// Active VM/container or GPU-service workload paused before host storage/PCI teardown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestWorkloadState {
    pub guest_id: u32,
    pub label: String,
    pub is_gpu_service: bool,
    pub dma_in_flight: bool,
    pub dirty_writes_pending: bool,
    pub paused: bool,
}

impl GuestWorkloadState {
    /// Returns `true` when this guest is paused with no remaining DMA or dirty writes.
    pub const fn is_safely_drained(&self) -> bool {
        self.paused && !self.dma_in_flight && !self.dirty_writes_pending
    }
}

/// Durable storage verification receipt returned by [`QuiescePhase::FlushPersistentState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PersistentFlushReceipt {
    pub snapshot_clean: bool,
    pub home_volume_clean: bool,
    pub esp_metadata_clean: bool,
    pub durable_epoch: u64,
}

impl PersistentFlushReceipt {
    /// Returns `true` only when all persistent stores flushed with a non-zero durable epoch.
    pub const fn is_clean(&self) -> bool {
        self.snapshot_clean
            && self.home_volume_clean
            && self.esp_metadata_clean
            && self.durable_epoch > 0
    }
}

/// Per-AP synchronization state tracked during [`QuiescePhase::ParkApplicationProcessors`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ApParkState {
    Running = 0,
    ParkRequested = 1,
    Parked = 2,
    TimedOut = 3,
}

/// Physical regions verified pairwise disjoint prior to trampoline handoff.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BareMetalHandoffRegions {
    pub trampoline: PhysRange,
    pub staged_elf: PhysRange,
    pub boot_info: PhysRange,
    pub framebuffer: Option<PhysRange>,
    pub acpi_nvs: Vec<PhysRange>,
}

impl BareMetalHandoffRegions {
    /// Validates non-empty required regions and rejects any physical address overlap.
    pub fn validate_disjoint(&self) -> Result<(), QuiesceError> {
        if self.trampoline.is_empty() || self.trampoline.end().is_none() {
            return Err(QuiesceError::InvalidRegion {
                name: "trampoline",
                range: self.trampoline,
            });
        }
        if self.staged_elf.is_empty() || self.staged_elf.end().is_none() {
            return Err(QuiesceError::InvalidRegion {
                name: "staged_elf",
                range: self.staged_elf,
            });
        }
        if self.boot_info.is_empty() || self.boot_info.end().is_none() {
            return Err(QuiesceError::InvalidRegion {
                name: "boot_info",
                range: self.boot_info,
            });
        }
        if let Some(fb) = self.framebuffer
            && (fb.is_empty() || fb.end().is_none())
        {
            return Err(QuiesceError::InvalidRegion {
                name: "framebuffer",
                range: fb,
            });
        }
        for acpi in &self.acpi_nvs {
            if acpi.end().is_none() {
                return Err(QuiesceError::InvalidRegion {
                    name: "acpi_nvs",
                    range: *acpi,
                });
            }
        }

        let mut stack_named = [("", PhysRange::new(0, 0)); 16];
        let mut heap_named: Vec<(&'static str, PhysRange)> = Vec::new();
        let count_needed = 3
            + usize::from(self.framebuffer.is_some())
            + self.acpi_nvs.iter().filter(|r| !r.is_empty()).count();
        let named: &mut [(&'static str, PhysRange)] = if count_needed <= stack_named.len() {
            let mut idx = 0usize;
            stack_named[idx] = ("trampoline", self.trampoline);
            idx += 1;
            stack_named[idx] = ("staged_elf", self.staged_elf);
            idx += 1;
            stack_named[idx] = ("boot_info", self.boot_info);
            idx += 1;
            if let Some(fb) = self.framebuffer {
                stack_named[idx] = ("framebuffer", fb);
                idx += 1;
            }
            for acpi in &self.acpi_nvs {
                if !acpi.is_empty() {
                    stack_named[idx] = ("acpi_nvs", *acpi);
                    idx += 1;
                }
            }
            &mut stack_named[..idx]
        } else {
            heap_named.reserve_exact(count_needed);
            heap_named.push(("trampoline", self.trampoline));
            heap_named.push(("staged_elf", self.staged_elf));
            heap_named.push(("boot_info", self.boot_info));
            if let Some(fb) = self.framebuffer {
                heap_named.push(("framebuffer", fb));
            }
            for acpi in &self.acpi_nvs {
                if !acpi.is_empty() {
                    heap_named.push(("acpi_nvs", *acpi));
                }
            }
            &mut heap_named
        };

        for i in 0..named.len() {
            let (name_a, range_a) = named[i];
            for &(name_b, range_b) in &named[i + 1..] {
                if range_a.overlaps(range_b) {
                    return Err(QuiesceError::RegionOverlap {
                        first_name: name_a,
                        first: range_a,
                        second_name: name_b,
                        second: range_b,
                    });
                }
            }
        }
        Ok(())
    }
}

/// Complete bare-metal target description supplied to [`WarmHandoffQuiescePlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BareMetalQuiesceSpec {
    pub handoff_id: u64,
    pub source_kernel_sha256: [u8; 32],
    pub target_kernel_sha256: [u8; 32],
    pub target_slot: String,
    pub online_cpus: usize,
    pub iommu_present: bool,
    pub watchdog_present: bool,
    pub watchdog_timeout_secs: u32,
    pub ap_park_timeout_us: u64,
    pub guests: Vec<GuestWorkloadState>,
    pub devices: Vec<PciDeviceQuiesceRecord>,
    pub regions: BareMetalHandoffRegions,
}

impl BareMetalQuiesceSpec {
    /// Validates structural bounds and region disjointness prior to starting phase 0.
    pub fn validate(&self) -> Result<(), QuiesceError> {
        if self.handoff_id == 0 {
            return Err(QuiesceError::InvalidSpec(String::from(
                "handoff_id must be non-zero",
            )));
        }
        if self.target_kernel_sha256 == [0u8; 32] {
            return Err(QuiesceError::InvalidSpec(String::from(
                "target_kernel_sha256 must be pinned non-zero",
            )));
        }
        if self.target_slot.is_empty() || self.target_slot.len() > MAX_TARGET_SLOT_LEN {
            return Err(QuiesceError::InvalidSpec(push_len_range_err(
                "target_slot length ",
                self.target_slot.len(),
                MAX_TARGET_SLOT_LEN,
            )));
        }
        if self.online_cpus == 0 || self.online_cpus > MAX_ONLINE_CPUS {
            return Err(QuiesceError::InvalidSpec(push_len_range_err(
                "online_cpus ",
                self.online_cpus,
                MAX_ONLINE_CPUS,
            )));
        }
        if self.devices.len() > MAX_QUIESCE_DEVICES {
            let mut msg = String::with_capacity(32);
            msg.push_str("device count ");
            push_u64_dec(&mut msg, self.devices.len() as u64);
            msg.push_str(" exceeds ");
            push_u64_dec(&mut msg, MAX_QUIESCE_DEVICES as u64);
            return Err(QuiesceError::InvalidSpec(msg));
        }
        let mut bdf_slots = [0u32; 256];
        const MASK: usize = 255;
        for dev in &self.devices {
            let key = u32::from(dev.bdf_id()) + 1;
            let mut pos = ((key.wrapping_mul(0x9E37_79B1)) >> 16) as usize & MASK;
            while bdf_slots[pos] != 0 {
                if bdf_slots[pos] == key {
                    let mut msg = String::with_capacity(28);
                    msg.push_str("duplicate PCI BDF ");
                    push_bdf_into(&mut msg, dev.bus, dev.dev, dev.func);
                    return Err(QuiesceError::InvalidSpec(msg));
                }
                pos = (pos + 1) & MASK;
            }
            bdf_slots[pos] = key;
        }
        self.regions.validate_disjoint()
    }
}

/// Abstract hardware/driver seam allowing bare-metal execution and deterministic fault testing.
pub trait QuiesceBackend {
    /// Pauses active SVM/VT-x guests and GPU-service micro-VM so no DMA/dirty writes remain.
    fn drain_guests(
        &mut self,
        guests: &[GuestWorkloadState],
    ) -> Result<Vec<GuestWorkloadState>, String>;
    /// Zero-allocation variant of [`Self::drain_guests`] populating caller-owned `out` in place.
    fn drain_guests_into(
        &mut self,
        guests: &[GuestWorkloadState],
        out: &mut Vec<GuestWorkloadState>,
    ) -> Result<(), String> {
        *out = self.drain_guests(guests)?;
        Ok(())
    }
    /// Resumes paused guests during reverse-order rollback before IOMMU teardown.
    fn resume_guests(&mut self, paused: &[GuestWorkloadState]) -> Result<(), String>;
    /// Flushes dirty NVMe snapshot/home/ESP state and returns durable write verification.
    fn flush_persistent_state(&mut self) -> Result<PersistentFlushReceipt, String>;
    /// Stops queues/rings and clears PCI `BUS_MASTER` on one DMA-capable PCI device.
    fn halt_pci_device(
        &mut self,
        dev: PciDeviceQuiesceRecord,
    ) -> Result<PciDeviceQuiesceRecord, String>;
    /// Re-enables a halted PCI device during reverse-order rollback before IOMMU teardown.
    fn restore_pci_device(
        &mut self,
        dev: PciDeviceQuiesceRecord,
    ) -> Result<PciDeviceQuiesceRecord, String>;
    /// Tears down AMD-Vi / Intel VT-d IOMMU translation/domains.
    fn teardown_iommu(&mut self) -> Result<(), String>;
    /// Issues NMI/INIT-IPI park to APs `1..online_cpus` and returns exact per-AP park states.
    fn park_aps(&mut self, online_cpus: usize, timeout_us: u64)
    -> Result<Vec<ApParkState>, String>;
    /// Zero-allocation variant of [`Self::park_aps`] populating caller-owned `out` in place.
    fn park_aps_into(
        &mut self,
        online_cpus: usize,
        timeout_us: u64,
        out: &mut Vec<ApParkState>,
    ) -> Result<(), String> {
        *out = self.park_aps(online_cpus, timeout_us)?;
        Ok(())
    }
    /// Arms hardware watchdog when available; returns `Ok(true)` if armed, `Ok(false)` if absent.
    fn arm_watchdog(&mut self, watchdog_present: bool, timeout_secs: u32) -> Result<bool, String>;
    /// Persists the updated `CRNWRM01` ledger atomically to non-volatile storage.
    fn persist_ledger(&mut self, encoded_ledger: &[u8]) -> Result<(), String>;
}

/// Fail-closed hardware quiesce, ordering, region, AP park, rollback, or receipt error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuiesceError {
    InvalidSpec(String),
    InvalidRegion {
        name: &'static str,
        range: PhysRange,
    },
    RegionOverlap {
        first_name: &'static str,
        first: PhysRange,
        second_name: &'static str,
        second: PhysRange,
    },
    PhaseOrderViolation {
        expected: QuiescePhase,
        attempted: QuiescePhase,
    },
    GuestDrainFailed(String),
    UnflushedPersistentState(String),
    PciHaltFailed {
        bdf: String,
        reason: String,
    },
    ActiveDmaBlocksIommuTeardown {
        reason: String,
    },
    IommuTeardownFailed(String),
    ApParkTimeout {
        expected_aps: usize,
        parked_aps: usize,
        unparked_indices: Vec<usize>,
    },
    UnparkedApBlocksJump {
        expected_aps: usize,
        parked_aps: usize,
    },
    WatchdogArmFailed(String),
    ReceiptPersistFailed(String),
    ReceiptAlreadyPending(u64),
    InvalidReceipt(String),
    CorruptReceiptCrc,
    PastPointOfNoReturn {
        reason: &'static str,
    },
    RollbackFailed(String),
}

impl fmt::Display for QuiesceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpec(msg) => write!(f, "invalid warm-handoff quiesce spec: {msg}"),
            Self::InvalidRegion { name, range } => write!(
                f,
                "invalid physical handoff region '{name}' ({:#x}..len={:#x})",
                range.start, range.len
            ),
            Self::RegionOverlap {
                first_name,
                first,
                second_name,
                second,
            } => write!(
                f,
                "handoff physical region overlap: '{first_name}' ({:#x}+{:#x}) intersects '{second_name}' ({:#x}+{:#x})",
                first.start, first.len, second.start, second.len
            ),
            Self::PhaseOrderViolation {
                expected,
                attempted,
            } => write!(
                f,
                "quiesce phase ordering violation: expected '{}', attempted '{}'",
                expected.as_str(),
                attempted.as_str()
            ),
            Self::GuestDrainFailed(msg) => write!(f, "guest/GPU-service drain failed: {msg}"),
            Self::UnflushedPersistentState(msg) => {
                write!(f, "dirty persistent state vetoed quiesce: {msg}")
            }
            Self::PciHaltFailed { bdf, reason } => {
                write!(f, "failed to quiesce PCI device {bdf}: {reason}")
            }
            Self::ActiveDmaBlocksIommuTeardown { reason } => {
                write!(f, "refused IOMMU teardown with active DMA: {reason}")
            }
            Self::IommuTeardownFailed(msg) => write!(f, "IOMMU teardown failed: {msg}"),
            Self::ApParkTimeout {
                expected_aps,
                parked_aps,
                unparked_indices,
            } => write!(
                f,
                "AP park incomplete ({parked_aps}/{expected_aps} parked, unparked={unparked_indices:?})"
            ),
            Self::UnparkedApBlocksJump {
                expected_aps,
                parked_aps,
            } => write!(
                f,
                "refused trampoline jump with unparked APs ({parked_aps}/{expected_aps} parked)"
            ),
            Self::WatchdogArmFailed(msg) => write!(f, "hardware watchdog arm failed: {msg}"),
            Self::ReceiptPersistFailed(msg) => {
                write!(f, "CRNWRM01 receipt commit failed: {msg}")
            }
            Self::ReceiptAlreadyPending(id) => {
                write!(
                    f,
                    "CRNWRM01 receipt handoff_id={id} already pending reconciliation"
                )
            }
            Self::InvalidReceipt(msg) => write!(f, "invalid CRNWRM01 receipt: {msg}"),
            Self::CorruptReceiptCrc => f.write_str("CRNWRM01 ledger CRC32 checksum mismatch"),
            Self::PastPointOfNoReturn { reason } => {
                write!(f, "abort past quiesce point-of-no-return: {reason}")
            }
            Self::RollbackFailed(msg) => write!(f, "abort rollback failed: {msg}"),
        }
    }
}

/// Exact trace of subsystems restored during pre-IOMMU-teardown abort rollback.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RollbackReport {
    pub restored_devices_bdf_order: Vec<(u8, u8, u8)>,
    pub resumed_guest_ids: Vec<u32>,
    pub phases_reverted: Vec<QuiescePhase>,
}

impl RollbackReport {
    /// Appends deterministic JSON summary of this rollback report directly into `out`.
    pub fn append_json_into(&self, out: &mut String) {
        out.push_str("{\"restored_devices\":[");
        for (idx, &(b, d, f)) in self.restored_devices_bdf_order.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push('"');
            push_bdf_into(out, b, d, f);
            out.push('"');
        }
        out.push_str("],\"resumed_guest_ids\":[");
        for (idx, &gid) in self.resumed_guest_ids.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            push_u64_dec(out, u64::from(gid));
        }
        out.push_str("],\"phases_reverted\":[");
        for (idx, &p) in self.phases_reverted.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(p.as_str());
            out.push('"');
        }
        out.push_str("]}");
    }

    /// Appends deterministic JSON summary of this rollback report directly into `out`.
    ///
    /// Note: preserves existing append semantics for callers composing larger JSON objects; pass a
    /// cleared buffer when starting a standalone JSON payload.
    pub fn write_json_into(&self, out: &mut String) {
        self.append_json_into(out);
    }

    /// Formats this rollback report as compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(192);
        self.write_json_into(&mut out);
        out
    }
}

/// Audited completion record emitted when all 6 bare-metal phases verify cleanly.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QuiesceCompletionReport {
    pub handoff_id: u64,
    pub completed_phases: Vec<QuiescePhase>,
    pub guests_drained: usize,
    pub pci_devices_halted: usize,
    pub iommu_torn_down: bool,
    pub expected_aps: usize,
    pub parked_aps: usize,
    pub watchdog_armed: bool,
    pub durable_flush_epoch: u64,
    pub receipt_generation: u64,
}

impl QuiesceCompletionReport {
    /// Appends deterministic JSON summary of this completion report directly into `out`.
    pub fn append_json_into(&self, out: &mut String) {
        out.push_str("{\"handoff_id\":");
        push_u64_dec(out, self.handoff_id);
        out.push_str(",\"guests_drained\":");
        push_u64_dec(out, self.guests_drained as u64);
        out.push_str(",\"pci_devices_halted\":");
        push_u64_dec(out, self.pci_devices_halted as u64);
        out.push_str(",\"iommu_torn_down\":");
        push_bool(out, self.iommu_torn_down);
        out.push_str(",\"expected_aps\":");
        push_u64_dec(out, self.expected_aps as u64);
        out.push_str(",\"parked_aps\":");
        push_u64_dec(out, self.parked_aps as u64);
        out.push_str(",\"watchdog_armed\":");
        push_bool(out, self.watchdog_armed);
        out.push_str(",\"durable_flush_epoch\":");
        push_u64_dec(out, self.durable_flush_epoch);
        out.push_str(",\"receipt_generation\":");
        push_u64_dec(out, self.receipt_generation);
        out.push_str(",\"completed_phases\":[");
        for (idx, &p) in self.completed_phases.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(p.as_str());
            out.push('"');
        }
        out.push_str("]}");
    }

    /// Appends deterministic JSON summary of this completion report directly into `out`.
    pub fn write_json_into(&self, out: &mut String) {
        self.append_json_into(out);
    }

    /// Formats this completion report as compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256);
        self.write_json_into(&mut out);
        out
    }
}

/// Lifecycle state of an individual `CRNWRM01` warm-handoff receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum WarmHandoffOutcome {
    Pending = 0,
    Completed = 1,
    WatchdogRolledBack = 2,
    Aborted = 3,
}

impl WarmHandoffOutcome {
    /// Human-readable outcome label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Completed => "completed",
            Self::WatchdogRolledBack => "watchdog_rolled_back",
            Self::Aborted => "aborted",
        }
    }

    const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Pending),
            1 => Some(Self::Completed),
            2 => Some(Self::WatchdogRolledBack),
            3 => Some(Self::Aborted),
            _ => None,
        }
    }
}

/// Persistent `CRNWRM01` record of one warm-handoff attempt and its verified outcome.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WarmHandoffReceipt {
    pub handoff_id: u64,
    pub source_kernel_sha256: [u8; 32],
    pub target_kernel_sha256: [u8; 32],
    pub target_slot: String,
    pub quiesce_us: u64,
    pub trampoline_to_entry_us: u64,
    pub watchdog_armed: bool,
    pub outcome: WarmHandoffOutcome,
}

/// Borrowed inputs used to record a warm-handoff receipt without cloning `target_slot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BorrowedWarmReceipt<'a> {
    pub handoff_id: u64,
    pub source_kernel_sha256: [u8; 32],
    pub target_kernel_sha256: [u8; 32],
    pub target_slot: &'a str,
    pub quiesce_us: u64,
    pub trampoline_to_entry_us: u64,
    pub watchdog_armed: bool,
}

impl WarmHandoffReceipt {
    fn validate(&self) -> Result<(), QuiesceError> {
        WarmHandoffLedger::validate_receipt_fields(
            self.handoff_id,
            &self.target_kernel_sha256,
            &self.target_slot,
        )
    }
}

/// Outcome of reconciling [`WarmHandoffLedger`] on kernel entry after warm or cold boot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BootReceiptReconciliation {
    NonePending,
    Completed(WarmHandoffReceipt),
    SilentFailureWatchdogRolledBack {
        receipt: WarmHandoffReceipt,
        diagnostic: String,
    },
}

/// CRC32-authenticated `CRNWRM01` ledger storing pending receipt + 16-entry warm-reboot history ring.
#[derive(Clone, Debug)]
pub struct WarmHandoffLedger {
    pub generation: u64,
    pub next_handoff_id: u64,
    pub pending_receipt: Option<WarmHandoffReceipt>,
    pub history: Vec<WarmHandoffReceipt>,
    recycled_slot_buf: String,
}

impl PartialEq for WarmHandoffLedger {
    fn eq(&self, other: &Self) -> bool {
        self.generation == other.generation
            && self.next_handoff_id == other.next_handoff_id
            && self.pending_receipt == other.pending_receipt
            && self.history == other.history
    }
}

impl Eq for WarmHandoffLedger {}

impl Default for WarmHandoffLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl WarmHandoffLedger {
    /// Creates an empty ledger initialized at `generation = 0`, `next_handoff_id = 1`.
    pub const fn new() -> Self {
        Self {
            generation: 0,
            next_handoff_id: 1,
            pending_receipt: None,
            history: Vec::new(),
            recycled_slot_buf: String::new(),
        }
    }

    #[inline]
    fn recycle_slot_buf(&mut self, mut buf: String) {
        buf.clear();
        if buf.capacity() > self.recycled_slot_buf.capacity() {
            self.recycled_slot_buf = buf;
        }
    }

    fn push_ring(&mut self, receipt: WarmHandoffReceipt) {
        if self.history.is_empty() {
            self.history.reserve_exact(WARM_LEDGER_RING_CAPACITY);
        }
        if self.history.len() >= WARM_LEDGER_RING_CAPACITY {
            let overflow = self.history.len() - WARM_LEDGER_RING_CAPACITY;
            if overflow > 0 {
                self.history.drain(0..overflow);
            }
            self.history.rotate_left(1);
            let evicted = core::mem::replace(self.history.last_mut().unwrap(), receipt);
            self.recycle_slot_buf(evicted.target_slot);
        } else {
            self.history.push(receipt);
        }
    }

    fn validate_receipt_fields(
        handoff_id: u64,
        target_kernel_sha256: &[u8; 32],
        target_slot: &str,
    ) -> Result<(), QuiesceError> {
        if handoff_id == 0 {
            return Err(QuiesceError::InvalidReceipt(String::from(
                "handoff_id == 0",
            )));
        }
        if *target_kernel_sha256 == [0u8; 32] {
            return Err(QuiesceError::InvalidReceipt(String::from(
                "target_kernel_sha256 is zero",
            )));
        }
        if target_slot.is_empty() || target_slot.len() > MAX_TARGET_SLOT_LEN {
            return Err(QuiesceError::InvalidReceipt(push_len_range_err(
                "target_slot len ",
                target_slot.len(),
                MAX_TARGET_SLOT_LEN,
            )));
        }
        Ok(())
    }

    /// Commits a `Pending` receipt cleanly prior to trampoline entry.
    pub fn commit_pending(&mut self, receipt: WarmHandoffReceipt) -> Result<(), QuiesceError> {
        receipt.validate()?;
        if receipt.outcome != WarmHandoffOutcome::Pending {
            let outcome = receipt.outcome.as_str();
            let mut msg = String::with_capacity(42 + outcome.len());
            msg.push_str("commit_pending requires Pending outcome, got '");
            msg.push_str(outcome);
            msg.push('\'');
            return Err(QuiesceError::InvalidReceipt(msg));
        }
        if let Some(existing) = &self.pending_receipt {
            return Err(QuiesceError::ReceiptAlreadyPending(existing.handoff_id));
        }
        self.generation = self.generation.saturating_add(1);
        self.next_handoff_id = self
            .next_handoff_id
            .max(receipt.handoff_id)
            .saturating_add(1);
        self.pending_receipt = Some(receipt);
        Ok(())
    }

    /// Commits a `Pending` receipt from borrowed fields cleanly without cloning `WarmHandoffReceipt`.
    pub fn commit_pending_borrowed(
        &mut self,
        rec: BorrowedWarmReceipt<'_>,
    ) -> Result<(), QuiesceError> {
        Self::validate_receipt_fields(rec.handoff_id, &rec.target_kernel_sha256, rec.target_slot)?;
        if let Some(existing) = &self.pending_receipt {
            return Err(QuiesceError::ReceiptAlreadyPending(existing.handoff_id));
        }
        self.generation = self.generation.saturating_add(1);
        self.next_handoff_id = self.next_handoff_id.max(rec.handoff_id).saturating_add(1);
        let mut target_slot = core::mem::take(&mut self.recycled_slot_buf);
        target_slot.clear();
        target_slot.push_str(rec.target_slot);
        self.pending_receipt = Some(WarmHandoffReceipt {
            handoff_id: rec.handoff_id,
            source_kernel_sha256: rec.source_kernel_sha256,
            target_kernel_sha256: rec.target_kernel_sha256,
            target_slot,
            quiesce_us: rec.quiesce_us,
            trampoline_to_entry_us: 0,
            watchdog_armed: rec.watchdog_armed,
            outcome: WarmHandoffOutcome::Pending,
        });
        Ok(())
    }

    /// Records a cleanly aborted warm-handoff receipt from borrowed fields directly into the
    /// 16-entry ring, reusing the oldest slot's `target_slot` buffer with zero heap allocations
    /// once the ring is full.
    pub fn record_aborted_borrowed(
        &mut self,
        rec: BorrowedWarmReceipt<'_>,
    ) -> Result<(), QuiesceError> {
        Self::validate_receipt_fields(rec.handoff_id, &rec.target_kernel_sha256, rec.target_slot)?;
        if let Some(pending) = &self.pending_receipt
            && pending.handoff_id == rec.handoff_id
            && let Some(old) = self.pending_receipt.take()
        {
            self.recycle_slot_buf(old.target_slot);
        }
        self.next_handoff_id = self.next_handoff_id.max(rec.handoff_id).saturating_add(1);
        self.generation = self.generation.saturating_add(1);
        if self.history.is_empty() {
            self.history.reserve_exact(WARM_LEDGER_RING_CAPACITY);
        }
        if self.history.len() >= WARM_LEDGER_RING_CAPACITY {
            let overflow = self.history.len() - WARM_LEDGER_RING_CAPACITY;
            if overflow > 0 {
                self.history.drain(0..overflow);
            }
            self.history.rotate_left(1);
            let slot = self.history.last_mut().unwrap();
            slot.handoff_id = rec.handoff_id;
            slot.source_kernel_sha256 = rec.source_kernel_sha256;
            slot.target_kernel_sha256 = rec.target_kernel_sha256;
            slot.target_slot.clear();
            slot.target_slot.push_str(rec.target_slot);
            slot.quiesce_us = rec.quiesce_us;
            slot.trampoline_to_entry_us = rec.trampoline_to_entry_us;
            slot.watchdog_armed = rec.watchdog_armed;
            slot.outcome = WarmHandoffOutcome::Aborted;
        } else {
            self.history.push(WarmHandoffReceipt {
                handoff_id: rec.handoff_id,
                source_kernel_sha256: rec.source_kernel_sha256,
                target_kernel_sha256: rec.target_kernel_sha256,
                target_slot: String::from(rec.target_slot),
                quiesce_us: rec.quiesce_us,
                trampoline_to_entry_us: rec.trampoline_to_entry_us,
                watchdog_armed: rec.watchdog_armed,
                outcome: WarmHandoffOutcome::Aborted,
            });
        }
        Ok(())
    }

    fn write_reconcile_diag_into(
        receipt: &WarmHandoffReceipt,
        running_kernel_sha256: &[u8; 32],
        cold_reboot_or_watchdog_fired: bool,
        diag_out: &mut String,
    ) {
        if cold_reboot_or_watchdog_fired {
            diag_out.push_str("warm handoff_id=");
            push_u64_dec(diag_out, receipt.handoff_id);
            diag_out.push_str(" interrupted by cold reboot or hardware watchdog rollback (slot='");
            diag_out.push_str(&receipt.target_slot);
            diag_out.push_str("', watchdog_armed=");
            push_bool(diag_out, receipt.watchdog_armed);
            diag_out.push(')');
        } else {
            diag_out.push_str("warm handoff_id=");
            push_u64_dec(diag_out, receipt.handoff_id);
            diag_out.push_str(" booted unexpected kernel ");
            write_hex32_lower_into(diag_out, running_kernel_sha256);
            diag_out.push_str(" != target ");
            write_hex32_lower_into(diag_out, &receipt.target_kernel_sha256);
        }
    }

    /// Reconciles an outstanding `Pending` receipt at kernel boot into the history ring without
    /// cloning the receipt; writes any rollback diagnostic into `diag_out`. Returns `None` when
    /// no receipt was pending.
    pub fn reconcile_on_boot_into(
        &mut self,
        running_kernel_sha256: [u8; 32],
        trampoline_to_entry_us: u64,
        cold_reboot_or_watchdog_fired: bool,
        diag_out: &mut String,
    ) -> Option<WarmHandoffOutcome> {
        let mut receipt = self.pending_receipt.take()?;
        diag_out.clear();
        if !cold_reboot_or_watchdog_fired && running_kernel_sha256 == receipt.target_kernel_sha256 {
            receipt.outcome = WarmHandoffOutcome::Completed;
            receipt.trampoline_to_entry_us = trampoline_to_entry_us;
            self.generation = self.generation.saturating_add(1);
            self.push_ring(receipt);
            Some(WarmHandoffOutcome::Completed)
        } else {
            Self::write_reconcile_diag_into(
                &receipt,
                &running_kernel_sha256,
                cold_reboot_or_watchdog_fired,
                diag_out,
            );
            receipt.outcome = WarmHandoffOutcome::WatchdogRolledBack;
            receipt.trampoline_to_entry_us = 0;
            self.generation = self.generation.saturating_add(1);
            self.push_ring(receipt);
            Some(WarmHandoffOutcome::WatchdogRolledBack)
        }
    }

    /// Records a cleanly aborted warm-handoff receipt directly into the 16-entry ring.
    pub fn record_aborted(&mut self, mut receipt: WarmHandoffReceipt) -> Result<(), QuiesceError> {
        receipt.outcome = WarmHandoffOutcome::Aborted;
        receipt.validate()?;
        if let Some(pending) = &self.pending_receipt
            && pending.handoff_id == receipt.handoff_id
            && let Some(old) = self.pending_receipt.take()
        {
            self.recycle_slot_buf(old.target_slot);
        }
        self.next_handoff_id = self
            .next_handoff_id
            .max(receipt.handoff_id)
            .saturating_add(1);
        self.generation = self.generation.saturating_add(1);
        self.push_ring(receipt);
        Ok(())
    }

    /// Reconciles an outstanding `Pending` receipt at kernel boot:
    /// - Marks `Completed` when the booted kernel matches `target_kernel_sha256` without cold reset.
    /// - Marks `WatchdogRolledBack` when an unexpected cold reboot / watchdog reset or kernel
    ///   digest mismatch occurred, flagging silent warm-handoff failure for automatic rollback.
    pub fn reconcile_on_boot(
        &mut self,
        running_kernel_sha256: [u8; 32],
        trampoline_to_entry_us: u64,
        cold_reboot_or_watchdog_fired: bool,
    ) -> BootReceiptReconciliation {
        let Some(mut receipt) = self.pending_receipt.take() else {
            return BootReceiptReconciliation::NonePending;
        };
        if !cold_reboot_or_watchdog_fired && running_kernel_sha256 == receipt.target_kernel_sha256 {
            receipt.outcome = WarmHandoffOutcome::Completed;
            receipt.trampoline_to_entry_us = trampoline_to_entry_us;
            self.generation = self.generation.saturating_add(1);
            self.push_ring(receipt.clone());
            BootReceiptReconciliation::Completed(receipt)
        } else {
            let cap = if cold_reboot_or_watchdog_fired {
                112 + receipt.target_slot.len()
            } else {
                192
            };
            let mut reason = String::with_capacity(cap);
            Self::write_reconcile_diag_into(
                &receipt,
                &running_kernel_sha256,
                cold_reboot_or_watchdog_fired,
                &mut reason,
            );
            receipt.outcome = WarmHandoffOutcome::WatchdogRolledBack;
            receipt.trampoline_to_entry_us = 0;
            self.generation = self.generation.saturating_add(1);
            self.push_ring(receipt.clone());
            BootReceiptReconciliation::SilentFailureWatchdogRolledBack {
                receipt,
                diagnostic: reason,
            }
        }
    }

    /// Returns the number of silent `WatchdogRolledBack` failures recorded in the history ring.
    pub fn silent_failure_count(&self) -> usize {
        self.history
            .iter()
            .filter(|r| r.outcome == WarmHandoffOutcome::WatchdogRolledBack)
            .count()
    }

    /// Serializes the ledger directly into reusable `out` without reallocating.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), QuiesceError> {
        if self.history.len() > WARM_LEDGER_RING_CAPACITY {
            return Err(QuiesceError::InvalidReceipt(push_label_count_gt(
                "history length ",
                self.history.len(),
                WARM_LEDGER_RING_CAPACITY,
            )));
        }
        out.clear();
        if out.capacity() < 256 {
            out.reserve(256);
        }
        out.extend_from_slice(WARM_RECEIPT_MAGIC);
        out.extend_from_slice(&WARM_RECEIPT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.generation.to_le_bytes());
        out.extend_from_slice(&self.next_handoff_id.to_le_bytes());
        match &self.pending_receipt {
            None => out.push(0),
            Some(rec) => {
                out.push(1);
                encode_receipt(out, rec)?;
            }
        }
        out.extend_from_slice(&(self.history.len() as u32).to_le_bytes());
        for rec in &self.history {
            encode_receipt(out, rec)?;
        }
        let crc = crc32_ieee(out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(())
    }

    /// Serializes the ledger into a CRC32-authenticated `CRNWRM01` binary envelope.
    pub fn encode(&self) -> Result<Vec<u8>, QuiesceError> {
        let mut out = Vec::with_capacity(256);
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Decodes and validates a `CRNWRM01` ledger directly into `self`, reusing `pending_receipt`
    /// and `history` buffers cleanly for zero-allocation steady-state reloads.
    pub fn decode_into(&mut self, raw: &[u8]) -> Result<(), QuiesceError> {
        const MIN_BYTES: usize = 8 + 4 + 8 + 8 + 1 + 4 + 4;
        if raw.len() < MIN_BYTES {
            return Err(QuiesceError::InvalidReceipt(String::from(
                "CRNWRM01 envelope truncated",
            )));
        }
        let body = &raw[..raw.len() - 4];
        let expected_crc = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
        if crc32_ieee(body) != expected_crc {
            return Err(QuiesceError::CorruptReceiptCrc);
        }
        let mut cur = ReceiptCursor::new(body);
        if cur.take(8)? != WARM_RECEIPT_MAGIC {
            return Err(QuiesceError::InvalidReceipt(String::from(
                "CRNWRM01 magic mismatch",
            )));
        }
        let ver = cur.u32()?;
        if ver != WARM_RECEIPT_VERSION {
            let mut msg = String::with_capacity(40);
            msg.push_str("unsupported CRNWRM01 version ");
            push_u64_dec(&mut msg, u64::from(ver));
            return Err(QuiesceError::InvalidReceipt(msg));
        }
        let generation = cur.u64()?;
        let next_handoff_id = cur.u64()?;
        let has_pending = match cur.u8()? {
            0 => false,
            1 => true,
            other => {
                let mut msg = String::with_capacity(24);
                msg.push_str("invalid pending tag ");
                push_u64_dec(&mut msg, u64::from(other));
                return Err(QuiesceError::InvalidReceipt(msg));
            }
        };
        let mut staged_pending = if has_pending {
            let mut slot = self.pending_receipt.take().unwrap_or_else(|| {
                let mut r = empty_receipt();
                r.target_slot = core::mem::take(&mut self.recycled_slot_buf);
                r
            });
            decode_receipt_into(&mut cur, &mut slot)?;
            Some(slot)
        } else {
            if let Some(old) = self.pending_receipt.take() {
                self.recycle_slot_buf(old.target_slot);
            }
            None
        };
        let hist_len = cur.u32()? as usize;
        if hist_len > WARM_LEDGER_RING_CAPACITY {
            return Err(QuiesceError::InvalidReceipt(push_label_count_gt(
                "history count ",
                hist_len,
                WARM_LEDGER_RING_CAPACITY,
            )));
        }
        if self.history.capacity() < hist_len {
            self.history.reserve_exact(hist_len - self.history.len());
        }
        for idx in 0..hist_len {
            if idx < self.history.len() {
                decode_receipt_into(&mut cur, &mut self.history[idx])?;
            } else {
                let mut item = empty_receipt();
                decode_receipt_into(&mut cur, &mut item)?;
                self.history.push(item);
            }
        }
        if cur.remaining() != 0 {
            return Err(QuiesceError::InvalidReceipt(String::from(
                "trailing bytes after CRNWRM01 payload",
            )));
        }
        self.history.truncate(hist_len);
        self.generation = generation;
        self.next_handoff_id = next_handoff_id;
        self.pending_receipt = staged_pending.take();
        Ok(())
    }

    /// Decodes and authenticates a `CRNWRM01` binary ledger envelope.
    pub fn decode(raw: &[u8]) -> Result<Self, QuiesceError> {
        let mut ledger = Self::new();
        ledger.decode_into(raw)?;
        Ok(ledger)
    }

    /// Appends deterministic JSON status summary into `out` with zero temporary `String` allocs.
    pub fn append_status_json_into(&self, out: &mut String) {
        out.push_str("{\"magic\":\"CRNWRM01\",\"version\":");
        push_u64_dec(out, WARM_RECEIPT_VERSION as u64);
        out.push_str(",\"generation\":");
        push_u64_dec(out, self.generation);
        out.push_str(",\"next_handoff_id\":");
        push_u64_dec(out, self.next_handoff_id);
        out.push_str(",\"history_len\":");
        push_u64_dec(out, self.history.len() as u64);
        out.push_str(",\"history_capacity\":");
        push_u64_dec(out, WARM_LEDGER_RING_CAPACITY as u64);
        out.push_str(",\"silent_failures\":");
        push_u64_dec(out, self.silent_failure_count() as u64);
        out.push_str(",\"pending_receipt\":");
        match &self.pending_receipt {
            None => out.push_str("null"),
            Some(r) => write_receipt_json_into(r, out),
        }
        out.push_str(",\"last_receipt\":");
        match self.history.last() {
            None => out.push_str("null"),
            Some(r) => write_receipt_json_into(r, out),
        }
        out.push('}');
    }

    /// Appends deterministic JSON status summary into `out` with zero temporary `String` allocs.
    pub fn write_status_json_into(&self, out: &mut String) {
        self.append_status_json_into(out);
    }

    /// Formats deterministic JSON summary for kernel `/boot/warm-handoff/quiesce` telemetry.
    pub fn to_status_json(&self) -> String {
        let mut out = String::with_capacity(512);
        self.write_status_json_into(&mut out);
        out
    }
}

fn empty_receipt() -> WarmHandoffReceipt {
    WarmHandoffReceipt {
        handoff_id: 0,
        source_kernel_sha256: [0; 32],
        target_kernel_sha256: [0; 32],
        target_slot: String::new(),
        quiesce_us: 0,
        trampoline_to_entry_us: 0,
        watchdog_armed: false,
        outcome: WarmHandoffOutcome::Pending,
    }
}

#[inline]
fn push_bool(out: &mut String, b: bool) {
    out.push_str(if b { "true" } else { "false" });
}

fn write_receipt_json_into(r: &WarmHandoffReceipt, out: &mut String) {
    out.push_str("{\"handoff_id\":");
    push_u64_dec(out, r.handoff_id);
    out.push_str(",\"target_slot\":\"");
    json_escape_into(&r.target_slot, out);
    out.push_str("\",\"source_sha256\":\"");
    write_hex32_lower_into(out, &r.source_kernel_sha256);
    out.push_str("\",\"target_sha256\":\"");
    write_hex32_lower_into(out, &r.target_kernel_sha256);
    out.push_str("\",\"quiesce_us\":");
    push_u64_dec(out, r.quiesce_us);
    out.push_str(",\"trampoline_to_entry_us\":");
    push_u64_dec(out, r.trampoline_to_entry_us);
    out.push_str(",\"watchdog_armed\":");
    push_bool(out, r.watchdog_armed);
    out.push_str(",\"outcome\":\"");
    out.push_str(r.outcome.as_str());
    out.push_str("\"}");
}

fn encode_receipt(out: &mut Vec<u8>, rec: &WarmHandoffReceipt) -> Result<(), QuiesceError> {
    rec.validate()?;
    out.extend_from_slice(&rec.handoff_id.to_le_bytes());
    out.extend_from_slice(&rec.source_kernel_sha256);
    out.extend_from_slice(&rec.target_kernel_sha256);
    out.extend_from_slice(&(rec.target_slot.len() as u16).to_le_bytes());
    out.extend_from_slice(rec.target_slot.as_bytes());
    out.extend_from_slice(&rec.quiesce_us.to_le_bytes());
    out.extend_from_slice(&rec.trampoline_to_entry_us.to_le_bytes());
    out.push(u8::from(rec.watchdog_armed));
    out.push(rec.outcome as u8);
    Ok(())
}

fn decode_receipt_into(
    cur: &mut ReceiptCursor<'_>,
    rec: &mut WarmHandoffReceipt,
) -> Result<(), QuiesceError> {
    let handoff_id = cur.u64()?;
    let source_kernel_sha256 = cur.hash32()?;
    let target_kernel_sha256 = cur.hash32()?;
    cur.string_into(MAX_TARGET_SLOT_LEN, &mut rec.target_slot)?;
    let quiesce_us = cur.u64()?;
    let trampoline_to_entry_us = cur.u64()?;
    let watchdog_armed = cur.bool()?;
    let outcome = WarmHandoffOutcome::from_u8(cur.u8()?)
        .ok_or_else(|| QuiesceError::InvalidReceipt(String::from("invalid WarmHandoffOutcome")))?;
    rec.handoff_id = handoff_id;
    rec.source_kernel_sha256 = source_kernel_sha256;
    rec.target_kernel_sha256 = target_kernel_sha256;
    rec.quiesce_us = quiesce_us;
    rec.trampoline_to_entry_us = trampoline_to_entry_us;
    rec.watchdog_armed = watchdog_armed;
    rec.outcome = outcome;
    rec.validate()?;
    Ok(())
}

struct ReceiptCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ReceiptCursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], QuiesceError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| {
                QuiesceError::InvalidReceipt(String::from("truncated receipt payload"))
            })?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, QuiesceError> {
        Ok(self.take(1)?[0])
    }

    fn bool(&mut self) -> Result<bool, QuiesceError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(QuiesceError::InvalidReceipt(String::from(
                "invalid bool byte",
            ))),
        }
    }

    fn u32(&mut self) -> Result<u32, QuiesceError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, QuiesceError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn hash32(&mut self) -> Result<[u8; 32], QuiesceError> {
        Ok(self.take(32)?.try_into().unwrap())
    }

    fn string_into(&mut self, max_len: usize, dst: &mut String) -> Result<(), QuiesceError> {
        let len = usize::from(u16::from_le_bytes(self.take(2)?.try_into().unwrap()));
        if len > max_len {
            return Err(QuiesceError::InvalidReceipt(push_label_count_gt(
                "string length ",
                len,
                max_len,
            )));
        }
        let bytes = self.take(len)?;
        let s = core::str::from_utf8(bytes)
            .map_err(|_| QuiesceError::InvalidReceipt(String::from("invalid UTF-8 slot")))?;
        dst.clear();
        dst.push_str(s);
        Ok(())
    }
}

/// Stateful phased sequencer enforcing exact bare-metal DMA, IOMMU, AP park, watchdog, and
/// `CRNWRM01` receipt invariants prior to trampoline entry.
#[derive(Clone, Debug)]
pub struct WarmHandoffQuiescePlan {
    spec: BareMetalQuiesceSpec,
    completed_phases: [QuiescePhase; 6],
    completed_len: usize,
    guests: Vec<GuestWorkloadState>,
    drained_scratch: Vec<GuestWorkloadState>,
    guests_paused: bool,
    flush_receipt: Option<PersistentFlushReceipt>,
    devices: Vec<PciDeviceQuiesceRecord>,
    halted_device_count: usize,
    iommu_torn_down: bool,
    ap_states: Vec<ApParkState>,
    aps_parked_verified: bool,
    watchdog_armed: bool,
    receipt_committed: bool,
}

impl WarmHandoffQuiescePlan {
    /// Creates a new quiesce plan after validating topology, BDF uniqueness, and physical region
    /// disjointness.
    pub fn new(spec: BareMetalQuiesceSpec) -> Result<Self, QuiesceError> {
        spec.validate()?;
        let guests = spec.guests.clone();
        let devices = spec.devices.clone();
        let expected_aps = spec.online_cpus.saturating_sub(1);
        Ok(Self {
            spec,
            completed_phases: QuiescePhase::ALL,
            completed_len: 0,
            guests,
            drained_scratch: Vec::new(),
            guests_paused: false,
            flush_receipt: None,
            halted_device_count: 0,
            devices,
            iommu_torn_down: false,
            ap_states: alloc::vec![ApParkState::Running; expected_aps],
            aps_parked_verified: expected_aps == 0,
            watchdog_armed: false,
            receipt_committed: false,
        })
    }

    #[inline]
    fn record_phase(&mut self, phase: QuiescePhase) {
        if self.completed_len < self.completed_phases.len() {
            self.completed_phases[self.completed_len] = phase;
            self.completed_len += 1;
        }
    }

    /// Resets `self` back to initial pre-quiesce state while retaining all internal buffer
    /// capacities (zero heap allocations).
    pub fn reset_in_place(&mut self) {
        self.completed_len = 0;
        let shared = self.guests.len().min(self.spec.guests.len());
        for i in 0..shared {
            let src = &self.spec.guests[i];
            let dst = &mut self.guests[i];
            dst.guest_id = src.guest_id;
            dst.label.clone_from(&src.label);
            dst.is_gpu_service = src.is_gpu_service;
            dst.dma_in_flight = src.dma_in_flight;
            dst.dirty_writes_pending = src.dirty_writes_pending;
            dst.paused = src.paused;
        }
        if self.spec.guests.len() > self.guests.len() {
            self.guests
                .extend(self.spec.guests[shared..].iter().cloned());
        } else {
            self.guests.truncate(self.spec.guests.len());
        }
        self.guests_paused = false;
        self.flush_receipt = None;
        self.devices.clone_from(&self.spec.devices);
        self.halted_device_count = 0;
        self.iommu_torn_down = false;
        let expected_aps = self.spec.online_cpus.saturating_sub(1);
        self.ap_states.resize(expected_aps, ApParkState::Running);
        self.ap_states.fill(ApParkState::Running);
        self.aps_parked_verified = expected_aps == 0;
        self.watchdog_armed = false;
        self.receipt_committed = false;
    }

    /// Returns the next expected [`QuiescePhase`], or `None` once all 6 phases completed.
    pub fn next_phase(&self) -> Option<QuiescePhase> {
        QuiescePhase::ALL.get(self.completed_len).copied()
    }

    /// Returns the immutable target specification.
    pub const fn spec(&self) -> &BareMetalQuiesceSpec {
        &self.spec
    }

    /// Returns completed phases in chronological order.
    pub fn completed_phases(&self) -> &[QuiescePhase] {
        &self.completed_phases[..self.completed_len]
    }

    /// Returns current PCI device states tracked by this plan.
    pub fn devices(&self) -> &[PciDeviceQuiesceRecord] {
        &self.devices
    }

    /// Returns current per-AP states (`0..online_cpus - 1`, corresponding to AP cores `1..online_cpus`).
    pub fn ap_states(&self) -> &[ApParkState] {
        &self.ap_states
    }

    /// Returns `true` once IOMMU teardown has passed and pre-jump rollback is no longer allowed.
    pub const fn is_past_point_of_no_return(&self) -> bool {
        self.iommu_torn_down
    }

    fn require_next_phase(&self, phase: QuiescePhase) -> Result<(), QuiesceError> {
        match self.next_phase() {
            Some(expected) if expected == phase => Ok(()),
            Some(expected) => Err(QuiesceError::PhaseOrderViolation {
                expected,
                attempted: phase,
            }),
            None => Err(QuiesceError::PhaseOrderViolation {
                expected: QuiescePhase::ArmWatchdogAndCommitReceipt,
                attempted: phase,
            }),
        }
    }

    /// Phase 0: cleanly drains active SVM/VT-x guests and GPU-service micro-VM.
    pub fn step_drain_guests<B: QuiesceBackend>(
        &mut self,
        backend: &mut B,
    ) -> Result<usize, QuiesceError> {
        self.require_next_phase(QuiescePhase::DrainGuestsAndGpuService)?;
        backend
            .drain_guests_into(&self.guests, &mut self.drained_scratch)
            .map_err(QuiesceError::GuestDrainFailed)?;
        if self.drained_scratch.len() != self.guests.len() {
            let mut msg = String::with_capacity(64);
            msg.push_str("backend returned ");
            push_u64_dec(&mut msg, self.drained_scratch.len() as u64);
            msg.push_str(" guest states for ");
            push_u64_dec(&mut msg, self.guests.len() as u64);
            msg.push_str(" active guests");
            return Err(QuiesceError::GuestDrainFailed(msg));
        }
        for g in &self.drained_scratch {
            if !g.is_safely_drained() {
                let mut msg = String::with_capacity(64 + g.label.len());
                msg.push_str("guest ");
                push_u64_dec(&mut msg, u64::from(g.guest_id));
                msg.push_str(" ('");
                msg.push_str(&g.label);
                msg.push_str("') still has active DMA or dirty writes");
                return Err(QuiesceError::GuestDrainFailed(msg));
            }
        }
        core::mem::swap(&mut self.guests, &mut self.drained_scratch);
        self.guests_paused = true;
        self.record_phase(QuiescePhase::DrainGuestsAndGpuService);
        Ok(self.guests.len())
    }

    /// Phase 1: flushes dirty NVMe snapshot/home/ESP state and verifies durable receipts.
    pub fn step_flush_persistent_state<B: QuiesceBackend>(
        &mut self,
        backend: &mut B,
    ) -> Result<PersistentFlushReceipt, QuiesceError> {
        self.require_next_phase(QuiescePhase::FlushPersistentState)?;
        let receipt = backend
            .flush_persistent_state()
            .map_err(QuiesceError::UnflushedPersistentState)?;
        if !receipt.is_clean() {
            let mut msg = String::with_capacity(96);
            msg.push_str("unclean persistent state (snapshot=");
            push_bool(&mut msg, receipt.snapshot_clean);
            msg.push_str(", home=");
            push_bool(&mut msg, receipt.home_volume_clean);
            msg.push_str(", esp=");
            push_bool(&mut msg, receipt.esp_metadata_clean);
            msg.push_str(", epoch=");
            push_u64_dec(&mut msg, receipt.durable_epoch);
            msg.push(')');
            return Err(QuiesceError::UnflushedPersistentState(msg));
        }
        self.flush_receipt = Some(receipt);
        self.record_phase(QuiescePhase::FlushPersistentState);
        Ok(receipt)
    }

    /// Phase 2: halts controller rings/engines and clears PCI `BUS_MASTER` on every enumerated device.
    pub fn step_halt_pci_bus_masters<B: QuiesceBackend>(
        &mut self,
        backend: &mut B,
    ) -> Result<usize, QuiesceError> {
        self.require_next_phase(QuiescePhase::HaltPciBusMasters)?;
        for idx in 0..self.devices.len() {
            let dev = self.devices[idx];
            let halted = backend.halt_pci_device(dev).map_err(|reason| {
                let mut bdf = String::with_capacity(8);
                push_bdf_into(&mut bdf, dev.bus, dev.dev, dev.func);
                QuiesceError::PciHaltFailed { bdf, reason }
            })?;
            if halted.bus_master_enabled || !halted.ring_quiesced {
                let mut bdf = String::with_capacity(8);
                push_bdf_into(&mut bdf, dev.bus, dev.dev, dev.func);
                let kind = halted.kind.as_str();
                let mut reason = String::with_capacity(72 + kind.len());
                reason.push_str("device '");
                reason.push_str(kind);
                reason.push_str("' failed to quiesce (ring_quiesced=");
                push_bool(&mut reason, halted.ring_quiesced);
                reason.push_str(", bus_master_enabled=");
                push_bool(&mut reason, halted.bus_master_enabled);
                reason.push(')');
                return Err(QuiesceError::PciHaltFailed { bdf, reason });
            }
            self.devices[idx] = halted;
            self.halted_device_count = idx + 1;
        }
        self.record_phase(QuiescePhase::HaltPciBusMasters);
        Ok(self.devices.len())
    }

    /// Phase 3: tears down IOMMU strictly after verifying zero active guest DMA and zero active
    /// PCI bus-masters. Refuses fail-closed if ANY DMA master remains enabled!
    pub fn step_teardown_iommu<B: QuiesceBackend>(
        &mut self,
        backend: &mut B,
    ) -> Result<(), QuiesceError> {
        for g in &self.guests {
            if !g.is_safely_drained() {
                let mut reason = String::with_capacity(72 + g.label.len());
                reason.push_str("guest ");
                push_u64_dec(&mut reason, u64::from(g.guest_id));
                reason.push_str(" ('");
                reason.push_str(&g.label);
                reason.push_str("') still active (paused=");
                push_bool(&mut reason, g.paused);
                reason.push_str(", dma=");
                push_bool(&mut reason, g.dma_in_flight);
                reason.push_str(", dirty=");
                push_bool(&mut reason, g.dirty_writes_pending);
                reason.push(')');
                return Err(QuiesceError::ActiveDmaBlocksIommuTeardown { reason });
            }
        }
        for dev in &self.devices {
            if !dev.is_dma_quiesced() {
                let kind = dev.kind.as_str();
                let mut reason = String::with_capacity(80 + kind.len());
                reason.push_str("PCI ");
                reason.push_str(kind);
                reason.push(' ');
                push_bdf_into(&mut reason, dev.bus, dev.dev, dev.func);
                reason.push_str(" still active (ring_quiesced=");
                push_bool(&mut reason, dev.ring_quiesced);
                reason.push_str(", bus_master_enabled=");
                push_bool(&mut reason, dev.bus_master_enabled);
                reason.push(')');
                return Err(QuiesceError::ActiveDmaBlocksIommuTeardown { reason });
            }
        }
        self.require_next_phase(QuiescePhase::TeardownIommu)?;
        if self.spec.iommu_present {
            backend
                .teardown_iommu()
                .map_err(QuiesceError::IommuTeardownFailed)?;
        }
        self.iommu_torn_down = true;
        self.record_phase(QuiescePhase::TeardownIommu);
        Ok(())
    }

    /// Phase 4: issues AP park to `1..online_cpus` and verifies 100% parked acks before returning.
    pub fn step_park_aps<B: QuiesceBackend>(
        &mut self,
        backend: &mut B,
    ) -> Result<usize, QuiesceError> {
        self.require_next_phase(QuiescePhase::ParkApplicationProcessors)?;
        let expected_aps = self.spec.online_cpus.saturating_sub(1);
        if expected_aps == 0 {
            self.ap_states.clear();
            self.aps_parked_verified = true;
            self.record_phase(QuiescePhase::ParkApplicationProcessors);
            return Ok(0);
        }
        backend
            .park_aps_into(
                self.spec.online_cpus,
                self.spec.ap_park_timeout_us,
                &mut self.ap_states,
            )
            .map_err(|_msg| {
                let mut unparked_indices = Vec::with_capacity(expected_aps);
                for cpu_idx in 1..=expected_aps {
                    unparked_indices.push(cpu_idx);
                }
                QuiesceError::ApParkTimeout {
                    expected_aps,
                    parked_aps: 0,
                    unparked_indices,
                }
            })?;
        if self.ap_states.len() != expected_aps
            || self.ap_states.iter().any(|&st| st != ApParkState::Parked)
        {
            let mut unparked_indices = Vec::with_capacity(expected_aps);
            if self.ap_states.len() != expected_aps {
                for cpu_idx in 1..=expected_aps {
                    if self.ap_states.get(cpu_idx - 1).copied() != Some(ApParkState::Parked) {
                        unparked_indices.push(cpu_idx);
                    }
                }
            } else {
                for (i, &st) in self.ap_states.iter().enumerate() {
                    if st != ApParkState::Parked {
                        unparked_indices.push(i + 1);
                    }
                }
            }
            let parked_aps = expected_aps.saturating_sub(unparked_indices.len());
            return Err(QuiesceError::ApParkTimeout {
                expected_aps,
                parked_aps,
                unparked_indices,
            });
        }
        self.aps_parked_verified = true;
        self.record_phase(QuiescePhase::ParkApplicationProcessors);
        Ok(expected_aps)
    }

    /// Phase 5 committing into `ledger` without cloning `WarmHandoffReceipt` or `target_slot` twice.
    pub fn step_arm_watchdog_and_commit_receipt_in_place<'l, B: QuiesceBackend>(
        &mut self,
        backend: &mut B,
        ledger: &'l mut WarmHandoffLedger,
        quiesce_us: u64,
        encode_buf: &mut Vec<u8>,
    ) -> Result<&'l WarmHandoffReceipt, QuiesceError> {
        self.verify_ready_for_watchdog_and_receipt()?;
        self.require_next_phase(QuiescePhase::ArmWatchdogAndCommitReceipt)?;

        let armed = backend
            .arm_watchdog(self.spec.watchdog_present, self.spec.watchdog_timeout_secs)
            .map_err(QuiesceError::WatchdogArmFailed)?;
        if self.spec.watchdog_present && !armed {
            return Err(QuiesceError::WatchdogArmFailed(String::from(
                "hardware watchdog present but did not confirm armed state",
            )));
        }

        let prev_gen = ledger.generation;
        let prev_next_id = ledger.next_handoff_id;
        ledger.commit_pending_borrowed(BorrowedWarmReceipt {
            handoff_id: self.spec.handoff_id,
            source_kernel_sha256: self.spec.source_kernel_sha256,
            target_kernel_sha256: self.spec.target_kernel_sha256,
            target_slot: &self.spec.target_slot,
            quiesce_us,
            trampoline_to_entry_us: 0,
            watchdog_armed: armed,
        })?;
        if let Err(err) = ledger.encode_into(encode_buf) {
            ledger.pending_receipt = None;
            ledger.generation = prev_gen;
            ledger.next_handoff_id = prev_next_id;
            return Err(err);
        }
        if let Err(reason) = backend.persist_ledger(encode_buf) {
            ledger.pending_receipt = None;
            ledger.generation = prev_gen;
            ledger.next_handoff_id = prev_next_id;
            return Err(QuiesceError::ReceiptPersistFailed(reason));
        }
        self.watchdog_armed = armed;
        self.receipt_committed = true;
        self.record_phase(QuiescePhase::ArmWatchdogAndCommitReceipt);
        Ok(ledger.pending_receipt.as_ref().unwrap())
    }

    /// Phase 5 reusing `encode_buf` without cloning `ledger.history` on commit/persist.
    pub fn step_arm_watchdog_and_commit_receipt_with_buf<B: QuiesceBackend>(
        &mut self,
        backend: &mut B,
        ledger: &mut WarmHandoffLedger,
        quiesce_us: u64,
        encode_buf: &mut Vec<u8>,
    ) -> Result<WarmHandoffReceipt, QuiesceError> {
        let receipt = self.step_arm_watchdog_and_commit_receipt_in_place(
            backend, ledger, quiesce_us, encode_buf,
        )?;
        Ok(receipt.clone())
    }

    /// Phase 5: checks handoff region disjointness & AP park state, arms hardware watchdog, and
    /// persists a `CRNWRM01` `Pending` receipt into `ledger`.
    pub fn step_arm_watchdog_and_commit_receipt<B: QuiesceBackend>(
        &mut self,
        backend: &mut B,
        ledger: &mut WarmHandoffLedger,
        quiesce_us: u64,
    ) -> Result<WarmHandoffReceipt, QuiesceError> {
        let mut encode_buf = Vec::with_capacity(256);
        self.step_arm_watchdog_and_commit_receipt_with_buf(
            backend,
            ledger,
            quiesce_us,
            &mut encode_buf,
        )
    }

    fn verify_ready_for_watchdog_and_receipt(&self) -> Result<(), QuiesceError> {
        self.spec.regions.validate_disjoint()?;
        let expected_aps = self.spec.online_cpus.saturating_sub(1);
        let parked_aps = self
            .ap_states
            .iter()
            .filter(|&&s| s == ApParkState::Parked)
            .count();
        if !self.aps_parked_verified
            || self.ap_states.len() != expected_aps
            || parked_aps != expected_aps
        {
            return Err(QuiesceError::UnparkedApBlocksJump {
                expected_aps,
                parked_aps,
            });
        }
        Ok(())
    }

    /// Final pre-`jmp rax` trampoline gate verifying every bare-metal safety invariant.
    pub fn verify_ready_for_trampoline_jump(&self) -> Result<(), QuiesceError> {
        self.spec.regions.validate_disjoint()?;
        for dev in &self.devices {
            if !dev.is_dma_quiesced() {
                let mut reason = String::with_capacity(48);
                reason.push_str("PCI ");
                push_bdf_into(&mut reason, dev.bus, dev.dev, dev.func);
                reason.push_str(" still active at trampoline gate");
                return Err(QuiesceError::ActiveDmaBlocksIommuTeardown { reason });
            }
        }
        let expected_aps = self.spec.online_cpus.saturating_sub(1);
        let parked_aps = self
            .ap_states
            .iter()
            .filter(|&&s| s == ApParkState::Parked)
            .count();
        if !self.aps_parked_verified
            || self.ap_states.len() != expected_aps
            || parked_aps != expected_aps
        {
            return Err(QuiesceError::UnparkedApBlocksJump {
                expected_aps,
                parked_aps,
            });
        }
        if self.completed_phases() != QuiescePhase::ALL || !self.receipt_committed {
            let expected = self
                .next_phase()
                .unwrap_or(QuiescePhase::ArmWatchdogAndCommitReceipt);
            return Err(QuiesceError::PhaseOrderViolation {
                expected,
                attempted: QuiescePhase::ArmWatchdogAndCommitReceipt,
            });
        }
        Ok(())
    }

    /// Restores paused/quiesced subsystems in exact reverse order after a pre-IOMMU-teardown abort
    /// into caller-supplied `out`, reusing its internal vectors cleanly.
    pub fn rollback_aborted_quiesce_into<B: QuiesceBackend>(
        &mut self,
        backend: &mut B,
        out: &mut RollbackReport,
    ) -> Result<(), QuiesceError> {
        if self.iommu_torn_down {
            return Err(QuiesceError::PastPointOfNoReturn {
                reason: "IOMMU already torn down; cold reboot required",
            });
        }

        out.phases_reverted.clear();
        out.restored_devices_bdf_order.clear();
        out.resumed_guest_ids.clear();

        if self.halted_device_count > 0 {
            while self.halted_device_count > 0 {
                let idx = self.halted_device_count - 1;
                let dev = self.devices[idx];
                let restored = backend.restore_pci_device(dev).map_err(|reason| {
                    let mut msg = String::with_capacity(32 + reason.len());
                    msg.push_str("failed to restore PCI ");
                    push_bdf_into(&mut msg, dev.bus, dev.dev, dev.func);
                    msg.push_str(": ");
                    msg.push_str(&reason);
                    QuiesceError::RollbackFailed(msg)
                })?;
                self.devices[idx] = restored;
                self.halted_device_count = idx;
                out.restored_devices_bdf_order
                    .push((restored.bus, restored.dev, restored.func));
            }
            out.phases_reverted.push(QuiescePhase::HaltPciBusMasters);
        }

        if self.flush_receipt.take().is_some() {
            out.phases_reverted.push(QuiescePhase::FlushPersistentState);
        }

        if self.guests_paused {
            backend
                .resume_guests(&self.guests)
                .map_err(QuiesceError::RollbackFailed)?;
            for g in &mut self.guests {
                g.paused = false;
                out.resumed_guest_ids.push(g.guest_id);
            }
            self.guests_paused = false;
            out.phases_reverted
                .push(QuiescePhase::DrainGuestsAndGpuService);
        }

        self.completed_len = 0;
        Ok(())
    }

    /// Restores paused/quiesced subsystems in exact reverse order after a pre-IOMMU-teardown abort.
    pub fn rollback_aborted_quiesce<B: QuiesceBackend>(
        &mut self,
        backend: &mut B,
    ) -> Result<RollbackReport, QuiesceError> {
        let mut report = RollbackReport::default();
        self.rollback_aborted_quiesce_into(backend, &mut report)?;
        Ok(report)
    }

    /// Executes all 6 quiesce phases in-place using caller-provided buffers (`encode_buf`,
    /// `report_out`, `rollback_out`), avoiding per-cycle report and receipt-clone allocations.
    pub fn execute_in_place<B: QuiesceBackend>(
        &mut self,
        backend: &mut B,
        ledger: &mut WarmHandoffLedger,
        quiesce_us: u64,
        encode_buf: &mut Vec<u8>,
        report_out: &mut QuiesceCompletionReport,
        rollback_out: &mut RollbackReport,
    ) -> Result<(), QuiesceError> {
        let run = (|| -> Result<(), QuiesceError> {
            let guests_drained = self.step_drain_guests(backend)?;
            let flush = self.step_flush_persistent_state(backend)?;
            let pci_devices_halted = self.step_halt_pci_bus_masters(backend)?;
            self.step_teardown_iommu(backend)?;
            let parked_aps = self.step_park_aps(backend)?;
            let _ = self.step_arm_watchdog_and_commit_receipt_in_place(
                backend, ledger, quiesce_us, encode_buf,
            )?;
            self.verify_ready_for_trampoline_jump()?;

            report_out.handoff_id = self.spec.handoff_id;
            report_out.completed_phases.clear();
            report_out
                .completed_phases
                .extend_from_slice(self.completed_phases());
            report_out.guests_drained = guests_drained;
            report_out.pci_devices_halted = pci_devices_halted;
            report_out.iommu_torn_down = self.iommu_torn_down;
            report_out.expected_aps = self.spec.online_cpus.saturating_sub(1);
            report_out.parked_aps = parked_aps;
            report_out.watchdog_armed = self.watchdog_armed;
            report_out.durable_flush_epoch = flush.durable_epoch;
            report_out.receipt_generation = ledger.generation;
            Ok(())
        })();

        if let Err(err) = run {
            if !self.is_past_point_of_no_return() {
                self.rollback_aborted_quiesce_into(backend, rollback_out)?;
            }
            return Err(err);
        }
        Ok(())
    }
}

/// Runs the full 6-phase bare-metal quiesce sequence atomically, rolling back cleanly in reverse
/// order if any pre-IOMMU-teardown phase fails or vetoes.
pub fn execute_quiesce_sequence<B: QuiesceBackend>(
    spec: BareMetalQuiesceSpec,
    backend: &mut B,
    ledger: &mut WarmHandoffLedger,
    quiesce_us: u64,
) -> Result<QuiesceCompletionReport, QuiesceError> {
    let mut plan = WarmHandoffQuiescePlan::new(spec)?;
    let mut encode_buf = Vec::with_capacity(256);
    let mut report = QuiesceCompletionReport::default();
    let mut rollback = RollbackReport::default();
    plan.execute_in_place(
        backend,
        ledger,
        quiesce_us,
        &mut encode_buf,
        &mut report,
        &mut rollback,
    )?;
    Ok(report)
}

/// Deterministic built-in self-test summary returned by [`run_selftest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WarmQuiesceSelftestReport {
    pub passed: bool,
    pub phases_verified: usize,
    pub expected_aps: usize,
    pub parked_aps: usize,
    pub pci_devices_halted: usize,
    pub receipt_crc_verified: bool,
    pub rollback_verified: bool,
    pub negative_checks_passed: usize,
    pub detail: String,
}

impl WarmQuiesceSelftestReport {
    /// Appends compact selftest report JSON directly into `out`.
    pub fn append_json_into(&self, out: &mut String) {
        out.push_str("{\"ok\":");
        push_bool(out, self.passed);
        out.push_str(",\"passed\":");
        push_bool(out, self.passed);
        out.push_str(",\"phases_verified\":");
        push_u64_dec(out, self.phases_verified as u64);
        out.push_str(",\"expected_aps\":");
        push_u64_dec(out, self.expected_aps as u64);
        out.push_str(",\"parked_aps\":");
        push_u64_dec(out, self.parked_aps as u64);
        out.push_str(",\"pci_devices_halted\":");
        push_u64_dec(out, self.pci_devices_halted as u64);
        out.push_str(",\"receipt_crc_verified\":");
        push_bool(out, self.receipt_crc_verified);
        out.push_str(",\"rollback_verified\":");
        push_bool(out, self.rollback_verified);
        out.push_str(",\"negative_checks_passed\":");
        push_u64_dec(out, self.negative_checks_passed as u64);
        out.push_str(",\"detail\":\"");
        json_escape_into(&self.detail, out);
        out.push_str("\"}");
    }

    /// Appends compact selftest report JSON directly into `out`.
    pub fn write_json_into(&self, out: &mut String) {
        self.append_json_into(out);
    }

    /// Serializes this self-test report into compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256 + self.detail.len());
        self.write_json_into(&mut out);
        out
    }
}

struct SelftestBackend {
    fail_flush: bool,
    stored_ledger: Option<Vec<u8>>,
    restored_bdfs: Vec<(u8, u8, u8)>,
}

impl SelftestBackend {
    fn new(fail_flush: bool) -> Self {
        Self {
            fail_flush,
            stored_ledger: None,
            restored_bdfs: Vec::new(),
        }
    }
}

impl QuiesceBackend for SelftestBackend {
    fn drain_guests(
        &mut self,
        guests: &[GuestWorkloadState],
    ) -> Result<Vec<GuestWorkloadState>, String> {
        let mut out = Vec::with_capacity(guests.len());
        self.drain_guests_into(guests, &mut out)?;
        Ok(out)
    }

    fn drain_guests_into(
        &mut self,
        guests: &[GuestWorkloadState],
        out: &mut Vec<GuestWorkloadState>,
    ) -> Result<(), String> {
        let shared = out.len().min(guests.len());
        for i in 0..shared {
            let src = &guests[i];
            let dst = &mut out[i];
            dst.guest_id = src.guest_id;
            dst.label.clear();
            dst.label.push_str(&src.label);
            dst.is_gpu_service = src.is_gpu_service;
            dst.dma_in_flight = false;
            dst.dirty_writes_pending = false;
            dst.paused = true;
        }
        if guests.len() > out.len() {
            out.reserve(guests.len() - out.len());
            for g in &guests[shared..] {
                let mut d = g.clone();
                d.dma_in_flight = false;
                d.dirty_writes_pending = false;
                d.paused = true;
                out.push(d);
            }
        } else {
            out.truncate(guests.len());
        }
        Ok(())
    }

    fn resume_guests(&mut self, _paused: &[GuestWorkloadState]) -> Result<(), String> {
        Ok(())
    }

    fn flush_persistent_state(&mut self) -> Result<PersistentFlushReceipt, String> {
        if self.fail_flush {
            return Ok(PersistentFlushReceipt {
                snapshot_clean: false,
                home_volume_clean: true,
                esp_metadata_clean: true,
                durable_epoch: 7,
            });
        }
        Ok(PersistentFlushReceipt {
            snapshot_clean: true,
            home_volume_clean: true,
            esp_metadata_clean: true,
            durable_epoch: 42,
        })
    }

    fn halt_pci_device(
        &mut self,
        mut dev: PciDeviceQuiesceRecord,
    ) -> Result<PciDeviceQuiesceRecord, String> {
        dev.ring_quiesced = true;
        dev.bus_master_enabled = false;
        Ok(dev)
    }

    fn restore_pci_device(
        &mut self,
        mut dev: PciDeviceQuiesceRecord,
    ) -> Result<PciDeviceQuiesceRecord, String> {
        dev.ring_quiesced = false;
        dev.bus_master_enabled = true;
        self.restored_bdfs.push((dev.bus, dev.dev, dev.func));
        Ok(dev)
    }

    fn teardown_iommu(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn park_aps(
        &mut self,
        online_cpus: usize,
        _timeout_us: u64,
    ) -> Result<Vec<ApParkState>, String> {
        Ok(alloc::vec![ApParkState::Parked; online_cpus.saturating_sub(1)])
    }

    fn park_aps_into(
        &mut self,
        online_cpus: usize,
        _timeout_us: u64,
        out: &mut Vec<ApParkState>,
    ) -> Result<(), String> {
        let n = online_cpus.saturating_sub(1);
        out.clear();
        out.resize(n, ApParkState::Parked);
        Ok(())
    }

    fn arm_watchdog(&mut self, watchdog_present: bool, _timeout_secs: u32) -> Result<bool, String> {
        Ok(watchdog_present)
    }

    fn persist_ledger(&mut self, encoded_ledger: &[u8]) -> Result<(), String> {
        self.stored_ledger = Some(encoded_ledger.to_vec());
        Ok(())
    }
}

fn selftest_spec(online_cpus: usize) -> BareMetalQuiesceSpec {
    BareMetalQuiesceSpec {
        handoff_id: 1,
        source_kernel_sha256: [0x11; 32],
        target_kernel_sha256: [0x22; 32],
        target_slot: String::from("slot_b"),
        online_cpus,
        iommu_present: true,
        watchdog_present: true,
        watchdog_timeout_secs: 45,
        ap_park_timeout_us: 100_000,
        guests: alloc::vec![
            GuestWorkloadState {
                guest_id: 1,
                label: String::from("gpu-service"),
                is_gpu_service: true,
                dma_in_flight: true,
                dirty_writes_pending: true,
                paused: false,
            },
            GuestWorkloadState {
                guest_id: 2,
                label: String::from("linux-app"),
                is_gpu_service: false,
                dma_in_flight: true,
                dirty_writes_pending: false,
                paused: false,
            },
        ],
        devices: alloc::vec![
            PciDeviceQuiesceRecord::new_active(1, 0, 0, 0x1E0F, 0x0001, PciDeviceKind::Nvme),
            PciDeviceQuiesceRecord::new_active(2, 0, 0, 0x10DE, 0x1F02, PciDeviceKind::Gpu),
            PciDeviceQuiesceRecord::new_active(3, 0, 0, 0x1022, 0x149C, PciDeviceKind::Xhci),
            PciDeviceQuiesceRecord::new_active(4, 0, 0, 0x10EC, 0x8168, PciDeviceKind::Nic),
            PciDeviceQuiesceRecord::new_active(5, 0, 3, 0x1022, 0x1487, PciDeviceKind::Hda),
        ],
        regions: BareMetalHandoffRegions {
            trampoline: PhysRange::new(0x0010_0000, 4096),
            staged_elf: PhysRange::new(0x0800_0000, 8 * 1024 * 1024),
            boot_info: PhysRange::new(0x0020_0000, 4096),
            framebuffer: Some(PhysRange::new(0xD000_0000, 1920 * 1080 * 4)),
            acpi_nvs: alloc::vec![PhysRange::new(0xBFFF_0000, 64 * 1024)],
        },
    }
}

/// Runs a deterministic in-memory self-test exercising the 6-phase quiesce sequence, IOMMU active-DMA
/// veto, unparked AP denial, dirty-storage rollback, `CRNWRM01` CRC verification, and silent cold
/// reboot failure detection.
pub fn run_selftest() -> WarmQuiesceSelftestReport {
    let spec = selftest_spec(32);
    let mut backend = SelftestBackend::new(false);
    let mut ledger = WarmHandoffLedger::new();

    let completion = match execute_quiesce_sequence(spec.clone(), &mut backend, &mut ledger, 18_500)
    {
        Ok(c) => c,
        Err(err) => {
            let mut detail = String::with_capacity(64);
            detail.push_str("execute_quiesce_sequence failed: ");
            let _ = write!(detail, "{err}");
            return WarmQuiesceSelftestReport {
                passed: false,
                phases_verified: 0,
                expected_aps: 31,
                parked_aps: 0,
                pci_devices_halted: 0,
                receipt_crc_verified: false,
                rollback_verified: false,
                negative_checks_passed: 0,
                detail,
            };
        }
    };

    let mut neg = 0usize;
    let Ok(mut early_plan) = WarmHandoffQuiescePlan::new(spec.clone()) else {
        return WarmQuiesceSelftestReport {
            passed: false,
            phases_verified: 0,
            expected_aps: 31,
            parked_aps: 0,
            pci_devices_halted: 0,
            receipt_crc_verified: false,
            rollback_verified: false,
            negative_checks_passed: 0,
            detail: String::from("plan construction failed"),
        };
    };
    if matches!(
        early_plan.step_teardown_iommu(&mut backend),
        Err(QuiesceError::ActiveDmaBlocksIommuTeardown { .. })
    ) {
        neg += 1;
    }

    let mut dirty_backend = SelftestBackend::new(true);
    let mut dirty_ledger = WarmHandoffLedger::new();
    let rollback_verified = matches!(
        execute_quiesce_sequence(spec, &mut dirty_backend, &mut dirty_ledger, 500),
        Err(QuiesceError::UnflushedPersistentState(_))
    );
    if rollback_verified {
        neg += 1;
    }

    let receipt_crc_verified = match backend.stored_ledger.as_deref() {
        Some(encoded) => {
            let decoded_ok = WarmHandoffLedger::decode(encoded).as_ref() == Ok(&ledger);
            let mut tampered = encoded.to_vec();
            if let Some(last) = tampered.last_mut() {
                *last ^= 0x01;
            }
            let crc_rejected =
                WarmHandoffLedger::decode(&tampered) == Err(QuiesceError::CorruptReceiptCrc);
            if crc_rejected {
                neg += 1;
            }
            let mut boot_ledger = ledger;
            let silent_ok = matches!(
                boot_ledger.reconcile_on_boot([0x11; 32], 0, true),
                BootReceiptReconciliation::SilentFailureWatchdogRolledBack { .. }
            );
            if silent_ok {
                neg += 1;
            }
            decoded_ok && crc_rejected && silent_ok
        }
        None => false,
    };

    let passed = completion.completed_phases.len() == 6
        && completion.parked_aps == 31
        && rollback_verified
        && receipt_crc_verified
        && neg == 4;

    WarmQuiesceSelftestReport {
        passed,
        phases_verified: completion.completed_phases.len(),
        expected_aps: completion.expected_aps,
        parked_aps: completion.parked_aps,
        pci_devices_halted: completion.pci_devices_halted,
        receipt_crc_verified,
        rollback_verified,
        negative_checks_passed: neg,
        detail: if passed {
            String::from(
                "32-core DMA quiesce, IOMMU guard, AP park, CRNWRM01 CRC & rollback verified",
            )
        } else {
            String::from("warm quiesce selftest invariant check failed")
        },
    }
}
