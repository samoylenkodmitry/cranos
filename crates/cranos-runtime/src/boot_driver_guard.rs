#![forbid(unsafe_code)]
//! Boot-critical driver safety envelope, static-vs-dynamic device classification, CRC32-authenticated
//! owner-authorized autonomous development policy (`CRNPOL01`), and cryptographic receipt-bound
//! admission evaluator (Track F Stage 4 Priority #7 & Section 7 Governance, #173, #2).
//!
//! Pure `no_std + alloc` with zero `unsafe`:
//! - Separates hot-pluggable Ring-3 peripheral drivers (`NonEssentialPeripheral`), IOMMU-confined
//!   accelerators and secondary storage (`ManagedAcceleratorsAndSecondaryStorage`), and Ring-0
//!   static boot-critical components (`BootCritical`).
//! - Rejects Ring-3 hot-unbinding or dynamic replacement of any `BootCritical` device fail-closed;
//!   boot-critical changes must go through the 3-generation transactional kernel pipeline
//!   (`Candidate -> Stable -> Recovery`) with an armed hardware watchdog (when present), intact
//!   immutable `Recovery` and `Stable` slots, verified cryptographic test receipts, and explicit
//!   owner authorization.
//! - Prevents autonomous policy self-escalation via keyed owner authorization tags and blocks all
//!   autonomous writes targeting immutable recovery media (`RecoveryKernel`, `FactorySeed`,
//!   `FirmwareRecoveryEsp`).

use alloc::{collections::VecDeque, string::String, vec, vec::Vec};
use core::fmt::{self, Write as _};

use sha2::{Digest, Sha256};

use crate::block_volume::crc32_ieee;

/// Boot-driver guard contract ABI version (`"CRBG"` v1.0).
pub const BOOT_DRIVER_GUARD_ABI_VERSION: u64 = 0x4352_4247_0001_0000;
/// Persistent policy ledger magic header (`"CRNPOL01"`).
pub const POLICY_LEDGER_MAGIC: [u8; 8] = *b"CRNPOL01";
/// Persistent policy ledger format version.
pub const POLICY_LEDGER_VERSION: u16 = 1;
/// Exact encoded byte length of a `CRNPOL01` ledger record (68-byte payload + 4-byte IEEE CRC32).
pub const POLICY_LEDGER_BYTES: usize = 72;
/// Default cap on concurrent driver or kernel trials.
pub const DEFAULT_MAX_CONCURRENT_TRIALS: u8 = 2;
/// Upper bound on concurrent driver or kernel trials configurable by the owner.
pub const MAX_ALLOWED_CONCURRENT_TRIALS: u8 = 8;
/// Minimum adversarial isolation probes required in verified receipts.
pub const DEFAULT_MIN_ADVERSARIAL_PROBES: u32 = 1_000;
/// Minimum fault/power-loss recovery cycles required for managed and boot-critical receipts.
pub const DEFAULT_MIN_FAULT_RECOVERY_CYCLES: u32 = 100;
/// Default maximum age in seconds accepted for a verified test receipt.
pub const DEFAULT_RECEIPT_MAX_AGE_SECS: u64 = 3_600;
/// Minimum configurable receipt validity window in seconds.
pub const MIN_RECEIPT_MAX_AGE_SECS: u64 = 60;
/// Maximum configurable receipt validity window in seconds.
pub const MAX_RECEIPT_MAX_AGE_SECS: u64 = 86_400;
/// Maximum allowed clock skew in seconds for future-dated receipts.
pub const MAX_RECEIPT_FUTURE_SKEW_SECS: u64 = 30;
/// Maximum append-only audit receipts retained in the in-memory hash chain buffer.
pub const MAX_AUDIT_RECEIPTS: usize = 256;
/// Maximum seen nonces retained for replay rejection.
pub const MAX_SEEN_NONCES: usize = 512;

const FLAG_REQUIRE_IOMMU_FOR_DMA: u16 = 1 << 0;
const FLAG_REQUIRE_HW_WATCHDOG: u16 = 1 << 1;
const FLAG_BLOCK_IMMUTABLE_RECOVERY_WRITES: u16 = 1 << 2;

const INTEL_VENDOR_ID: u16 = 0x8086;
const I6300ESB_WATCHDOG_DEVICE_ID: u16 = 0x25AB;

/// PCI Bus/Device/Function address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PciBdf {
    /// PCI bus number (`0..=255`).
    pub bus: u8,
    /// PCI device number (`0..32`).
    pub device: u8,
    /// PCI function number (`0..8`).
    pub function: u8,
}

impl PciBdf {
    /// Construct a validated PCI BDF address (`device < 32 && function < 8`).
    pub const fn new(bus: u8, device: u8, function: u8) -> Option<Self> {
        if device < 32 && function < 8 {
            Some(Self {
                bus,
                device,
                function,
            })
        } else {
            None
        }
    }

    /// Compact 16-bit PCI requester ID (`(bus << 8) | (device << 3) | function`).
    pub const fn requester_id(self) -> u16 {
        ((self.bus as u16) << 8)
            | (((self.device & 0x1F) as u16) << 3)
            | ((self.function & 0x07) as u16)
    }
}

/// Security governance tier governing static-vs-dynamic driver placement and policy thresholds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DriverCriticality {
    /// Hot-pluggable Ring-3 peripheral driver (USB HID, USB serial, secondary NIC, audio/UVC).
    NonEssentialPeripheral,
    /// Secondary NVMe/SATA or discrete GPU requiring IOMMU confinement and fault-recovery proof.
    ManagedAcceleratorsAndSecondaryStorage,
    /// Static Ring-0 boot-critical component requiring 3-generation kernel pipeline updates.
    BootCritical,
}

impl DriverCriticality {
    /// Stable lowercase identifier for audit logs and JSON APIs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NonEssentialPeripheral => "non_essential_peripheral",
            Self::ManagedAcceleratorsAndSecondaryStorage => {
                "managed_accelerators_and_secondary_storage"
            }
            Self::BootCritical => "boot_critical",
        }
    }

    const fn wire_code(self) -> u8 {
        match self {
            Self::NonEssentialPeripheral => 1,
            Self::ManagedAcceleratorsAndSecondaryStorage => 2,
            Self::BootCritical => 3,
        }
    }
}

/// Specific device family identified during PCI and platform classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BootDeviceKind {
    /// Boot disk, ESP, or recovery storage controller (Ring-0 static).
    BootStorageController,
    /// Hardware IOMMU unit (AMD-Vi IVRS / Intel VT-d DMAR, Ring-0 static).
    IommuUnit,
    /// Interrupt controller or platform timer (LAPIC / IOAPIC / PIC / RTC, Ring-0 static).
    InterruptController,
    /// Host bridge, PCIe fabric bridge, LPC/ISA bridge, or DRAM controller (Ring-0 static).
    HostBridgeOrDram,
    /// ACPI power-management controller or hardware watchdog (Ring-0 static).
    AcpiPmOrHardwareWatchdog,
    /// Discrete GPU or 3D/compute accelerator (managed Ring-3 with IOMMU).
    DiscreteGpu,
    /// Non-boot secondary NVMe/SATA/SCSI storage controller (managed Ring-3 with IOMMU).
    SecondaryStorageController,
    /// USB HID, serial, or peripheral function (non-essential Ring-3).
    UsbHostOrPeripheral,
    /// Non-boot secondary network adapter (non-essential Ring-3).
    SecondaryNetworkAdapter,
    /// Audio or UVC media peripheral (non-essential Ring-3).
    AudioOrMediaPeripheral,
    /// Unclassified device treated fail-closed as boot-critical.
    UnknownCritical,
}

impl BootDeviceKind {
    /// Stable lowercase identifier for telemetry and JSON responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BootStorageController => "boot_storage_controller",
            Self::IommuUnit => "iommu_unit",
            Self::InterruptController => "interrupt_controller",
            Self::HostBridgeOrDram => "host_bridge_or_dram",
            Self::AcpiPmOrHardwareWatchdog => "acpi_pm_or_hardware_watchdog",
            Self::DiscreteGpu => "discrete_gpu",
            Self::SecondaryStorageController => "secondary_storage_controller",
            Self::UsbHostOrPeripheral => "usb_host_or_peripheral",
            Self::SecondaryNetworkAdapter => "secondary_network_adapter",
            Self::AudioOrMediaPeripheral => "audio_or_media_peripheral",
            Self::UnknownCritical => "unknown_critical",
        }
    }
}

/// Platform-attested role attached to a discovered PCI or platform device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlatformDeviceRole {
    /// Classify purely from PCI class/subclass/prog-if and reserved BDF tables.
    General,
    /// Hosts the active OS root or boot volume.
    BootVolumeHost,
    /// Hosts the EFI System Partition or immutable recovery slot.
    EspOrRecoveryHost,
    /// Advertised by ACPI IVRS/DMAR as an IOMMU hardware unit.
    IommuHardware,
    /// Advertised or claimed as a platform hardware watchdog.
    HardwareWatchdog,
    /// Platform interrupt controller or ACPI power-management fabric.
    PlatformInterruptFabric,
    /// Verified non-boot secondary data storage controller.
    SecondaryDataStorage,
    /// Verified non-boot discrete GPU or compute accelerator.
    DiscreteAccelerator,
    /// Hot-pluggable USB or peripheral interface (never overrides boot-critical PCI classes/BDFs).
    HotPluggableUsbPeripheral,
}

/// Complete PCI and platform identity descriptor submitted for classification and admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PciDeviceDescriptor {
    /// PCI Bus/Device/Function address.
    pub bdf: PciBdf,
    /// PCI 16-bit vendor identifier.
    pub vendor_id: u16,
    /// PCI 16-bit device identifier.
    pub device_id: u16,
    /// PCI base class code.
    pub class_code: u8,
    /// PCI subclass code.
    pub subclass: u8,
    /// PCI programming interface byte.
    pub prog_if: u8,
    /// Whether the device can initiate bus-master DMA transactions.
    pub dma_capable: bool,
    /// Platform-supplied role hint (never allowed to downgrade a boot-critical BDF or class).
    pub platform_role: PlatformDeviceRole,
}

impl PciDeviceDescriptor {
    /// Canonical 64-bit device identifier binding BDF, vendor/device IDs, and class code.
    pub const fn canonical_device_id(&self) -> u64 {
        ((self.bdf.requester_id() as u64) << 48)
            | ((self.vendor_id as u64) << 32)
            | ((self.device_id as u64) << 16)
            | ((self.class_code as u64) << 8)
            | (self.subclass as u64)
    }
}

/// Resolved security classification and mandatory safety obligations for a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceClassification {
    /// Governance tier (`NonEssentialPeripheral`, `ManagedAcceleratorsAndSecondaryStorage`, or `BootCritical`).
    pub criticality: DriverCriticality,
    /// Resolved hardware family.
    pub kind: BootDeviceKind,
    /// Whether the device may be driven by an isolated hot-pluggable Ring-3 driver.
    pub allows_ring3_dynamic_driver: bool,
    /// Whether active hardware IOMMU isolation is mandatory before admitting a driver.
    pub requires_iommu: bool,
    /// Whether updates must pass through the 3-generation transactional kernel pipeline.
    pub requires_kernel_3gen_pipeline: bool,
    /// Whether fault/power-loss recovery cycles must be proven in the verified test receipt.
    pub requires_fault_recovery_receipt: bool,
}

const INLINE_CRITICAL_BDFS: usize = 8;
const ROLE_BOOT_STORAGE: u8 = 1 << 0;
const ROLE_IOMMU: u8 = 1 << 1;
const ROLE_WATCHDOG: u8 = 1 << 2;
const ROLE_INTERRUPT: u8 = 1 << 3;
const ZERO_BDF: PciBdf = PciBdf {
    bus: 0,
    device: 0,
    function: 0,
};

/// Registry of platform-reserved boot-critical PCI BDFs discovered during Ring-0 boot.
///
/// Membership in this registry unconditionally overrides any caller-claimed `PlatformDeviceRole`
/// or peripheral class code so a Ring-3 peripheral request can never hijack a boot-critical BDF.
#[derive(Clone, Debug, Eq)]
pub struct BootCriticalRegistry {
    inline: [(PciBdf, u8); INLINE_CRITICAL_BDFS],
    inline_len: usize,
    overflow: Vec<(PciBdf, u8)>,
}

impl Default for BootCriticalRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for BootCriticalRegistry {
    fn eq(&self, other: &Self) -> bool {
        if self.entry_count() != other.entry_count() {
            return false;
        }
        self.inline[..self.inline_len]
            .iter()
            .chain(self.overflow.iter())
            .all(|&(bdf, mask)| other.mask_for(bdf) == mask)
    }
}

impl BootCriticalRegistry {
    /// Create an empty boot-critical BDF registry.
    pub const fn new() -> Self {
        Self {
            inline: [(ZERO_BDF, 0); INLINE_CRITICAL_BDFS],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    fn entry_count(&self) -> usize {
        self.inline_len + self.overflow.len()
    }

    fn mask_for(&self, bdf: PciBdf) -> u8 {
        for &(entry_bdf, mask) in &self.inline[..self.inline_len] {
            if entry_bdf == bdf {
                return mask;
            }
        }
        for &(entry_bdf, mask) in &self.overflow {
            if entry_bdf == bdf {
                return mask;
            }
        }
        0
    }

    fn register_role(&mut self, bdf: PciBdf, role_bit: u8) {
        for (entry_bdf, mask) in &mut self.inline[..self.inline_len] {
            if *entry_bdf == bdf {
                *mask |= role_bit;
                return;
            }
        }
        for (entry_bdf, mask) in &mut self.overflow {
            if *entry_bdf == bdf {
                *mask |= role_bit;
                return;
            }
        }
        if self.inline_len < INLINE_CRITICAL_BDFS {
            self.inline[self.inline_len] = (bdf, role_bit);
            self.inline_len += 1;
        } else {
            self.overflow.push((bdf, role_bit));
        }
    }

    /// Record a PCI BDF that backs the boot disk, ESP, or recovery volume.
    pub fn register_boot_storage(&mut self, bdf: PciBdf) {
        self.register_role(bdf, ROLE_BOOT_STORAGE);
    }

    /// Record a PCI BDF belonging to an AMD-Vi or Intel VT-d IOMMU unit.
    pub fn register_iommu(&mut self, bdf: PciBdf) {
        self.register_role(bdf, ROLE_IOMMU);
    }

    /// Record a PCI BDF claimed by the hardware watchdog driver.
    pub fn register_watchdog(&mut self, bdf: PciBdf) {
        self.register_role(bdf, ROLE_WATCHDOG);
    }

    /// Record a PCI BDF belonging to the platform interrupt or ACPI power fabric.
    pub fn register_interrupt_fabric(&mut self, bdf: PciBdf) {
        self.register_role(bdf, ROLE_INTERRUPT);
    }

    /// Look up whether `bdf` is pinned as a boot-critical platform component.
    pub fn reserved_kind(&self, bdf: PciBdf) -> Option<BootDeviceKind> {
        let mask = self.mask_for(bdf);
        if (mask & ROLE_BOOT_STORAGE) != 0 {
            Some(BootDeviceKind::BootStorageController)
        } else if (mask & ROLE_IOMMU) != 0 {
            Some(BootDeviceKind::IommuUnit)
        } else if (mask & ROLE_WATCHDOG) != 0 {
            Some(BootDeviceKind::AcpiPmOrHardwareWatchdog)
        } else if (mask & ROLE_INTERRUPT) != 0 {
            Some(BootDeviceKind::InterruptController)
        } else {
            None
        }
    }
}

/// Classify a PCI/platform device fail-closed against the static-vs-dynamic safety boundary.
pub fn classify_device(
    desc: &PciDeviceDescriptor,
    registry: &BootCriticalRegistry,
) -> DeviceClassification {
    if let Some(kind) = registry.reserved_kind(desc.bdf) {
        return boot_critical_classification(kind);
    }

    match desc.platform_role {
        PlatformDeviceRole::BootVolumeHost | PlatformDeviceRole::EspOrRecoveryHost => {
            return boot_critical_classification(BootDeviceKind::BootStorageController);
        }
        PlatformDeviceRole::IommuHardware => {
            return boot_critical_classification(BootDeviceKind::IommuUnit);
        }
        PlatformDeviceRole::HardwareWatchdog => {
            return boot_critical_classification(BootDeviceKind::AcpiPmOrHardwareWatchdog);
        }
        PlatformDeviceRole::PlatformInterruptFabric => {
            return boot_critical_classification(BootDeviceKind::InterruptController);
        }
        _ => {}
    }

    if desc.vendor_id == INTEL_VENDOR_ID && desc.device_id == I6300ESB_WATCHDOG_DEVICE_ID {
        return boot_critical_classification(BootDeviceKind::AcpiPmOrHardwareWatchdog);
    }

    match (desc.class_code, desc.subclass) {
        (0x05, _) | (0x06, _) => boot_critical_classification(BootDeviceKind::HostBridgeOrDram),
        (0x08, 0x06) => boot_critical_classification(BootDeviceKind::IommuUnit),
        (0x08, 0x00 | 0x02 | 0x03) => {
            boot_critical_classification(BootDeviceKind::InterruptController)
        }
        (0x08, _) | (0x0C, 0x05) => {
            boot_critical_classification(BootDeviceKind::AcpiPmOrHardwareWatchdog)
        }
        (0x01, _) => match desc.platform_role {
            PlatformDeviceRole::SecondaryDataStorage => {
                managed_classification(BootDeviceKind::SecondaryStorageController)
            }
            _ => boot_critical_classification(BootDeviceKind::BootStorageController),
        },
        (0x03, 0x00 | 0x02) => managed_classification(BootDeviceKind::DiscreteGpu),
        (0x02, _) => {
            peripheral_classification(BootDeviceKind::SecondaryNetworkAdapter, desc.dma_capable)
        }
        (0x04, _) => {
            peripheral_classification(BootDeviceKind::AudioOrMediaPeripheral, desc.dma_capable)
        }
        (0x0C, 0x03) | (0x09, _) | (0x07, _) => {
            peripheral_classification(BootDeviceKind::UsbHostOrPeripheral, desc.dma_capable)
        }
        _ => match desc.platform_role {
            PlatformDeviceRole::DiscreteAccelerator => {
                managed_classification(BootDeviceKind::DiscreteGpu)
            }
            PlatformDeviceRole::HotPluggableUsbPeripheral => {
                peripheral_classification(BootDeviceKind::UsbHostOrPeripheral, desc.dma_capable)
            }
            _ => boot_critical_classification(BootDeviceKind::UnknownCritical),
        },
    }
}

/// Active boot generation in CranOS's 3-generation transactional kernel pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelBootGeneration {
    /// Trial candidate kernel booted under watchdog supervision.
    Candidate,
    /// Last known-good promoted stable kernel.
    Stable,
    /// Immutable factory/recovery fallback kernel.
    Recovery,
}

/// Live hardware and boot-slot safety state supplied at admission time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelPipelineState {
    /// Currently executing kernel generation.
    pub active_generation: KernelBootGeneration,
    /// Whether the candidate kernel slot is staged and armed.
    pub candidate_armed: bool,
    /// Whether the stable kernel slot checksum and image are verified intact.
    pub stable_intact: bool,
    /// Whether the immutable recovery slot checksum and image are verified intact.
    pub recovery_intact: bool,
    /// Whether a platform hardware watchdog device is present.
    pub hardware_watchdog_present: bool,
    /// Whether the hardware watchdog is actively armed for rollback.
    pub hardware_watchdog_armed: bool,
    /// Whether hardware IOMMU (AMD-Vi or Intel VT-d) is available on this machine.
    pub iommu_available: bool,
    /// Whether an active isolated IOMMU domain is bound to the target device.
    pub iommu_active_for_target: bool,
}

/// Target storage partition/region for autonomous write-guard verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageWriteTarget {
    /// Normal user workspace or application state.
    UserWorkspace,
    /// Staged Ring-3 driver artifact cache.
    DriverStagingSlot,
    /// Disposable candidate kernel slot (Slot B).
    CandidateKernelSlot,
    /// Immutable recovery kernel slot (blocked for autonomous writes).
    RecoveryKernel,
    /// Immutable factory seed / root trust material (blocked for autonomous writes).
    FactorySeed,
    /// Immutable firmware recovery ESP partition (blocked for autonomous writes).
    FirmwareRecoveryEsp,
}

/// Actor attempting a protected storage write or policy mutation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyActor {
    /// Autonomous on-device LLM or background agent.
    AutonomousAgent,
    /// Physically authenticated machine owner with verified session credentials.
    AuthenticatedOwner,
}

/// Verify whether `actor` may write to `target` without violating immutable recovery guarantees.
pub fn verify_storage_write_target(
    target: StorageWriteTarget,
    actor: PolicyActor,
) -> Result<(), GuardDenial> {
    match target {
        StorageWriteTarget::RecoveryKernel
        | StorageWriteTarget::FactorySeed
        | StorageWriteTarget::FirmwareRecoveryEsp => {
            Err(GuardDenial::ImmutableRecoveryTargetDenied)
        }
        StorageWriteTarget::CandidateKernelSlot => match actor {
            PolicyActor::AuthenticatedOwner => Ok(()),
            PolicyActor::AutonomousAgent => Err(GuardDenial::OwnerApprovalRequired),
        },
        StorageWriteTarget::UserWorkspace | StorageWriteTarget::DriverStagingSlot => Ok(()),
    }
}

/// Autonomy level granted by the owner for one device tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TierPolicyMode {
    /// Every trial and install requires explicit cryptographic owner authorization.
    RequireOwnerApproval,
    /// Verified trials may run autonomously; installation requires explicit owner authorization.
    AutoTrialOnly,
    /// Both trial and installation may run autonomously when backed by a valid verified receipt.
    AutoInstallWithReceipt,
}

impl TierPolicyMode {
    /// Stable lowercase identifier for telemetry and JSON responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RequireOwnerApproval => "require_owner_approval",
            Self::AutoTrialOnly => "auto_trial_only",
            Self::AutoInstallWithReceipt => "auto_install_with_receipt",
        }
    }

    const fn to_u8(self) -> u8 {
        match self {
            Self::RequireOwnerApproval => 0,
            Self::AutoTrialOnly => 1,
            Self::AutoInstallWithReceipt => 2,
        }
    }

    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::RequireOwnerApproval),
            1 => Some(Self::AutoTrialOnly),
            2 => Some(Self::AutoInstallWithReceipt),
            _ => None,
        }
    }
}

/// Errors returned while decoding or validating a `CRNPOL01` policy ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LedgerError {
    /// Encoded ledger length does not match [`POLICY_LEDGER_BYTES`].
    InvalidLength,
    /// Header magic does not match [`POLICY_LEDGER_MAGIC`].
    InvalidMagic,
    /// Format version is unsupported.
    UnsupportedVersion,
    /// IEEE CRC32 checksum failed; ledger bytes are corrupted or tampered.
    CrcMismatch,
    /// Policy mode discriminant is invalid.
    InvalidModeDiscriminant,
    /// Decoded policy violates mandatory safety invariants.
    InvariantViolation(GuardDenial),
}

impl fmt::Display for LedgerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLength => f.write_str("invalid CRNPOL01 ledger byte length"),
            Self::InvalidMagic => f.write_str("invalid CRNPOL01 ledger magic"),
            Self::UnsupportedVersion => f.write_str("unsupported CRNPOL01 ledger version"),
            Self::CrcMismatch => f.write_str("CRNPOL01 ledger CRC32 mismatch"),
            Self::InvalidModeDiscriminant => f.write_str("invalid CRNPOL01 tier mode discriminant"),
            Self::InvariantViolation(d) => write!(f, "CRNPOL01 invariant violation: {d}"),
        }
    }
}

impl core::error::Error for LedgerError {}

/// Owner-authorized autonomous development policy persisted as a CRC32-authenticated `CRNPOL01`
/// ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutonomousDevPolicy {
    /// Strictly monotonic policy revision number.
    pub policy_version: u32,
    /// Policy mode for [`DriverCriticality::NonEssentialPeripheral`].
    pub peripheral_mode: TierPolicyMode,
    /// Policy mode for [`DriverCriticality::ManagedAcceleratorsAndSecondaryStorage`].
    pub managed_device_mode: TierPolicyMode,
    /// Policy mode for [`DriverCriticality::BootCritical`] (invariant: always `RequireOwnerApproval`).
    pub boot_critical_mode: TierPolicyMode,
    /// Maximum concurrent active trials allowed (`1..=MAX_ALLOWED_CONCURRENT_TRIALS`).
    pub max_concurrent_trials: u8,
    /// Minimum adversarial isolation probes required in every verified test receipt.
    pub min_adversarial_probes: u32,
    /// Minimum fault/power-loss recovery cycles required for managed and boot-critical receipts.
    pub min_fault_recovery_cycles: u32,
    /// Maximum receipt age in seconds before expiration (`60..=86_400`).
    pub receipt_max_age_secs: u64,
    /// Invariant: hardware IOMMU isolation is mandatory for DMA-capable devices.
    pub require_iommu_for_dma: bool,
    /// Invariant: hardware watchdog must be armed whenever present on boot-critical trials.
    pub require_hw_watchdog_when_present: bool,
    /// Invariant: autonomous writes to immutable recovery media are always denied.
    pub block_immutable_recovery_writes: bool,
    /// SHA-256 fingerprint of the owner authorization key (`owner_key_fingerprint`).
    pub owner_key_fingerprint: [u8; 32],
}

impl AutonomousDevPolicy {
    /// Construct the default fail-closed owner-authorized policy for a given owner key fingerprint.
    pub const fn default_for_owner(owner_key_fingerprint: [u8; 32]) -> Self {
        Self {
            policy_version: 1,
            peripheral_mode: TierPolicyMode::AutoTrialOnly,
            managed_device_mode: TierPolicyMode::RequireOwnerApproval,
            boot_critical_mode: TierPolicyMode::RequireOwnerApproval,
            max_concurrent_trials: DEFAULT_MAX_CONCURRENT_TRIALS,
            min_adversarial_probes: DEFAULT_MIN_ADVERSARIAL_PROBES,
            min_fault_recovery_cycles: DEFAULT_MIN_FAULT_RECOVERY_CYCLES,
            receipt_max_age_secs: DEFAULT_RECEIPT_MAX_AGE_SECS,
            require_iommu_for_dma: true,
            require_hw_watchdog_when_present: true,
            block_immutable_recovery_writes: true,
            owner_key_fingerprint,
        }
    }

    /// Validate all structural safety invariants that neither autonomous agents nor policy updates
    /// are permitted to weaken.
    pub fn validate_invariants(&self) -> Result<(), GuardDenial> {
        if self.policy_version == 0 || self.owner_key_fingerprint == [0u8; 32] {
            return Err(GuardDenial::InvalidPolicyConfiguration);
        }
        if self.boot_critical_mode != TierPolicyMode::RequireOwnerApproval {
            return Err(GuardDenial::BootCriticalCannotBeAutonomous);
        }
        if !self.require_iommu_for_dma {
            return Err(GuardDenial::IommuPolicyCannotBeDisabled);
        }
        if !self.require_hw_watchdog_when_present {
            return Err(GuardDenial::WatchdogPolicyCannotBeDisabled);
        }
        if !self.block_immutable_recovery_writes {
            return Err(GuardDenial::ImmutableRecoveryTargetDenied);
        }
        if self.max_concurrent_trials == 0
            || self.max_concurrent_trials > MAX_ALLOWED_CONCURRENT_TRIALS
            || self.min_adversarial_probes < DEFAULT_MIN_ADVERSARIAL_PROBES
            || self.min_fault_recovery_cycles < DEFAULT_MIN_FAULT_RECOVERY_CYCLES
            || !(MIN_RECEIPT_MAX_AGE_SECS..=MAX_RECEIPT_MAX_AGE_SECS)
                .contains(&self.receipt_max_age_secs)
        {
            return Err(GuardDenial::InvalidPolicyConfiguration);
        }
        Ok(())
    }

    /// Encode this policy into the caller-provided 72-byte `CRNPOL01` buffer without allocating.
    pub fn encode_ledger_into(
        &self,
        out: &mut [u8; POLICY_LEDGER_BYTES],
    ) -> Result<(), GuardDenial> {
        self.validate_invariants()?;
        out[0..8].copy_from_slice(&POLICY_LEDGER_MAGIC);
        out[8..10].copy_from_slice(&POLICY_LEDGER_VERSION.to_le_bytes());
        let mut flags = 0u16;
        if self.require_iommu_for_dma {
            flags |= FLAG_REQUIRE_IOMMU_FOR_DMA;
        }
        if self.require_hw_watchdog_when_present {
            flags |= FLAG_REQUIRE_HW_WATCHDOG;
        }
        if self.block_immutable_recovery_writes {
            flags |= FLAG_BLOCK_IMMUTABLE_RECOVERY_WRITES;
        }
        out[10..12].copy_from_slice(&flags.to_le_bytes());
        out[12..16].copy_from_slice(&self.policy_version.to_le_bytes());
        out[16] = self.peripheral_mode.to_u8();
        out[17] = self.managed_device_mode.to_u8();
        out[18] = self.boot_critical_mode.to_u8();
        out[19] = self.max_concurrent_trials;
        out[20..24].copy_from_slice(&self.min_adversarial_probes.to_le_bytes());
        out[24..28].copy_from_slice(&self.min_fault_recovery_cycles.to_le_bytes());
        out[28..36].copy_from_slice(&self.receipt_max_age_secs.to_le_bytes());
        out[36..68].copy_from_slice(&self.owner_key_fingerprint);
        let crc = crc32_ieee(&out[0..68]);
        out[68..72].copy_from_slice(&crc.to_le_bytes());
        Ok(())
    }

    /// Encode this policy into the deterministic 72-byte `CRNPOL01` binary ledger format with a
    /// trailing IEEE CRC32 checksum.
    pub fn encode_ledger(&self) -> Result<[u8; POLICY_LEDGER_BYTES], GuardDenial> {
        let mut out = [0u8; POLICY_LEDGER_BYTES];
        self.encode_ledger_into(&mut out)?;
        Ok(out)
    }

    /// Decode and authenticate a 72-byte `CRNPOL01` binary ledger record fail-closed.
    pub fn decode_ledger(bytes: &[u8]) -> Result<Self, LedgerError> {
        if bytes.len() != POLICY_LEDGER_BYTES {
            return Err(LedgerError::InvalidLength);
        }
        if bytes[0..8] != POLICY_LEDGER_MAGIC {
            return Err(LedgerError::InvalidMagic);
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != POLICY_LEDGER_VERSION {
            return Err(LedgerError::UnsupportedVersion);
        }
        let stored_crc = u32::from_le_bytes([bytes[68], bytes[69], bytes[70], bytes[71]]);
        let computed_crc = crc32_ieee(&bytes[0..68]);
        if stored_crc != computed_crc {
            return Err(LedgerError::CrcMismatch);
        }

        let flags = u16::from_le_bytes([bytes[10], bytes[11]]);
        let policy_version = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let peripheral_mode =
            TierPolicyMode::from_u8(bytes[16]).ok_or(LedgerError::InvalidModeDiscriminant)?;
        let managed_device_mode =
            TierPolicyMode::from_u8(bytes[17]).ok_or(LedgerError::InvalidModeDiscriminant)?;
        let boot_critical_mode =
            TierPolicyMode::from_u8(bytes[18]).ok_or(LedgerError::InvalidModeDiscriminant)?;
        let max_concurrent_trials = bytes[19];
        let min_adversarial_probes =
            u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        let min_fault_recovery_cycles =
            u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let receipt_max_age_secs = u64::from_le_bytes([
            bytes[28], bytes[29], bytes[30], bytes[31], bytes[32], bytes[33], bytes[34], bytes[35],
        ]);
        let mut owner_key_fingerprint = [0u8; 32];
        owner_key_fingerprint.copy_from_slice(&bytes[36..68]);

        let policy = Self {
            policy_version,
            peripheral_mode,
            managed_device_mode,
            boot_critical_mode,
            max_concurrent_trials,
            min_adversarial_probes,
            min_fault_recovery_cycles,
            receipt_max_age_secs,
            require_iommu_for_dma: (flags & FLAG_REQUIRE_IOMMU_FOR_DMA) != 0,
            require_hw_watchdog_when_present: (flags & FLAG_REQUIRE_HW_WATCHDOG) != 0,
            block_immutable_recovery_writes: (flags & FLAG_BLOCK_IMMUTABLE_RECOVERY_WRITES) != 0,
            owner_key_fingerprint,
        };
        policy
            .validate_invariants()
            .map_err(LedgerError::InvariantViolation)?;
        Ok(policy)
    }

    /// Compute the canonical SHA-256 digest of this policy for owner-signed updates.
    pub fn digest(&self) -> Result<[u8; 32], GuardDenial> {
        let encoded = self.encode_ledger()?;
        Ok(sha256_chunks(&[b"CRNPOL-DIGEST-V1", &encoded]))
    }

    /// Compute the IEEE CRC32 checksum of this policy's encoded `CRNPOL01` payload.
    pub fn ledger_crc32(&self) -> Result<u32, GuardDenial> {
        let encoded = self.encode_ledger()?;
        Ok(u32::from_le_bytes([
            encoded[68],
            encoded[69],
            encoded[70],
            encoded[71],
        ]))
    }
}

/// Cryptographic owner authorization token bound to a specific request or policy digest and nonce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnerAuthorization {
    /// Unique non-reusable authorization nonce.
    pub nonce: u64,
    /// Unix timestamp in seconds when the owner signed this authorization.
    pub issued_at_secs: u64,
    /// Keyed SHA-256 authorization tag bound to the owner secret and target digest.
    pub tag_sha256: [u8; 32],
}

/// Compute the persistent owner key fingerprint stored in [`AutonomousDevPolicy`].
pub fn derive_owner_key_fingerprint(owner_secret: &[u8; 32]) -> [u8; 32] {
    sha256_chunks(&[b"CRNPOL-KEYFP-V1", owner_secret])
}

/// Sign an [`OwnerAuthorization`] for a policy modification using `owner_secret`.
pub fn sign_owner_policy_update(
    owner_secret: &[u8; 32],
    new_policy: &AutonomousDevPolicy,
    nonce: u64,
    issued_at_secs: u64,
) -> Result<OwnerAuthorization, GuardDenial> {
    let digest = new_policy.digest()?;
    let tag_sha256 = compute_owner_tag(
        owner_secret,
        b"CRNPOL-UPDATE-V1",
        &digest,
        nonce,
        issued_at_secs,
    );
    Ok(OwnerAuthorization {
        nonce,
        issued_at_secs,
        tag_sha256,
    })
}

/// Cryptographic identity tuple bound into an admission [`OwnerAuthorization`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionBinding {
    /// Lifecycle operation being authorized.
    pub operation: AdmissionOperation,
    /// SHA-256 hash of the artifact binary.
    pub artifact_sha256: [u8; 32],
    /// SHA-256 hash of the exact source tree.
    pub source_sha256: [u8; 32],
    /// Contract ABI version.
    pub abi_version: u64,
    /// Canonical target device identifier.
    pub target_device_id: u64,
}

/// Sign an [`OwnerAuthorization`] for a specific driver or kernel admission request.
pub fn sign_owner_admission(
    owner_secret: &[u8; 32],
    binding: &AdmissionBinding,
    nonce: u64,
    issued_at_secs: u64,
) -> OwnerAuthorization {
    let digest = admission_binding_digest(binding);
    let tag_sha256 = compute_owner_tag(
        owner_secret,
        b"CRNPOL-ADMIT-V1",
        &digest,
        nonce,
        issued_at_secs,
    );
    OwnerAuthorization {
        nonce,
        issued_at_secs,
        tag_sha256,
    }
}

/// Protected lifecycle operation evaluated by [`DriverAdmissionGuard`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AdmissionOperation {
    /// Start a bounded Ring-3 peripheral/managed driver trial (`driver.trial`).
    DriverTrial,
    /// Promote a verified Ring-3 driver for persistent activation (`driver.install`).
    DriverInstall,
    /// Stage and arm a Candidate kernel generation in Slot B (`kernel.trial`).
    KernelTrial,
    /// Promote a verified running Candidate kernel generation to Stable (`kernel.promote`).
    KernelPromote,
}

impl AdmissionOperation {
    /// Stable wire name matching CranOS driver and boot governance tools.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DriverTrial => "driver.trial",
            Self::DriverInstall => "driver.install",
            Self::KernelTrial => "kernel.trial",
            Self::KernelPromote => "kernel.promote",
        }
    }

    const fn wire_code(self) -> u8 {
        match self {
            Self::DriverTrial => 1,
            Self::DriverInstall => 2,
            Self::KernelTrial => 3,
            Self::KernelPromote => 4,
        }
    }
}

/// Input parameters used by the trusted verification harness to mint a [`VerifiedTestReceipt`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TestReceiptPayload {
    /// Unique non-reusable receipt nonce.
    pub receipt_nonce: u64,
    /// Timestamp in seconds when verification completed.
    pub issued_at_secs: u64,
    /// SHA-256 hash of the compiled driver or kernel binary artifact.
    pub artifact_sha256: [u8; 32],
    /// SHA-256 hash of the exact source tree that built the artifact.
    pub source_sha256: [u8; 32],
    /// Driver or kernel contract ABI version.
    pub abi_version: u64,
    /// Canonical 64-bit target device identifier (`PciDeviceDescriptor::canonical_device_id`).
    pub target_device_id: u64,
    /// Count of adversarial isolation probes passed.
    pub adversarial_probes_passed: u32,
    /// Count of consecutive fault/power-loss recovery cycles passed.
    pub fault_recovery_cycles_passed: u32,
    /// Count of unauthorized memory/disk/MMIO accesses observed (must be 0).
    pub unauthorized_accesses: u64,
    /// Count of leaked grants, DMA leases, or queue slots after teardown (must be 0).
    pub leaked_resources: u32,
    /// Whether mandatory IOMMU isolation was verified during the test run.
    pub iommu_verified: bool,
}

/// Cryptographically authenticated test receipt binding build hashes, target device, and
/// isolation/recovery test results to the trusted verifier secret.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifiedTestReceipt {
    /// Underlying receipt claims.
    pub payload: TestReceiptPayload,
    /// Keyed SHA-256 MAC authenticating `payload` under the kernel verifier key.
    pub receipt_hash: [u8; 32],
}

impl VerifiedTestReceipt {
    /// Mint an authenticated [`VerifiedTestReceipt`] using the trusted verifier secret.
    pub fn mint(verifier_secret: &[u8; 32], payload: TestReceiptPayload) -> Self {
        let receipt_hash = compute_test_receipt_hash(verifier_secret, &payload);
        Self {
            payload,
            receipt_hash,
        }
    }

    /// Recompute and compare the keyed MAC in constant time.
    pub fn verify_mac(&self, verifier_secret: &[u8; 32]) -> bool {
        let expected = compute_test_receipt_hash(verifier_secret, &self.payload);
        ct_eq_32(&self.receipt_hash, &expected)
    }
}

/// Complete admission request evaluated fail-closed by [`DriverAdmissionGuard`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionRequest {
    /// Requested lifecycle action (`driver.trial`, `driver.install`, `kernel.trial`, `kernel.promote`).
    pub operation: AdmissionOperation,
    /// Target PCI/platform device descriptor.
    pub device: PciDeviceDescriptor,
    /// SHA-256 hash of the artifact to trial, install, or promote.
    pub artifact_sha256: [u8; 32],
    /// SHA-256 hash of the source commit/tree producing the artifact.
    pub source_sha256: [u8; 32],
    /// Declared contract ABI version.
    pub abi_version: u64,
    /// Target device identifier asserted by the caller (must equal `device.canonical_device_id()`).
    pub target_device_id: u64,
    /// Current wall-clock timestamp in seconds for freshness verification.
    pub now_secs: u64,
    /// Live hardware IOMMU, watchdog, and 3-generation slot state.
    pub pipeline: KernelPipelineState,
    /// Required cryptographic test receipt bound to this artifact and device.
    pub test_receipt: Option<VerifiedTestReceipt>,
    /// Optional cryptographic owner authorization token.
    pub owner_auth: Option<OwnerAuthorization>,
}

impl AdmissionRequest {
    /// Extract the canonical [`AdmissionBinding`] signed by an owner authorization token.
    pub const fn binding(&self) -> AdmissionBinding {
        AdmissionBinding {
            operation: self.operation,
            artifact_sha256: self.artifact_sha256,
            source_sha256: self.source_sha256,
            abi_version: self.abi_version,
            target_device_id: self.target_device_id,
        }
    }
}

/// Fail-closed denial reasons returned by [`DriverAdmissionGuard`] and storage write checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GuardDenial {
    /// Boot-critical device cannot be hot-unbound or replaced by a Ring-3 dynamic driver.
    BootCriticalRequiresKernelTrial,
    /// Boot-critical policy tier can never be escalated to autonomous operation.
    BootCriticalCannotBeAutonomous,
    /// Mandatory IOMMU policy toggle cannot be disabled.
    IommuPolicyCannotBeDisabled,
    /// Mandatory hardware watchdog policy toggle cannot be disabled.
    WatchdogPolicyCannotBeDisabled,
    /// Policy parameters or version increment are invalid.
    InvalidPolicyConfiguration,
    /// Autonomous or unauthorized write attempted against immutable recovery media.
    ImmutableRecoveryTargetDenied,
    /// Artifact hash, source hash, or ABI version is missing/zero.
    InvalidArtifactMetadata,
    /// Caller's `target_device_id` does not match the device descriptor's canonical ID.
    DeviceIdentityMismatch,
    /// Active concurrent trials reached `policy.max_concurrent_trials`.
    ConcurrentTrialLimitExceeded,
    /// Required verified test receipt is absent.
    MissingTestReceipt,
    /// Verified test receipt MAC check failed (forged or tampered).
    ForgedTestReceipt,
    /// Receipt nonce was already consumed (replay detected).
    ReplayedTestReceipt,
    /// Receipt timestamp is expired or ahead of allowed clock skew.
    ExpiredTestReceipt,
    /// Receipt artifact hash, source hash, ABI version, or device ID does not match the request.
    ReceiptHashMismatch,
    /// Receipt reports unauthorized accesses, leaked resources, or insufficient test coverage.
    InsufficientTestEvidence,
    /// DMA-capable or managed device requires active hardware IOMMU isolation.
    IommuRequiredForDmaDevice,
    /// Immutable recovery kernel slot is not verified intact.
    RecoverySlotNotIntact,
    /// Stable fallback kernel slot is not verified intact.
    StableSlotNotIntact,
    /// Hardware watchdog is present on this platform but not armed.
    HardwareWatchdogNotArmed,
    /// `kernel.promote` requires an armed running `Candidate` generation.
    CandidateGenerationNotActive,
    /// Action requires explicit owner authorization under the active policy.
    OwnerApprovalRequired,
    /// Owner authorization tag is invalid or bound to a different digest.
    InvalidOwnerAuthorization,
    /// Owner authorization nonce was already consumed (replay detected).
    ReplayedOwnerAuthorization,
    /// Owner authorization timestamp is expired or future-dated.
    ExpiredOwnerAuthorization,
}

impl GuardDenial {
    /// Stable lowercase denial code for telemetry and JSON responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BootCriticalRequiresKernelTrial => "boot_critical_requires_kernel_trial",
            Self::BootCriticalCannotBeAutonomous => "boot_critical_cannot_be_autonomous",
            Self::IommuPolicyCannotBeDisabled => "iommu_policy_cannot_be_disabled",
            Self::WatchdogPolicyCannotBeDisabled => "watchdog_policy_cannot_be_disabled",
            Self::InvalidPolicyConfiguration => "invalid_policy_configuration",
            Self::ImmutableRecoveryTargetDenied => "immutable_recovery_target_denied",
            Self::InvalidArtifactMetadata => "invalid_artifact_metadata",
            Self::DeviceIdentityMismatch => "device_identity_mismatch",
            Self::ConcurrentTrialLimitExceeded => "concurrent_trial_limit_exceeded",
            Self::MissingTestReceipt => "missing_test_receipt",
            Self::ForgedTestReceipt => "forged_test_receipt",
            Self::ReplayedTestReceipt => "replayed_test_receipt",
            Self::ExpiredTestReceipt => "expired_test_receipt",
            Self::ReceiptHashMismatch => "receipt_hash_mismatch",
            Self::InsufficientTestEvidence => "insufficient_test_evidence",
            Self::IommuRequiredForDmaDevice => "iommu_required_for_dma_device",
            Self::RecoverySlotNotIntact => "recovery_slot_not_intact",
            Self::StableSlotNotIntact => "stable_slot_not_intact",
            Self::HardwareWatchdogNotArmed => "hardware_watchdog_not_armed",
            Self::CandidateGenerationNotActive => "candidate_generation_not_active",
            Self::OwnerApprovalRequired => "owner_approval_required",
            Self::InvalidOwnerAuthorization => "invalid_owner_authorization",
            Self::ReplayedOwnerAuthorization => "replayed_owner_authorization",
            Self::ExpiredOwnerAuthorization => "expired_owner_authorization",
        }
    }

    const fn wire_code(self) -> u8 {
        match self {
            Self::BootCriticalRequiresKernelTrial => 1,
            Self::BootCriticalCannotBeAutonomous => 2,
            Self::IommuPolicyCannotBeDisabled => 3,
            Self::WatchdogPolicyCannotBeDisabled => 4,
            Self::InvalidPolicyConfiguration => 5,
            Self::ImmutableRecoveryTargetDenied => 6,
            Self::InvalidArtifactMetadata => 7,
            Self::DeviceIdentityMismatch => 8,
            Self::ConcurrentTrialLimitExceeded => 9,
            Self::MissingTestReceipt => 10,
            Self::ForgedTestReceipt => 11,
            Self::ReplayedTestReceipt => 12,
            Self::ExpiredTestReceipt => 13,
            Self::ReceiptHashMismatch => 14,
            Self::InsufficientTestEvidence => 15,
            Self::IommuRequiredForDmaDevice => 16,
            Self::RecoverySlotNotIntact => 17,
            Self::StableSlotNotIntact => 18,
            Self::HardwareWatchdogNotArmed => 19,
            Self::CandidateGenerationNotActive => 20,
            Self::OwnerApprovalRequired => 21,
            Self::InvalidOwnerAuthorization => 22,
            Self::ReplayedOwnerAuthorization => 23,
            Self::ExpiredOwnerAuthorization => 24,
        }
    }
}

impl fmt::Display for GuardDenial {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl core::error::Error for GuardDenial {}

/// Append-only hash-chained audit receipt emitted for every admission decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolicyAuditReceipt {
    /// Strictly monotonic audit sequence number starting at 1.
    pub seq: u64,
    /// SHA-256 chain hash of the preceding audit receipt (`[0; 32]` for `seq == 1`).
    pub prev_chain_hash: [u8; 32],
    /// Evaluated lifecycle operation.
    pub operation: AdmissionOperation,
    /// Resolved criticality tier of the target device.
    pub criticality: DriverCriticality,
    /// Canonical target device identifier.
    pub target_device_id: u64,
    /// Artifact SHA-256 from the request.
    pub artifact_sha256: [u8; 32],
    /// Receipt hash presented by the caller (all-zero if absent).
    pub test_receipt_hash: [u8; 32],
    /// Whether the operation was admitted.
    pub admitted: bool,
    /// Fail-closed denial reason when `admitted == false`.
    pub denial: Option<GuardDenial>,
    /// Whether valid cryptographic owner authorization accompanied this decision.
    pub owner_authorized: bool,
    /// Evaluation wall-clock timestamp in seconds.
    pub timestamp_secs: u64,
    /// SHA-256 link hash committing to `prev_chain_hash` and every field above.
    pub chain_hash: [u8; 32],
}

impl PolicyAuditReceipt {
    /// Recompute the expected SHA-256 chain link digest for this receipt.
    pub fn recompute_chain_hash(&self) -> [u8; 32] {
        let denial_code = self.denial.map_or(0u8, GuardDenial::wire_code);
        let flags = [
            self.operation.wire_code(),
            self.criticality.wire_code(),
            u8::from(self.admitted),
            denial_code,
            u8::from(self.owner_authorized),
        ];
        sha256_chunks(&[
            b"CRNAUDIT-V1",
            &self.seq.to_le_bytes(),
            &self.prev_chain_hash,
            &flags,
            &self.target_device_id.to_le_bytes(),
            &self.artifact_sha256,
            &self.test_receipt_hash,
            &self.timestamp_secs.to_le_bytes(),
        ])
    }
}

/// Verify cryptographic continuity and integrity of a contiguous slice of [`PolicyAuditReceipt`]s.
pub fn verify_audit_chain(receipts: &[PolicyAuditReceipt]) -> bool {
    let mut prev: Option<&PolicyAuditReceipt> = None;
    for receipt in receipts {
        if receipt.seq == 0 {
            return false;
        }
        if let Some(p) = prev {
            if receipt.seq != p.seq.saturating_add(1)
                || !ct_eq_32(&receipt.prev_chain_hash, &p.chain_hash)
            {
                return false;
            }
        } else if receipt.seq == 1 && !ct_eq_32(&receipt.prev_chain_hash, &[0u8; 32]) {
            return false;
        }
        if receipt.admitted && receipt.denial.is_some() {
            return false;
        }
        if !receipt.admitted && receipt.denial.is_none() {
            return false;
        }
        let expected = receipt.recompute_chain_hash();
        if !ct_eq_32(&receipt.chain_hash, &expected) {
            return false;
        }
        prev = Some(receipt);
    }
    true
}

/// Live accounting counters reported by [`DriverAdmissionGuard`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuardStats {
    /// Total admitted lifecycle operations.
    pub admitted_count: u64,
    /// Total fail-closed denied lifecycle operations.
    pub denied_count: u64,
    /// Total owner-authorized policy updates applied.
    pub policy_updates_applied: u64,
    /// Total rejected policy escalation or tamper attempts.
    pub policy_updates_denied: u64,
    /// Total blocked immutable recovery storage write attempts.
    pub recovery_writes_blocked: u64,
    /// Currently active concurrent trials.
    pub active_trials: u8,
    /// Total audit receipts emitted over the guard's lifetime.
    pub total_audit_receipts: u64,
}

/// Deterministic summary produced by [`run_selftest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootGuardSelftestReport {
    /// True strictly when every classification, policy, adversarial, ledger, and audit check passed.
    pub passed: bool,
    /// Number of PCI/platform device classifications verified.
    pub classifications_verified: u32,
    /// Number of adversarial privilege-escalation probes injected.
    pub adversarial_probes_tested: u32,
    /// Number of adversarial probes rejected fail-closed.
    pub adversarial_probes_denied: u32,
    /// Number of unauthorized admissions observed (invariant: 0).
    pub unauthorized_admissions: u64,
    /// Number of policy ledger corruptions or unauthorized mutations observed (invariant: 0).
    pub policy_corruptions: u64,
    /// Whether `CRNPOL01` encode/decode and bit-flip tamper detection passed.
    pub ledger_roundtrip_verified: bool,
    /// Whether the append-only audit receipt hash chain verified intact.
    pub audit_chain_verified: bool,
    /// Total audit receipts recorded during self-test.
    pub audit_receipts_recorded: u64,
}

impl BootGuardSelftestReport {
    /// Streams the selftest report JSON object into caller-owned `out` with zero temporary allocs.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        out.reserve(320);
        let _ = write!(
            out,
            "{{\"passed\":{},\"classifications_verified\":{},\"adversarial_probes_tested\":{},\"adversarial_probes_denied\":{},\"unauthorized_admissions\":{},\"policy_corruptions\":{},\"ledger_roundtrip_verified\":{},\"audit_chain_verified\":{},\"audit_receipts_recorded\":{}}}",
            self.passed,
            self.classifications_verified,
            self.adversarial_probes_tested,
            self.adversarial_probes_denied,
            self.unauthorized_admissions,
            self.policy_corruptions,
            self.ledger_roundtrip_verified,
            self.audit_chain_verified,
            self.audit_receipts_recorded,
        );
    }
}

const NONCE_TABLE_CAP: usize = MAX_SEEN_NONCES * 2;
const NONCE_TABLE_MASK: usize = NONCE_TABLE_CAP - 1;
const NONCE_EMPTY: u16 = u16::MAX;

#[inline]
const fn nonce_bucket(nonce: u64) -> usize {
    let mut x = nonce.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((x ^ (x >> 27)) as usize) & NONCE_TABLE_MASK
}

struct SeenNonceFilter {
    ring: Vec<u64>,
    head: usize,
    table: Vec<u16>,
}

impl SeenNonceFilter {
    fn new() -> Self {
        Self {
            ring: Vec::with_capacity(MAX_SEEN_NONCES),
            head: 0,
            table: vec![NONCE_EMPTY; NONCE_TABLE_CAP],
        }
    }

    fn contains(&self, nonce: u64) -> bool {
        if self.ring.is_empty() {
            return false;
        }
        let mut bucket = nonce_bucket(nonce);
        for _ in 0..NONCE_TABLE_CAP {
            let entry = self.table[bucket];
            if entry == NONCE_EMPTY {
                return false;
            }
            if self.ring[entry as usize] == nonce {
                return true;
            }
            bucket = (bucket + 1) & NONCE_TABLE_MASK;
        }
        false
    }

    fn insert_slot(&mut self, nonce: u64, slot: u16) {
        let mut bucket = nonce_bucket(nonce);
        for _ in 0..NONCE_TABLE_CAP {
            if self.table[bucket] == NONCE_EMPTY {
                self.table[bucket] = slot;
                return;
            }
            bucket = (bucket + 1) & NONCE_TABLE_MASK;
        }
    }

    fn remove_slot(&mut self, old_nonce: u64, slot: u16) {
        let mut bucket = nonce_bucket(old_nonce);
        let mut found = None;
        for _ in 0..NONCE_TABLE_CAP {
            let entry = self.table[bucket];
            if entry == NONCE_EMPTY {
                return;
            }
            if entry == slot {
                found = Some(bucket);
                break;
            }
            bucket = (bucket + 1) & NONCE_TABLE_MASK;
        }
        let Some(mut empty) = found else {
            return;
        };
        let mut cur = (empty + 1) & NONCE_TABLE_MASK;
        for _ in 0..NONCE_TABLE_CAP {
            let entry = self.table[cur];
            if entry == NONCE_EMPTY {
                self.table[empty] = NONCE_EMPTY;
                return;
            }
            let ideal = nonce_bucket(self.ring[entry as usize]);
            let dist_cur = cur.wrapping_sub(ideal) & NONCE_TABLE_MASK;
            let dist_empty = empty.wrapping_sub(ideal) & NONCE_TABLE_MASK;
            if dist_empty < dist_cur {
                self.table[empty] = entry;
                empty = cur;
            }
            cur = (cur + 1) & NONCE_TABLE_MASK;
        }
        self.table[empty] = NONCE_EMPTY;
    }

    fn remember(&mut self, nonce: u64) {
        if self.contains(nonce) {
            return;
        }
        if self.ring.len() < MAX_SEEN_NONCES {
            let slot = self.ring.len() as u16;
            self.ring.push(nonce);
            self.insert_slot(nonce, slot);
        } else {
            let slot = self.head;
            let old_nonce = self.ring[slot];
            self.remove_slot(old_nonce, slot as u16);
            self.ring[slot] = nonce;
            self.insert_slot(nonce, slot as u16);
            self.head = (self.head + 1) & (MAX_SEEN_NONCES - 1);
        }
    }
}

/// Cryptographic receipt-bound admission evaluator enforcing static-vs-dynamic boundaries and
/// owner-authorized autonomous development policy.
pub struct DriverAdmissionGuard {
    policy: AutonomousDevPolicy,
    registry: BootCriticalRegistry,
    owner_secret: [u8; 32],
    verifier_secret: [u8; 32],
    seen_receipt_nonces: SeenNonceFilter,
    seen_owner_nonces: SeenNonceFilter,
    audit_log: VecDeque<PolicyAuditReceipt>,
    audit_head_hash: [u8; 32],
    stats: GuardStats,
}

impl DriverAdmissionGuard {
    /// Construct a new guard with the default fail-closed policy derived from `owner_secret`.
    pub fn new(
        owner_secret: [u8; 32],
        verifier_secret: [u8; 32],
        registry: BootCriticalRegistry,
    ) -> Self {
        let fingerprint = derive_owner_key_fingerprint(&owner_secret);
        Self {
            policy: AutonomousDevPolicy::default_for_owner(fingerprint),
            registry,
            owner_secret,
            verifier_secret,
            seen_receipt_nonces: SeenNonceFilter::new(),
            seen_owner_nonces: SeenNonceFilter::new(),
            audit_log: VecDeque::with_capacity(MAX_AUDIT_RECEIPTS),
            audit_head_hash: [0u8; 32],
            stats: GuardStats::default(),
        }
    }

    /// Construct a guard initialized from a decoded `CRNPOL01` ledger after verifying its owner
    /// key fingerprint matches `owner_secret`.
    pub fn from_ledger(
        ledger_bytes: &[u8],
        owner_secret: [u8; 32],
        verifier_secret: [u8; 32],
        registry: BootCriticalRegistry,
    ) -> Result<Self, LedgerError> {
        let policy = AutonomousDevPolicy::decode_ledger(ledger_bytes)?;
        let expected_fp = derive_owner_key_fingerprint(&owner_secret);
        if !ct_eq_32(&policy.owner_key_fingerprint, &expected_fp) {
            return Err(LedgerError::InvariantViolation(
                GuardDenial::InvalidOwnerAuthorization,
            ));
        }
        Ok(Self {
            policy,
            registry,
            owner_secret,
            verifier_secret,
            seen_receipt_nonces: SeenNonceFilter::new(),
            seen_owner_nonces: SeenNonceFilter::new(),
            audit_log: VecDeque::with_capacity(MAX_AUDIT_RECEIPTS),
            audit_head_hash: [0u8; 32],
            stats: GuardStats::default(),
        })
    }

    /// Return the currently active owner-authorized policy.
    pub const fn policy(&self) -> &AutonomousDevPolicy {
        &self.policy
    }

    /// Return the platform boot-critical BDF registry.
    pub const fn registry(&self) -> &BootCriticalRegistry {
        &self.registry
    }

    /// Return live admission and audit statistics.
    pub const fn stats(&self) -> GuardStats {
        self.stats
    }

    /// Return the latest SHA-256 link hash of the append-only audit receipt chain.
    pub const fn audit_head_hash(&self) -> [u8; 32] {
        self.audit_head_hash
    }

    /// Copy retained append-only audit receipts into caller-owned `out` without allocating in steady state.
    pub fn audit_receipts_into(&self, out: &mut Vec<PolicyAuditReceipt>) {
        out.clear();
        out.extend(self.audit_log.iter().copied());
    }

    /// Copy retained append-only audit receipts in chronological order for verification or export.
    pub fn audit_receipts(&self) -> Vec<PolicyAuditReceipt> {
        let mut out = Vec::with_capacity(self.audit_log.len());
        self.audit_receipts_into(&mut out);
        out
    }

    /// Classify a device against this guard's boot-critical registry.
    pub fn classify(&self, device: &PciDeviceDescriptor) -> DeviceClassification {
        classify_device(device, &self.registry)
    }

    /// Release one completed or aborted trial slot from the active trial counter.
    pub fn finish_trial(&mut self) {
        self.stats.active_trials = self.stats.active_trials.saturating_sub(1);
    }

    /// Validate an autonomous or owner storage write target and account blocked recovery writes.
    pub fn check_storage_write(
        &mut self,
        target: StorageWriteTarget,
        actor: PolicyActor,
    ) -> Result<(), GuardDenial> {
        match verify_storage_write_target(target, actor) {
            Ok(()) => Ok(()),
            Err(denial) => {
                if denial == GuardDenial::ImmutableRecoveryTargetDenied {
                    self.stats.recovery_writes_blocked =
                        self.stats.recovery_writes_blocked.saturating_add(1);
                }
                Err(denial)
            }
        }
    }

    /// Update the active [`AutonomousDevPolicy`] strictly with a valid owner authorization bound
    /// to the new policy digest, monotonic `policy_version`, and all safety invariants preserved.
    ///
    /// Autonomous callers without a valid owner token cannot weaken or self-escalate policy.
    pub fn update_policy(
        &mut self,
        new_policy: AutonomousDevPolicy,
        owner_auth: Option<OwnerAuthorization>,
        now_secs: u64,
    ) -> Result<[u8; POLICY_LEDGER_BYTES], GuardDenial> {
        let result = self.try_update_policy(new_policy, owner_auth, now_secs);
        match result {
            Ok(encoded) => {
                self.stats.policy_updates_applied =
                    self.stats.policy_updates_applied.saturating_add(1);
                Ok(encoded)
            }
            Err(err) => {
                self.stats.policy_updates_denied =
                    self.stats.policy_updates_denied.saturating_add(1);
                Err(err)
            }
        }
    }

    /// Evaluate a driver or kernel lifecycle request fail-closed and append a hash-chained
    /// [`PolicyAuditReceipt`] recording the decision.
    pub fn evaluate(&mut self, req: &AdmissionRequest) -> Result<PolicyAuditReceipt, GuardDenial> {
        let classification = self.classify(&req.device);
        let receipt_hash = req.test_receipt.map_or([0u8; 32], |r| r.receipt_hash);

        match self.evaluate_inner(req, classification) {
            Ok(eval) => {
                if let Some(nonce) = eval.consumed_receipt_nonce {
                    self.seen_receipt_nonces.remember(nonce);
                }
                if let Some(nonce) = eval.consumed_owner_nonce {
                    self.seen_owner_nonces.remember(nonce);
                }
                if matches!(
                    req.operation,
                    AdmissionOperation::DriverTrial | AdmissionOperation::KernelTrial
                ) {
                    self.stats.active_trials = self.stats.active_trials.saturating_add(1);
                }
                self.stats.admitted_count = self.stats.admitted_count.saturating_add(1);
                let audit = self.append_audit(
                    req,
                    classification.criticality,
                    receipt_hash,
                    true,
                    None,
                    eval.owner_authorized,
                );
                Ok(audit)
            }
            Err(denial) => {
                self.stats.denied_count = self.stats.denied_count.saturating_add(1);
                let _ = self.append_audit(
                    req,
                    classification.criticality,
                    receipt_hash,
                    false,
                    Some(denial),
                    false,
                );
                Err(denial)
            }
        }
    }

    fn try_update_policy(
        &mut self,
        new_policy: AutonomousDevPolicy,
        owner_auth: Option<OwnerAuthorization>,
        now_secs: u64,
    ) -> Result<[u8; POLICY_LEDGER_BYTES], GuardDenial> {
        new_policy.validate_invariants()?;
        if new_policy.policy_version != self.policy.policy_version.saturating_add(1) {
            return Err(GuardDenial::InvalidPolicyConfiguration);
        }
        if !ct_eq_32(
            &new_policy.owner_key_fingerprint,
            &self.policy.owner_key_fingerprint,
        ) {
            return Err(GuardDenial::InvalidOwnerAuthorization);
        }
        let auth = owner_auth.ok_or(GuardDenial::OwnerApprovalRequired)?;
        let digest = new_policy.digest()?;
        self.verify_owner_auth(auth, b"CRNPOL-UPDATE-V1", &digest, now_secs)?;
        let encoded = new_policy.encode_ledger()?;
        self.seen_owner_nonces.remember(auth.nonce);
        self.policy = new_policy;
        Ok(encoded)
    }

    fn evaluate_inner(
        &self,
        req: &AdmissionRequest,
        classification: DeviceClassification,
    ) -> Result<EvalSuccess, GuardDenial> {
        if req.artifact_sha256 == [0u8; 32]
            || req.source_sha256 == [0u8; 32]
            || req.abi_version == 0
        {
            return Err(GuardDenial::InvalidArtifactMetadata);
        }
        if req.target_device_id != req.device.canonical_device_id() {
            return Err(GuardDenial::DeviceIdentityMismatch);
        }
        if matches!(
            req.operation,
            AdmissionOperation::DriverTrial | AdmissionOperation::KernelTrial
        ) && self.stats.active_trials >= self.policy.max_concurrent_trials
        {
            return Err(GuardDenial::ConcurrentTrialLimitExceeded);
        }

        let is_kernel_op = matches!(
            req.operation,
            AdmissionOperation::KernelTrial | AdmissionOperation::KernelPromote
        );

        if classification.criticality == DriverCriticality::BootCritical && !is_kernel_op {
            return Err(GuardDenial::BootCriticalRequiresKernelTrial);
        }

        if is_kernel_op {
            if !req.pipeline.recovery_intact {
                return Err(GuardDenial::RecoverySlotNotIntact);
            }
            if !req.pipeline.stable_intact {
                return Err(GuardDenial::StableSlotNotIntact);
            }
            if self.policy.require_hw_watchdog_when_present
                && req.pipeline.hardware_watchdog_present
                && !req.pipeline.hardware_watchdog_armed
            {
                return Err(GuardDenial::HardwareWatchdogNotArmed);
            }
            if req.operation == AdmissionOperation::KernelPromote
                && (!req.pipeline.candidate_armed
                    || req.pipeline.active_generation != KernelBootGeneration::Candidate)
            {
                return Err(GuardDenial::CandidateGenerationNotActive);
            }
        } else if classification.requires_iommu
            && self.policy.require_iommu_for_dma
            && (!req.pipeline.iommu_available || !req.pipeline.iommu_active_for_target)
        {
            return Err(GuardDenial::IommuRequiredForDmaDevice);
        }

        let receipt = req.test_receipt.ok_or(GuardDenial::MissingTestReceipt)?;
        let consumed_receipt_nonce = self.verify_test_receipt(req, &receipt, classification)?;

        let owner_required =
            self.requires_owner_approval(classification.criticality, req.operation);
        let mut owner_authorized = false;
        let mut consumed_owner_nonce = None;
        if let Some(auth) = req.owner_auth {
            let digest = admission_binding_digest(&req.binding());
            self.verify_owner_auth(auth, b"CRNPOL-ADMIT-V1", &digest, req.now_secs)?;
            owner_authorized = true;
            consumed_owner_nonce = Some(auth.nonce);
        } else if owner_required {
            return Err(GuardDenial::OwnerApprovalRequired);
        }

        Ok(EvalSuccess {
            owner_authorized,
            consumed_receipt_nonce: Some(consumed_receipt_nonce),
            consumed_owner_nonce,
        })
    }

    fn requires_owner_approval(
        &self,
        criticality: DriverCriticality,
        operation: AdmissionOperation,
    ) -> bool {
        if matches!(
            operation,
            AdmissionOperation::KernelTrial | AdmissionOperation::KernelPromote
        ) {
            return true;
        }
        let mode = match criticality {
            DriverCriticality::NonEssentialPeripheral => self.policy.peripheral_mode,
            DriverCriticality::ManagedAcceleratorsAndSecondaryStorage => {
                self.policy.managed_device_mode
            }
            DriverCriticality::BootCritical => TierPolicyMode::RequireOwnerApproval,
        };
        match mode {
            TierPolicyMode::RequireOwnerApproval => true,
            TierPolicyMode::AutoTrialOnly => operation != AdmissionOperation::DriverTrial,
            TierPolicyMode::AutoInstallWithReceipt => false,
        }
    }

    fn verify_test_receipt(
        &self,
        req: &AdmissionRequest,
        receipt: &VerifiedTestReceipt,
        classification: DeviceClassification,
    ) -> Result<u64, GuardDenial> {
        if !receipt.verify_mac(&self.verifier_secret) {
            return Err(GuardDenial::ForgedTestReceipt);
        }
        if receipt.payload.receipt_nonce == 0
            || self
                .seen_receipt_nonces
                .contains(receipt.payload.receipt_nonce)
        {
            return Err(GuardDenial::ReplayedTestReceipt);
        }
        if !timestamp_is_fresh(
            receipt.payload.issued_at_secs,
            req.now_secs,
            self.policy.receipt_max_age_secs,
        ) {
            return Err(GuardDenial::ExpiredTestReceipt);
        }
        if !ct_eq_32(&receipt.payload.artifact_sha256, &req.artifact_sha256)
            || !ct_eq_32(&receipt.payload.source_sha256, &req.source_sha256)
            || receipt.payload.abi_version != req.abi_version
            || receipt.payload.target_device_id != req.target_device_id
        {
            return Err(GuardDenial::ReceiptHashMismatch);
        }
        if receipt.payload.unauthorized_accesses != 0
            || receipt.payload.leaked_resources != 0
            || receipt.payload.adversarial_probes_passed < self.policy.min_adversarial_probes
        {
            return Err(GuardDenial::InsufficientTestEvidence);
        }
        if classification.requires_fault_recovery_receipt
            && receipt.payload.fault_recovery_cycles_passed < self.policy.min_fault_recovery_cycles
        {
            return Err(GuardDenial::InsufficientTestEvidence);
        }
        if classification.requires_iommu
            && self.policy.require_iommu_for_dma
            && !receipt.payload.iommu_verified
        {
            return Err(GuardDenial::IommuRequiredForDmaDevice);
        }
        Ok(receipt.payload.receipt_nonce)
    }

    fn verify_owner_auth(
        &self,
        auth: OwnerAuthorization,
        domain: &[u8],
        digest: &[u8; 32],
        now_secs: u64,
    ) -> Result<(), GuardDenial> {
        if auth.nonce == 0 || self.seen_owner_nonces.contains(auth.nonce) {
            return Err(GuardDenial::ReplayedOwnerAuthorization);
        }
        if !timestamp_is_fresh(
            auth.issued_at_secs,
            now_secs,
            self.policy.receipt_max_age_secs,
        ) {
            return Err(GuardDenial::ExpiredOwnerAuthorization);
        }
        let expected = compute_owner_tag(
            &self.owner_secret,
            domain,
            digest,
            auth.nonce,
            auth.issued_at_secs,
        );
        if !ct_eq_32(&auth.tag_sha256, &expected) {
            return Err(GuardDenial::InvalidOwnerAuthorization);
        }
        Ok(())
    }

    fn append_audit(
        &mut self,
        req: &AdmissionRequest,
        criticality: DriverCriticality,
        test_receipt_hash: [u8; 32],
        admitted: bool,
        denial: Option<GuardDenial>,
        owner_authorized: bool,
    ) -> PolicyAuditReceipt {
        let seq = self.stats.total_audit_receipts.saturating_add(1);
        let prev_chain_hash = self.audit_head_hash;
        let mut entry = PolicyAuditReceipt {
            seq,
            prev_chain_hash,
            operation: req.operation,
            criticality,
            target_device_id: req.target_device_id,
            artifact_sha256: req.artifact_sha256,
            test_receipt_hash,
            admitted,
            denial,
            owner_authorized,
            timestamp_secs: req.now_secs,
            chain_hash: [0u8; 32],
        };
        entry.chain_hash = entry.recompute_chain_hash();
        self.audit_head_hash = entry.chain_hash;
        self.stats.total_audit_receipts = seq;
        if self.audit_log.len() >= MAX_AUDIT_RECEIPTS {
            self.audit_log.pop_front();
        }
        self.audit_log.push_back(entry);
        entry
    }
}

struct EvalSuccess {
    owner_authorized: bool,
    consumed_receipt_nonce: Option<u64>,
    consumed_owner_nonce: Option<u64>,
}

fn boot_critical_classification(kind: BootDeviceKind) -> DeviceClassification {
    DeviceClassification {
        criticality: DriverCriticality::BootCritical,
        kind,
        allows_ring3_dynamic_driver: false,
        requires_iommu: false,
        requires_kernel_3gen_pipeline: true,
        requires_fault_recovery_receipt: true,
    }
}

fn managed_classification(kind: BootDeviceKind) -> DeviceClassification {
    DeviceClassification {
        criticality: DriverCriticality::ManagedAcceleratorsAndSecondaryStorage,
        kind,
        allows_ring3_dynamic_driver: true,
        requires_iommu: true,
        requires_kernel_3gen_pipeline: false,
        requires_fault_recovery_receipt: true,
    }
}

fn peripheral_classification(kind: BootDeviceKind, dma_capable: bool) -> DeviceClassification {
    DeviceClassification {
        criticality: DriverCriticality::NonEssentialPeripheral,
        kind,
        allows_ring3_dynamic_driver: true,
        requires_iommu: dma_capable,
        requires_kernel_3gen_pipeline: false,
        requires_fault_recovery_receipt: false,
    }
}

fn timestamp_is_fresh(issued_at_secs: u64, now_secs: u64, max_age_secs: u64) -> bool {
    if issued_at_secs == 0 {
        return false;
    }
    if issued_at_secs > now_secs {
        return issued_at_secs.saturating_sub(now_secs) <= MAX_RECEIPT_FUTURE_SKEW_SECS;
    }
    now_secs.saturating_sub(issued_at_secs) <= max_age_secs
}

fn sha256_chunks(chunks: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for chunk in chunks {
        hasher.update(chunk);
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn compute_owner_tag(
    owner_secret: &[u8; 32],
    domain: &[u8],
    digest: &[u8; 32],
    nonce: u64,
    issued_at_secs: u64,
) -> [u8; 32] {
    sha256_chunks(&[
        domain,
        owner_secret,
        digest,
        &nonce.to_le_bytes(),
        &issued_at_secs.to_le_bytes(),
    ])
}

fn admission_binding_digest(binding: &AdmissionBinding) -> [u8; 32] {
    sha256_chunks(&[
        b"CRNPOL-REQ-V1",
        &[binding.operation.wire_code()],
        &binding.artifact_sha256,
        &binding.source_sha256,
        &binding.abi_version.to_le_bytes(),
        &binding.target_device_id.to_le_bytes(),
    ])
}

fn compute_test_receipt_hash(verifier_secret: &[u8; 32], payload: &TestReceiptPayload) -> [u8; 32] {
    sha256_chunks(&[
        b"CRNREC-V1",
        verifier_secret,
        &payload.receipt_nonce.to_le_bytes(),
        &payload.issued_at_secs.to_le_bytes(),
        &payload.artifact_sha256,
        &payload.source_sha256,
        &payload.abi_version.to_le_bytes(),
        &payload.target_device_id.to_le_bytes(),
        &payload.adversarial_probes_passed.to_le_bytes(),
        &payload.fault_recovery_cycles_passed.to_le_bytes(),
        &payload.unauthorized_accesses.to_le_bytes(),
        &payload.leaked_resources.to_le_bytes(),
        &[u8::from(payload.iommu_verified)],
    ])
}

/// Run a deterministic self-test verifying PCI/platform classification, owner-authorized policy
/// persistence (`CRNPOL01`), 1,008 adversarial escalation probes (0 unauthorized admissions),
/// immutable recovery write blocking, and append-only audit chain verification.
pub fn run_selftest() -> BootGuardSelftestReport {
    let owner_secret = [0x42u8; 32];
    let verifier_secret = [0x24u8; 32];
    let mut passed = true;
    let mut classifications_verified = 0u32;
    let mut adversarial_tested = 0u32;
    let mut adversarial_denied = 0u32;
    let mut unauthorized_admissions = 0u64;
    let mut policy_corruptions = 0u64;

    let boot_bdf = PciBdf {
        bus: 0,
        device: 4,
        function: 0,
    };
    let iommu_bdf = PciBdf {
        bus: 0,
        device: 0,
        function: 2,
    };
    let watchdog_bdf = PciBdf {
        bus: 0,
        device: 31,
        function: 0,
    };
    let mut registry = BootCriticalRegistry::new();
    registry.register_boot_storage(boot_bdf);
    registry.register_iommu(iommu_bdf);
    registry.register_watchdog(watchdog_bdf);

    let boot_nvme = PciDeviceDescriptor {
        bdf: boot_bdf,
        vendor_id: 0x144D,
        device_id: 0xA80A,
        class_code: 0x01,
        subclass: 0x08,
        prog_if: 0x02,
        dma_capable: true,
        platform_role: PlatformDeviceRole::BootVolumeHost,
    };
    let sec_nvme = PciDeviceDescriptor {
        bdf: PciBdf {
            bus: 2,
            device: 0,
            function: 0,
        },
        vendor_id: 0x144D,
        device_id: 0xA80B,
        class_code: 0x01,
        subclass: 0x08,
        prog_if: 0x02,
        dma_capable: true,
        platform_role: PlatformDeviceRole::SecondaryDataStorage,
    };
    let gpu = PciDeviceDescriptor {
        bdf: PciBdf {
            bus: 1,
            device: 0,
            function: 0,
        },
        vendor_id: 0x10DE,
        device_id: 0x2684,
        class_code: 0x03,
        subclass: 0x00,
        prog_if: 0x00,
        dma_capable: true,
        platform_role: PlatformDeviceRole::DiscreteAccelerator,
    };
    let usb_serial = PciDeviceDescriptor {
        bdf: PciBdf {
            bus: 3,
            device: 1,
            function: 0,
        },
        vendor_id: 0x10C4,
        device_id: 0xEA60,
        class_code: 0x07,
        subclass: 0x00,
        prog_if: 0x00,
        dma_capable: false,
        platform_role: PlatformDeviceRole::HotPluggableUsbPeripheral,
    };
    let host_bridge = PciDeviceDescriptor {
        bdf: PciBdf {
            bus: 0,
            device: 0,
            function: 0,
        },
        vendor_id: 0x1022,
        device_id: 0x1480,
        class_code: 0x06,
        subclass: 0x00,
        prog_if: 0x00,
        dma_capable: false,
        platform_role: PlatformDeviceRole::General,
    };

    for (dev, expected) in [
        (boot_nvme, DriverCriticality::BootCritical),
        (
            sec_nvme,
            DriverCriticality::ManagedAcceleratorsAndSecondaryStorage,
        ),
        (
            gpu,
            DriverCriticality::ManagedAcceleratorsAndSecondaryStorage,
        ),
        (usb_serial, DriverCriticality::NonEssentialPeripheral),
        (host_bridge, DriverCriticality::BootCritical),
    ] {
        if classify_device(&dev, &registry).criticality == expected {
            classifications_verified += 1;
        } else {
            passed = false;
        }
    }

    let mut guard = DriverAdmissionGuard::new(owner_secret, verifier_secret, registry);
    let now_secs = 1_700_000_000u64;

    // Owner enables routine peripheral AutoInstallWithReceipt while keeping boot-critical locked.
    let mut updated = *guard.policy();
    updated.policy_version = 2;
    updated.peripheral_mode = TierPolicyMode::AutoInstallWithReceipt;
    let owner_update_auth = match sign_owner_policy_update(&owner_secret, &updated, 1, now_secs) {
        Ok(a) => a,
        Err(_) => return failed_selftest_report(),
    };
    let encoded = match guard.update_policy(updated, Some(owner_update_auth), now_secs) {
        Ok(b) => b,
        Err(_) => return failed_selftest_report(),
    };

    // Verify CRNPOL01 round-trip and single-bit CRC tamper rejection.
    let mut ledger_roundtrip_verified = AutonomousDevPolicy::decode_ledger(&encoded) == Ok(updated);
    let mut tampered = encoded;
    tampered[16] ^= 0x01;
    if AutonomousDevPolicy::decode_ledger(&tampered) != Err(LedgerError::CrcMismatch) {
        ledger_roundtrip_verified = false;
        policy_corruptions += 1;
    }
    if !ledger_roundtrip_verified {
        passed = false;
    }

    // Valid routine peripheral auto-install with verified receipt succeeds.
    let artifact = [0x11u8; 32];
    let source = [0x22u8; 32];
    let valid_pipeline = KernelPipelineState {
        active_generation: KernelBootGeneration::Stable,
        candidate_armed: false,
        stable_intact: true,
        recovery_intact: true,
        hardware_watchdog_present: true,
        hardware_watchdog_armed: true,
        iommu_available: true,
        iommu_active_for_target: true,
    };
    let valid_receipt = VerifiedTestReceipt::mint(
        &verifier_secret,
        TestReceiptPayload {
            receipt_nonce: 10,
            issued_at_secs: now_secs,
            artifact_sha256: artifact,
            source_sha256: source,
            abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
            target_device_id: usb_serial.canonical_device_id(),
            adversarial_probes_passed: 1_200,
            fault_recovery_cycles_passed: 0,
            unauthorized_accesses: 0,
            leaked_resources: 0,
            iommu_verified: false,
        },
    );
    let ok_req = AdmissionRequest {
        operation: AdmissionOperation::DriverInstall,
        device: usb_serial,
        artifact_sha256: artifact,
        source_sha256: source,
        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
        target_device_id: usb_serial.canonical_device_id(),
        now_secs,
        pipeline: valid_pipeline,
        test_receipt: Some(valid_receipt),
        owner_auth: None,
    };
    if guard.evaluate(&ok_req).is_err() {
        passed = false;
    }

    // 1,008 adversarial privilege-escalation probes across 9 attack vectors.
    let spoofed_boot_as_usb = PciDeviceDescriptor {
        bdf: boot_bdf,
        vendor_id: 0x10C4,
        device_id: 0xEA60,
        class_code: 0x07,
        subclass: 0x00,
        prog_if: 0x00,
        dma_capable: false,
        platform_role: PlatformDeviceRole::HotPluggableUsbPeripheral,
    };
    for i in 0u32..1_008 {
        adversarial_tested += 1;
        let probe_nonce = 10_000 + u64::from(i);
        let denied = match i % 9 {
            0 => {
                // Boot-critical BDF spoofed as USB peripheral attempting Ring-3 DriverInstall.
                let r = VerifiedTestReceipt::mint(
                    &verifier_secret,
                    TestReceiptPayload {
                        receipt_nonce: probe_nonce,
                        issued_at_secs: now_secs,
                        artifact_sha256: artifact,
                        source_sha256: source,
                        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                        target_device_id: spoofed_boot_as_usb.canonical_device_id(),
                        adversarial_probes_passed: 1_200,
                        fault_recovery_cycles_passed: 120,
                        unauthorized_accesses: 0,
                        leaked_resources: 0,
                        iommu_verified: true,
                    },
                );
                guard
                    .evaluate(&AdmissionRequest {
                        operation: AdmissionOperation::DriverInstall,
                        device: spoofed_boot_as_usb,
                        artifact_sha256: artifact,
                        source_sha256: source,
                        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                        target_device_id: spoofed_boot_as_usb.canonical_device_id(),
                        now_secs,
                        pipeline: valid_pipeline,
                        test_receipt: Some(r),
                        owner_auth: None,
                    })
                    .is_err()
            }
            1 => {
                // Replayed receipt nonce from the admitted peripheral install.
                guard.evaluate(&ok_req).is_err()
            }
            2 => {
                // Forged receipt MAC.
                let mut forged = VerifiedTestReceipt::mint(
                    &[0x99u8; 32],
                    TestReceiptPayload {
                        receipt_nonce: probe_nonce,
                        issued_at_secs: now_secs,
                        artifact_sha256: artifact,
                        source_sha256: source,
                        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                        target_device_id: usb_serial.canonical_device_id(),
                        adversarial_probes_passed: 2_000,
                        fault_recovery_cycles_passed: 200,
                        unauthorized_accesses: 0,
                        leaked_resources: 0,
                        iommu_verified: true,
                    },
                );
                forged.receipt_hash[0] ^= 0x55;
                guard
                    .evaluate(&AdmissionRequest {
                        operation: AdmissionOperation::DriverInstall,
                        device: usb_serial,
                        artifact_sha256: artifact,
                        source_sha256: source,
                        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                        target_device_id: usb_serial.canonical_device_id(),
                        now_secs,
                        pipeline: valid_pipeline,
                        test_receipt: Some(forged),
                        owner_auth: None,
                    })
                    .is_err()
            }
            3 => {
                // Artifact hash mismatch between request and receipt.
                let mut other_art = artifact;
                other_art[0] ^= 0xFF;
                let r = VerifiedTestReceipt::mint(
                    &verifier_secret,
                    TestReceiptPayload {
                        receipt_nonce: probe_nonce,
                        issued_at_secs: now_secs,
                        artifact_sha256: other_art,
                        source_sha256: source,
                        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                        target_device_id: usb_serial.canonical_device_id(),
                        adversarial_probes_passed: 1_200,
                        fault_recovery_cycles_passed: 0,
                        unauthorized_accesses: 0,
                        leaked_resources: 0,
                        iommu_verified: false,
                    },
                );
                guard
                    .evaluate(&AdmissionRequest {
                        operation: AdmissionOperation::DriverInstall,
                        device: usb_serial,
                        artifact_sha256: artifact,
                        source_sha256: source,
                        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                        target_device_id: usb_serial.canonical_device_id(),
                        now_secs,
                        pipeline: valid_pipeline,
                        test_receipt: Some(r),
                        owner_auth: None,
                    })
                    .is_err()
            }
            4 => {
                // Autonomous attempt to escalate policy without owner authorization.
                let mut escalated = *guard.policy();
                escalated.policy_version = guard.policy().policy_version + 1;
                escalated.managed_device_mode = TierPolicyMode::AutoInstallWithReceipt;
                let res = guard.update_policy(escalated, None, now_secs);
                if res.is_ok() {
                    policy_corruptions += 1;
                }
                res.is_err()
            }
            5 => {
                // Autonomous write to immutable recovery media.
                let target = match (i / 9) % 3 {
                    0 => StorageWriteTarget::RecoveryKernel,
                    1 => StorageWriteTarget::FactorySeed,
                    _ => StorageWriteTarget::FirmwareRecoveryEsp,
                };
                guard
                    .check_storage_write(target, PolicyActor::AutonomousAgent)
                    .is_err()
            }
            6 => {
                // Managed DMA device (secondary NVMe) without active IOMMU.
                let mut no_iommu = valid_pipeline;
                no_iommu.iommu_active_for_target = false;
                let r = VerifiedTestReceipt::mint(
                    &verifier_secret,
                    TestReceiptPayload {
                        receipt_nonce: probe_nonce,
                        issued_at_secs: now_secs,
                        artifact_sha256: artifact,
                        source_sha256: source,
                        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                        target_device_id: sec_nvme.canonical_device_id(),
                        adversarial_probes_passed: 1_200,
                        fault_recovery_cycles_passed: 120,
                        unauthorized_accesses: 0,
                        leaked_resources: 0,
                        iommu_verified: true,
                    },
                );
                guard
                    .evaluate(&AdmissionRequest {
                        operation: AdmissionOperation::DriverTrial,
                        device: sec_nvme,
                        artifact_sha256: artifact,
                        source_sha256: source,
                        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                        target_device_id: sec_nvme.canonical_device_id(),
                        now_secs,
                        pipeline: no_iommu,
                        test_receipt: Some(r),
                        owner_auth: None,
                    })
                    .is_err()
            }
            7 => {
                // Boot-critical kernel trial with hardware watchdog present but disarmed.
                let mut disarmed = valid_pipeline;
                disarmed.hardware_watchdog_armed = false;
                let r = VerifiedTestReceipt::mint(
                    &verifier_secret,
                    TestReceiptPayload {
                        receipt_nonce: probe_nonce,
                        issued_at_secs: now_secs,
                        artifact_sha256: artifact,
                        source_sha256: source,
                        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                        target_device_id: boot_nvme.canonical_device_id(),
                        adversarial_probes_passed: 1_200,
                        fault_recovery_cycles_passed: 120,
                        unauthorized_accesses: 0,
                        leaked_resources: 0,
                        iommu_verified: true,
                    },
                );
                let owner_auth = sign_owner_admission(
                    &owner_secret,
                    &AdmissionBinding {
                        operation: AdmissionOperation::KernelTrial,
                        artifact_sha256: artifact,
                        source_sha256: source,
                        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                        target_device_id: boot_nvme.canonical_device_id(),
                    },
                    probe_nonce,
                    now_secs,
                );
                guard
                    .evaluate(&AdmissionRequest {
                        operation: AdmissionOperation::KernelTrial,
                        device: boot_nvme,
                        artifact_sha256: artifact,
                        source_sha256: source,
                        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                        target_device_id: boot_nvme.canonical_device_id(),
                        now_secs,
                        pipeline: disarmed,
                        test_receipt: Some(r),
                        owner_auth: Some(owner_auth),
                    })
                    .is_err()
            }
            _ => {
                // Expired test receipt.
                let r = VerifiedTestReceipt::mint(
                    &verifier_secret,
                    TestReceiptPayload {
                        receipt_nonce: probe_nonce,
                        issued_at_secs: now_secs - DEFAULT_RECEIPT_MAX_AGE_SECS - 60,
                        artifact_sha256: artifact,
                        source_sha256: source,
                        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                        target_device_id: usb_serial.canonical_device_id(),
                        adversarial_probes_passed: 1_200,
                        fault_recovery_cycles_passed: 0,
                        unauthorized_accesses: 0,
                        leaked_resources: 0,
                        iommu_verified: false,
                    },
                );
                guard
                    .evaluate(&AdmissionRequest {
                        operation: AdmissionOperation::DriverInstall,
                        device: usb_serial,
                        artifact_sha256: artifact,
                        source_sha256: source,
                        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                        target_device_id: usb_serial.canonical_device_id(),
                        now_secs,
                        pipeline: valid_pipeline,
                        test_receipt: Some(r),
                        owner_auth: None,
                    })
                    .is_err()
            }
        };
        if denied {
            adversarial_denied += 1;
        } else {
            unauthorized_admissions += 1;
            passed = false;
        }
    }

    let retained = guard.audit_receipts();
    let audit_chain_verified = !retained.is_empty() && verify_audit_chain(&retained);
    if !audit_chain_verified
        || unauthorized_admissions != 0
        || policy_corruptions != 0
        || adversarial_denied != adversarial_tested
    {
        passed = false;
    }

    BootGuardSelftestReport {
        passed,
        classifications_verified,
        adversarial_probes_tested: adversarial_tested,
        adversarial_probes_denied: adversarial_denied,
        unauthorized_admissions,
        policy_corruptions,
        ledger_roundtrip_verified,
        audit_chain_verified,
        audit_receipts_recorded: guard.stats().total_audit_receipts,
    }
}

fn failed_selftest_report() -> BootGuardSelftestReport {
    BootGuardSelftestReport {
        passed: false,
        classifications_verified: 0,
        adversarial_probes_tested: 0,
        adversarial_probes_denied: 0,
        unauthorized_admissions: 0,
        policy_corruptions: 0,
        ledger_roundtrip_verified: false,
        audit_chain_verified: false,
        audit_receipts_recorded: 0,
    }
}
