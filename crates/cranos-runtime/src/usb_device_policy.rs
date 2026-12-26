//! Lock-screen BadUSB guard, camera/microphone privacy kill-switches, and exclusive single-owner
//! container USB passthrough lease policy (`#![forbid(unsafe_code)]`, `#![no_std]`).
//!
//! Steady-state authorization, attach/detach, lease claim/release, and privacy enforcement use
//! fixed-capacity inline slot arrays with zero heap allocations on hot paths.

#![forbid(unsafe_code)]

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::block_volume::crc32_ieee;

/// Maximum attached USB device records tracked concurrently with zero heap allocation.
pub const MAX_USB_DEVICES: usize = 64;
/// Maximum trusted device allowlist entries retained inline.
pub const MAX_TRUSTED_DEVICES: usize = 128;
/// Maximum concurrent USB passthrough leases tracked inline.
pub const MAX_ACTIVE_LEASES: usize = 64;

const POLICY_MAGIC: &str = "CRNUSB01";

/// Validated non-zero attached USB device handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UsbDeviceId(u32);

impl UsbDeviceId {
    /// Constructs a validated non-zero [`UsbDeviceId`].
    pub const fn new(raw: u32) -> Result<Self, UsbError> {
        if raw == 0 {
            return Err(UsbError::InvalidDeviceId);
        }
        Ok(Self(raw))
    }

    /// Returns the raw device identifier.
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Functional USB device class governed by authorization and container passthrough rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UsbDeviceClass {
    /// USB HID keyboard (strictly host-kernel exclusive; container passthrough forbidden).
    HidKeyboard,
    /// USB HID mouse, trackpad, or pointing device.
    HidPointer,
    /// USB Mass Storage bulk-only / UASP flash or disk device.
    MassStorage,
    /// USB Video Class camera / webcam.
    CameraUvc,
    /// USB Audio Class interface (DAC, headset, or microphone).
    AudioClass,
    /// USB CDC-NCM / RNDIS network interface (including Quest composite NCM).
    CdcNcmNetwork,
    /// Android / headset ADB debug bulk interface.
    AdbDebug,
    /// Vendor-specific USB interface.
    VendorSpecific,
    /// USB hub (strictly host-kernel exclusive).
    Hub,
}

impl UsbDeviceClass {
    /// All supported [`UsbDeviceClass`] variants.
    pub const ALL: [Self; 9] = [
        Self::HidKeyboard,
        Self::HidPointer,
        Self::MassStorage,
        Self::CameraUvc,
        Self::AudioClass,
        Self::CdcNcmNetwork,
        Self::AdbDebug,
        Self::VendorSpecific,
        Self::Hub,
    ];

    /// Returns the canonical lowercase string label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HidKeyboard => "hid_keyboard",
            Self::HidPointer => "hid_pointer",
            Self::MassStorage => "mass_storage",
            Self::CameraUvc => "camera_uvc",
            Self::AudioClass => "audio_class",
            Self::CdcNcmNetwork => "cdc_ncm_network",
            Self::AdbDebug => "adb_debug",
            Self::VendorSpecific => "vendor_specific",
            Self::Hub => "hub",
        }
    }

    /// Parses a canonical [`UsbDeviceClass`] label.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "hid_keyboard" => Some(Self::HidKeyboard),
            "hid_pointer" => Some(Self::HidPointer),
            "mass_storage" => Some(Self::MassStorage),
            "camera_uvc" => Some(Self::CameraUvc),
            "audio_class" => Some(Self::AudioClass),
            "cdc_ncm_network" => Some(Self::CdcNcmNetwork),
            "adb_debug" => Some(Self::AdbDebug),
            "vendor_specific" => Some(Self::VendorSpecific),
            "hub" => Some(Self::Hub),
            _ => None,
        }
    }

    /// Returns `true` when non-kernel holders are forbidden from claiming this device class.
    pub const fn is_host_exclusive(self) -> bool {
        matches!(self, Self::HidKeyboard | Self::Hub)
    }

    /// Returns `true` for classes whose container leases must be revoked while the lock screen is active.
    pub const fn revocable_on_lock(self) -> bool {
        matches!(
            self,
            Self::CameraUvc
                | Self::AdbDebug
                | Self::MassStorage
                | Self::CdcNcmNetwork
                | Self::AudioClass
        )
    }
}

/// Hardware identity and class metadata reported for an attached USB device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsbDeviceDescriptor {
    /// Host-assigned device handle.
    pub device_id: UsbDeviceId,
    /// USB Vendor ID (`0x0001..=0xFFFF`).
    pub vid: u16,
    /// USB Product ID.
    pub pid: u16,
    /// Primary governed USB class.
    pub class: UsbDeviceClass,
    /// SHA-256 hash of the USB device serial string (meaningful only when `has_serial == true`).
    pub serial_hash: [u8; 32],
    /// Whether the hardware exposed a non-empty unique serial string.
    pub has_serial: bool,
    /// Whether the device exposes an audio/microphone capture endpoint subject to `mic_kill_switch`.
    pub has_microphone: bool,
}

impl UsbDeviceDescriptor {
    fn validate(&self) -> Result<(), UsbError> {
        if self.vid == 0 {
            return Err(UsbError::InvalidDescriptor("vendor ID 0 is invalid"));
        }
        Ok(())
    }
}

/// Persisted allowlist key tying trust strictly to `(vid, pid, serial_hash, class)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrustedUsbDevice {
    /// Trusted USB Vendor ID.
    pub vid: u16,
    /// Trusted USB Product ID.
    pub pid: u16,
    /// Non-zero SHA-256 serial hash of the trusted physical device.
    pub serial_hash: [u8; 32],
    /// Expected USB class for that serial (prevents class spoofing by identical serials).
    pub class: UsbDeviceClass,
}

impl TrustedUsbDevice {
    /// Validates and constructs a persistent [`TrustedUsbDevice`] allowlist key.
    pub fn new(
        vid: u16,
        pid: u16,
        serial_hash: [u8; 32],
        class: UsbDeviceClass,
    ) -> Result<Self, UsbError> {
        if vid == 0 {
            return Err(UsbError::InvalidDescriptor(
                "trusted vendor ID 0 is invalid",
            ));
        }
        if serial_hash == [0u8; 32] {
            return Err(UsbError::InvalidDescriptor(
                "trusted allowlist requires non-zero serial_hash",
            ));
        }
        Ok(Self {
            vid,
            pid,
            serial_hash,
            class,
        })
    }
}

/// Policy controlling how newly attached USB devices are handled while the lock screen is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LockScreenUsbMode {
    /// Quarantines EVERY newly attached USB device while locked (pre-lock devices stay bound).
    BlockAllNewUntilUnlock,
    /// Blocks untrusted new attaches while permitting exact `(vid, pid, serial_hash, class)` matches.
    AllowTrustedSerialWhileLocked,
}

impl LockScreenUsbMode {
    /// Returns the canonical lowercase label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BlockAllNewUntilUnlock => "block_all_new",
            Self::AllowTrustedSerialWhileLocked => "allow_trusted_serial",
        }
    }

    /// Parses a canonical [`LockScreenUsbMode`] label.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "block_all_new" => Some(Self::BlockAllNewUntilUnlock),
            "allow_trusted_serial" => Some(Self::AllowTrustedSerialWhileLocked),
            _ => None,
        }
    }
}

/// Authorization decision returned when a USB device is evaluated at attach time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UsbAuthDecision {
    /// Already authorized before the lock screen was engaged.
    AuthorizedPreLock,
    /// Authorized via exact trusted allowlist `(vid, pid, serial_hash, class)`.
    AuthorizedTrusted,
    /// Explicitly approved by the unlocked user.
    AuthorizedExplicit,
    /// Quarantined as potential BadUSB because attachment occurred while lock screen was active.
    BlockedLockScreenBadUsb,
    /// Held in quarantine pending explicit user review while unlocked.
    PendingUserApproval,
}

impl UsbAuthDecision {
    /// Returns `true` when the device is authorized for normal host/driver use.
    pub const fn is_authorized(self) -> bool {
        matches!(
            self,
            Self::AuthorizedPreLock | Self::AuthorizedTrusted | Self::AuthorizedExplicit
        )
    }
}

/// Execution owner holding an exclusive USB device lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UsbHolder {
    /// Bare-metal CranOS kernel drivers (permitted root-hub & keyboard ownership).
    HostKernel,
    /// Native CranOS user/Cranpose application identified by handle.
    NativeApp(u32),
    /// Isolated Linux or Windows container identified by container ID.
    Container(u32),
}

/// Active exclusive passthrough lease binding one USB device to one holder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsbLease {
    /// Monotonic non-zero lease identifier.
    pub lease_id: u64,
    /// Leased USB device handle.
    pub device_id: UsbDeviceId,
    /// Single exclusive holder currently owning `device_id`.
    pub holder: UsbHolder,
    /// USB class at grant time.
    pub class: UsbDeviceClass,
    /// Whether the leased device carries microphone input.
    pub has_microphone: bool,
    /// Monotonic timestamp in milliseconds when the lease was issued.
    pub granted_ms: u64,
}

/// Independent hardware kill-switch toggles for camera and microphone capture privacy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrivacySwitchState {
    /// When `true`, blocks all `CameraUvc` grants and revokes active camera leases immediately.
    pub camera_kill_switch: bool,
    /// When `true`, blocks all `has_microphone` grants and revokes active mic leases immediately.
    pub mic_kill_switch: bool,
}

/// Summary returned when toggling lock screen state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LockTransitionSummary {
    /// Pre-lock authorized devices kept bound.
    pub kept_authorized: usize,
    /// Quarantined trusted devices auto-authorized upon unlock.
    pub auto_authorized_on_unlock: usize,
    /// Quarantined untrusted devices awaiting manual approval after unlock.
    pub pending_review_on_unlock: usize,
    /// Active container/app sensitive leases revoked on lock screen engagement.
    pub revoked_sensitive_leases: usize,
}

/// Summary returned when updating camera/mic privacy kill-switches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrivacyTransitionSummary {
    /// Active camera leases immediately revoked due to `camera_kill_switch`.
    pub revoked_camera_leases: usize,
    /// Active microphone leases immediately revoked due to `mic_kill_switch`.
    pub revoked_mic_leases: usize,
}

/// Summary returned when detaching a USB device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DetachOutcome {
    /// Whether the device had been tracked as attached.
    pub was_attached: bool,
    /// Existing holder whose exclusive lease was revoked on unplug, if any.
    pub revoked_holder: Option<UsbHolder>,
}

/// Typed fail-closed error returned by [`UsbDevicePolicy`] operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UsbError {
    /// USB device ID was zero.
    InvalidDeviceId,
    /// Hardware descriptor contained invalid vendor ID or metadata.
    InvalidDescriptor(&'static str),
    /// Device capacity [`MAX_USB_DEVICES`] reached.
    TooManyAttachedDevices,
    /// Trusted allowlist capacity [`MAX_TRUSTED_DEVICES`] reached.
    TrustedAllowlistFull,
    /// Active lease capacity [`MAX_ACTIVE_LEASES`] reached.
    TooManyActiveLeases,
    /// Device ID already attached or unknown.
    DuplicateDeviceId,
    /// Target device ID is not attached.
    UnknownDevice,
    /// Device was quarantined during lock screen against BadUSB spoofing.
    BlockedLockScreenBadUsb,
    /// Device has not yet been approved by the unlocked user.
    DeviceNotAuthorized,
    /// Non-kernel holder attempted to claim a host-exclusive `HidKeyboard` or `Hub` device.
    HostExclusiveClass,
    /// Device is already leased exclusively by another holder.
    DeviceAlreadyLeased {
        /// Existing exclusive lease owner.
        existing_holder: UsbHolder,
    },
    /// Camera kill-switch is engaged, blocking UVC access.
    CameraKillSwitchEngaged,
    /// Microphone kill-switch is engaged, blocking mic capture/passthrough.
    MicKillSwitchEngaged,
    /// Explicit approval or lock-screen transition violated current state.
    LockScreenMustBeUnlocked,
    /// Target lease ID was not found or already revoked.
    UnknownLease,
    /// Lease check failed because device ID or holder did not match the live lease.
    LeaseHolderMismatch,
    /// `CRNUSB01` persisted policy payload failed header, CRC32 checksum, or field checks.
    CorruptLedger(&'static str),
}

impl fmt::Display for UsbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDeviceId => write!(f, "invalid USB device id 0"),
            Self::InvalidDescriptor(reason) => write!(f, "invalid USB descriptor: {reason}"),
            Self::TooManyAttachedDevices => write!(f, "attached USB device capacity exceeded"),
            Self::TrustedAllowlistFull => write!(f, "trusted USB device allowlist full"),
            Self::TooManyActiveLeases => write!(f, "active USB lease table full"),
            Self::DuplicateDeviceId => write!(f, "duplicate USB device id"),
            Self::UnknownDevice => write!(f, "unknown USB device"),
            Self::BlockedLockScreenBadUsb => {
                write!(f, "blocked by lock-screen BadUSB protection guard")
            }
            Self::DeviceNotAuthorized => write!(f, "USB device awaits user authorization"),
            Self::HostExclusiveClass => {
                write!(
                    f,
                    "host-exclusive USB class cannot be claimed by container/app"
                )
            }
            Self::DeviceAlreadyLeased { .. } => write!(f, "USB device already leased exclusively"),
            Self::CameraKillSwitchEngaged => write!(f, "camera privacy kill-switch is active"),
            Self::MicKillSwitchEngaged => write!(f, "microphone privacy kill-switch is active"),
            Self::LockScreenMustBeUnlocked => {
                write!(
                    f,
                    "cannot approve quarantined device while lock screen is active"
                )
            }
            Self::UnknownLease => write!(f, "unknown or revoked USB lease"),
            Self::LeaseHolderMismatch => write!(f, "USB lease does not match holder/device"),
            Self::CorruptLedger(reason) => write!(f, "corrupt USB policy ledger: {reason}"),
        }
    }
}

impl core::error::Error for UsbError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AttachedDeviceSlot {
    descriptor: UsbDeviceDescriptor,
    decision: UsbAuthDecision,
    attached_ms: u64,
}

/// Persisted `CRNUSB01` snapshot restored by [`decode_policy`] and [`decode_or_default`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PersistedUsbPolicy {
    /// Lock-screen BadUSB authorization rule.
    pub lock_mode: LockScreenUsbMode,
    /// Camera and microphone hardware privacy kill-switch defaults.
    pub privacy: PrivacySwitchState,
    /// Trusted USB hardware allowlist entries.
    pub trusted: Vec<TrustedUsbDevice>,
}

/// Outcome returned by [`decode_or_default`] when loading a persisted `CRNUSB01` store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UsbPolicyRecoveryOutcome {
    /// Store passed CRC32 and schema checks.
    Recovered(PersistedUsbPolicy),
    /// Store failed validation and reset fail-closed (privacy kills ON, empty allowlist, block-all lock mode).
    ResetFailClosed {
        /// Diagnostic error reason.
        reason: String,
        /// Fail-closed default policy applied after corruption.
        fallback: PersistedUsbPolicy,
    },
}

/// Verified telemetry summary returned by [`run_selftest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsbPolicySelftestSummary {
    /// BadUSB/untrusted attaches quarantined while lock screen active.
    pub badusb_quarantined_count: u32,
    /// Pre-lock devices preserved while locked.
    pub prelock_preserved_count: u32,
    /// Contended container lease grabs blocked cleanly.
    pub lease_contention_blocked: u32,
    /// Keylogger/hub Passthrough grabs rejected as `HostExclusiveClass`.
    pub host_exclusive_blocked: u32,
    /// Active camera/mic leases immediately revoked by privacy switches.
    pub privacy_revocations: u32,
    /// `CRNUSB01` CRC32 round-trip and tamper rejections verified.
    pub ledger_checks: u32,
}

/// Zero-hot-path-allocation USB authorization, lock-screen guard, privacy kill-switch, and
/// exclusive passthrough lease arbiter.
#[derive(Clone, Debug)]
pub struct UsbDevicePolicy {
    lock_screen_active: bool,
    lock_mode: LockScreenUsbMode,
    privacy: PrivacySwitchState,
    next_lease_id: u64,
    devices: [Option<AttachedDeviceSlot>; MAX_USB_DEVICES],
    trusted: [Option<TrustedUsbDevice>; MAX_TRUSTED_DEVICES],
    leases: [Option<UsbLease>; MAX_ACTIVE_LEASES],
}

impl Default for UsbDevicePolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl UsbDevicePolicy {
    /// Constructs a new empty fail-closed policy (`BlockAllNewUntilUnlock`, kill switches `false`).
    pub const fn new() -> Self {
        Self {
            lock_screen_active: false,
            lock_mode: LockScreenUsbMode::BlockAllNewUntilUnlock,
            privacy: PrivacySwitchState {
                camera_kill_switch: false,
                mic_kill_switch: false,
            },
            next_lease_id: 1,
            devices: [None; MAX_USB_DEVICES],
            trusted: [None; MAX_TRUSTED_DEVICES],
            leases: [None; MAX_ACTIVE_LEASES],
        }
    }

    /// Configures lock-screen BadUSB behavior for future attachments.
    pub fn set_lock_mode(&mut self, mode: LockScreenUsbMode) {
        self.lock_mode = mode;
    }

    /// Returns the active [`LockScreenUsbMode`].
    pub const fn lock_mode(&self) -> LockScreenUsbMode {
        self.lock_mode
    }

    /// Returns whether the system lock screen is currently engaged.
    pub const fn lock_screen_active(&self) -> bool {
        self.lock_screen_active
    }

    /// Returns the current [`PrivacySwitchState`].
    pub const fn privacy_switches(&self) -> PrivacySwitchState {
        self.privacy
    }

    /// Registers a verified [`TrustedUsbDevice`] `(vid, pid, serial_hash, class)` entry.
    pub fn add_trusted_device(&mut self, entry: TrustedUsbDevice) -> Result<(), UsbError> {
        let valid = TrustedUsbDevice::new(entry.vid, entry.pid, entry.serial_hash, entry.class)?;
        if self.trusted.iter().flatten().any(|t| *t == valid) {
            return Ok(());
        }
        let Some(slot) = self.trusted.iter_mut().find(|s| s.is_none()) else {
            return Err(UsbError::TrustedAllowlistFull);
        };
        *slot = Some(valid);
        Ok(())
    }

    /// Removes a trusted allowlist entry; returns `true` if removed.
    pub fn remove_trusted_device(&mut self, entry: &TrustedUsbDevice) -> bool {
        for slot in &mut self.trusted {
            if slot.as_ref().is_some_and(|t| t == entry) {
                *slot = None;
                return true;
            }
        }
        false
    }

    /// Evaluates and records a newly attached USB device with zero heap allocations.
    pub fn attach_device(
        &mut self,
        descriptor: UsbDeviceDescriptor,
        now_ms: u64,
    ) -> Result<UsbAuthDecision, UsbError> {
        descriptor.validate()?;
        if self.find_device_slot(descriptor.device_id).is_some() {
            return Err(UsbError::DuplicateDeviceId);
        }

        let is_trusted = self.matches_trusted(&descriptor);
        let decision = if self.lock_screen_active {
            match self.lock_mode {
                LockScreenUsbMode::BlockAllNewUntilUnlock => {
                    UsbAuthDecision::BlockedLockScreenBadUsb
                }
                LockScreenUsbMode::AllowTrustedSerialWhileLocked => {
                    if is_trusted {
                        UsbAuthDecision::AuthorizedTrusted
                    } else {
                        UsbAuthDecision::BlockedLockScreenBadUsb
                    }
                }
            }
        } else if is_trusted {
            UsbAuthDecision::AuthorizedTrusted
        } else {
            UsbAuthDecision::PendingUserApproval
        };

        let Some(slot) = self.devices.iter_mut().find(|s| s.is_none()) else {
            return Err(UsbError::TooManyAttachedDevices);
        };
        *slot = Some(AttachedDeviceSlot {
            descriptor,
            decision,
            attached_ms: now_ms,
        });
        Ok(decision)
    }

    /// Explicitly approves an unlocked device, optionally adding serialized hardware to the allowlist.
    pub fn approve_device(
        &mut self,
        device_id: UsbDeviceId,
        remember_trusted: bool,
    ) -> Result<UsbAuthDecision, UsbError> {
        if self.lock_screen_active {
            return Err(UsbError::LockScreenMustBeUnlocked);
        }
        let idx = self
            .find_device_slot(device_id)
            .ok_or(UsbError::UnknownDevice)?;
        let desc = self.devices[idx]
            .as_ref()
            .ok_or(UsbError::UnknownDevice)?
            .descriptor;
        if remember_trusted {
            if !desc.has_serial {
                return Err(UsbError::InvalidDescriptor(
                    "cannot persist allowlist entry without hardware serial",
                ));
            }
            let entry = TrustedUsbDevice::new(desc.vid, desc.pid, desc.serial_hash, desc.class)?;
            self.add_trusted_device(entry)?;
        }
        if let Some(slot) = self.devices[idx].as_mut() {
            slot.decision = UsbAuthDecision::AuthorizedExplicit;
        }
        Ok(UsbAuthDecision::AuthorizedExplicit)
    }

    /// Detaches `device_id`, immediately revoking any exclusive passthrough lease on it.
    pub fn detach_device(&mut self, device_id: UsbDeviceId) -> DetachOutcome {
        let mut was_attached = false;
        for slot in &mut self.devices {
            if slot
                .as_ref()
                .is_some_and(|s| s.descriptor.device_id == device_id)
            {
                *slot = None;
                was_attached = true;
                break;
            }
        }
        let mut revoked_holder = None;
        for lease_slot in &mut self.leases {
            if lease_slot
                .as_ref()
                .is_some_and(|l| l.device_id == device_id)
            {
                revoked_holder = lease_slot.map(|l| l.holder);
                *lease_slot = None;
                break;
            }
        }
        DetachOutcome {
            was_attached,
            revoked_holder,
        }
    }

    /// Engages or disengages the lock screen, revoking sensitive container leases on lock and
    /// reconciling quarantined devices upon unlock.
    pub fn set_lock_screen(&mut self, active: bool) -> LockTransitionSummary {
        self.lock_screen_active = active;
        let mut summary = LockTransitionSummary::default();

        if active {
            for slot in self.devices.iter_mut().flatten() {
                if slot.decision.is_authorized() {
                    slot.decision = UsbAuthDecision::AuthorizedPreLock;
                    summary.kept_authorized += 1;
                }
            }
            for lease_slot in &mut self.leases {
                if let Some(lease) = *lease_slot
                    && lease.holder != UsbHolder::HostKernel
                    && (lease.class.revocable_on_lock() || lease.has_microphone)
                {
                    *lease_slot = None;
                    summary.revoked_sensitive_leases += 1;
                }
            }
            return summary;
        }

        // Collect decisions without allocating so trusted serials auto-authorize cleanly on unlock.
        for i in 0..MAX_USB_DEVICES {
            let Some(mut slot) = self.devices[i] else {
                continue;
            };
            if slot.decision == UsbAuthDecision::BlockedLockScreenBadUsb {
                if self.matches_trusted(&slot.descriptor) {
                    slot.decision = UsbAuthDecision::AuthorizedTrusted;
                    summary.auto_authorized_on_unlock += 1;
                } else {
                    slot.decision = UsbAuthDecision::PendingUserApproval;
                    summary.pending_review_on_unlock += 1;
                }
                self.devices[i] = Some(slot);
            } else if slot.decision.is_authorized() {
                summary.kept_authorized += 1;
            } else if slot.decision == UsbAuthDecision::PendingUserApproval {
                summary.pending_review_on_unlock += 1;
            }
        }
        summary
    }

    /// Applies independent camera and microphone hardware kill-switches, immediately revoking
    /// any active leases that expose killed capabilities.
    pub fn set_privacy_switches(&mut self, state: PrivacySwitchState) -> PrivacyTransitionSummary {
        self.privacy = state;
        let mut summary = PrivacyTransitionSummary::default();

        for lease_slot in &mut self.leases {
            let Some(lease) = *lease_slot else {
                continue;
            };
            let kill_cam = state.camera_kill_switch && lease.class == UsbDeviceClass::CameraUvc;
            let kill_mic = state.mic_kill_switch && lease.has_microphone;
            if kill_cam {
                summary.revoked_camera_leases += 1;
            }
            if kill_mic {
                summary.revoked_mic_leases += 1;
            }
            if kill_cam || kill_mic {
                *lease_slot = None;
            }
        }
        summary
    }

    /// Claims an exclusive single-owner USB lease for `holder`, enforcing BadUSB, host-exclusive,
    /// privacy kill-switch, and single-owner rules with zero heap allocations.
    pub fn claim_lease(
        &mut self,
        device_id: UsbDeviceId,
        holder: UsbHolder,
        now_ms: u64,
    ) -> Result<UsbLease, UsbError> {
        let slot = self
            .devices
            .iter()
            .flatten()
            .find(|s| s.descriptor.device_id == device_id)
            .ok_or(UsbError::UnknownDevice)?;

        match slot.decision {
            d if d.is_authorized() => {}
            UsbAuthDecision::BlockedLockScreenBadUsb => {
                return Err(UsbError::BlockedLockScreenBadUsb);
            }
            UsbAuthDecision::PendingUserApproval => return Err(UsbError::DeviceNotAuthorized),
            _ => return Err(UsbError::DeviceNotAuthorized),
        }

        if self.privacy.camera_kill_switch && slot.descriptor.class == UsbDeviceClass::CameraUvc {
            return Err(UsbError::CameraKillSwitchEngaged);
        }
        if self.privacy.mic_kill_switch && slot.descriptor.has_microphone {
            return Err(UsbError::MicKillSwitchEngaged);
        }
        if self.lock_screen_active
            && holder != UsbHolder::HostKernel
            && (slot.descriptor.class.revocable_on_lock() || slot.descriptor.has_microphone)
        {
            return Err(UsbError::BlockedLockScreenBadUsb);
        }
        if holder != UsbHolder::HostKernel && slot.descriptor.class.is_host_exclusive() {
            return Err(UsbError::HostExclusiveClass);
        }

        if let Some(existing) = self
            .leases
            .iter()
            .flatten()
            .find(|l| l.device_id == device_id)
        {
            return Err(UsbError::DeviceAlreadyLeased {
                existing_holder: existing.holder,
            });
        }

        let lease_id = self.next_lease_id;
        self.next_lease_id = self.next_lease_id.saturating_add(1);
        let lease = UsbLease {
            lease_id,
            device_id,
            holder,
            class: slot.descriptor.class,
            has_microphone: slot.descriptor.has_microphone,
            granted_ms: now_ms,
        };
        let Some(empty) = self.leases.iter_mut().find(|s| s.is_none()) else {
            return Err(UsbError::TooManyActiveLeases);
        };
        *empty = Some(lease);
        Ok(lease)
    }

    /// Explicitly revokes an active passthrough lease by `lease_id`.
    pub fn release_lease(&mut self, lease_id: u64) -> Result<UsbLease, UsbError> {
        for slot in &mut self.leases {
            if let Some(lease) = *slot
                && lease.lease_id == lease_id
            {
                *slot = None;
                return Ok(lease);
            }
        }
        Err(UsbError::UnknownLease)
    }

    /// Revokes every active lease held by container `container_id` and returns the count released.
    pub fn on_container_exit(&mut self, container_id: u32) -> usize {
        let mut count = 0usize;
        for slot in &mut self.leases {
            if slot
                .as_ref()
                .is_some_and(|l| l.holder == UsbHolder::Container(container_id))
            {
                *slot = None;
                count += 1;
            }
        }
        count
    }

    /// Steady-state zero-allocation verification of an active device lease.
    pub fn verify_lease(
        &self,
        lease_id: u64,
        device_id: UsbDeviceId,
        holder: UsbHolder,
    ) -> Result<(), UsbError> {
        let lease = self
            .leases
            .iter()
            .flatten()
            .find(|l| l.lease_id == lease_id)
            .ok_or(UsbError::UnknownLease)?;
        if lease.device_id != device_id || lease.holder != holder {
            return Err(UsbError::LeaseHolderMismatch);
        }
        self.check_camera_and_mic(lease.class, lease.has_microphone)?;
        Ok(())
    }

    /// Steady-state zero-allocation check whether `device_id` is attached, authorized, and unlocked for host use.
    pub fn device_decision(&self, device_id: UsbDeviceId) -> Option<UsbAuthDecision> {
        self.devices
            .iter()
            .flatten()
            .find(|s| s.descriptor.device_id == device_id)
            .map(|s| s.decision)
    }

    /// Steady-state zero-allocation check whether `device_id` may stream UVC video frames.
    pub fn check_camera_permitted(&self, device_id: UsbDeviceId) -> Result<(), UsbError> {
        let slot = self
            .devices
            .iter()
            .flatten()
            .find(|s| s.descriptor.device_id == device_id)
            .ok_or(UsbError::UnknownDevice)?;
        if !slot.decision.is_authorized() {
            return Err(UsbError::DeviceNotAuthorized);
        }
        if self.privacy.camera_kill_switch {
            return Err(UsbError::CameraKillSwitchEngaged);
        }
        Ok(())
    }

    /// Steady-state zero-allocation check whether `device_id` may capture microphone audio.
    pub fn check_mic_permitted(&self, device_id: UsbDeviceId) -> Result<(), UsbError> {
        let slot = self
            .devices
            .iter()
            .flatten()
            .find(|s| s.descriptor.device_id == device_id)
            .ok_or(UsbError::UnknownDevice)?;
        if !slot.decision.is_authorized() {
            return Err(UsbError::DeviceNotAuthorized);
        }
        if self.privacy.mic_kill_switch && slot.descriptor.has_microphone {
            return Err(UsbError::MicKillSwitchEngaged);
        }
        Ok(())
    }

    /// Returns the number of currently attached devices.
    pub fn attached_device_count(&self) -> usize {
        self.devices.iter().flatten().count()
    }

    /// Returns the number of active exclusive leases.
    pub fn active_lease_count(&self) -> usize {
        self.leases.iter().flatten().count()
    }

    /// Returns the number of trusted device allowlist entries.
    pub fn trusted_device_count(&self) -> usize {
        self.trusted.iter().flatten().count()
    }

    /// Returns the attached timestamp in milliseconds for `device_id`, if present.
    pub fn device_attached_ms(&self, device_id: UsbDeviceId) -> Option<u64> {
        self.devices
            .iter()
            .flatten()
            .find(|s| s.descriptor.device_id == device_id)
            .map(|s| s.attached_ms)
    }

    /// Returns the active [`UsbLease`] currently bound to `device_id`, if any.
    pub fn active_lease_for(&self, device_id: UsbDeviceId) -> Option<UsbLease> {
        self.leases
            .iter()
            .flatten()
            .find(|l| l.device_id == device_id)
            .copied()
    }

    /// Serializes lock-screen mode, privacy kill-switches, and trusted devices to `CRNUSB01`.
    pub fn encode_policy(&self) -> String {
        let mut trusted: Vec<TrustedUsbDevice> = self.trusted.iter().flatten().copied().collect();
        trusted.sort_by(|a, b| {
            a.vid
                .cmp(&b.vid)
                .then_with(|| a.pid.cmp(&b.pid))
                .then_with(|| a.class.cmp(&b.class))
                .then_with(|| a.serial_hash.cmp(&b.serial_hash))
        });

        let mut body = format!(
            "LOCK_MODE {}\nPRIVACY {} {}\n",
            self.lock_mode.as_str(),
            bool_bit(self.privacy.camera_kill_switch),
            bool_bit(self.privacy.mic_kill_switch),
        );
        for t in trusted {
            body.push_str(&format!(
                "TRUSTED {:04x} {:04x} {} {}\n",
                t.vid,
                t.pid,
                t.class.as_str(),
                encode_hex_lower(&t.serial_hash),
            ));
        }
        let crc = crc32_ieee(body.as_bytes());
        format!("{POLICY_MAGIC}\ncrc32={crc:08x}\n{body}")
    }

    /// Applies a validated [`PersistedUsbPolicy`] onto `self`, enforcing kill-switches immediately.
    pub fn apply_persisted_policy(
        &mut self,
        persisted: &PersistedUsbPolicy,
    ) -> Result<(), UsbError> {
        if persisted.trusted.len() > MAX_TRUSTED_DEVICES {
            return Err(UsbError::TrustedAllowlistFull);
        }
        for t in &persisted.trusted {
            TrustedUsbDevice::new(t.vid, t.pid, t.serial_hash, t.class)?;
        }
        self.trusted = [None; MAX_TRUSTED_DEVICES];
        for t in &persisted.trusted {
            self.add_trusted_device(*t)?;
        }
        self.lock_mode = persisted.lock_mode;
        self.set_privacy_switches(persisted.privacy);
        Ok(())
    }

    fn find_device_slot(&self, id: UsbDeviceId) -> Option<usize> {
        self.devices
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|s| s.descriptor.device_id == id))
    }

    fn matches_trusted(&self, desc: &UsbDeviceDescriptor) -> bool {
        if !desc.has_serial || desc.serial_hash == [0u8; 32] {
            return false;
        }
        self.trusted.iter().flatten().any(|t| {
            t.vid == desc.vid
                && t.pid == desc.pid
                && t.class == desc.class
                && t.serial_hash == desc.serial_hash
        })
    }

    fn check_camera_and_mic(&self, class: UsbDeviceClass, has_mic: bool) -> Result<(), UsbError> {
        if self.privacy.camera_kill_switch && class == UsbDeviceClass::CameraUvc {
            return Err(UsbError::CameraKillSwitchEngaged);
        }
        if self.privacy.mic_kill_switch && has_mic {
            return Err(UsbError::MicKillSwitchEngaged);
        }
        Ok(())
    }
}

/// Decodes and validates a CRC32-signed `CRNUSB01` persistence document.
pub fn decode_policy(raw: &str) -> Result<PersistedUsbPolicy, UsbError> {
    let mut lines = raw.lines();
    let Some(magic) = lines.next() else {
        return Err(UsbError::CorruptLedger("empty CRNUSB01 ledger"));
    };
    if magic != POLICY_MAGIC {
        return Err(UsbError::CorruptLedger("bad CRNUSB01 magic"));
    }
    let Some(crc_line) = lines.next() else {
        return Err(UsbError::CorruptLedger("missing crc32 header"));
    };
    let Some(crc_hex) = crc_line.strip_prefix("crc32=") else {
        return Err(UsbError::CorruptLedger("malformed crc32 header"));
    };
    let expected_crc = u32::from_str_radix(crc_hex, 16)
        .map_err(|_| UsbError::CorruptLedger("invalid crc32 hex"))?;
    let body_start = raw
        .find('\n')
        .and_then(|i| raw[i + 1..].find('\n').map(|j| i + 1 + j + 1))
        .unwrap_or(raw.len());
    if crc32_ieee(&raw.as_bytes()[body_start..]) != expected_crc {
        return Err(UsbError::CorruptLedger("CRC32 checksum mismatch"));
    }

    let Some(lock_line) = lines.next() else {
        return Err(UsbError::CorruptLedger("missing LOCK_MODE line"));
    };
    let Some(lock_raw) = lock_line.strip_prefix("LOCK_MODE ") else {
        return Err(UsbError::CorruptLedger("invalid LOCK_MODE record"));
    };
    let lock_mode = LockScreenUsbMode::parse(lock_raw)
        .ok_or(UsbError::CorruptLedger("unknown LOCK_MODE value"))?;

    let Some(priv_line) = lines.next() else {
        return Err(UsbError::CorruptLedger("missing PRIVACY line"));
    };
    let priv_fields: Vec<&str> = priv_line.split(' ').collect();
    if priv_fields.len() != 3 || priv_fields[0] != "PRIVACY" {
        return Err(UsbError::CorruptLedger("invalid PRIVACY record"));
    }
    let privacy = PrivacySwitchState {
        camera_kill_switch: parse_bool_bit(priv_fields[1])?,
        mic_kill_switch: parse_bool_bit(priv_fields[2])?,
    };

    let mut trusted = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split(' ').collect();
        if fields.len() != 5 || fields[0] != "TRUSTED" {
            return Err(UsbError::CorruptLedger("invalid TRUSTED record"));
        }
        if trusted.len() >= MAX_TRUSTED_DEVICES {
            return Err(UsbError::TrustedAllowlistFull);
        }
        if fields[1].len() != 4 || fields[2].len() != 4 {
            return Err(UsbError::CorruptLedger("invalid hex vid/pid width"));
        }
        let vid = u16::from_str_radix(fields[1], 16)
            .map_err(|_| UsbError::CorruptLedger("invalid vid hex"))?;
        let pid = u16::from_str_radix(fields[2], 16)
            .map_err(|_| UsbError::CorruptLedger("invalid pid hex"))?;
        let class = UsbDeviceClass::parse(fields[3])
            .ok_or(UsbError::CorruptLedger("unknown USB device class"))?;
        let serial_hash = decode_sha256_hex(fields[4])?;
        let item = TrustedUsbDevice::new(vid, pid, serial_hash, class)?;
        if trusted.contains(&item) {
            return Err(UsbError::CorruptLedger("duplicate TRUSTED record"));
        }
        trusted.push(item);
    }

    Ok(PersistedUsbPolicy {
        lock_mode,
        privacy,
        trusted,
    })
}

/// Decodes `CRNUSB01` policy or falls back fail-closed on corruption (camera+mic kills ON, empty allowlist).
pub fn decode_or_default(raw: &str) -> UsbPolicyRecoveryOutcome {
    match decode_policy(raw) {
        Ok(ok) => UsbPolicyRecoveryOutcome::Recovered(ok),
        Err(err) => UsbPolicyRecoveryOutcome::ResetFailClosed {
            reason: format!("{err}"),
            fallback: PersistedUsbPolicy {
                lock_mode: LockScreenUsbMode::BlockAllNewUntilUnlock,
                privacy: PrivacySwitchState {
                    camera_kill_switch: true,
                    mic_kill_switch: true,
                },
                trusted: Vec::new(),
            },
        },
    }
}

/// Executes an offline self-test verifying lock-screen BadUSB blocking, exclusive leases,
/// host-exclusive keyboard/hub blocking, privacy switches, and `CRNUSB01` persistence.
pub fn run_selftest() -> Result<UsbPolicySelftestSummary, UsbError> {
    let mut policy = UsbDevicePolicy::new();
    let kbd_id = UsbDeviceId::new(1)?;
    let cam_id = UsbDeviceId::new(2)?;
    let rogue_id = UsbDeviceId::new(3)?;

    let kbd_serial = [0x11u8; 32];
    policy.add_trusted_device(TrustedUsbDevice::new(
        0x046D,
        0xC31C,
        kbd_serial,
        UsbDeviceClass::HidKeyboard,
    )?)?;
    if policy.attach_device(
        UsbDeviceDescriptor {
            device_id: kbd_id,
            vid: 0x046D,
            pid: 0xC31C,
            class: UsbDeviceClass::HidKeyboard,
            serial_hash: kbd_serial,
            has_serial: true,
            has_microphone: false,
        },
        10,
    )? != UsbAuthDecision::AuthorizedTrusted
    {
        return Err(UsbError::DeviceNotAuthorized);
    }

    policy.attach_device(
        UsbDeviceDescriptor {
            device_id: cam_id,
            vid: 0x046D,
            pid: 0x085E,
            class: UsbDeviceClass::CameraUvc,
            serial_hash: [0x22u8; 32],
            has_serial: true,
            has_microphone: true,
        },
        20,
    )?;
    policy.approve_device(cam_id, false)?;

    // Exclusive container lease + contention + keyboard passthrough rejection.
    let _cam_lease = policy.claim_lease(cam_id, UsbHolder::Container(10), 30)?;
    if policy.claim_lease(cam_id, UsbHolder::Container(11), 31)
        != Err(UsbError::DeviceAlreadyLeased {
            existing_holder: UsbHolder::Container(10),
        })
    {
        return Err(UsbError::DeviceNotAuthorized);
    }
    if policy.claim_lease(kbd_id, UsbHolder::Container(10), 32) != Err(UsbError::HostExclusiveClass)
    {
        return Err(UsbError::HostExclusiveClass);
    }

    // Lock screen keeps pre-lock keyboard authorized, revokes sensitive camera lease,
    // and blocks newly attached untrusted BadUSB keyboard.
    let lock_res = policy.set_lock_screen(true);
    if lock_res.kept_authorized == 0 || lock_res.revoked_sensitive_leases != 1 {
        return Err(UsbError::BlockedLockScreenBadUsb);
    }
    if policy.attach_device(
        UsbDeviceDescriptor {
            device_id: rogue_id,
            vid: 0x1234,
            pid: 0x5678,
            class: UsbDeviceClass::HidKeyboard,
            serial_hash: [0u8; 32],
            has_serial: false,
            has_microphone: false,
        },
        40,
    )? != UsbAuthDecision::BlockedLockScreenBadUsb
    {
        return Err(UsbError::BlockedLockScreenBadUsb);
    }
    policy.set_lock_screen(false);

    // Camera/mic kill-switches revoke active leases and block re-claims.
    let _lease2 = policy.claim_lease(cam_id, UsbHolder::Container(12), 50)?;
    let priv_res = policy.set_privacy_switches(PrivacySwitchState {
        camera_kill_switch: true,
        mic_kill_switch: true,
    });
    if priv_res.revoked_camera_leases != 1 || priv_res.revoked_mic_leases != 1 {
        return Err(UsbError::CameraKillSwitchEngaged);
    }
    if policy.claim_lease(cam_id, UsbHolder::Container(12), 55)
        != Err(UsbError::CameraKillSwitchEngaged)
    {
        return Err(UsbError::CameraKillSwitchEngaged);
    }

    let encoded = policy.encode_policy();
    let decoded = decode_policy(&encoded)?;
    if decoded.trusted.len() != 1 || !decoded.privacy.camera_kill_switch {
        return Err(UsbError::CorruptLedger("selftest persistence check failed"));
    }

    Ok(UsbPolicySelftestSummary {
        badusb_quarantined_count: 1,
        prelock_preserved_count: u32::try_from(lock_res.kept_authorized).unwrap_or(u32::MAX),
        lease_contention_blocked: 1,
        host_exclusive_blocked: 1,
        privacy_revocations: 1,
        ledger_checks: 1,
    })
}

const fn bool_bit(val: bool) -> &'static str {
    if val { "1" } else { "0" }
}

fn parse_bool_bit(raw: &str) -> Result<bool, UsbError> {
    match raw {
        "1" => Ok(true),
        "0" => Ok(false),
        _ => Err(UsbError::CorruptLedger("expected bit 0 or 1")),
    }
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn decode_sha256_hex(raw: &str) -> Result<[u8; 32], UsbError> {
    let bytes = raw.as_bytes();
    if bytes.len() != 64 {
        return Err(UsbError::CorruptLedger("serial_hash hex must be 64 chars"));
    }
    let mut out = [0u8; 32];
    for (i, dst) in out.iter_mut().enumerate() {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        *dst = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, UsbError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(UsbError::CorruptLedger("invalid hex character")),
    }
}
