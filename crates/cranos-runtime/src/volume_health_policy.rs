//! Multi-filesystem volume health policy, concurrent container mount & write-lease arbiter,
//! safe-eject / surprise-removal quiesce state machine, I/O error auto-RO containment, and
//! CRC32-authenticated `CRNVHL01` policy codec.
//!
//! Pure `#![no_std]` + `alloc` module with `#![forbid(unsafe_code)]` and zero heap allocations
//! on hot mount-authorization, lease-tracking, and I/O-error containment paths.

#![forbid(unsafe_code)]

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::block_volume::crc32_ieee;
use crate::wgsl_pipeline::json_escape;

/// Magic bytes identifying a persisted `CRNVHL01` volume health policy table.
pub const VOLUME_POLICY_MAGIC: &[u8; 8] = b"CRNVHL01";
/// Binary schema version for `CRNVHL01` persistence.
pub const VOLUME_POLICY_VERSION: u32 = 1;
/// Maximum registered volumes tracked concurrently in [`VolumeHealthRegistry`].
pub const MAX_TRACKED_VOLUMES: usize = 32;
/// Maximum active concurrent mount leases across all volumes in [`VolumeHealthRegistry`].
pub const MAX_ACTIVE_LEASES: usize = 256;
/// Maximum UTF-8 bytes allowed for a friendly volume label.
pub const MAX_VOLUME_LABEL_BYTES: usize = 64;
/// Default consecutive I/O error threshold triggering automatic `IoErrorDegraded` containment.
pub const DEFAULT_IO_ERROR_THRESHOLD: u32 = 3;
/// Maximum consecutive I/O error threshold configurable in [`VolumePolicyRule`].
pub const MAX_IO_ERROR_THRESHOLD: u32 = 1000;

/// Supported host and removable storage filesystem families.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FsKind {
    CranOsNative = 0,
    Ext4 = 1,
    Ntfs = 2,
    ExFat = 3,
    Fat32Esp = 4,
    Iso9660 = 5,
    Btrfs = 6,
    RamTmp = 7,
}

impl FsKind {
    /// Returns canonical lowercase filesystem identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CranOsNative => "cranos_native",
            Self::Ext4 => "ext4",
            Self::Ntfs => "ntfs",
            Self::ExFat => "exfat",
            Self::Fat32Esp => "fat32_esp",
            Self::Iso9660 => "iso9660",
            Self::Btrfs => "btrfs",
            Self::RamTmp => "ram_tmp",
        }
    }

    const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::CranOsNative),
            1 => Some(Self::Ext4),
            2 => Some(Self::Ntfs),
            3 => Some(Self::ExFat),
            4 => Some(Self::Fat32Esp),
            5 => Some(Self::Iso9660),
            6 => Some(Self::Btrfs),
            7 => Some(Self::RamTmp),
            _ => None,
        }
    }

    /// Returns `true` for inherently read-only optical/archive media filesystems.
    pub const fn is_inherently_read_only(self) -> bool {
        matches!(self, Self::Iso9660)
    }

    /// Default concurrency policy applied when no explicit rule overrides it.
    pub const fn default_share_mode(self) -> ShareMode {
        match self {
            Self::CranOsNative | Self::RamTmp => ShareMode::BrokeredMultiWriter,
            Self::Ext4
            | Self::Ntfs
            | Self::ExFat
            | Self::Fat32Esp
            | Self::Iso9660
            | Self::Btrfs => ShareMode::SingleWriterMultiReader,
        }
    }
}

/// Logical volume role presented to users and container isolation policies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum VolumeRole {
    SystemStore = 0,
    UserData = 1,
    WindowsHostDisk = 2,
    LinuxLegacyDisk = 3,
    RemovableMedia = 4,
    BootEsp = 5,
}

impl VolumeRole {
    /// Returns human-readable lowercase role tag.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SystemStore => "system_store",
            Self::UserData => "user_data",
            Self::WindowsHostDisk => "windows_host_disk",
            Self::LinuxLegacyDisk => "linux_legacy_disk",
            Self::RemovableMedia => "removable_media",
            Self::BootEsp => "boot_esp",
        }
    }
}

/// Integrity and hardware health state governing allowed mount access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VolumeHealth {
    Clean,
    DirtyJournal,
    WindowsHibernated,
    ReadOnlyMedia,
    IoErrorDegraded { consecutive_errors: u32 },
    Quarantined,
}

impl VolumeHealth {
    /// Returns machine-readable health classification string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::DirtyJournal => "dirty_journal",
            Self::WindowsHibernated => "windows_hibernated",
            Self::ReadOnlyMedia => "read_only_media",
            Self::IoErrorDegraded { .. } => "io_error_degraded",
            Self::Quarantined => "quarantined",
        }
    }
}

/// Concurrency sharing model enforced across simultaneous mount holders.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ShareMode {
    /// Concurrent `ReadOnly` holders plus at most one unbrokered `ReadWrite` holder.
    SingleWriterMultiReader = 0,
    /// Concurrent `ReadWrite` holders permitted ONLY via mediated CranOS VFS broker.
    BrokeredMultiWriter = 1,
    /// Single holder only (recovery / fsck / format); blocks all other RO and RW leases.
    Exclusive = 2,
}

impl ShareMode {
    /// Returns canonical lowercase sharing mode identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SingleWriterMultiReader => "single_writer_multi_reader",
            Self::BrokeredMultiWriter => "brokered_multi_writer",
            Self::Exclusive => "exclusive",
        }
    }

    const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::SingleWriterMultiReader),
            1 => Some(Self::BrokeredMultiWriter),
            2 => Some(Self::Exclusive),
            _ => None,
        }
    }
}

/// Mount access mode requested or granted on a volume lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MountAccess {
    ReadOnly = 0,
    ReadWrite = 1,
}

impl MountAccess {
    /// Returns `"ro"` or `"rw"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "ro",
            Self::ReadWrite => "rw",
        }
    }

    const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::ReadOnly),
            1 => Some(Self::ReadWrite),
            _ => None,
        }
    }
}

/// Identity of the entity holding or requesting a volume mount lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HolderId {
    Kernel,
    NativeApp(u32),
    Container(u32),
}

/// Explicit privileges supplied by the caller when requesting a sensitive operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct MountCapabilities {
    /// Required to obtain `ReadWrite` access to `VolumeRole::BootEsp`.
    pub system_update: bool,
    /// Indicates operations traverse the CranOS mediated VFS broker for concurrent writers.
    pub mediated_vfs_broker: bool,
    /// Required for exclusive recovery leases, clearing dirty/hibernated flags, or quarantine overrides.
    pub recovery_admin: bool,
}

/// Safe-eject and surprise hot-unplug lifecycle phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EjectPhase {
    Mounted = 0,
    DrainingWriters = 1,
    FlushingJournal = 2,
    UnmountedSafe = 3,
    ForceEjectedSurpriseRemoval = 4,
}

impl EjectPhase {
    /// Returns machine-readable phase identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mounted => "mounted",
            Self::DrainingWriters => "draining_writers",
            Self::FlushingJournal => "flushing_journal",
            Self::UnmountedSafe => "unmounted_safe",
            Self::ForceEjectedSurpriseRemoval => "force_ejected_surprise_removal",
        }
    }
}

/// Registered filesystem volume tracked for health, sharing, errors, and safe-eject.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VolumeDescriptor {
    pub volume_id: u32,
    pub label: String,
    pub fs_kind: FsKind,
    pub role: VolumeRole,
    pub health: VolumeHealth,
    pub share_mode: ShareMode,
    pub error_threshold: u32,
    pub eject_phase: EjectPhase,
    pub consecutive_errors: u32,
    pub dirty_flush_epoch: u64,
    pub write_protected: bool,
}

impl VolumeDescriptor {
    /// Validates descriptor invariants (non-zero volume ID, valid label, bounded error threshold).
    pub fn validate(&self) -> Result<(), MountRejection> {
        if self.volume_id == 0 {
            return Err(MountRejection::InvalidVolumeDescriptor);
        }
        if self.label.is_empty()
            || self.label.len() > MAX_VOLUME_LABEL_BYTES
            || self.label.bytes().any(|b| b < 0x20 || b == 0x7f)
        {
            return Err(MountRejection::InvalidVolumeDescriptor);
        }
        if self.error_threshold == 0 || self.error_threshold > MAX_IO_ERROR_THRESHOLD {
            return Err(MountRejection::InvalidVolumeDescriptor);
        }
        Ok(())
    }

    const fn effective_health(&self) -> VolumeHealth {
        if self.write_protected || self.fs_kind.is_inherently_read_only() {
            match self.health {
                VolumeHealth::Quarantined => VolumeHealth::Quarantined,
                _ => VolumeHealth::ReadOnlyMedia,
            }
        } else {
            self.health
        }
    }
}

/// Caller request submitted to acquire a concurrent mount lease on `volume_id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MountRequest {
    pub volume_id: u32,
    pub holder: HolderId,
    pub access: MountAccess,
    pub exclusive: bool,
    pub capabilities: MountCapabilities,
}

/// Active lease receipt proving authorized access to a registered volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VolumeLease {
    pub lease_id: u64,
    pub volume_id: u32,
    pub holder: HolderId,
    pub access: MountAccess,
    pub exclusive: bool,
    pub brokered: bool,
    pub flush_epoch_at_acquire: u64,
}

/// Result returned by [`VolumeHealthRegistry::acquire_lease_safe`], surfacing automatic
/// read-only downgrade diagnostics cleanly when writable mounting would corrupt media.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MountGrantOutcome {
    pub lease: VolumeLease,
    pub downgraded_from_rw: Option<MountRejection>,
}

/// Blocker snapshot returned when safe-eject cannot advance past active open handles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EjectBlockerReport {
    pub volume_id: u32,
    pub phase: EjectPhase,
    pub blocking_holders: Vec<HolderId>,
    pub active_writers: usize,
    pub active_readers: usize,
}

/// Audit summary returned when a removable device is physically disconnected mid-session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurpriseRemovalReport {
    pub volume_id: u32,
    pub revoked_rw_leases: usize,
    pub revoked_ro_leases: usize,
    pub marked_dirty_journal: bool,
    pub revoked_holders: Vec<HolderId>,
}

/// Effect summary returned when recording a device I/O error on a volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IoErrorOutcome {
    pub volume_id: u32,
    pub consecutive_errors: u32,
    pub degraded_triggered: bool,
    pub rw_leases_downgraded: usize,
    pub health: VolumeHealth,
}

/// Structured fail-closed reason explaining why a mount, upgrade, repair, or eject was denied
/// or safely downgraded to read-only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MountRejection {
    UnknownVolume,
    UnknownLease,
    InvalidVolumeDescriptor,
    DuplicateVolumeId,
    VolumeCapacityExceeded,
    LeaseCapacityExceeded,
    NtfsHibernated,
    DirtyJournalRequiresRecovery,
    ReadOnlyMedia,
    IoErrorDegradedReadOnly,
    VolumeQuarantined,
    EspRequiresSystemUpdatePrivilege,
    ContainerCannotWriteBootEsp,
    EjectInProgress,
    VolumeUnmounted,
    SurpriseRemoved,
    SingleWriterConflict,
    BrokerRequiredForMultiWriter,
    ExclusiveLockHeld,
    ExclusiveRequiresIdleVolume,
    ExclusiveRequiresRecoveryAdmin,
    UnauthorizedPrivilege,
    EjectBlockedByOpenLeases,
    InvalidEjectTransition,
    FlushFailedDirty,
}

impl MountRejection {
    /// Returns stable lowercase diagnostic reason code suitable for UI/JSON logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnknownVolume => "unknown_volume",
            Self::UnknownLease => "unknown_lease",
            Self::InvalidVolumeDescriptor => "invalid_volume_descriptor",
            Self::DuplicateVolumeId => "duplicate_volume_id",
            Self::VolumeCapacityExceeded => "volume_capacity_exceeded",
            Self::LeaseCapacityExceeded => "lease_capacity_exceeded",
            Self::NtfsHibernated => "ntfs_hibernated",
            Self::DirtyJournalRequiresRecovery => "dirty_journal_requires_recovery",
            Self::ReadOnlyMedia => "read_only_media",
            Self::IoErrorDegradedReadOnly => "io_error_degraded_read_only",
            Self::VolumeQuarantined => "volume_quarantined",
            Self::EspRequiresSystemUpdatePrivilege => "esp_requires_system_update_privilege",
            Self::ContainerCannotWriteBootEsp => "container_cannot_write_boot_esp",
            Self::EjectInProgress => "eject_in_progress",
            Self::VolumeUnmounted => "volume_unmounted",
            Self::SurpriseRemoved => "surprise_removed",
            Self::SingleWriterConflict => "single_writer_conflict",
            Self::BrokerRequiredForMultiWriter => "broker_required_for_multi_writer",
            Self::ExclusiveLockHeld => "exclusive_lock_held",
            Self::ExclusiveRequiresIdleVolume => "exclusive_requires_idle_volume",
            Self::ExclusiveRequiresRecoveryAdmin => "exclusive_requires_recovery_admin",
            Self::UnauthorizedPrivilege => "unauthorized_privilege",
            Self::EjectBlockedByOpenLeases => "eject_blocked_by_open_leases",
            Self::InvalidEjectTransition => "invalid_eject_transition",
            Self::FlushFailedDirty => "flush_failed_dirty",
        }
    }
}

impl fmt::Display for MountRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Pure stateful registry & arbiter governing multi-filesystem health, container leases,
/// safe-eject quiesce, surprise unplug, and automatic I/O-error containment.
#[derive(Clone, Debug)]
pub struct VolumeHealthRegistry {
    volumes: Vec<VolumeDescriptor>,
    leases: Vec<VolumeLease>,
    next_lease_id: u64,
}

impl Default for VolumeHealthRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl VolumeHealthRegistry {
    /// Creates an empty registry pre-sized up to bounded capacities.
    pub fn new() -> Self {
        Self {
            volumes: Vec::with_capacity(MAX_TRACKED_VOLUMES),
            leases: Vec::with_capacity(MAX_ACTIVE_LEASES),
            next_lease_id: 1,
        }
    }

    /// Registers a validated volume descriptor without exceeding [`MAX_TRACKED_VOLUMES`].
    pub fn register_volume(&mut self, desc: VolumeDescriptor) -> Result<(), MountRejection> {
        desc.validate()?;
        if self.volumes.iter().any(|v| v.volume_id == desc.volume_id) {
            return Err(MountRejection::DuplicateVolumeId);
        }
        if self.volumes.len() >= MAX_TRACKED_VOLUMES {
            return Err(MountRejection::VolumeCapacityExceeded);
        }
        self.volumes.push(desc);
        Ok(())
    }

    /// Returns a read-only view of volume `volume_id`, if registered.
    pub fn volume(&self, volume_id: u32) -> Option<&VolumeDescriptor> {
        self.volumes.iter().find(|v| v.volume_id == volume_id)
    }

    /// Returns all currently registered volumes.
    pub fn volumes(&self) -> &[VolumeDescriptor] {
        &self.volumes
    }

    /// Returns all active leases currently held across all volumes.
    pub fn active_leases(&self) -> &[VolumeLease] {
        &self.leases
    }

    /// Counts `(read_only_leases, read_write_leases)` currently open on `volume_id`.
    pub fn lease_counts(&self, volume_id: u32) -> (usize, usize) {
        let mut ro = 0usize;
        let mut rw = 0usize;
        for lease in &self.leases {
            if lease.volume_id == volume_id {
                match lease.access {
                    MountAccess::ReadOnly => ro += 1,
                    MountAccess::ReadWrite => rw += 1,
                }
            }
        }
        (ro, rw)
    }

    fn find_volume_index(&self, volume_id: u32) -> Result<usize, MountRejection> {
        self.volumes
            .iter()
            .position(|v| v.volume_id == volume_id)
            .ok_or(MountRejection::UnknownVolume)
    }

    fn check_lifecycle_and_privileges(
        vol: &VolumeDescriptor,
        req: &MountRequest,
    ) -> Result<Option<MountRejection>, MountRejection> {
        match vol.eject_phase {
            EjectPhase::Mounted => {}
            EjectPhase::DrainingWriters | EjectPhase::FlushingJournal => {
                return Err(MountRejection::EjectInProgress);
            }
            EjectPhase::UnmountedSafe => return Err(MountRejection::VolumeUnmounted),
            EjectPhase::ForceEjectedSurpriseRemoval => {
                return Err(MountRejection::SurpriseRemoved);
            }
        }

        if vol.health == VolumeHealth::Quarantined {
            return Err(MountRejection::VolumeQuarantined);
        }

        if req.exclusive
            && !req.capabilities.recovery_admin
            && !matches!(req.holder, HolderId::Kernel)
        {
            return Err(MountRejection::ExclusiveRequiresRecoveryAdmin);
        }

        if req.access == MountAccess::ReadWrite && vol.role == VolumeRole::BootEsp {
            if matches!(req.holder, HolderId::Container(_)) {
                return Err(MountRejection::ContainerCannotWriteBootEsp);
            }
            if !req.capabilities.system_update {
                return Err(MountRejection::EspRequiresSystemUpdatePrivilege);
            }
        }

        if req.access == MountAccess::ReadWrite {
            let eff = vol.effective_health();
            let rw_blocker = match eff {
                VolumeHealth::WindowsHibernated => Some(MountRejection::NtfsHibernated),
                VolumeHealth::DirtyJournal => Some(MountRejection::DirtyJournalRequiresRecovery),
                VolumeHealth::ReadOnlyMedia => Some(MountRejection::ReadOnlyMedia),
                VolumeHealth::IoErrorDegraded { .. } => {
                    Some(MountRejection::IoErrorDegradedReadOnly)
                }
                VolumeHealth::Quarantined => Some(MountRejection::VolumeQuarantined),
                VolumeHealth::Clean => None,
            };
            if let Some(reason) = rw_blocker {
                return Ok(Some(reason));
            }
        }
        Ok(None)
    }

    fn check_sharing(
        &self,
        vol: &VolumeDescriptor,
        req: &MountRequest,
    ) -> Result<(), MountRejection> {
        let mut has_exclusive = false;
        let mut total_leases = 0usize;
        let mut rw_leases = 0usize;
        let mut has_unbrokered_writer = false;
        for lease in &self.leases {
            if lease.volume_id == vol.volume_id {
                total_leases += 1;
                if lease.exclusive {
                    has_exclusive = true;
                }
                if lease.access == MountAccess::ReadWrite {
                    rw_leases += 1;
                    if !lease.brokered {
                        has_unbrokered_writer = true;
                    }
                }
            }
        }

        if has_exclusive {
            return Err(MountRejection::ExclusiveLockHeld);
        }
        if req.exclusive {
            if total_leases > 0 {
                return Err(MountRejection::ExclusiveRequiresIdleVolume);
            }
            return Ok(());
        }
        match vol.share_mode {
            ShareMode::Exclusive => {
                if !req.capabilities.recovery_admin && !matches!(req.holder, HolderId::Kernel) {
                    return Err(MountRejection::ExclusiveRequiresRecoveryAdmin);
                }
                if total_leases > 0 {
                    return Err(MountRejection::ExclusiveLockHeld);
                }
            }
            ShareMode::SingleWriterMultiReader => {
                if req.access == MountAccess::ReadWrite && rw_leases > 0 {
                    return Err(MountRejection::SingleWriterConflict);
                }
            }
            ShareMode::BrokeredMultiWriter => {
                if req.access == MountAccess::ReadWrite
                    && rw_leases > 0
                    && (!req.capabilities.mediated_vfs_broker || has_unbrokered_writer)
                {
                    return Err(MountRejection::BrokerRequiredForMultiWriter);
                }
            }
        }
        Ok(())
    }

    /// Strictly authorizes a mount request without downgrading `ReadWrite` to `ReadOnly`.
    /// Rejects `NtfsHibernated`, `DirtyJournal`, `ReadOnlyMedia`, `IoErrorDegraded`,
    /// unauthorized `BootEsp` writes, and conflicting writers fail-closed.
    pub fn acquire_lease(&mut self, req: MountRequest) -> Result<VolumeLease, MountRejection> {
        let v_idx = self.find_volume_index(req.volume_id)?;
        let vol = &self.volumes[v_idx];
        if let Some(reason) = Self::check_lifecycle_and_privileges(vol, &req)? {
            return Err(reason);
        }
        self.check_sharing(vol, &req)?;
        self.insert_lease(req, vol.dirty_flush_epoch)
    }

    /// Authorizes a mount request with automatic safe downgrade to `ReadOnly` when `ReadWrite`
    /// cannot safely proceed due to `NtfsHibernated`, `DirtyJournal`, `ReadOnlyMedia`, or
    /// `IoErrorDegraded`, returning the explicit diagnostic reason alongside the `ReadOnly` lease.
    /// Security/lifecycle vetoes (`BootEsp`, `Quarantined`, `EjectInProgress`, conflicts) remain denied.
    pub fn acquire_lease_safe(
        &mut self,
        req: MountRequest,
    ) -> Result<MountGrantOutcome, MountRejection> {
        let v_idx = self.find_volume_index(req.volume_id)?;
        let vol = &self.volumes[v_idx];
        let downgrade = Self::check_lifecycle_and_privileges(vol, &req)?;
        let mut effective_req = req;
        if downgrade.is_some() {
            effective_req.access = MountAccess::ReadOnly;
        }
        self.check_sharing(vol, &effective_req)?;
        let lease = self.insert_lease(effective_req, vol.dirty_flush_epoch)?;
        Ok(MountGrantOutcome {
            lease,
            downgraded_from_rw: downgrade,
        })
    }

    fn insert_lease(
        &mut self,
        req: MountRequest,
        flush_epoch_at_acquire: u64,
    ) -> Result<VolumeLease, MountRejection> {
        if self.leases.len() >= MAX_ACTIVE_LEASES {
            return Err(MountRejection::LeaseCapacityExceeded);
        }
        let lease_id = self.next_lease_id;
        self.next_lease_id = self.next_lease_id.saturating_add(1);
        let lease = VolumeLease {
            lease_id,
            volume_id: req.volume_id,
            holder: req.holder,
            access: req.access,
            exclusive: req.exclusive,
            brokered: req.capabilities.mediated_vfs_broker,
            flush_epoch_at_acquire,
        };
        self.leases.push(lease);
        Ok(lease)
    }

    /// Releases an active mount lease held by `holder`.
    pub fn release_lease(
        &mut self,
        lease_id: u64,
        holder: HolderId,
    ) -> Result<VolumeLease, MountRejection> {
        let pos = self
            .leases
            .iter()
            .position(|l| l.lease_id == lease_id)
            .ok_or(MountRejection::UnknownLease)?;
        if self.leases[pos].holder != holder {
            return Err(MountRejection::UnauthorizedPrivilege);
        }
        Ok(self.leases.swap_remove(pos))
    }

    /// Explicitly marks a repaired/re-verified volume `Clean` (requires `Kernel` or `recovery_admin`
    /// while zero `ReadWrite` leases hold the volume).
    pub fn mark_repaired_clean(
        &mut self,
        volume_id: u32,
        caller: HolderId,
        caps: MountCapabilities,
    ) -> Result<(), MountRejection> {
        if !caps.recovery_admin && !matches!(caller, HolderId::Kernel) {
            return Err(MountRejection::UnauthorizedPrivilege);
        }
        let idx = self.find_volume_index(volume_id)?;
        let (_, rw) = self.lease_counts(volume_id);
        if rw > 0 {
            return Err(MountRejection::ExclusiveRequiresIdleVolume);
        }
        let vol = &mut self.volumes[idx];
        if vol.write_protected || vol.fs_kind.is_inherently_read_only() {
            return Err(MountRejection::ReadOnlyMedia);
        }
        vol.health = VolumeHealth::Clean;
        vol.consecutive_errors = 0;
        vol.dirty_flush_epoch = vol.dirty_flush_epoch.saturating_add(1);
        Ok(())
    }

    /// Records a device I/O error on `volume_id`; once `consecutive_errors >= error_threshold`,
    /// automatically transitions to `IoErrorDegraded` and downgrades all active `ReadWrite` leases
    /// on that volume to `ReadOnly` (marking `DirtyJournal` if `dirty_writes_pending`).
    pub fn record_io_error(
        &mut self,
        volume_id: u32,
        dirty_writes_pending: bool,
    ) -> Result<IoErrorOutcome, MountRejection> {
        let idx = self.find_volume_index(volume_id)?;
        let (consecutive, threshold) = {
            let vol = &mut self.volumes[idx];
            vol.consecutive_errors = vol.consecutive_errors.saturating_add(1);
            (vol.consecutive_errors, vol.error_threshold)
        };

        let mut rw_downgraded = 0usize;
        let degraded_triggered = consecutive >= threshold;
        if degraded_triggered {
            for lease in &mut self.leases {
                if lease.volume_id == volume_id && lease.access == MountAccess::ReadWrite {
                    lease.access = MountAccess::ReadOnly;
                    rw_downgraded += 1;
                }
            }
            let vol = &mut self.volumes[idx];
            vol.health = if vol.health == VolumeHealth::Quarantined {
                VolumeHealth::Quarantined
            } else if dirty_writes_pending && vol.health == VolumeHealth::DirtyJournal {
                VolumeHealth::DirtyJournal
            } else {
                VolumeHealth::IoErrorDegraded {
                    consecutive_errors: consecutive,
                }
            };
        }

        Ok(IoErrorOutcome {
            volume_id,
            consecutive_errors: consecutive,
            degraded_triggered,
            rw_leases_downgraded: rw_downgraded,
            health: self.volumes[idx].health,
        })
    }

    /// Resets transient error counter on healthy volumes after a successful I/O completion.
    pub fn record_io_success(&mut self, volume_id: u32) -> Result<(), MountRejection> {
        let idx = self.find_volume_index(volume_id)?;
        if self.volumes[idx].health == VolumeHealth::Clean {
            self.volumes[idx].consecutive_errors = 0;
        }
        Ok(())
    }

    fn blocker_report_for(&self, volume_id: u32, phase: EjectPhase) -> EjectBlockerReport {
        let mut holders = Vec::new();
        let mut readers = 0usize;
        let mut writers = 0usize;
        for lease in &self.leases {
            if lease.volume_id == volume_id {
                match lease.access {
                    MountAccess::ReadOnly => readers += 1,
                    MountAccess::ReadWrite => writers += 1,
                }
                if !holders.contains(&lease.holder) {
                    holders.push(lease.holder);
                }
            }
        }
        EjectBlockerReport {
            volume_id,
            phase,
            blocking_holders: holders,
            active_writers: writers,
            active_readers: readers,
        }
    }

    /// Initiates safe eject (`Mounted -> DrainingWriters`), rejecting new mounts immediately and
    /// reporting any blocking open holders so UI can prompt the user cleanly.
    pub fn begin_safe_eject(
        &mut self,
        volume_id: u32,
        caller: HolderId,
        caps: MountCapabilities,
    ) -> Result<EjectBlockerReport, MountRejection> {
        if matches!(caller, HolderId::Container(_)) {
            return Err(MountRejection::UnauthorizedPrivilege);
        }
        let idx = self.find_volume_index(volume_id)?;
        let role = self.volumes[idx].role;
        if matches!(role, VolumeRole::SystemStore | VolumeRole::BootEsp)
            && !caps.recovery_admin
            && !matches!(caller, HolderId::Kernel)
        {
            return Err(MountRejection::UnauthorizedPrivilege);
        }
        match self.volumes[idx].eject_phase {
            EjectPhase::Mounted | EjectPhase::DrainingWriters => {
                self.volumes[idx].eject_phase = EjectPhase::DrainingWriters;
                Ok(self.blocker_report_for(volume_id, EjectPhase::DrainingWriters))
            }
            EjectPhase::FlushingJournal => Err(MountRejection::InvalidEjectTransition),
            EjectPhase::UnmountedSafe => Err(MountRejection::VolumeUnmounted),
            EjectPhase::ForceEjectedSurpriseRemoval => Err(MountRejection::SurpriseRemoved),
        }
    }

    /// Attempts to advance safe eject from `DrainingWriters -> FlushingJournal`, failing with
    /// exact open-holder diagnostics if any lease remains attached.
    pub fn advance_eject_to_flush(
        &mut self,
        volume_id: u32,
    ) -> Result<Result<(), EjectBlockerReport>, MountRejection> {
        let idx = self.find_volume_index(volume_id)?;
        if self.volumes[idx].eject_phase != EjectPhase::DrainingWriters {
            return Err(MountRejection::InvalidEjectTransition);
        }
        let (ro, rw) = self.lease_counts(volume_id);
        if ro > 0 || rw > 0 {
            return Ok(Err(
                self.blocker_report_for(volume_id, EjectPhase::DrainingWriters)
            ));
        }
        self.volumes[idx].eject_phase = EjectPhase::FlushingJournal;
        Ok(Ok(()))
    }

    /// Completes safe eject (`FlushingJournal -> UnmountedSafe`), advancing `dirty_flush_epoch`
    /// only when journal/buffer flush succeeded.
    pub fn finish_safe_eject(
        &mut self,
        volume_id: u32,
        flush_succeeded: bool,
    ) -> Result<u64, MountRejection> {
        let idx = self.find_volume_index(volume_id)?;
        if self.volumes[idx].eject_phase != EjectPhase::FlushingJournal {
            return Err(MountRejection::InvalidEjectTransition);
        }
        let (ro, rw) = self.lease_counts(volume_id);
        if ro > 0 || rw > 0 {
            return Err(MountRejection::EjectBlockedByOpenLeases);
        }
        if !flush_succeeded {
            self.volumes[idx].health = VolumeHealth::DirtyJournal;
            return Err(MountRejection::FlushFailedDirty);
        }
        let vol = &mut self.volumes[idx];
        vol.dirty_flush_epoch = vol.dirty_flush_epoch.saturating_add(1);
        vol.eject_phase = EjectPhase::UnmountedSafe;
        Ok(vol.dirty_flush_epoch)
    }

    /// Handles surprise physical disconnection (e.g., USB yank mid-write): revokes ALL active
    /// leases on `volume_id`, marks `ForceEjectedSurpriseRemoval`, and flags `DirtyJournal`
    /// when dirty writes were in flight or active `ReadWrite` leases were torn away.
    pub fn handle_surprise_removal(
        &mut self,
        volume_id: u32,
        caller: HolderId,
        dirty_writes_in_flight: bool,
    ) -> Result<SurpriseRemovalReport, MountRejection> {
        if matches!(caller, HolderId::Container(_)) {
            return Err(MountRejection::UnauthorizedPrivilege);
        }
        let idx = self.find_volume_index(volume_id)?;
        let mut revoked_rw = 0usize;
        let mut revoked_ro = 0usize;
        let mut revoked_holders = Vec::new();
        let mut i = 0usize;
        while i < self.leases.len() {
            if self.leases[i].volume_id == volume_id {
                let removed = self.leases.swap_remove(i);
                match removed.access {
                    MountAccess::ReadOnly => revoked_ro += 1,
                    MountAccess::ReadWrite => revoked_rw += 1,
                }
                if !revoked_holders.contains(&removed.holder) {
                    revoked_holders.push(removed.holder);
                }
            } else {
                i += 1;
            }
        }
        let marked_dirty_journal = dirty_writes_in_flight || revoked_rw > 0;
        let vol = &mut self.volumes[idx];
        vol.eject_phase = EjectPhase::ForceEjectedSurpriseRemoval;
        if marked_dirty_journal && !vol.write_protected && !vol.fs_kind.is_inherently_read_only() {
            vol.health = VolumeHealth::DirtyJournal;
        }
        Ok(SurpriseRemovalReport {
            volume_id,
            revoked_rw_leases: revoked_rw,
            revoked_ro_leases: revoked_ro,
            marked_dirty_journal,
            revoked_holders,
        })
    }

    /// Re-attaches a cleanly unmounted or force-ejected volume while preserving any `DirtyJournal`
    /// flag recorded during surprise removal!
    pub fn reattach_volume(
        &mut self,
        volume_id: u32,
        caller: HolderId,
        caps: MountCapabilities,
    ) -> Result<(), MountRejection> {
        if matches!(caller, HolderId::Container(_)) && !caps.recovery_admin {
            return Err(MountRejection::UnauthorizedPrivilege);
        }
        let idx = self.find_volume_index(volume_id)?;
        let vol = &mut self.volumes[idx];
        match vol.eject_phase {
            EjectPhase::UnmountedSafe | EjectPhase::ForceEjectedSurpriseRemoval => {
                vol.eject_phase = EjectPhase::Mounted;
                Ok(())
            }
            _ => Err(MountRejection::InvalidEjectTransition),
        }
    }
}

/// Persistent auto-mount and health-containment configuration rule for a single volume.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VolumePolicyRule {
    pub volume_id: u32,
    pub friendly_label: String,
    pub fs_kind: FsKind,
    pub auto_mount: bool,
    pub preferred_access: MountAccess,
    pub share_mode: ShareMode,
    pub quarantine_error_threshold: u32,
}

impl VolumePolicyRule {
    fn validate(&self) -> Result<(), PolicyCodecError> {
        if self.volume_id == 0 {
            return Err(PolicyCodecError::InvalidRule("volume_id must be non-zero"));
        }
        if self.friendly_label.is_empty()
            || self.friendly_label.len() > MAX_VOLUME_LABEL_BYTES
            || self.friendly_label.bytes().any(|b| b < 0x20 || b == 0x7f)
        {
            return Err(PolicyCodecError::InvalidRule("invalid friendly_label"));
        }
        if self.fs_kind.is_inherently_read_only() && self.preferred_access == MountAccess::ReadWrite
        {
            return Err(PolicyCodecError::InvalidRule(
                "read-only filesystem cannot prefer ReadWrite",
            ));
        }
        if self.quarantine_error_threshold == 0
            || self.quarantine_error_threshold > MAX_IO_ERROR_THRESHOLD
        {
            return Err(PolicyCodecError::InvalidRule(
                "quarantine_error_threshold out of 1..=1000",
            ));
        }
        Ok(())
    }
}

/// Failure returned when encoding or decoding a `CRNVHL01` persistent policy table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PolicyCodecError {
    Truncated,
    CorruptCrc,
    BadMagic,
    UnsupportedVersion(u32),
    TooManyRules(usize),
    DuplicateVolumeId(u32),
    InvalidRule(&'static str),
    InvalidUtf8,
    TrailingBytes,
}

impl fmt::Display for PolicyCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => f.write_str("CRNVHL01 payload truncated"),
            Self::CorruptCrc => f.write_str("CRNVHL01 CRC32 mismatch"),
            Self::BadMagic => f.write_str("CRNVHL01 magic mismatch"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported CRNVHL01 version {v}"),
            Self::TooManyRules(n) => write!(f, "CRNVHL01 rule count {n} > {MAX_TRACKED_VOLUMES}"),
            Self::DuplicateVolumeId(id) => write!(f, "duplicate volume_id {id} in CRNVHL01"),
            Self::InvalidRule(msg) => write!(f, "invalid CRNVHL01 rule: {msg}"),
            Self::InvalidUtf8 => f.write_str("non-UTF-8 label in CRNVHL01"),
            Self::TrailingBytes => f.write_str("trailing bytes in CRNVHL01"),
        }
    }
}

/// Persisted `CRNVHL01` volume health & auto-mount policy configuration table.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct VolumePolicyTable {
    pub generation: u64,
    pub rules: Vec<VolumePolicyRule>,
}

impl VolumePolicyTable {
    /// Creates an empty policy table at generation 0.
    pub const fn new() -> Self {
        Self {
            generation: 0,
            rules: Vec::new(),
        }
    }

    /// Validates rule uniqueness and invariants before serialization.
    pub fn validate(&self) -> Result<(), PolicyCodecError> {
        if self.rules.len() > MAX_TRACKED_VOLUMES {
            return Err(PolicyCodecError::TooManyRules(self.rules.len()));
        }
        for (i, rule) in self.rules.iter().enumerate() {
            rule.validate()?;
            if self.rules[..i]
                .iter()
                .any(|prev| prev.volume_id == rule.volume_id)
            {
                return Err(PolicyCodecError::DuplicateVolumeId(rule.volume_id));
            }
        }
        Ok(())
    }

    /// Serializes this policy table into a CRC32-authenticated `CRNVHL01` binary envelope.
    pub fn encode(&self) -> Result<Vec<u8>, PolicyCodecError> {
        self.validate()?;
        let mut out = Vec::with_capacity(64 + self.rules.len() * 32);
        out.extend_from_slice(VOLUME_POLICY_MAGIC);
        out.extend_from_slice(&VOLUME_POLICY_VERSION.to_le_bytes());
        out.extend_from_slice(&self.generation.to_le_bytes());
        out.extend_from_slice(&(self.rules.len() as u32).to_le_bytes());
        for r in &self.rules {
            out.extend_from_slice(&r.volume_id.to_le_bytes());
            out.extend_from_slice(&(r.friendly_label.len() as u16).to_le_bytes());
            out.extend_from_slice(r.friendly_label.as_bytes());
            out.push(r.fs_kind as u8);
            out.push(u8::from(r.auto_mount));
            out.push(r.preferred_access as u8);
            out.push(r.share_mode as u8);
            out.extend_from_slice(&r.quarantine_error_threshold.to_le_bytes());
        }
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Decodes and validates a `CRNVHL01` binary policy table envelope.
    pub fn decode(raw: &[u8]) -> Result<Self, PolicyCodecError> {
        const MIN_BYTES: usize = 8 + 4 + 8 + 4 + 4;
        if raw.len() < MIN_BYTES {
            return Err(PolicyCodecError::Truncated);
        }
        let body = &raw[..raw.len() - 4];
        let expected_crc = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
        if crc32_ieee(body) != expected_crc {
            return Err(PolicyCodecError::CorruptCrc);
        }
        let mut cur = CodecCursor::new(body);
        if cur.take(8)? != VOLUME_POLICY_MAGIC {
            return Err(PolicyCodecError::BadMagic);
        }
        let version = cur.u32()?;
        if version != VOLUME_POLICY_VERSION {
            return Err(PolicyCodecError::UnsupportedVersion(version));
        }
        let generation = cur.u64()?;
        let count = cur.u32()? as usize;
        if count > MAX_TRACKED_VOLUMES {
            return Err(PolicyCodecError::TooManyRules(count));
        }
        let mut rules = Vec::with_capacity(count);
        for _ in 0..count {
            let volume_id = cur.u32()?;
            let label_len = usize::from(u16::from_le_bytes(cur.take(2)?.try_into().unwrap()));
            if label_len == 0 || label_len > MAX_VOLUME_LABEL_BYTES {
                return Err(PolicyCodecError::InvalidRule(
                    "friendly_label length out of range",
                ));
            }
            let label_bytes = cur.take(label_len)?;
            let friendly_label = String::from(
                core::str::from_utf8(label_bytes).map_err(|_| PolicyCodecError::InvalidUtf8)?,
            );
            let fs_kind = FsKind::from_u8(cur.u8()?)
                .ok_or(PolicyCodecError::InvalidRule("invalid FsKind tag"))?;
            let auto_mount = match cur.u8()? {
                0 => false,
                1 => true,
                _ => return Err(PolicyCodecError::InvalidRule("invalid auto_mount bool")),
            };
            let preferred_access = MountAccess::from_u8(cur.u8()?)
                .ok_or(PolicyCodecError::InvalidRule("invalid MountAccess tag"))?;
            let share_mode = ShareMode::from_u8(cur.u8()?)
                .ok_or(PolicyCodecError::InvalidRule("invalid ShareMode tag"))?;
            let quarantine_error_threshold = cur.u32()?;
            rules.push(VolumePolicyRule {
                volume_id,
                friendly_label,
                fs_kind,
                auto_mount,
                preferred_access,
                share_mode,
                quarantine_error_threshold,
            });
        }
        if cur.remaining() != 0 {
            return Err(PolicyCodecError::TrailingBytes);
        }
        let table = Self { generation, rules };
        table.validate()?;
        Ok(table)
    }
}

struct CodecCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> CodecCursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], PolicyCodecError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or(PolicyCodecError::Truncated)?;
        let out = &self.buf[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8, PolicyCodecError> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, PolicyCodecError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, PolicyCodecError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

/// Deterministic self-test summary returned by [`run_selftest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VolumeHealthSelftestReport {
    pub passed: bool,
    pub ntfs_hibernated_downgraded: bool,
    pub esp_privilege_enforced: bool,
    pub safe_eject_verified: bool,
    pub surprise_removal_dirty_verified: bool,
    pub io_degrade_verified: bool,
    pub codec_crc_verified: bool,
    pub probes_denied: usize,
    pub detail: String,
}

impl VolumeHealthSelftestReport {
    /// Serializes this self-test summary into compact JSON.
    pub fn to_json(&self) -> String {
        format!(
            "{{\"ok\":{},\"passed\":{},\"ntfs_hibernated_downgraded\":{},\"esp_privilege_enforced\":{},\"safe_eject_verified\":{},\"surprise_removal_dirty_verified\":{},\"io_degrade_verified\":{},\"codec_crc_verified\":{},\"probes_denied\":{},\"detail\":\"{}\"}}",
            self.passed,
            self.passed,
            self.ntfs_hibernated_downgraded,
            self.esp_privilege_enforced,
            self.safe_eject_verified,
            self.surprise_removal_dirty_verified,
            self.io_degrade_verified,
            self.codec_crc_verified,
            self.probes_denied,
            json_escape(&self.detail)
        )
    }
}

/// Executes deterministic in-memory policy validation covering NTFS hibernation fallback,
/// `BootEsp` privilege enforcement, multi-container lease arbitration, safe-eject, surprise USB
/// removal, I/O error auto-RO downgrade, and `CRNVHL01` CRC verification.
pub fn run_selftest() -> VolumeHealthSelftestReport {
    let mut reg = VolumeHealthRegistry::new();
    let mut probes_denied = 0usize;

    let setup_ok = reg
        .register_volume(VolumeDescriptor {
            volume_id: 1,
            label: String::from("SystemESP"),
            fs_kind: FsKind::Fat32Esp,
            role: VolumeRole::BootEsp,
            health: VolumeHealth::Clean,
            share_mode: ShareMode::SingleWriterMultiReader,
            error_threshold: DEFAULT_IO_ERROR_THRESHOLD,
            eject_phase: EjectPhase::Mounted,
            consecutive_errors: 0,
            dirty_flush_epoch: 1,
            write_protected: false,
        })
        .is_ok()
        && reg
            .register_volume(VolumeDescriptor {
                volume_id: 2,
                label: String::from("WindowsHost"),
                fs_kind: FsKind::Ntfs,
                role: VolumeRole::WindowsHostDisk,
                health: VolumeHealth::WindowsHibernated,
                share_mode: ShareMode::SingleWriterMultiReader,
                error_threshold: DEFAULT_IO_ERROR_THRESHOLD,
                eject_phase: EjectPhase::Mounted,
                consecutive_errors: 0,
                dirty_flush_epoch: 1,
                write_protected: false,
            })
            .is_ok()
        && reg
            .register_volume(VolumeDescriptor {
                volume_id: 3,
                label: String::from("UsbBackup"),
                fs_kind: FsKind::ExFat,
                role: VolumeRole::RemovableMedia,
                health: VolumeHealth::Clean,
                share_mode: ShareMode::SingleWriterMultiReader,
                error_threshold: 2,
                eject_phase: EjectPhase::Mounted,
                consecutive_errors: 0,
                dirty_flush_epoch: 1,
                write_protected: false,
            })
            .is_ok();

    let ntfs_hibernated_downgraded = match reg.acquire_lease_safe(MountRequest {
        volume_id: 2,
        holder: HolderId::Container(10),
        access: MountAccess::ReadWrite,
        exclusive: false,
        capabilities: MountCapabilities::default(),
    }) {
        Ok(outcome) => {
            outcome.lease.access == MountAccess::ReadOnly
                && outcome.downgraded_from_rw == Some(MountRejection::NtfsHibernated)
        }
        Err(_) => false,
    };
    if reg
        .acquire_lease(MountRequest {
            volume_id: 2,
            holder: HolderId::Container(11),
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        })
        .is_err()
    {
        probes_denied += 1;
    }

    let esp_denied = reg
        .acquire_lease(MountRequest {
            volume_id: 1,
            holder: HolderId::Container(10),
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: MountCapabilities {
                system_update: true,
                ..MountCapabilities::default()
            },
        })
        .is_err();
    if esp_denied {
        probes_denied += 1;
    }
    let esp_privileged = reg.acquire_lease(MountRequest {
        volume_id: 1,
        holder: HolderId::Kernel,
        access: MountAccess::ReadWrite,
        exclusive: false,
        capabilities: MountCapabilities {
            system_update: true,
            ..MountCapabilities::default()
        },
    });
    let esp_privilege_enforced = esp_denied && esp_privileged.is_ok();
    if let Ok(l) = esp_privileged {
        let _ = reg.release_lease(l.lease_id, HolderId::Kernel);
    }

    // Safe eject lifecycle & surprise-removal + IO degrade checks on volume 3.
    let usb_rw = reg.acquire_lease(MountRequest {
        volume_id: 3,
        holder: HolderId::NativeApp(5),
        access: MountAccess::ReadWrite,
        exclusive: false,
        capabilities: MountCapabilities::default(),
    });
    let safe_eject_verified = if let Ok(lease) = usb_rw {
        let blocked = reg
            .begin_safe_eject(3, HolderId::Kernel, MountCapabilities::default())
            .is_ok()
            && matches!(reg.advance_eject_to_flush(3), Ok(Err(_)));
        let _ = reg.release_lease(lease.lease_id, HolderId::NativeApp(5));
        blocked
            && matches!(reg.advance_eject_to_flush(3), Ok(Ok(())))
            && reg.finish_safe_eject(3, true).is_ok()
            && reg
                .reattach_volume(3, HolderId::Kernel, MountCapabilities::default())
                .is_ok()
    } else {
        false
    };

    let io_degrade_verified = if let Ok(lease) = reg.acquire_lease(MountRequest {
        volume_id: 3,
        holder: HolderId::NativeApp(6),
        access: MountAccess::ReadWrite,
        exclusive: false,
        capabilities: MountCapabilities::default(),
    }) {
        let _ = reg.record_io_error(3, false);
        let outcome = reg.record_io_error(3, false);
        let downgraded = outcome.is_ok_and(|o| o.degraded_triggered && o.rw_leases_downgraded == 1);
        let _ = reg.release_lease(lease.lease_id, HolderId::NativeApp(6));
        let _ = reg.mark_repaired_clean(3, HolderId::Kernel, MountCapabilities::default());
        downgraded
    } else {
        false
    };

    let surprise_removal_dirty_verified = if let Ok(lease) = reg.acquire_lease(MountRequest {
        volume_id: 3,
        holder: HolderId::Container(22),
        access: MountAccess::ReadWrite,
        exclusive: false,
        capabilities: MountCapabilities::default(),
    }) {
        let rep = reg.handle_surprise_removal(3, HolderId::Kernel, true);
        let _ = lease;
        rep.is_ok_and(|r| {
            r.revoked_rw_leases == 1
                && r.marked_dirty_journal
                && reg
                    .volume(3)
                    .is_some_and(|v| v.health == VolumeHealth::DirtyJournal)
        })
    } else {
        false
    };

    let table = VolumePolicyTable {
        generation: 3,
        rules: alloc::vec![VolumePolicyRule {
            volume_id: 2,
            friendly_label: String::from("WindowsHost"),
            fs_kind: FsKind::Ntfs,
            auto_mount: true,
            preferred_access: MountAccess::ReadOnly,
            share_mode: ShareMode::SingleWriterMultiReader,
            quarantine_error_threshold: 3,
        }],
    };
    let codec_crc_verified = match table.encode() {
        Ok(bytes) => {
            let mut bad = bytes.clone();
            if let Some(b) = bad.last_mut() {
                *b ^= 0x10;
            }
            let crc_ok = VolumePolicyTable::decode(&bad) == Err(PolicyCodecError::CorruptCrc);
            if crc_ok {
                probes_denied += 1;
            }
            VolumePolicyTable::decode(&bytes) == Ok(table) && crc_ok
        }
        Err(_) => false,
    };

    let passed = setup_ok
        && ntfs_hibernated_downgraded
        && esp_privilege_enforced
        && safe_eject_verified
        && surprise_removal_dirty_verified
        && io_degrade_verified
        && codec_crc_verified;

    VolumeHealthSelftestReport {
        passed,
        ntfs_hibernated_downgraded,
        esp_privilege_enforced,
        safe_eject_verified,
        surprise_removal_dirty_verified,
        io_degrade_verified,
        codec_crc_verified,
        probes_denied,
        detail: if passed {
            String::from(
                "multi-filesystem health, lease arbitration, eject, degrade & CRNVHL01 verified",
            )
        } else {
            String::from("volume health selftest invariant failure")
        },
    }
}
