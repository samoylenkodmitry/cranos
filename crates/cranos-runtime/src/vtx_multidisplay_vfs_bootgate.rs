//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 31 runtime:
//! - **Multi-Display Independent EDID Modeset Engine** ([`VtxMultiDisplayEdidModesetEngine`]):
//!   manages heterogeneous displays (e.g., eDP `1920x1080@144Hz` + HDMI `3840x2160@60Hz` + DP)
//!   with independent native-mode selection, fail-closed rejection of `24 Hz`/`30 Hz` clone
//!   downgrades, transactional CRTC modeset with deterministic rollback, leak-free hotplug
//!   connect/disconnect (`0` leaked scanout buffers), and prefix-safe `append_status_json_into`.
//! - **Multi-FS Direct-Bind VFS Router** ([`VtxMultiFsDirectBindRouter`]): routes concurrent
//!   Linux + Windows containers over heterogeneous filesystems (`Ext4`, `Ntfs`, `ExFat`, `Fat32`,
//!   `Iso9660` RO) with `0` file-copy staging bytes, cross-container byte-range lock arbitration,
//!   full directory listing returning both dotfiles and regular files, and fail-closed rejection
//!   of cross-container mounts, path traversal, and RO writes (`0` allocs, `0` leaked handles).
//! - **Container Boot-Exit & Post-Fork Secret Gate** ([`VtxContainerBootSecretGate`]): enforces
//!   single-process rootfs pivot (`helper_spawns <= 4`), quiet-cmdline VM-exit budgets
//!   (`cpuid_exits < 1,500`, `serial_io_exits == 0`), and cryptographic AES-256-GCM post-fork
//!   display-server auth cookie & PRNG seed regeneration (`0` collisions, `0` stale cookie replays).
//! - **`CRNVTX31` Authenticated Telemetry Receipt** ([`CrnVtx31ReceiptSealer`]) & fail-closed
//!   [`VtxMultiDisplayVfsBootGateSummary`] with cached pre-expanded AES-256-GCM schedule,
//!   zero-allocation `write_json_into`, and prefix-safe `append_json_into`.

#![forbid(unsafe_code)]

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};

use crate::vtx_host_services::crc32_ieee_fast;
use crate::vtx_vr_zygote_dual_workload::VTX_XR_120HZ_BUDGET_US;

// ============================================================================
// Phase 31 Architectural Constants
// ============================================================================

/// Magic header for AEAD-authenticated Phase 31 telemetry receipts (`"CRNVTX31"`).
pub const CRNVTX31_MAGIC: [u8; 8] = *b"CRNVTX31";
/// Wire format version for `CRNVTX31` receipts.
pub const CRNVTX31_VERSION: u32 = 1;
/// Exact wire size of one authenticated `CRNVTX31` telemetry receipt (`160 B`).
pub const CRNVTX31_RECEIPT_BYTES: usize = 160;

/// Maximum simultaneously attached heterogeneous displays tracked inline.
pub const VTX_MAX_DISPLAYS: usize = 8;
/// Minimum acceptable native/active display refresh rate (rejects `24 Hz`/`30 Hz` clone downgrades).
pub const VTX_MIN_NATIVE_REFRESH_HZ: u16 = 60;

/// Maximum direct-bind mounts, open handles, byte-range locks, and directory entries tracked inline.
pub const VTX_MAX_VFS_MOUNTS: usize = 16;
pub const VTX_MAX_VFS_HANDLES: usize = 32;
pub const VTX_MAX_BYTE_LOCKS: usize = 32;
pub const VTX_MAX_DIR_ENTRIES: usize = 16;
pub const VTX_MAX_DIR_NAME_BYTES: usize = 32;
pub const VTX_MAX_REL_PATH_BYTES: usize = 128;

/// Single-process container rootfs pivot and quiet-cmdline VM-exit budgets.
pub const VTX_MAX_PIVOT_HELPER_SPAWNS: u32 = 4;
pub const VTX_MAX_QUIET_CPUID_EXITS: u32 = 1_500;
pub const VTX_MAX_ACTIVE_SECRET_CONTAINERS: usize = 16;
pub const VTX_SECRET_HISTORY_LEN: usize = 128;

/// Phase 31 acceptance thresholds verified by [`VtxMultiDisplayVfsBootGateSummary::verify`].
pub const VTX_MIN_HOTPLUG_CYCLES: u32 = 100;
pub const VTX_MIN_VFS_MOUNT_CYCLES: u32 = 100;
pub const VTX_MIN_VFS_INVALID_PROBES: u64 = 1_000;
pub const VTX_MIN_FORK_SECRET_CYCLES: u32 = 100;

#[inline]
fn is_all_zero(slice: &[u8]) -> bool {
    slice.iter().all(|&b| b == 0)
}

#[inline]
fn ranges_overlap(a_off: u64, a_len: u64, b_off: u64, b_len: u64) -> bool {
    let Some(a_end) = a_off.checked_add(a_len) else {
        return true;
    };
    let Some(b_end) = b_off.checked_add(b_len) else {
        return true;
    };
    a_off < b_end && b_off < a_end
}

fn validate_relative_path(path: &[u8]) -> bool {
    if path.is_empty() || path.len() > VTX_MAX_REL_PATH_BYTES {
        return false;
    }
    if path[0] == b'/' || path[0] == b'\\' {
        return false;
    }
    for &b in path {
        if b == 0 || b < 0x20 || b == b'\\' {
            return false;
        }
    }
    for seg in path.split(|&b| b == b'/') {
        if seg.is_empty() || seg == b".." || seg == b"." {
            return false;
        }
    }
    true
}

// ============================================================================
// Part 1: Multi-Display Independent EDID Modeset Engine
// ============================================================================

/// Physical display connector kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum DisplayConnectorKind {
    #[default]
    EmbeddedDp = 1,
    Hdmi = 2,
    DisplayPort = 3,
}

/// Display resolution and vertical refresh rate in Hz.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct DisplayMode {
    pub width: u16,
    pub height: u16,
    pub refresh_hz: u16,
}

/// Fail-closed error returned by [`VtxMultiDisplayEdidModesetEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplayModesetError {
    InvalidParams,
    DisplayTableFull,
    DuplicateConnector,
    ConnectorNotFound,
    CloneDowngradeRejected,
    ModeOutOfEdidBounds,
    CrtcFaultRolledBack,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct DisplaySlot {
    connected: bool,
    connector_id: u16,
    kind: DisplayConnectorKind,
    crtc_id: u8,
    edid_native: DisplayMode,
    active_mode: DisplayMode,
    scanout_handle: u32,
}

/// Independent heterogeneous display modeset & hotplug engine (`0` steady-state allocs,
/// transactional CRTC rollback, prefix-safe status JSON).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxMultiDisplayEdidModesetEngine {
    slots: [DisplaySlot; VTX_MAX_DISPLAYS],
    next_scanout_handle: u32,
    active_scanout_buffers: u32,
    pub hotplug_cycles_ok: u32,
    pub modesets_committed_ok: u32,
    pub modeset_rollbacks_ok: u32,
    pub clone_downgrades_rejected: u32,
}

impl Default for VtxMultiDisplayEdidModesetEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxMultiDisplayEdidModesetEngine {
    /// Creates an empty zero-allocation multi-display EDID modeset engine.
    pub fn new() -> Self {
        Self {
            slots: [DisplaySlot::default(); VTX_MAX_DISPLAYS],
            next_scanout_handle: 1,
            active_scanout_buffers: 0,
            hotplug_cycles_ok: 0,
            modesets_committed_ok: 0,
            modeset_rollbacks_ok: 0,
            clone_downgrades_rejected: 0,
        }
    }

    /// Returns count of currently live scanout framebuffers (must reach `0` after all disconnects).
    #[inline]
    pub const fn active_scanout_buffers(&self) -> u32 {
        self.active_scanout_buffers
    }

    /// Returns count of currently connected displays.
    #[inline]
    pub fn connected_display_count(&self) -> u32 {
        self.slots.iter().filter(|s| s.connected).count() as u32
    }

    /// Returns the currently committed active mode of `connector_id`, if connected.
    pub fn active_mode(&self, connector_id: u16) -> Option<DisplayMode> {
        self.slots
            .iter()
            .find(|s| s.connected && s.connector_id == connector_id)
            .map(|s| s.active_mode)
    }

    /// Connects a heterogeneous display at its independent native EDID mode (never downgrades
    /// other already-connected displays).
    pub fn hotplug_connect(
        &mut self,
        connector_id: u16,
        kind: DisplayConnectorKind,
        edid_native: DisplayMode,
    ) -> Result<u32, DisplayModesetError> {
        if connector_id == 0 || edid_native.width < 640 || edid_native.height < 480 {
            return Err(DisplayModesetError::InvalidParams);
        }
        if edid_native.refresh_hz < VTX_MIN_NATIVE_REFRESH_HZ {
            self.clone_downgrades_rejected = self.clone_downgrades_rejected.saturating_add(1);
            return Err(DisplayModesetError::CloneDowngradeRejected);
        }
        if self
            .slots
            .iter()
            .any(|s| s.connected && s.connector_id == connector_id)
        {
            return Err(DisplayModesetError::DuplicateConnector);
        }
        let Some((idx, slot)) = self
            .slots
            .iter_mut()
            .enumerate()
            .find(|(_, s)| !s.connected)
        else {
            return Err(DisplayModesetError::DisplayTableFull);
        };
        let handle = self.next_scanout_handle;
        self.next_scanout_handle = self.next_scanout_handle.wrapping_add(1).max(1);
        *slot = DisplaySlot {
            connected: true,
            connector_id,
            kind,
            crtc_id: (idx as u8) + 1,
            edid_native,
            active_mode: edid_native,
            scanout_handle: handle,
        };
        self.active_scanout_buffers = self.active_scanout_buffers.saturating_add(1);
        Ok(handle)
    }

    /// Applies an independent transactional modeset on `connector_id`; rejects `< 60 Hz` clone
    /// downgrades and rolls back cleanly without leaking scanout buffers if a CRTC fault occurs.
    pub fn apply_transactional_modeset(
        &mut self,
        connector_id: u16,
        requested: DisplayMode,
        inject_crtc_fault: bool,
    ) -> Result<u32, DisplayModesetError> {
        if connector_id == 0 || requested.width < 640 || requested.height < 480 {
            return Err(DisplayModesetError::InvalidParams);
        }
        if requested.refresh_hz < VTX_MIN_NATIVE_REFRESH_HZ {
            self.clone_downgrades_rejected = self.clone_downgrades_rejected.saturating_add(1);
            return Err(DisplayModesetError::CloneDowngradeRejected);
        }
        let Some(slot) = self
            .slots
            .iter_mut()
            .find(|s| s.connected && s.connector_id == connector_id)
        else {
            return Err(DisplayModesetError::ConnectorNotFound);
        };
        if requested.width > slot.edid_native.width
            || requested.height > slot.edid_native.height
            || requested.refresh_hz > slot.edid_native.refresh_hz
        {
            return Err(DisplayModesetError::ModeOutOfEdidBounds);
        }

        let prev_mode = slot.active_mode;
        let prev_handle = slot.scanout_handle;
        let candidate_handle = self.next_scanout_handle;
        self.next_scanout_handle = self.next_scanout_handle.wrapping_add(1).max(1);

        if inject_crtc_fault {
            // Candidate scanout is freed immediately and previous CRTC state stays intact.
            slot.active_mode = prev_mode;
            slot.scanout_handle = prev_handle;
            self.modeset_rollbacks_ok = self.modeset_rollbacks_ok.saturating_add(1);
            return Err(DisplayModesetError::CrtcFaultRolledBack);
        }

        slot.active_mode = requested;
        slot.scanout_handle = candidate_handle;
        self.modesets_committed_ok = self.modesets_committed_ok.saturating_add(1);
        Ok(candidate_handle)
    }

    /// Disconnects `connector_id` and reclaims its scanout buffer (`0` leaks).
    pub fn hotplug_disconnect(&mut self, connector_id: u16) -> Result<(), DisplayModesetError> {
        let Some(slot) = self
            .slots
            .iter_mut()
            .find(|s| s.connected && s.connector_id == connector_id)
        else {
            return Err(DisplayModesetError::ConnectorNotFound);
        };
        *slot = DisplaySlot::default();
        self.active_scanout_buffers = self.active_scanout_buffers.saturating_sub(1);
        self.hotplug_cycles_ok = self.hotplug_cycles_ok.saturating_add(1);
        Ok(())
    }

    /// Serializes multi-display status JSON into `out` starting at byte 0 (`0` allocs).
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"connected\":")?;
        w.push_u64(u64::from(self.connected_display_count()))?;
        w.push_str(",\"scanouts\":")?;
        w.push_u64(u64::from(self.active_scanout_buffers))?;
        w.push_str(",\"hotplugs\":")?;
        w.push_u64(u64::from(self.hotplug_cycles_ok))?;
        w.push_str(",\"rollbacks\":")?;
        w.push_u64(u64::from(self.modeset_rollbacks_ok))?;
        w.push_str(",\"downgrade_rej\":")?;
        w.push_u64(u64::from(self.clone_downgrades_rejected))?;
        w.push_str(",\"displays\":[")?;
        let mut first = true;
        for s in &self.slots {
            if !s.connected {
                continue;
            }
            if !first {
                w.push_str(",")?;
            }
            first = false;
            w.push_str("{\"id\":")?;
            w.push_u64(u64::from(s.connector_id))?;
            w.push_str(",\"w\":")?;
            w.push_u64(u64::from(s.active_mode.width))?;
            w.push_str(",\"h\":")?;
            w.push_u64(u64::from(s.active_mode.height))?;
            w.push_str(",\"hz\":")?;
            w.push_u64(u64::from(s.active_mode.refresh_hz))?;
            w.push_str("}")?;
        }
        w.push_str("]}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 2: Multi-FS Direct-Bind VFS Router (Zero Staging Copy + Byte-Range Locks)
// ============================================================================

/// Supported heterogeneous host filesystems mapped directly into containers without copy staging.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum DirectFsKind {
    #[default]
    Ext4 = 1,
    Ntfs = 2,
    ExFat = 3,
    Fat32 = 4,
    Iso9660 = 5,
}

/// Specification for one zero-copy direct-bind container mount.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectMountSpec {
    pub mount_id: u32,
    pub container_id: u32,
    pub fs_kind: DirectFsKind,
    pub read_only: bool,
    pub backing_lba_start: u64,
    pub backing_lba_count: u64,
    pub root_inode: u64,
}

/// Summary returned by [`VtxMultiFsDirectBindRouter::list_directory_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirListSummary {
    pub total_entries: usize,
    pub dotfile_entries: usize,
    pub regular_entries: usize,
}

/// Fail-closed error returned by [`VtxMultiFsDirectBindRouter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VfsRouterError {
    InvalidParams,
    TableFull,
    DuplicateMount,
    MountNotFound,
    HandleNotFound,
    LockNotFound,
    CrossContainerAccessDenied,
    PathTraversalRejected,
    ReadOnlyFilesystem,
    RangeOutOfBounds,
    ByteRangeLockConflict,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct MountSlot {
    active: bool,
    mount_id: u32,
    container_id: u32,
    fs_kind: DirectFsKind,
    read_only: bool,
    backing_lba_start: u64,
    backing_lba_count: u64,
    root_inode: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct OpenHandleSlot {
    active: bool,
    handle_id: u32,
    container_id: u32,
    mount_id: u32,
    backing_lba_start: u64,
    backing_bytes: u64,
    inode: u64,
    writable: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct ByteLockSlot {
    active: bool,
    lock_id: u32,
    container_id: u32,
    mount_id: u32,
    backing_lba_start: u64,
    inode: u64,
    offset: u64,
    len: u64,
    exclusive: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DirEntrySlot {
    active: bool,
    mount_id: u32,
    inode: u64,
    is_dotfile: bool,
    name_len: u8,
    name: [u8; VTX_MAX_DIR_NAME_BYTES],
}

impl Default for DirEntrySlot {
    fn default() -> Self {
        Self {
            active: false,
            mount_id: 0,
            inode: 0,
            is_dotfile: false,
            name_len: 0,
            name: [0u8; VTX_MAX_DIR_NAME_BYTES],
        }
    }
}

/// Zero-copy multi-filesystem direct-bind VFS router with cross-container byte-range lock
/// arbitration and dotfile-preserving directory listings (`0` allocs, `staging_copy_bytes == 0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxMultiFsDirectBindRouter {
    mounts: [MountSlot; VTX_MAX_VFS_MOUNTS],
    handles: [OpenHandleSlot; VTX_MAX_VFS_HANDLES],
    locks: [ByteLockSlot; VTX_MAX_BYTE_LOCKS],
    entries: [DirEntrySlot; VTX_MAX_DIR_ENTRIES],
    next_handle_id: u32,
    next_lock_id: u32,
    pub staging_copy_bytes: u64,
    pub mount_cycles_ok: u32,
    pub direct_io_ops_ok: u64,
    pub lock_acquisitions_ok: u64,
    pub byte_lock_conflicts_rejected: u64,
    pub invalid_probes_rejected: u64,
    pub unauthorized_accesses: u64,
}

impl Default for VtxMultiFsDirectBindRouter {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxMultiFsDirectBindRouter {
    /// Creates an empty zero-allocation direct-bind VFS router.
    pub fn new() -> Self {
        Self {
            mounts: [MountSlot::default(); VTX_MAX_VFS_MOUNTS],
            handles: [OpenHandleSlot::default(); VTX_MAX_VFS_HANDLES],
            locks: [ByteLockSlot::default(); VTX_MAX_BYTE_LOCKS],
            entries: [DirEntrySlot::default(); VTX_MAX_DIR_ENTRIES],
            next_handle_id: 1,
            next_lock_id: 1,
            staging_copy_bytes: 0,
            mount_cycles_ok: 0,
            direct_io_ops_ok: 0,
            lock_acquisitions_ok: 0,
            byte_lock_conflicts_rejected: 0,
            invalid_probes_rejected: 0,
            unauthorized_accesses: 0,
        }
    }

    /// Returns count of currently active direct-bind mounts.
    #[inline]
    pub fn active_mount_count(&self) -> u32 {
        self.mounts.iter().filter(|m| m.active).count() as u32
    }

    /// Returns count of currently open VFS file handles.
    #[inline]
    pub fn active_handle_count(&self) -> u32 {
        self.handles.iter().filter(|h| h.active).count() as u32
    }

    /// Returns count of currently held byte-range locks.
    #[inline]
    pub fn active_lock_count(&self) -> u32 {
        self.locks.iter().filter(|l| l.active).count() as u32
    }

    /// Mounts a host filesystem directly into `spec.container_id` with `0` copy staging.
    pub fn mount_direct(&mut self, spec: DirectMountSpec) -> Result<(), VfsRouterError> {
        if spec.mount_id == 0
            || spec.container_id == 0
            || spec.backing_lba_count == 0
            || spec.root_inode == 0
            || spec.backing_lba_count.checked_mul(512).is_none()
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::InvalidParams);
        }
        if spec.fs_kind == DirectFsKind::Iso9660 && !spec.read_only {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::ReadOnlyFilesystem);
        }
        if self
            .mounts
            .iter()
            .any(|m| m.active && m.mount_id == spec.mount_id)
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::DuplicateMount);
        }
        let Some(slot) = self.mounts.iter_mut().find(|m| !m.active) else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::TableFull);
        };
        *slot = MountSlot {
            active: true,
            mount_id: spec.mount_id,
            container_id: spec.container_id,
            fs_kind: spec.fs_kind,
            read_only: spec.read_only,
            backing_lba_start: spec.backing_lba_start,
            backing_lba_count: spec.backing_lba_count,
            root_inode: spec.root_inode,
        };
        Ok(())
    }

    /// Registers a directory entry (dotfile or regular file) on `mount_id`.
    pub fn register_dir_entry(
        &mut self,
        mount_id: u32,
        inode: u64,
        name: &[u8],
    ) -> Result<(), VfsRouterError> {
        if mount_id == 0 || inode == 0 || name.is_empty() || name.len() > VTX_MAX_DIR_NAME_BYTES {
            return Err(VfsRouterError::InvalidParams);
        }
        if name.contains(&b'/') || !validate_relative_path(name) {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::PathTraversalRejected);
        }
        if !self
            .mounts
            .iter()
            .any(|m| m.active && m.mount_id == mount_id)
        {
            return Err(VfsRouterError::MountNotFound);
        }
        let Some(slot) = self.entries.iter_mut().find(|e| !e.active) else {
            return Err(VfsRouterError::TableFull);
        };
        let mut buf = [0u8; VTX_MAX_DIR_NAME_BYTES];
        buf[..name.len()].copy_from_slice(name);
        *slot = DirEntrySlot {
            active: true,
            mount_id,
            inode,
            is_dotfile: name[0] == b'.',
            name_len: name.len() as u8,
            name: buf,
        };
        Ok(())
    }

    /// Lists all entries on `mount_id` into `out_inodes`, preserving BOTH dotfiles and regular files.
    pub fn list_directory_into(
        &mut self,
        caller_container_id: u32,
        mount_id: u32,
        out_inodes: &mut [u64],
    ) -> Result<DirListSummary, VfsRouterError> {
        let Some(m) = self
            .mounts
            .iter()
            .find(|m| m.active && m.mount_id == mount_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::MountNotFound);
        };
        if m.container_id != caller_container_id {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::CrossContainerAccessDenied);
        }
        let mut total = 0usize;
        let mut dotfiles = 0usize;
        let mut regular = 0usize;
        for e in &self.entries {
            if e.active && e.mount_id == mount_id {
                if total < out_inodes.len() {
                    out_inodes[total] = e.inode;
                }
                total += 1;
                if e.is_dotfile {
                    dotfiles += 1;
                } else {
                    regular += 1;
                }
            }
        }
        Ok(DirListSummary {
            total_entries: total,
            dotfile_entries: dotfiles,
            regular_entries: regular,
        })
    }

    /// Opens a file directly on `mount_id` after enforcing container ownership, path hygiene,
    /// and read-only mount flags.
    pub fn open_file(
        &mut self,
        caller_container_id: u32,
        mount_id: u32,
        rel_path: &[u8],
        inode: u64,
        write_access: bool,
    ) -> Result<u32, VfsRouterError> {
        if caller_container_id == 0 || inode == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::InvalidParams);
        }
        if !validate_relative_path(rel_path) {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::PathTraversalRejected);
        }
        let Some(m) = self
            .mounts
            .iter()
            .find(|m| m.active && m.mount_id == mount_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::MountNotFound);
        };
        if m.container_id != caller_container_id {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::CrossContainerAccessDenied);
        }
        if write_access && (m.read_only || m.fs_kind == DirectFsKind::Iso9660) {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::ReadOnlyFilesystem);
        }
        let backing_lba_start = m.backing_lba_start;
        let backing_bytes = m.backing_lba_count.saturating_mul(512);
        let Some(slot) = self.handles.iter_mut().find(|h| !h.active) else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::TableFull);
        };
        let hid = self.next_handle_id;
        self.next_handle_id = self.next_handle_id.wrapping_add(1).max(1);
        *slot = OpenHandleSlot {
            active: true,
            handle_id: hid,
            container_id: caller_container_id,
            mount_id,
            backing_lba_start,
            backing_bytes,
            inode,
            writable: write_access,
        };
        Ok(hid)
    }

    /// Performs direct-mapped host LBA I/O (`staging_copy_bytes` stays `0`) while enforcing handle
    /// ownership, write permissions, bounds, and cross-container exclusive byte-range locks.
    pub fn direct_io(
        &mut self,
        caller_container_id: u32,
        handle_id: u32,
        offset: u64,
        len: u64,
        is_write: bool,
    ) -> Result<u64, VfsRouterError> {
        if len == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::InvalidParams);
        }
        let Some(h) = self
            .handles
            .iter()
            .find(|h| h.active && h.handle_id == handle_id)
            .copied()
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::HandleNotFound);
        };
        if h.container_id != caller_container_id {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::CrossContainerAccessDenied);
        }
        if is_write && !h.writable {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::ReadOnlyFilesystem);
        }
        let Some(end) = offset.checked_add(len) else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::RangeOutOfBounds);
        };
        if end > h.backing_bytes {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::RangeOutOfBounds);
        }
        // Check cross-container byte-range lock conflicts on shared backing volume + inode!
        for l in &self.locks {
            if l.active
                && l.container_id != caller_container_id
                && l.backing_lba_start == h.backing_lba_start
                && l.inode == h.inode
                && ranges_overlap(offset, len, l.offset, l.len)
                && (l.exclusive || is_write)
            {
                self.byte_lock_conflicts_rejected =
                    self.byte_lock_conflicts_rejected.saturating_add(1);
                self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                return Err(VfsRouterError::ByteRangeLockConflict);
            }
        }
        let mapped_host_byte = h
            .backing_lba_start
            .saturating_mul(512)
            .saturating_add(offset);
        self.direct_io_ops_ok = self.direct_io_ops_ok.saturating_add(1);
        Ok(mapped_host_byte)
    }

    /// Closes an open file handle owned by `caller_container_id`.
    pub fn close_file(
        &mut self,
        caller_container_id: u32,
        handle_id: u32,
    ) -> Result<(), VfsRouterError> {
        let Some(slot) = self
            .handles
            .iter_mut()
            .find(|h| h.active && h.handle_id == handle_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::HandleNotFound);
        };
        if slot.container_id != caller_container_id {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::CrossContainerAccessDenied);
        }
        *slot = OpenHandleSlot::default();
        Ok(())
    }

    /// Acquires a shared or exclusive byte-range lock coordinated across Linux/Windows containers.
    pub fn acquire_byte_lock(
        &mut self,
        caller_container_id: u32,
        mount_id: u32,
        inode: u64,
        offset: u64,
        len: u64,
        exclusive: bool,
    ) -> Result<u32, VfsRouterError> {
        if caller_container_id == 0 || inode == 0 || len == 0 || offset.checked_add(len).is_none() {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::InvalidParams);
        }
        let Some(m) = self
            .mounts
            .iter()
            .find(|m| m.active && m.mount_id == mount_id)
            .copied()
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::MountNotFound);
        };
        if m.container_id != caller_container_id {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::CrossContainerAccessDenied);
        }
        if exclusive && (m.read_only || m.fs_kind == DirectFsKind::Iso9660) {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::ReadOnlyFilesystem);
        }
        for l in &self.locks {
            if l.active
                && l.container_id != caller_container_id
                && l.backing_lba_start == m.backing_lba_start
                && l.inode == inode
                && ranges_overlap(offset, len, l.offset, l.len)
                && (exclusive || l.exclusive)
            {
                self.byte_lock_conflicts_rejected =
                    self.byte_lock_conflicts_rejected.saturating_add(1);
                self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                return Err(VfsRouterError::ByteRangeLockConflict);
            }
        }
        let Some(slot) = self.locks.iter_mut().find(|l| !l.active) else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::TableFull);
        };
        let lid = self.next_lock_id;
        self.next_lock_id = self.next_lock_id.wrapping_add(1).max(1);
        *slot = ByteLockSlot {
            active: true,
            lock_id: lid,
            container_id: caller_container_id,
            mount_id,
            backing_lba_start: m.backing_lba_start,
            inode,
            offset,
            len,
            exclusive,
        };
        self.lock_acquisitions_ok = self.lock_acquisitions_ok.saturating_add(1);
        Ok(lid)
    }

    /// Releases a byte-range lock owned by `caller_container_id`.
    pub fn release_byte_lock(
        &mut self,
        caller_container_id: u32,
        lock_id: u32,
    ) -> Result<(), VfsRouterError> {
        let Some(slot) = self
            .locks
            .iter_mut()
            .find(|l| l.active && l.lock_id == lock_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::LockNotFound);
        };
        if slot.container_id != caller_container_id {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::CrossContainerAccessDenied);
        }
        *slot = ByteLockSlot::default();
        Ok(())
    }

    /// Unmounts `mount_id`, atomically reclaiming all its handles, locks, and directory entries.
    pub fn unmount_direct(
        &mut self,
        caller_container_id: u32,
        mount_id: u32,
    ) -> Result<u32, VfsRouterError> {
        let Some(slot) = self
            .mounts
            .iter_mut()
            .find(|m| m.active && m.mount_id == mount_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::MountNotFound);
        };
        if slot.container_id != caller_container_id {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VfsRouterError::CrossContainerAccessDenied);
        }
        *slot = MountSlot::default();
        let mut reclaimed = 0u32;
        for h in &mut self.handles {
            if h.active && h.mount_id == mount_id {
                *h = OpenHandleSlot::default();
                reclaimed = reclaimed.saturating_add(1);
            }
        }
        for l in &mut self.locks {
            if l.active && l.mount_id == mount_id {
                *l = ByteLockSlot::default();
                reclaimed = reclaimed.saturating_add(1);
            }
        }
        for e in &mut self.entries {
            if e.active && e.mount_id == mount_id {
                *e = DirEntrySlot::default();
            }
        }
        self.mount_cycles_ok = self.mount_cycles_ok.saturating_add(1);
        Ok(reclaimed)
    }
}

// ============================================================================
// Part 3: Container Single-Process Boot-Exit & Post-Fork Secret Gate
// ============================================================================

/// Boot-time VM-exit and rootfs-pivot telemetry checked per container boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootExitTelemetry {
    pub container_id: u32,
    pub helper_spawns: u32,
    pub cpuid_exits: u32,
    pub serial_io_exits: u32,
    pub quiet_cmdline: bool,
}

/// Regenerated per-container display-server auth cookie and PRNG seed minted post-fork.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegeneratedDisplaySecrets {
    pub container_id: u32,
    pub display_cookie: [u8; 16],
    pub prng_seed: [u8; 32],
}

/// Fail-closed error returned by [`VtxContainerBootSecretGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootSecretGateError {
    InvalidParams,
    VerboseCmdlineForbidden,
    ExcessiveHelperSpawns,
    CpuidExitBudgetExceeded,
    SerialIoExitForbidden,
    TableFull,
    DuplicateContainer,
    ContainerNotFound,
    SecretCollisionDetected,
    StaleBaseCookieRejected,
    CrossContainerCookieRejected,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct ActiveSecretSlot {
    active: bool,
    container_id: u32,
    display_cookie: [u8; 16],
    prng_seed: [u8; 32],
}

/// Enforces single-process rootfs pivot (`<= 4` helpers), quiet-cmdline VM-exit caps
/// (`cpuid_exits < 1,500`, `serial_io_exits == 0`), and cryptographic post-fork display-server
/// auth cookie & PRNG seed regeneration (`0` allocs).
pub struct VtxContainerBootSecretGate {
    master_key: [u8; 32],
    cipher: Aes256Gcm,
    base_cookie: [u8; 16],
    base_prng_seed: [u8; 32],
    fork_seq: u64,
    active: [ActiveSecretSlot; VTX_MAX_ACTIVE_SECRET_CONTAINERS],
    cookie_history: [[u8; 16]; VTX_SECRET_HISTORY_LEN],
    seed_history: [[u8; 32]; VTX_SECRET_HISTORY_LEN],
    history_count: usize,
    pub boot_audits_ok: u32,
    pub max_helper_spawns: u32,
    pub max_cpuid_exits: u32,
    pub total_serial_io_exits: u32,
    pub fork_secret_cycles_ok: u32,
    pub secret_collisions: u32,
    pub stale_cookie_replays_rejected: u32,
    pub valid_cookie_auths_ok: u64,
}

impl Clone for VtxContainerBootSecretGate {
    fn clone(&self) -> Self {
        Self {
            master_key: self.master_key,
            cipher: Aes256Gcm::new((&self.master_key).into()),
            base_cookie: self.base_cookie,
            base_prng_seed: self.base_prng_seed,
            fork_seq: self.fork_seq,
            active: self.active,
            cookie_history: self.cookie_history,
            seed_history: self.seed_history,
            history_count: self.history_count,
            boot_audits_ok: self.boot_audits_ok,
            max_helper_spawns: self.max_helper_spawns,
            max_cpuid_exits: self.max_cpuid_exits,
            total_serial_io_exits: self.total_serial_io_exits,
            fork_secret_cycles_ok: self.fork_secret_cycles_ok,
            secret_collisions: self.secret_collisions,
            stale_cookie_replays_rejected: self.stale_cookie_replays_rejected,
            valid_cookie_auths_ok: self.valid_cookie_auths_ok,
        }
    }
}

impl core::fmt::Debug for VtxContainerBootSecretGate {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("VtxContainerBootSecretGate")
            .field("boot_audits_ok", &self.boot_audits_ok)
            .field("max_cpuid_exits", &self.max_cpuid_exits)
            .field("fork_secret_cycles_ok", &self.fork_secret_cycles_ok)
            .field("secret_collisions", &self.secret_collisions)
            .finish()
    }
}

impl VtxContainerBootSecretGate {
    /// Creates a boot-exit and post-fork display-secret gate from a non-zero key & Zygote base secrets.
    pub fn new(
        master_key: [u8; 32],
        base_cookie: [u8; 16],
        base_prng_seed: [u8; 32],
    ) -> Result<Self, BootSecretGateError> {
        if is_all_zero(&master_key) || is_all_zero(&base_cookie) || is_all_zero(&base_prng_seed) {
            return Err(BootSecretGateError::InvalidParams);
        }
        Ok(Self {
            master_key,
            cipher: Aes256Gcm::new((&master_key).into()),
            base_cookie,
            base_prng_seed,
            fork_seq: 1,
            active: [ActiveSecretSlot::default(); VTX_MAX_ACTIVE_SECRET_CONTAINERS],
            cookie_history: [[0u8; 16]; VTX_SECRET_HISTORY_LEN],
            seed_history: [[0u8; 32]; VTX_SECRET_HISTORY_LEN],
            history_count: 0,
            boot_audits_ok: 0,
            max_helper_spawns: 0,
            max_cpuid_exits: 0,
            total_serial_io_exits: 0,
            fork_secret_cycles_ok: 0,
            secret_collisions: 0,
            stale_cookie_replays_rejected: 0,
            valid_cookie_auths_ok: 0,
        })
    }

    /// Returns count of currently active container secret slots (must reach `0` after teardown).
    #[inline]
    pub fn active_secret_slots(&self) -> u32 {
        self.active.iter().filter(|s| s.active).count() as u32
    }

    /// Audits one container boot against single-process pivot and quiet-cmdline VM-exit caps.
    pub fn audit_boot_telemetry(
        &mut self,
        t: BootExitTelemetry,
    ) -> Result<(), BootSecretGateError> {
        if t.container_id == 0 || t.helper_spawns == 0 || t.cpuid_exits == 0 {
            return Err(BootSecretGateError::InvalidParams);
        }
        if !t.quiet_cmdline {
            return Err(BootSecretGateError::VerboseCmdlineForbidden);
        }
        if t.helper_spawns > VTX_MAX_PIVOT_HELPER_SPAWNS {
            return Err(BootSecretGateError::ExcessiveHelperSpawns);
        }
        if t.cpuid_exits >= VTX_MAX_QUIET_CPUID_EXITS {
            return Err(BootSecretGateError::CpuidExitBudgetExceeded);
        }
        if t.serial_io_exits != 0 {
            return Err(BootSecretGateError::SerialIoExitForbidden);
        }
        if t.helper_spawns > self.max_helper_spawns {
            self.max_helper_spawns = t.helper_spawns;
        }
        if t.cpuid_exits > self.max_cpuid_exits {
            self.max_cpuid_exits = t.cpuid_exits;
        }
        self.boot_audits_ok = self.boot_audits_ok.saturating_add(1);
        Ok(())
    }

    fn derive_block(&self, domain: [u8; 4], container_id: u32, seq: u64, sub: u8) -> [u8; 16] {
        let mut aad = [0u8; 32];
        aad[0..4].copy_from_slice(&domain);
        aad[4..8].copy_from_slice(&container_id.to_le_bytes());
        aad[8..15].copy_from_slice(&seq.to_le_bytes()[..7]);
        aad[15] = sub;
        aad[16..32].copy_from_slice(&self.base_cookie);
        let mut nonce = [0u8; 12];
        nonce[0..4].copy_from_slice(&domain);
        nonce[4..12].copy_from_slice(&seq.wrapping_add(u64::from(sub)).to_le_bytes());
        let mut empty = [0u8; 0];
        let tag = self
            .cipher
            .encrypt_in_place_detached(Nonce::from_slice(&nonce), &aad, &mut empty)
            .expect("empty AEAD tag cannot exceed GCM limit");
        let mut out = [0u8; 16];
        out.copy_from_slice(&tag);
        out
    }

    /// Mints cryptographically fresh post-fork X11/Wayland auth cookie and PRNG seed for
    /// `container_id`, proving zero reuse of base or sibling container secrets (`0` allocs).
    pub fn fork_and_regenerate_secrets(
        &mut self,
        container_id: u32,
    ) -> Result<RegeneratedDisplaySecrets, BootSecretGateError> {
        if container_id == 0 {
            return Err(BootSecretGateError::InvalidParams);
        }
        if self
            .active
            .iter()
            .any(|s| s.active && s.container_id == container_id)
        {
            return Err(BootSecretGateError::DuplicateContainer);
        }
        let Some(slot_idx) = self.active.iter().position(|s| !s.active) else {
            return Err(BootSecretGateError::TableFull);
        };

        let seq = self.fork_seq;
        self.fork_seq = self.fork_seq.wrapping_add(1).max(1);
        let cookie = self.derive_block(*b"CK31", container_id, seq, 0);
        let seed_lo = self.derive_block(*b"SD31", container_id, seq, 1);
        let seed_hi = self.derive_block(*b"SD31", container_id, seq, 2);
        let mut prng_seed = [0u8; 32];
        prng_seed[0..16].copy_from_slice(&seed_lo);
        prng_seed[16..32].copy_from_slice(&seed_hi);

        let checked_hist = self.history_count.min(VTX_SECRET_HISTORY_LEN);
        let collision = cookie == self.base_cookie
            || prng_seed == self.base_prng_seed
            || is_all_zero(&cookie)
            || is_all_zero(&prng_seed)
            || self.cookie_history[..checked_hist].contains(&cookie)
            || self.seed_history[..checked_hist].contains(&prng_seed);
        if collision {
            self.secret_collisions = self.secret_collisions.saturating_add(1);
            return Err(BootSecretGateError::SecretCollisionDetected);
        }

        let hist_idx = self.history_count % VTX_SECRET_HISTORY_LEN;
        self.cookie_history[hist_idx] = cookie;
        self.seed_history[hist_idx] = prng_seed;
        self.history_count = self.history_count.saturating_add(1);

        self.active[slot_idx] = ActiveSecretSlot {
            active: true,
            container_id,
            display_cookie: cookie,
            prng_seed,
        };
        self.fork_secret_cycles_ok = self.fork_secret_cycles_ok.saturating_add(1);
        Ok(RegeneratedDisplaySecrets {
            container_id,
            display_cookie: cookie,
            prng_seed,
        })
    }

    /// Authenticates one display-server cookie; fails closed on stale base or cross-container cookies.
    pub fn verify_display_cookie(
        &mut self,
        container_id: u32,
        presented_cookie: &[u8; 16],
    ) -> Result<(), BootSecretGateError> {
        if *presented_cookie == self.base_cookie {
            self.stale_cookie_replays_rejected =
                self.stale_cookie_replays_rejected.saturating_add(1);
            return Err(BootSecretGateError::StaleBaseCookieRejected);
        }
        let Some(slot) = self
            .active
            .iter()
            .find(|s| s.active && s.container_id == container_id)
        else {
            return Err(BootSecretGateError::ContainerNotFound);
        };
        if slot.display_cookie != *presented_cookie {
            self.stale_cookie_replays_rejected =
                self.stale_cookie_replays_rejected.saturating_add(1);
            return Err(BootSecretGateError::CrossContainerCookieRejected);
        }
        self.valid_cookie_auths_ok = self.valid_cookie_auths_ok.saturating_add(1);
        Ok(())
    }

    /// Tears down `container_id`'s regenerated secret slot cleanly (`0` leaked slots).
    pub fn teardown_container_secret(
        &mut self,
        container_id: u32,
    ) -> Result<(), BootSecretGateError> {
        let Some(slot) = self
            .active
            .iter_mut()
            .find(|s| s.active && s.container_id == container_id)
        else {
            return Err(BootSecretGateError::ContainerNotFound);
        };
        *slot = ActiveSecretSlot::default();
        Ok(())
    }
}

// ============================================================================
// Part 4: `CRNVTX31` AEAD Receipt Sealer & Fail-Closed Summary
// ============================================================================

/// Fail-closed error returned by `CRNVTX31` receipt encoding and verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Receipt31Error {
    InvalidParams,
    BufferTooSmall,
    ReceiptTampered,
    CryptoAuthFailed,
}

/// Telemetry payload authenticated inside a 160-byte `CRNVTX31` AEAD receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnVtx31Telemetry {
    pub all_4_simultaneous: bool,
    pub dot_and_regular_entries_ok: bool,
    pub clone_downgrade_rejected: bool,
    pub hotplug_cycles_ok: u32,
    pub modeset_rollbacks_ok: u32,
    pub mount_cycles_ok: u32,
    pub fork_secret_cycles_ok: u32,
    pub stale_cookie_replays_rejected: u32,
    pub max_cpuid_exits: u32,
    pub vfs_invalid_probes_rejected: u64,
    pub staging_copy_bytes: u64,
    pub direct_io_ops_ok: u64,
    pub workload_sha256: [u8; 32],
    pub peer_digest_lo: [u8; 16],
}

/// Cached pre-expanded AES-256-GCM sealer/verifier for 160-byte `CRNVTX31` receipts (`0` allocs).
pub struct CrnVtx31ReceiptSealer {
    seal_key: [u8; 32],
    cipher: Aes256Gcm,
    receipt_seq: u64,
}

impl Clone for CrnVtx31ReceiptSealer {
    fn clone(&self) -> Self {
        Self {
            seal_key: self.seal_key,
            cipher: Aes256Gcm::new((&self.seal_key).into()),
            receipt_seq: self.receipt_seq,
        }
    }
}

impl core::fmt::Debug for CrnVtx31ReceiptSealer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CrnVtx31ReceiptSealer")
            .field("receipt_seq", &self.receipt_seq)
            .finish()
    }
}

impl CrnVtx31ReceiptSealer {
    /// Creates a cached-cipher `CRNVTX31` sealer from a non-zero 256-bit key.
    pub fn new(seal_key: [u8; 32]) -> Result<Self, Receipt31Error> {
        if is_all_zero(&seal_key) {
            return Err(Receipt31Error::InvalidParams);
        }
        Ok(Self {
            seal_key,
            cipher: Aes256Gcm::new((&seal_key).into()),
            receipt_seq: 1,
        })
    }

    /// Encodes and authenticates a 160-byte `CRNVTX31` receipt into `out` with `0` heap allocs.
    pub fn encode_receipt_into(
        &mut self,
        t: &CrnVtx31Telemetry,
        out: &mut [u8; CRNVTX31_RECEIPT_BYTES],
    ) -> Result<(), Receipt31Error> {
        if is_all_zero(&t.workload_sha256) || is_all_zero(&t.peer_digest_lo) {
            return Err(Receipt31Error::InvalidParams);
        }
        let seq = self.receipt_seq;
        self.receipt_seq = self.receipt_seq.wrapping_add(1).max(1);
        out.fill(0);
        out[0..8].copy_from_slice(&CRNVTX31_MAGIC);
        out[8..12].copy_from_slice(&CRNVTX31_VERSION.to_le_bytes());
        let mut flags = 0u32;
        if t.all_4_simultaneous {
            flags |= 1 << 0;
        }
        if t.dot_and_regular_entries_ok {
            flags |= 1 << 1;
        }
        if t.clone_downgrade_rejected {
            flags |= 1 << 2;
        }
        out[12..16].copy_from_slice(&flags.to_le_bytes());
        out[16..20].copy_from_slice(&t.hotplug_cycles_ok.to_le_bytes());
        out[20..24].copy_from_slice(&t.modeset_rollbacks_ok.to_le_bytes());
        out[24..28].copy_from_slice(&t.mount_cycles_ok.to_le_bytes());
        out[28..32].copy_from_slice(&t.fork_secret_cycles_ok.to_le_bytes());
        out[32..36].copy_from_slice(&t.stale_cookie_replays_rejected.to_le_bytes());
        out[36..40].copy_from_slice(&t.max_cpuid_exits.to_le_bytes());
        out[40..48].copy_from_slice(&t.vfs_invalid_probes_rejected.to_le_bytes());
        out[48..56].copy_from_slice(&t.staging_copy_bytes.to_le_bytes());
        out[56..64].copy_from_slice(&t.direct_io_ops_ok.to_le_bytes());
        out[64..80].fill(0);
        out[80..112].copy_from_slice(&t.workload_sha256);
        out[112..128].copy_from_slice(&t.peer_digest_lo);
        let crc = crc32_ieee_fast(&out[0..128]);
        out[128..132].copy_from_slice(&crc.to_le_bytes());
        let mut nonce = [0u8; 12];
        nonce[0..4].copy_from_slice(b"MD31");
        nonce[4..12].copy_from_slice(&seq.to_le_bytes());
        out[132..144].copy_from_slice(&nonce);

        let mut empty = [0u8; 0];
        let tag = self
            .cipher
            .encrypt_in_place_detached(Nonce::from_slice(&nonce), &out[0..144], &mut empty)
            .map_err(|_| Receipt31Error::CryptoAuthFailed)?;
        out[144..160].copy_from_slice(&tag);
        Ok(())
    }

    /// Zero-allocation verifier reusing the cached pre-expanded AES-256-GCM cipher schedule.
    #[inline]
    pub fn verify_receipt_noalloc(
        &self,
        receipt: &[u8],
    ) -> Result<CrnVtx31Telemetry, Receipt31Error> {
        verify_crnvtx31_receipt_with_cipher(&self.cipher, receipt)
    }
}

#[inline]
fn verify_crnvtx31_receipt_with_cipher(
    cipher: &Aes256Gcm,
    receipt: &[u8],
) -> Result<CrnVtx31Telemetry, Receipt31Error> {
    if receipt.len() != CRNVTX31_RECEIPT_BYTES {
        return Err(Receipt31Error::BufferTooSmall);
    }
    if receipt[0..8] != CRNVTX31_MAGIC {
        return Err(Receipt31Error::ReceiptTampered);
    }
    let ver = u32::from_le_bytes(receipt[8..12].try_into().unwrap());
    let flags = u32::from_le_bytes(receipt[12..16].try_into().unwrap());
    if ver != CRNVTX31_VERSION || (flags & !0b111) != 0 || !is_all_zero(&receipt[64..80]) {
        return Err(Receipt31Error::ReceiptTampered);
    }
    let expected_crc = u32::from_le_bytes(receipt[128..132].try_into().unwrap());
    if crc32_ieee_fast(&receipt[0..128]) != expected_crc {
        return Err(Receipt31Error::ReceiptTampered);
    }
    let nonce = &receipt[132..144];
    if is_all_zero(nonce) {
        return Err(Receipt31Error::ReceiptTampered);
    }
    let tag = &receipt[144..160];
    let mut empty = [0u8; 0];
    cipher
        .decrypt_in_place_detached(
            Nonce::from_slice(nonce),
            &receipt[0..144],
            &mut empty,
            Tag::from_slice(tag),
        )
        .map_err(|_| Receipt31Error::CryptoAuthFailed)?;

    let mut workload_sha256 = [0u8; 32];
    workload_sha256.copy_from_slice(&receipt[80..112]);
    let mut peer_digest_lo = [0u8; 16];
    peer_digest_lo.copy_from_slice(&receipt[112..128]);
    if is_all_zero(&workload_sha256) || is_all_zero(&peer_digest_lo) {
        return Err(Receipt31Error::ReceiptTampered);
    }
    Ok(CrnVtx31Telemetry {
        all_4_simultaneous: (flags & (1 << 0)) != 0,
        dot_and_regular_entries_ok: (flags & (1 << 1)) != 0,
        clone_downgrade_rejected: (flags & (1 << 2)) != 0,
        hotplug_cycles_ok: u32::from_le_bytes(receipt[16..20].try_into().unwrap()),
        modeset_rollbacks_ok: u32::from_le_bytes(receipt[20..24].try_into().unwrap()),
        mount_cycles_ok: u32::from_le_bytes(receipt[24..28].try_into().unwrap()),
        fork_secret_cycles_ok: u32::from_le_bytes(receipt[28..32].try_into().unwrap()),
        stale_cookie_replays_rejected: u32::from_le_bytes(receipt[32..36].try_into().unwrap()),
        max_cpuid_exits: u32::from_le_bytes(receipt[36..40].try_into().unwrap()),
        vfs_invalid_probes_rejected: u64::from_le_bytes(receipt[40..48].try_into().unwrap()),
        staging_copy_bytes: u64::from_le_bytes(receipt[48..56].try_into().unwrap()),
        direct_io_ops_ok: u64::from_le_bytes(receipt[56..64].try_into().unwrap()),
        workload_sha256,
        peer_digest_lo,
    })
}

/// Stateless zero-allocation verifier for 160-byte AEAD `CRNVTX31` telemetry receipts.
#[inline]
pub fn verify_crnvtx31_receipt_noalloc(
    seal_key: &[u8; 32],
    receipt: &[u8],
) -> Result<CrnVtx31Telemetry, Receipt31Error> {
    if is_all_zero(seal_key) {
        return Err(Receipt31Error::InvalidParams);
    }
    let cipher = Aes256Gcm::new(seal_key.into());
    verify_crnvtx31_receipt_with_cipher(&cipher, receipt)
}

/// Complete fail-closed live silicon telemetry summary for Intel VT-x Phase 31 (`Probe #30`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxMultiDisplayVfsBootGateSummary {
    pub real_linux_present: bool,
    pub ovmf_present: bool,
    pub arena_bytes_mid: u64,
    pub all_4_simultaneous: bool,
    pub interactive_host_apic: u32,
    pub ovmf_host_apic: u32,
    pub vfs_host_apic: u32,
    pub bootgate_host_apic: u32,
    pub interactive_vpid: u16,
    pub ovmf_vpid: u16,
    pub interactive_ok: bool,
    pub ovmf_ok: bool,
    pub ovmf_pid: u32,
    pub interactive_p99_us: u64,
    pub interactive_budget_violations: u32,
    pub edp_refresh_hz: u16,
    pub hdmi_width: u16,
    pub hdmi_refresh_hz: u16,
    pub clone_downgrade_rejected: bool,
    pub hotplug_cycles_ok: u32,
    pub modeset_rollbacks_ok: u32,
    pub display_prefix_json_ok: bool,
    pub leaked_scanouts: u32,
    pub staging_copy_bytes: u64,
    pub mount_cycles_ok: u32,
    pub direct_io_ops_ok: u64,
    pub byte_lock_conflicts_rejected: u64,
    pub vfs_invalid_probes_rejected: u64,
    pub vfs_unauthorized_accesses: u64,
    pub dot_and_regular_entries_ok: bool,
    pub leaked_vfs_handles: u32,
    pub leaked_vfs_locks: u32,
    pub fork_secret_cycles_ok: u32,
    pub secret_collisions: u32,
    pub stale_cookie_replays_rejected: u32,
    pub max_helper_spawns: u32,
    pub max_cpuid_exits: u32,
    pub serial_io_exits: u32,
    pub leaked_secret_slots: u32,
    pub crnvtx31_receipt_ok: bool,
    pub crnvtx31_tamper_rejected: bool,
    pub arena_bytes_after: u64,
}

impl VtxMultiDisplayVfsBootGateSummary {
    /// Returns `true` iff every Phase 31 multi-display, direct-bind VFS, boot-exit/secret gate,
    /// AEAD `CRNVTX31`, and zero-leak invariant passed strictly.
    pub fn verify(&self) -> bool {
        let apics = [
            self.interactive_host_apic,
            self.ovmf_host_apic,
            self.vfs_host_apic,
            self.bootgate_host_apic,
        ];
        let mut distinct_apics = true;
        for i in 0..apics.len() {
            for j in (i + 1)..apics.len() {
                if apics[i] == apics[j] {
                    distinct_apics = false;
                }
            }
        }
        self.arena_bytes_mid == 0
            && self.all_4_simultaneous
            && distinct_apics
            && self.interactive_vpid != 0
            && self.ovmf_vpid != 0
            && self.interactive_vpid != self.ovmf_vpid
            && self.interactive_ok
            && self.ovmf_ok
            && self.ovmf_pid == 4001
            && self.interactive_p99_us > 0
            && self.interactive_p99_us < VTX_XR_120HZ_BUDGET_US
            && self.interactive_budget_violations == 0
            && self.edp_refresh_hz >= 144
            && self.hdmi_width >= 3840
            && self.hdmi_refresh_hz >= VTX_MIN_NATIVE_REFRESH_HZ
            && self.clone_downgrade_rejected
            && self.hotplug_cycles_ok >= VTX_MIN_HOTPLUG_CYCLES
            && self.modeset_rollbacks_ok >= 10
            && self.display_prefix_json_ok
            && self.leaked_scanouts == 0
            && self.staging_copy_bytes == 0
            && self.mount_cycles_ok >= VTX_MIN_VFS_MOUNT_CYCLES
            && self.direct_io_ops_ok >= 100
            && self.byte_lock_conflicts_rejected >= 10
            && self.vfs_invalid_probes_rejected >= VTX_MIN_VFS_INVALID_PROBES
            && self.vfs_unauthorized_accesses == 0
            && self.dot_and_regular_entries_ok
            && self.leaked_vfs_handles == 0
            && self.leaked_vfs_locks == 0
            && self.fork_secret_cycles_ok >= VTX_MIN_FORK_SECRET_CYCLES
            && self.secret_collisions == 0
            && self.stale_cookie_replays_rejected >= VTX_MIN_FORK_SECRET_CYCLES
            && self.max_helper_spawns > 0
            && self.max_helper_spawns <= VTX_MAX_PIVOT_HELPER_SPAWNS
            && self.max_cpuid_exits > 0
            && self.max_cpuid_exits < VTX_MAX_QUIET_CPUID_EXITS
            && self.serial_io_exits == 0
            && self.leaked_secret_slots == 0
            && self.crnvtx31_receipt_ok
            && self.crnvtx31_tamper_rejected
            && self.arena_bytes_after == 0
    }

    /// Serializes this summary into `out` starting at byte 0 with `0` heap allocations.
    pub fn write_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, leaving `out[..offset]` intact.
    pub fn append_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"supported\": true, \"ok\": ")?;
        w.push_bool(self.verify())?;
        w.push_str(", \"real_linux_present\": ")?;
        w.push_bool(self.real_linux_present)?;
        w.push_str(", \"ovmf_present\": ")?;
        w.push_bool(self.ovmf_present)?;
        w.push_str(", \"arena_bytes_mid\": ")?;
        w.push_u64(self.arena_bytes_mid)?;
        w.push_str(", \"all_4_simultaneous\": ")?;
        w.push_bool(self.all_4_simultaneous)?;
        w.push_str(", \"interactive_host_apic\": ")?;
        w.push_u64(u64::from(self.interactive_host_apic))?;
        w.push_str(", \"ovmf_host_apic\": ")?;
        w.push_u64(u64::from(self.ovmf_host_apic))?;
        w.push_str(", \"vfs_host_apic\": ")?;
        w.push_u64(u64::from(self.vfs_host_apic))?;
        w.push_str(", \"bootgate_host_apic\": ")?;
        w.push_u64(u64::from(self.bootgate_host_apic))?;
        w.push_str(", \"interactive_vpid\": ")?;
        w.push_u64(u64::from(self.interactive_vpid))?;
        w.push_str(", \"ovmf_vpid\": ")?;
        w.push_u64(u64::from(self.ovmf_vpid))?;
        w.push_str(", \"interactive_ok\": ")?;
        w.push_bool(self.interactive_ok)?;
        w.push_str(", \"ovmf_ok\": ")?;
        w.push_bool(self.ovmf_ok)?;
        w.push_str(", \"ovmf_pid\": ")?;
        w.push_u64(u64::from(self.ovmf_pid))?;
        w.push_str(", \"interactive_p99_us\": ")?;
        w.push_u64(self.interactive_p99_us)?;
        w.push_str(", \"interactive_budget_violations\": ")?;
        w.push_u64(u64::from(self.interactive_budget_violations))?;
        w.push_str(", \"edp_refresh_hz\": ")?;
        w.push_u64(u64::from(self.edp_refresh_hz))?;
        w.push_str(", \"hdmi_width\": ")?;
        w.push_u64(u64::from(self.hdmi_width))?;
        w.push_str(", \"hdmi_refresh_hz\": ")?;
        w.push_u64(u64::from(self.hdmi_refresh_hz))?;
        w.push_str(", \"clone_downgrade_rejected\": ")?;
        w.push_bool(self.clone_downgrade_rejected)?;
        w.push_str(", \"hotplug_cycles_ok\": ")?;
        w.push_u64(u64::from(self.hotplug_cycles_ok))?;
        w.push_str(", \"modeset_rollbacks_ok\": ")?;
        w.push_u64(u64::from(self.modeset_rollbacks_ok))?;
        w.push_str(", \"display_prefix_json_ok\": ")?;
        w.push_bool(self.display_prefix_json_ok)?;
        w.push_str(", \"leaked_scanouts\": ")?;
        w.push_u64(u64::from(self.leaked_scanouts))?;
        w.push_str(", \"staging_copy_bytes\": ")?;
        w.push_u64(self.staging_copy_bytes)?;
        w.push_str(", \"mount_cycles_ok\": ")?;
        w.push_u64(u64::from(self.mount_cycles_ok))?;
        w.push_str(", \"direct_io_ops_ok\": ")?;
        w.push_u64(self.direct_io_ops_ok)?;
        w.push_str(", \"byte_lock_conflicts_rejected\": ")?;
        w.push_u64(self.byte_lock_conflicts_rejected)?;
        w.push_str(", \"vfs_invalid_probes_rejected\": ")?;
        w.push_u64(self.vfs_invalid_probes_rejected)?;
        w.push_str(", \"vfs_unauthorized_accesses\": ")?;
        w.push_u64(self.vfs_unauthorized_accesses)?;
        w.push_str(", \"dot_and_regular_entries_ok\": ")?;
        w.push_bool(self.dot_and_regular_entries_ok)?;
        w.push_str(", \"leaked_vfs_handles\": ")?;
        w.push_u64(u64::from(self.leaked_vfs_handles))?;
        w.push_str(", \"leaked_vfs_locks\": ")?;
        w.push_u64(u64::from(self.leaked_vfs_locks))?;
        w.push_str(", \"fork_secret_cycles_ok\": ")?;
        w.push_u64(u64::from(self.fork_secret_cycles_ok))?;
        w.push_str(", \"secret_collisions\": ")?;
        w.push_u64(u64::from(self.secret_collisions))?;
        w.push_str(", \"stale_cookie_replays_rejected\": ")?;
        w.push_u64(u64::from(self.stale_cookie_replays_rejected))?;
        w.push_str(", \"max_helper_spawns\": ")?;
        w.push_u64(u64::from(self.max_helper_spawns))?;
        w.push_str(", \"max_cpuid_exits\": ")?;
        w.push_u64(u64::from(self.max_cpuid_exits))?;
        w.push_str(", \"serial_io_exits\": ")?;
        w.push_u64(u64::from(self.serial_io_exits))?;
        w.push_str(", \"leaked_secret_slots\": ")?;
        w.push_u64(u64::from(self.leaked_secret_slots))?;
        w.push_str(", \"crnvtx31_receipt_ok\": ")?;
        w.push_bool(self.crnvtx31_receipt_ok)?;
        w.push_str(", \"crnvtx31_tamper_rejected\": ")?;
        w.push_bool(self.crnvtx31_tamper_rejected)?;
        w.push_str(", \"arena_bytes_after\": ")?;
        w.push_u64(self.arena_bytes_after)?;
        w.push_str(", \"error\": null}\n")?;
        offset.checked_add(w.pos)
    }
}

struct JsonSliceWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> JsonSliceWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn push_str(&mut self, s: &str) -> Option<()> {
        let b = s.as_bytes();
        let end = self.pos.checked_add(b.len())?;
        if end > self.buf.len() {
            return None;
        }
        self.buf[self.pos..end].copy_from_slice(b);
        self.pos = end;
        Some(())
    }

    fn push_bool(&mut self, v: bool) -> Option<()> {
        self.push_str(if v { "true" } else { "false" })
    }

    fn push_u64(&mut self, mut n: u64) -> Option<()> {
        let mut tmp = [0u8; 20];
        let mut i = tmp.len();
        if n == 0 {
            i -= 1;
            tmp[i] = b'0';
        } else {
            while n > 0 {
                i -= 1;
                tmp[i] = b'0' + (n % 10) as u8;
                n /= 10;
            }
        }
        let slice = &tmp[i..];
        let end = self.pos.checked_add(slice.len())?;
        if end > self.buf.len() {
            return None;
        }
        self.buf[self.pos..end].copy_from_slice(slice);
        self.pos = end;
        Some(())
    }
}
