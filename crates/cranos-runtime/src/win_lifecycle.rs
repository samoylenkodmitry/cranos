//! Windows 11 storage boundary and multi-window recovery lifecycle.
//!
//! Enforces explicit disk allowlisting (zero silent `disk:auto` fallback), `StorageLeaseTable`
//! exclusivity for ephemeral physical partitions, `BaseRevision` drift refusal for persistent
//! CoW overlays, atomic import staging, availability-aware launcher actions, truthful
//! origin-derived access labels, single-owner `InputOwner` switching, `UncertainAfterDispatch`
//! non-replay semantics, and session-continuity window reconciliation.

#![forbid(unsafe_code)]

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use crate::focus_contract::HostWindowId;
use crate::virtual_nvme::{COW_PAGE_BYTES, CowRejectReason};

/// Opaque Windows VM environment instance identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EnvId(pub u64);

/// Opaque per-app run identifier inside a Windows environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RunId(pub u64);

/// Monotonic Windows user login session generation (changes on user switch / sign-out).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SessionGen(pub u64);

/// Monotonic guest multi-window agent connection generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AgentGen(pub u64);

/// Monotonic file-open request identifier (distinct even for two opens of the same path).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RequestId(pub u64);

/// Opaque host document grant identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GrantId(pub u64);

/// Immutable base-image revision binding a persistent CoW overlay to an exact base state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BaseRevision {
    pub partition_guid: [u8; 16],
    pub byte_len: u64,
    pub content_hash: [u8; 32],
}

/// Provenance of a CranOS-managed Windows base image, used to derive honest UI access labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageOrigin {
    /// Cleanly provisioned image with no pre-existing user profile or personal files.
    CleanProvisioned,
    /// Cloned/imported from an existing physical Windows installation (retains user files/apps).
    ImportedPhysicalWindows,
}

/// Explicit storage backing mode for a Windows profile (never silently falls back to `disk:auto`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WindowsBackingMode {
    /// CranOS-managed immutable base revision + persistent CoW overlay (zero physical disks).
    ManagedImage {
        base_rev: BaseRevision,
        overlay_id: String,
        origin: ImageOrigin,
    },
    /// Strictly temporary CoW overlay over one physical partition under an exclusive RO lease.
    /// Zero physical write-back; changes are discarded when the session ends.
    PhysicalPartitionEphemeral {
        disk_id: u32,
        partition_guid: [u8; 16],
        expected_size_bytes: u64,
    },
    /// Explicit whole-machine desktop mode with an allowlisted disk set (never auto-selected
    /// by individual app launches and never exposes unrelated host disks).
    LegacyWholeDisk { allowed_disks: Vec<u32> },
}

/// User-facing access boundary classification derived strictly from image provenance & shares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessBoundaryLevel {
    NarrowDocumentGrants,
    SharedWorkspaceProfile,
    ImportedExistingWindowsProfile,
    TemporaryPhysicalWindowsPartition,
    ExplicitLegacyWholeDisk,
}

/// Derived truthful UI disclosure for a Windows environment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AccessBoundarySummary {
    pub level: AccessBoundaryLevel,
    pub temporary_warning: bool,
    pub narrow_isolation_allowed: bool,
    pub exposed_physical_disks: Vec<u32>,
}

/// Summarizes the exact storage access boundary for a Windows backing mode and sharing policy.
pub fn derive_access_boundary(
    mode: &WindowsBackingMode,
    shared_workspace: bool,
) -> AccessBoundarySummary {
    match mode {
        WindowsBackingMode::ManagedImage {
            origin: ImageOrigin::CleanProvisioned,
            ..
        } => {
            if shared_workspace {
                AccessBoundarySummary {
                    level: AccessBoundaryLevel::SharedWorkspaceProfile,
                    temporary_warning: false,
                    narrow_isolation_allowed: false,
                    exposed_physical_disks: Vec::new(),
                }
            } else {
                AccessBoundarySummary {
                    level: AccessBoundaryLevel::NarrowDocumentGrants,
                    temporary_warning: false,
                    narrow_isolation_allowed: true,
                    exposed_physical_disks: Vec::new(),
                }
            }
        }
        WindowsBackingMode::ManagedImage {
            origin: ImageOrigin::ImportedPhysicalWindows,
            ..
        } => AccessBoundarySummary {
            level: AccessBoundaryLevel::ImportedExistingWindowsProfile,
            temporary_warning: false,
            narrow_isolation_allowed: false,
            exposed_physical_disks: Vec::new(),
        },
        WindowsBackingMode::PhysicalPartitionEphemeral { disk_id, .. } => AccessBoundarySummary {
            level: AccessBoundaryLevel::TemporaryPhysicalWindowsPartition,
            temporary_warning: true,
            narrow_isolation_allowed: false,
            exposed_physical_disks: alloc::vec![*disk_id],
        },
        WindowsBackingMode::LegacyWholeDisk { allowed_disks } => AccessBoundarySummary {
            level: AccessBoundaryLevel::ExplicitLegacyWholeDisk,
            temporary_warning: true,
            narrow_isolation_allowed: false,
            exposed_physical_disks: allowed_disks.clone(),
        },
    }
}

/// Errors returned when validating or acquiring a Windows storage backing before VM boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageMountError {
    MissingManagedImage,
    BaseRevisionDriftedOverlayPreserved,
    ActiveWriterConflict,
    InconsistentSourceVolume,
    EmptyAllowlist,
    UnrelatedDiskDenied,
    IndividualAppCannotUseWholeDisk,
}

/// Validates that a persistent CoW overlay's recorded [`BaseRevision`] still matches the live
/// immutable base revision byte-for-byte. Even if partition GUID and size stay unchanged, a
/// content hash mismatch refuses mount while leaving the overlay untouched for recovery.
pub fn validate_persistent_overlay(
    recorded: &BaseRevision,
    live: Option<&BaseRevision>,
) -> Result<(), StorageMountError> {
    let Some(live) = live else {
        return Err(StorageMountError::MissingManagedImage);
    };
    if recorded == live {
        Ok(())
    } else {
        Err(StorageMountError::BaseRevisionDriftedOverlayPreserved)
    }
}

/// Active lease kind held in [`StorageLeaseTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaseKind {
    ExclusiveReadOnlySession,
    ExclusiveWriter,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ActiveLease {
    lease_id: u64,
    disk_id: u32,
    partition_guid: [u8; 16],
    kind: LeaseKind,
}

/// Host-enforced lease table preventing concurrent writes while an ephemeral physical Windows
/// partition is mounted, and ensuring only allowlisted disks are ever attached to a VM.
#[derive(Clone, Debug, Default)]
pub struct StorageLeaseTable {
    next_id: u64,
    leases: Vec<ActiveLease>,
}

impl StorageLeaseTable {
    pub const fn new() -> Self {
        Self {
            next_id: 1,
            leases: Vec::new(),
        }
    }

    /// Acquires an exclusive read-only lease for a temporary physical Windows session.
    /// Refuses if any writer is active or if the source volume reports dirty/inconsistent state.
    pub fn acquire_ephemeral_ro(
        &mut self,
        disk_id: u32,
        partition_guid: [u8; 16],
        source_clean: bool,
    ) -> Result<u64, StorageMountError> {
        if !source_clean {
            return Err(StorageMountError::InconsistentSourceVolume);
        }
        if self.leases.iter().any(|l| {
            l.disk_id == disk_id
                && l.partition_guid == partition_guid
                && l.kind == LeaseKind::ExclusiveWriter
        }) {
            return Err(StorageMountError::ActiveWriterConflict);
        }
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.leases.push(ActiveLease {
            lease_id: id,
            disk_id,
            partition_guid,
            kind: LeaseKind::ExclusiveReadOnlySession,
        });
        Ok(id)
    }

    /// Acquires an exclusive writer lease on `(disk_id, partition_guid)`.
    /// Refuses if any ephemeral RO session or another writer holds a lease on the same partition.
    pub fn acquire_writer(
        &mut self,
        disk_id: u32,
        partition_guid: [u8; 16],
    ) -> Result<u64, StorageMountError> {
        if self
            .leases
            .iter()
            .any(|l| l.disk_id == disk_id && l.partition_guid == partition_guid)
        {
            return Err(StorageMountError::ActiveWriterConflict);
        }
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.leases.push(ActiveLease {
            lease_id: id,
            disk_id,
            partition_guid,
            kind: LeaseKind::ExclusiveWriter,
        });
        Ok(id)
    }

    pub fn release(&mut self, lease_id: u64) -> bool {
        if let Some(pos) = self.leases.iter().position(|l| l.lease_id == lease_id) {
            self.leases.swap_remove(pos);
            true
        } else {
            false
        }
    }

    /// Resolves the exact allowlisted disk IDs permitted for a VM launch into `out` after
    /// clearing it (zero heap allocations when `out` has capacity).
    pub fn resolve_allowed_disks_into(
        mode: &WindowsBackingMode,
        for_individual_app: bool,
        host_disks: &[u32],
        out: &mut Vec<u32>,
    ) -> Result<(), StorageMountError> {
        out.clear();
        match mode {
            WindowsBackingMode::ManagedImage { .. } => Ok(()),
            WindowsBackingMode::PhysicalPartitionEphemeral { disk_id, .. } => {
                if !host_disks.contains(disk_id) {
                    return Err(StorageMountError::MissingManagedImage);
                }
                out.push(*disk_id);
                Ok(())
            }
            WindowsBackingMode::LegacyWholeDisk { allowed_disks } => {
                if for_individual_app {
                    return Err(StorageMountError::IndividualAppCannotUseWholeDisk);
                }
                if allowed_disks.is_empty() {
                    return Err(StorageMountError::EmptyAllowlist);
                }
                for d in allowed_disks {
                    if !host_disks.contains(d) {
                        return Err(StorageMountError::UnrelatedDiskDenied);
                    }
                }
                out.extend_from_slice(allowed_disks);
                Ok(())
            }
        }
    }

    /// Resolves the exact allowlisted disk IDs permitted for a VM launch.
    /// Never scans or attaches unrelated host disks.
    pub fn resolve_allowed_disks(
        mode: &WindowsBackingMode,
        for_individual_app: bool,
        host_disks: &[u32],
    ) -> Result<Vec<u32>, StorageMountError> {
        let mut out = Vec::new();
        Self::resolve_allowed_disks_into(mode, for_individual_app, host_disks, &mut out)?;
        Ok(out)
    }
}

/// Atomic import transaction state ensuring interrupted or cancelled imports never corrupt
/// either the previously active saved Windows environment or the physical source partition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtomicImportManager {
    active_base: Option<BaseRevision>,
    staged: Option<BaseRevision>,
}

impl AtomicImportManager {
    pub const fn new(active_base: Option<BaseRevision>) -> Self {
        Self {
            active_base,
            staged: None,
        }
    }

    pub const fn active_base(&self) -> Option<BaseRevision> {
        self.active_base
    }

    pub const fn staged_base(&self) -> Option<BaseRevision> {
        self.staged
    }

    pub fn begin_import(&mut self, candidate: BaseRevision) {
        self.staged = Some(candidate);
    }

    /// Aborts an in-flight import, leaving `active_base` completely unchanged.
    pub fn cancel_import(&mut self) {
        self.staged = None;
    }

    /// Atomically swaps the verified completed import into the active slot.
    pub fn commit_verified(
        &mut self,
        verified_hash: [u8; 32],
    ) -> Result<BaseRevision, StorageMountError> {
        let Some(cand) = self.staged else {
            return Err(StorageMountError::MissingManagedImage);
        };
        if cand.content_hash != verified_hash {
            self.staged = None;
            return Err(StorageMountError::InconsistentSourceVolume);
        }
        self.active_base = Some(cand);
        self.staged = None;
        Ok(cand)
    }
}

/// Availability-aware launcher recommendation for an existing Windows application pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LauncherAction {
    UseExistingWindows,
    SetUpInWindows,
    LaunchWithWine,
}

pub fn resolve_launcher_action(
    installed_in_selected_env: bool,
    wine_compatible: bool,
    prefer_wine: bool,
) -> LauncherAction {
    if wine_compatible && (prefer_wine || !installed_in_selected_env) {
        LauncherAction::LaunchWithWine
    } else if installed_in_selected_env {
        LauncherAction::UseExistingWindows
    } else {
        LauncherAction::SetUpInWindows
    }
}

/// Strict single-owner input switch preventing duplicate keyboard/pointer delivery across
/// the per-app multi-window agent and the direct GOP/HID recovery desktop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputOwner {
    None,
    MultiWindowAgent(AgentGen),
    RecoveryDesktop,
}

/// High-level lifecycle phase of a single Windows VM environment (`EnvId`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvPhase {
    Stopped,
    Booting,
    AwaitingSignIn,
    /// Agent socket connected and handshaked, waiting for positive unlocked `DesktopReady`.
    AgentConnectedAwaitingDesktop {
        session_gen: SessionGen,
        agent_gen: AgentGen,
    },
    Ready {
        session_gen: SessionGen,
        agent_gen: AgentGen,
    },
    Locked {
        session_gen: SessionGen,
    },
    Degraded {
        session_gen: SessionGen,
    },
    ShuttingDownGraceful,
}

/// Pending per-app launch queued while the Windows environment is booting, locked, or awaiting
/// unlocked `DesktopReady`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingAppLaunch {
    pub req_id: RequestId,
    pub run_id: RunId,
    pub exe_path: String,
    pub args: Vec<String>,
    pub working_dir: String,
}

#[derive(Debug)]
struct WaitingApp {
    run: RunId,
    label: String,
    command: (String, Vec<String>, String),
    // The controller of the running guest has the command.
    given: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum LaunchStatus {
    AwaitingResult(RequestId),
    Started,
    Failed,
}

#[derive(Debug)]
struct SentApp {
    run: RunId,
    label: String,
    status: LaunchStatus,
}

/// Windows launches visible to the shell. The host serializes cancel and
/// dispatch with the same lock. A successful transport enqueue ends cancellation.
#[derive(Debug)]
pub struct WindowsLaunchInbox {
    waiting: VecDeque<WaitingApp>,
    recent: VecDeque<SentApp>,
    next_run: u64,
    revision: u64,
    changed: bool,
}

impl Default for WindowsLaunchInbox {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowsLaunchInbox {
    pub const fn new() -> Self {
        Self {
            waiting: VecDeque::new(),
            recent: VecDeque::new(),
            next_run: 1,
            revision: 0,
            changed: false,
        }
    }

    pub fn enqueue(
        &mut self,
        label: String,
        exe_path: String,
        args: Vec<String>,
        working_dir: String,
    ) -> RunId {
        let run = RunId(self.next_run);
        self.next_run = self.next_run.wrapping_add(1).max(1);
        self.waiting.push_back(WaitingApp {
            run,
            label,
            command: (exe_path, args, working_dir),
            given: false,
        });
        self.invalidate();
        run
    }

    pub fn pending(&self) -> impl Iterator<Item = (RunId, &str)> {
        self.waiting.iter().map(|app| (app.run, app.label.as_str()))
    }

    /// A program waits, or Windows did not answer yet whether it opened.
    pub fn is_busy(&self) -> bool {
        !self.waiting.is_empty()
            || self
                .recent
                .iter()
                .any(|app| matches!(app.status, LaunchStatus::AwaitingResult(_)))
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    fn invalidate(&mut self) {
        self.changed = true;
        self.revision = self.revision.wrapping_add(1);
    }

    pub fn cancel(&mut self, run: RunId) -> bool {
        let Some(i) = self.waiting.iter().position(|app| app.run == run) else {
            return false;
        };
        self.waiting.remove(i);
        self.invalidate();
        true
    }

    /// A stale button from an earlier VM must never refer to a new launch.
    pub fn clear(&mut self) {
        self.recent.clear();
        if !self.waiting.is_empty() {
            self.waiting.clear();
            self.invalidate();
        }
    }

    /// The guest ended. A program that it did not get waits for the next guest.
    pub fn guest_ended(&mut self) {
        self.recent.clear();
        for app in &mut self.waiting {
            app.given = false;
            self.changed = true;
        }
    }

    /// Reap cancellations even during a long boot or while the desktop is locked.
    pub fn sync(&mut self, ctrl: &mut WindowsEnvController) {
        if !self.changed {
            return;
        }
        // Both queues preserve insertion order. Skip cancelled entries in one pass.
        let mut kept = self.waiting.iter().map(|app| app.run).peekable();
        ctrl.queued_launches
            .retain(|launch| kept.next_if_eq(&launch.run_id).is_some());
        for app in &mut self.waiting {
            if !core::mem::replace(&mut app.given, true) {
                let (exe, args, dir) = app.command.clone();
                ctrl.enqueue_app_launch(app.run, exe, args, dir);
            }
        }
        self.changed = false;
    }

    /// Recheck cancellations immediately before sending. A full transport
    /// keeps the request at the front with its original request ID.
    pub fn dispatch_next(
        &mut self,
        ctrl: &mut WindowsEnvController,
        send: impl FnOnce(&PendingAppLaunch) -> bool,
    ) -> Option<RunId> {
        self.sync(ctrl);
        let launch = ctrl.peek_ready_launch()?;
        let app = self.waiting.front()?;
        if app.run != launch.run_id || !send(launch) {
            return None;
        }
        let req = ctrl.pop_ready_launch()?.req_id;
        let sent = self.waiting.pop_front()?;
        self.revision = self.revision.wrapping_add(1);
        // Keep the same bounded history as the shell's window label lookup.
        if self.recent.len() == 128 {
            self.recent.pop_front();
        }
        self.recent.push_back(SentApp {
            run: sent.run,
            label: sent.label,
            status: LaunchStatus::AwaitingResult(req),
        });
        Some(sent.run)
    }

    /// Window metadata uses the low 32 bits. A launch result requires both full IDs.
    pub fn label_for_window(&self, launch_id: u32) -> Option<&str> {
        self.recent
            .iter()
            .rev()
            .find(|app| app.run.0 as u32 == launch_id && app.status != LaunchStatus::Failed)
            .map(|app| app.label.as_str())
    }

    /// A result can complete its request only once, even across a reconnect.
    pub fn record_result(&mut self, req: RequestId, run: RunId, failed: bool) -> bool {
        let Some(app) = self
            .recent
            .iter_mut()
            .find(|app| app.run == run && app.status == LaunchStatus::AwaitingResult(req))
        else {
            return false;
        };
        app.status = if failed {
            self.revision = self.revision.wrapping_add(1);
            LaunchStatus::Failed
        } else {
            LaunchStatus::Started
        };
        true
    }

    /// Name the app from the host catalog. Guest messages can contain paths or arguments.
    pub fn take_failure_notice(&mut self) -> Option<String> {
        let i = self
            .recent
            .iter()
            .position(|app| app.status == LaunchStatus::Failed)?;
        let app = self.recent.remove(i)?;
        let mut out = String::with_capacity(32);
        sanitize_host_label_into(&app.label, 15, "Windows app", &mut out);
        out.push_str(" did not start");
        Some(out)
    }
}

/// Lifecycle state of a single file-open request (`RequestId`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileRequestState {
    /// Queued prior to dispatch (may be sent when the matching user session is ready).
    Queued,
    /// Wire frame left host on `AgentGen`; reply not yet received.
    Dispatched(AgentGen),
    /// Agent dropped after dispatch. Terminal for automatic replay; notice may be dismissed
    /// independently without revoking `grant_id`.
    UncertainAfterDispatch {
        grant_id: GrantId,
        notice_visible: bool,
    },
    Completed,
    ConfirmedFailed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileRequest {
    pub req_id: RequestId,
    pub run_id: RunId,
    pub session_gen: SessionGen,
    pub path: String,
    pub grant_id: GrantId,
    pub state: FileRequestState,
}

/// Continuity proof presented by a reconnecting Windows agent for a live top-level Win32 window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowContinuityProof {
    pub hwnd: u64,
    pub pid: u32,
    pub process_create_time_100ns: u64,
    pub win_token_prop: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManagedWin32Window {
    pub host_id: HostWindowId,
    pub run_id: RunId,
    pub session_gen: SessionGen,
    pub proof: WindowContinuityProof,
    pub disabled_placeholder: bool,
}

/// Result of routing a host key/pointer event through [`WindowsEnvController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputRouteResult {
    DeliveredToAgent(AgentGen, HostWindowId),
    DeliveredToRecoveryDesktop,
    DroppedDisabledOrUnowned,
}

/// Result of reconciling windows and uncertain requests upon agent reconnect.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReconcileSummary {
    pub survived_host_ids: Vec<HostWindowId>,
    pub retired_host_ids: Vec<HostWindowId>,
    pub fresh_host_ids: Vec<HostWindowId>,
    pub confirmed_requests: Vec<RequestId>,
    pub uncertain_requests: Vec<RequestId>,
}

/// Stateful host coordinator for one Windows environment (`EnvId`), enforcing Turn 31–34
/// pre-sign-in, lock/user-switch, agent disconnect, recovery desktop, and reconnect semantics.
#[derive(Clone, Debug)]
pub struct WindowsEnvController {
    pub env_id: EnvId,
    phase: EnvPhase,
    input_owner: InputOwner,
    previews_masked: bool,
    host_file_grants_enabled: bool,
    held_desktop_keys: Vec<u32>,
    held_agent_keys: Vec<(HostWindowId, u32)>,
    active_grants: Vec<(RunId, GrantId)>,
    windows: Vec<ManagedWin32Window>,
    reconcile_windows_scratch: Vec<ManagedWin32Window>,
    requests: Vec<FileRequest>,
    queued_launches: Vec<PendingAppLaunch>,
    queued_closes: Vec<(AgentGen, HostWindowId)>,
    coalesced_raises: Vec<RunId>,
    next_req_id: u64,
    next_grant_id: u64,
    next_host_id: u64,
}

impl WindowsEnvController {
    pub fn new(env_id: EnvId) -> Self {
        Self {
            env_id,
            phase: EnvPhase::Booting,
            input_owner: InputOwner::None,
            previews_masked: false,
            host_file_grants_enabled: false,
            held_desktop_keys: Vec::new(),
            held_agent_keys: Vec::new(),
            active_grants: Vec::new(),
            windows: Vec::new(),
            reconcile_windows_scratch: Vec::new(),
            requests: Vec::new(),
            queued_launches: Vec::new(),
            queued_closes: Vec::new(),
            coalesced_raises: Vec::new(),
            next_req_id: 1,
            next_grant_id: 1,
            next_host_id: 2000,
        }
    }

    pub const fn host_file_grants_enabled(&self) -> bool {
        self.host_file_grants_enabled
    }

    /// Explicitly enables or disables host file grants. The first vertical Windows proof keeps
    /// host file grants disabled (`false`) until verified agent identity and session handoff exist.
    pub fn set_host_file_grants_enabled(&mut self, enabled: bool) {
        self.host_file_grants_enabled = enabled;
    }

    pub fn queued_launches(&self) -> &[PendingAppLaunch] {
        &self.queued_launches
    }

    pub fn queued_closes(&self) -> &[(AgentGen, HostWindowId)] {
        &self.queued_closes
    }

    pub const fn phase(&self) -> EnvPhase {
        self.phase
    }

    pub const fn input_owner(&self) -> InputOwner {
        self.input_owner
    }

    pub const fn previews_masked(&self) -> bool {
        self.previews_masked
    }

    pub fn windows(&self) -> &[ManagedWin32Window] {
        &self.windows
    }

    pub fn requests(&self) -> &[FileRequest] {
        &self.requests
    }

    pub fn is_grant_active(&self, run_id: RunId, grant_id: GrantId) -> bool {
        self.active_grants
            .binary_search(&(run_id, grant_id))
            .is_ok()
    }

    pub fn mark_awaiting_sign_in(&mut self) {
        self.phase = EnvPhase::AwaitingSignIn;
    }

    /// Coalesces repeated raise clicks on an already-queued/running app without duplicating VMs.
    pub fn request_raise_app(&mut self, run_id: RunId) {
        if !self.coalesced_raises.contains(&run_id) {
            self.coalesced_raises.push(run_id);
        }
    }

    pub fn queued_raises(&self) -> &[RunId] {
        &self.coalesced_raises
    }

    /// Records initial agent connection `(session_gen, agent_gen)` in
    /// [`EnvPhase::AgentConnectedAwaitingDesktop`]. Does NOT mark the environment `Ready` or grant
    /// `InputOwner::MultiWindowAgent` until an explicit unlocked matching [`Self::on_desktop_ready`]
    /// arrives.
    pub fn on_agent_connected(&mut self, session_gen: SessionGen, agent_gen: AgentGen) {
        self.phase = EnvPhase::AgentConnectedAwaitingDesktop {
            session_gen,
            agent_gen,
        };
        self.previews_masked = false;
    }

    /// Applies a positive `DesktopReady` signal from the connected agent.
    /// Transitions to [`EnvPhase::Ready`] ONLY when `unlocked == true` and `(session_gen,
    /// agent_gen)` matches the active connected agent; otherwise locks or ignores stale events.
    pub fn on_desktop_ready(
        &mut self,
        session_gen: SessionGen,
        agent_gen: AgentGen,
        unlocked: bool,
    ) -> bool {
        let matches_active = match self.phase {
            EnvPhase::AgentConnectedAwaitingDesktop {
                session_gen: sg,
                agent_gen: ag,
            }
            | EnvPhase::Ready {
                session_gen: sg,
                agent_gen: ag,
            } => sg == session_gen && ag == agent_gen,
            EnvPhase::Locked { session_gen: sg } => sg == session_gen,
            _ => false,
        };
        if !matches_active {
            return false;
        }
        if !unlocked {
            self.on_session_locked();
            return false;
        }
        self.phase = EnvPhase::Ready {
            session_gen,
            agent_gen,
        };
        self.previews_masked = false;
        if self.input_owner == InputOwner::None {
            self.input_owner = InputOwner::MultiWindowAgent(agent_gen);
        }
        true
    }

    /// Queues an individual Windows application launch (held until [`EnvPhase::Ready`]).
    pub fn enqueue_app_launch(
        &mut self,
        run_id: RunId,
        exe_path: impl Into<String>,
        args: Vec<String>,
        working_dir: impl Into<String>,
    ) -> RequestId {
        let req_id = RequestId(self.next_req_id);
        self.next_req_id += 1;
        self.queued_launches.push(PendingAppLaunch {
            req_id,
            run_id,
            exe_path: exe_path.into(),
            args,
            working_dir: working_dir.into(),
        });
        req_id
    }

    /// Peeks the next queued app launch ONLY when the session is unlocked and [`EnvPhase::Ready`].
    /// Callers must call [`Self::pop_ready_launch`] only after the wire send succeeds so TX
    /// backpressure never silently drops a pending launch.
    pub fn peek_ready_launch(&self) -> Option<&PendingAppLaunch> {
        if !matches!(self.phase, EnvPhase::Ready { .. }) {
            return None;
        }
        self.queued_launches.first()
    }

    /// Removes the front queued app launch once it has been accepted by the transport.
    pub fn pop_ready_launch(&mut self) -> Option<PendingAppLaunch> {
        if !matches!(self.phase, EnvPhase::Ready { .. }) || self.queued_launches.is_empty() {
            return None;
        }
        Some(self.queued_launches.remove(0))
    }

    /// Drains queued app launches into `out` after clearing it ONLY when the session is unlocked
    /// and [`EnvPhase::Ready`].
    pub fn drain_ready_launches_into(&mut self, out: &mut Vec<PendingAppLaunch>) {
        out.clear();
        if matches!(self.phase, EnvPhase::Ready { .. }) {
            out.append(&mut self.queued_launches);
        }
    }

    /// Drains queued app launches ONLY when the session is unlocked and [`EnvPhase::Ready`].
    pub fn drain_ready_launches(&mut self) -> Vec<PendingAppLaunch> {
        if !matches!(self.phase, EnvPhase::Ready { .. }) {
            return Vec::new();
        }
        core::mem::take(&mut self.queued_launches)
    }

    /// Queues a graceful close targeting `host_id` bound to the active `AgentGen`.
    pub fn enqueue_close_request(&mut self, host_id: HostWindowId) -> bool {
        let EnvPhase::Ready { agent_gen, .. } = self.phase else {
            return false;
        };
        if !self
            .windows
            .iter()
            .any(|w| w.host_id == host_id && !w.disabled_placeholder)
        {
            return false;
        }
        self.queued_closes.push((agent_gen, host_id));
        true
    }

    /// Drains queued graceful closes belonging to the current ready `AgentGen` into `out` after
    /// clearing it (zero heap allocations when `out` has capacity).
    pub fn drain_ready_closes_into(&mut self, out: &mut Vec<HostWindowId>) {
        out.clear();
        let EnvPhase::Ready { agent_gen, .. } = self.phase else {
            return;
        };
        out.reserve(self.queued_closes.len());
        for &(ag, hid) in &self.queued_closes {
            if ag == agent_gen {
                out.push(hid);
            }
        }
        self.queued_closes.clear();
    }

    /// Drains queued graceful closes belonging to the current ready `AgentGen`.
    pub fn drain_ready_closes(&mut self) -> Vec<HostWindowId> {
        let mut out = Vec::new();
        self.drain_ready_closes_into(&mut out);
        out
    }

    /// Guarded file-grant enqueue returning `Err` when host file grants are disabled (the default
    /// for the first trusted-guest-session proof).
    pub fn try_enqueue_file_request(
        &mut self,
        run_id: RunId,
        session_gen: SessionGen,
        path: impl Into<String>,
    ) -> Result<(RequestId, GrantId), &'static str> {
        if !self.host_file_grants_enabled {
            return Err(
                "Host file grants are disabled until Windows agent identity and session handoff are verified.",
            );
        }
        Ok(self.enqueue_file_request(run_id, session_gen, path))
    }

    /// Maps a live top-level Win32 window with an externally allocated shell [`HostWindowId`]
    /// (keeping `live_window` as the single authoritative ID allocator across all providers).
    pub fn register_mapped_window(
        &mut self,
        host_id: HostWindowId,
        run_id: RunId,
        session_gen: SessionGen,
        proof: WindowContinuityProof,
    ) {
        self.windows.retain(|w| w.host_id != host_id);
        self.windows.push(ManagedWin32Window {
            host_id,
            run_id,
            session_gen,
            proof,
            disabled_placeholder: false,
        });
    }

    /// Removes an unmapped top-level Win32 window from the active controller table.
    pub fn unmap_window(&mut self, host_id: HostWindowId) -> bool {
        let before = self.windows.len();
        self.windows.retain(|w| w.host_id != host_id);
        self.windows.len() != before
    }

    /// Maps a live top-level Win32 window with its stamped continuity proof.
    pub fn map_window(
        &mut self,
        run_id: RunId,
        session_gen: SessionGen,
        proof: WindowContinuityProof,
    ) -> HostWindowId {
        let hid = HostWindowId(self.next_host_id);
        self.next_host_id += 1;
        self.windows.push(ManagedWin32Window {
            host_id: hid,
            run_id,
            session_gen,
            proof,
            disabled_placeholder: false,
        });
        hid
    }

    /// Enqueues a distinct file-open request (preserving two intentional opens of the same path)
    /// and mints a host grant bound to `(run_id, grant_id)`.
    pub fn enqueue_file_request(
        &mut self,
        run_id: RunId,
        session_gen: SessionGen,
        path: impl Into<String>,
    ) -> (RequestId, GrantId) {
        let req_id = RequestId(self.next_req_id);
        self.next_req_id += 1;
        let grant_id = GrantId(self.next_grant_id);
        self.next_grant_id += 1;
        let pair = (run_id, grant_id);
        if let Err(pos) = self.active_grants.binary_search(&pair) {
            self.active_grants.insert(pos, pair);
        }
        self.requests.push(FileRequest {
            req_id,
            run_id,
            session_gen,
            path: path.into(),
            grant_id,
            state: FileRequestState::Queued,
        });
        (req_id, grant_id)
    }

    /// Marks a queued request as dispatched over the active `agent_gen`.
    pub fn mark_request_dispatched(&mut self, req_id: RequestId, agent_gen: AgentGen) -> bool {
        if let Some(req) = self.requests.iter_mut().find(|r| r.req_id == req_id)
            && req.state == FileRequestState::Queued
        {
            req.state = FileRequestState::Dispatched(agent_gen);
            return true;
        }
        false
    }

    /// Handles a recoverable guest agent disconnect:
    /// - Keeps the VM, open document grants, and unsaved buffers alive.
    /// - Transitions `Dispatched(A)` -> `UncertainAfterDispatch` (never re-queued!).
    /// - Marks existing windows as disabled placeholders.
    /// - Drops `InputOwner` to `None` and clears tracked agent keys locally (a disconnected agent
    ///   cannot receive synthetic releases).
    pub fn on_agent_disconnected(&mut self) {
        let session_gen = match self.phase {
            EnvPhase::AgentConnectedAwaitingDesktop { session_gen, .. }
            | EnvPhase::Ready { session_gen, .. }
            | EnvPhase::Locked { session_gen }
            | EnvPhase::Degraded { session_gen } => session_gen,
            _ => return,
        };
        self.phase = EnvPhase::Degraded { session_gen };
        if matches!(self.input_owner, InputOwner::MultiWindowAgent(_)) {
            self.input_owner = InputOwner::None;
        }
        self.held_agent_keys.clear();
        // Discard any undelivered close requests bound to the dropped agent generation.
        self.queued_closes.clear();
        for w in &mut self.windows {
            w.disabled_placeholder = true;
        }
        for req in &mut self.requests {
            if let FileRequestState::Dispatched(_) = req.state {
                req.state = FileRequestState::UncertainAfterDispatch {
                    grant_id: req.grant_id,
                    notice_visible: true,
                };
            }
        }
    }

    /// Opens the direct GOP/HID recovery desktop, atomically taking `InputOwner::RecoveryDesktop`
    /// and returning every `(host_id, evdev_code)` still held in an agent window so the host can
    /// emit matching key-up releases to the Windows agent before desktop input begins.
    pub fn open_recovery_desktop(&mut self) -> Vec<(HostWindowId, u32)> {
        let releases = if matches!(self.input_owner, InputOwner::MultiWindowAgent(_)) {
            core::mem::take(&mut self.held_agent_keys)
        } else {
            self.held_agent_keys.clear();
            Vec::new()
        };
        self.input_owner = InputOwner::RecoveryDesktop;
        releases
    }

    /// Dismisses the "open unconfirmed" notice ONLY — preserves the grant on its original run
    /// even when live handle count is zero (Turn 34).
    pub fn dismiss_uncertain_notice(&mut self, req_id: RequestId) -> bool {
        if let Some(req) = self.requests.iter_mut().find(|r| r.req_id == req_id)
            && let FileRequestState::UncertainAfterDispatch {
                grant_id,
                notice_visible: true,
            } = req.state
        {
            req.state = FileRequestState::UncertainAfterDispatch {
                grant_id,
                notice_visible: false,
            };
            return true;
        }
        false
    }

    /// Explicitly revokes a document grant (user revocation, explicit release, or settled run exit).
    pub fn revoke_grant(&mut self, run_id: RunId, grant_id: GrantId) -> bool {
        if let Ok(pos) = self.active_grants.binary_search(&(run_id, grant_id)) {
            self.active_grants.remove(pos);
            true
        } else {
            false
        }
    }

    /// Explicit manual retry after an uncertain dispatch creates a brand-new `RequestId`.
    pub fn reopen_after_uncertain(
        &mut self,
        uncertain_req_id: RequestId,
    ) -> Option<(RequestId, GrantId)> {
        let (run_id, session_gen, path) = self
            .requests
            .iter()
            .find(|r| {
                r.req_id == uncertain_req_id
                    && matches!(r.state, FileRequestState::UncertainAfterDispatch { .. })
            })
            .map(|r| (r.run_id, r.session_gen, r.path.clone()))?;
        Some(self.enqueue_file_request(run_id, session_gen, path))
    }

    /// Same-user lock: masks pixels in previews/CranVR and suspends agent input & handoffs.
    pub fn on_session_locked(&mut self) {
        let session_gen = match self.phase {
            EnvPhase::AgentConnectedAwaitingDesktop { session_gen, .. }
            | EnvPhase::Ready { session_gen, .. }
            | EnvPhase::Locked { session_gen }
            | EnvPhase::Degraded { session_gen } => session_gen,
            _ => return,
        };
        self.phase = EnvPhase::Locked { session_gen };
        self.previews_masked = true;
        if matches!(self.input_owner, InputOwner::MultiWindowAgent(_)) {
            self.input_owner = InputOwner::None;
        }
        self.held_agent_keys.clear();
        self.queued_closes.clear();
    }

    /// Reconnects a fresh agent generation `agent_gen` for `session_gen`, reconciling windows via
    /// non-zero, non-duplicated continuity proofs directly into caller-owned `summary` and reusing
    /// internal window storage for zero steady-state heap allocations.
    pub fn on_agent_reconnected_into(
        &mut self,
        session_gen: SessionGen,
        agent_gen: AgentGen,
        live_windows: &[(RunId, WindowContinuityProof)],
        completed_receipts: &[RequestId],
        summary: &mut ReconcileSummary,
    ) {
        summary.survived_host_ids.clear();
        summary.retired_host_ids.clear();
        summary.fresh_host_ids.clear();
        summary.confirmed_requests.clear();
        summary.uncertain_requests.clear();

        let prev_session = match self.phase {
            EnvPhase::AgentConnectedAwaitingDesktop { session_gen: s, .. }
            | EnvPhase::Ready { session_gen: s, .. }
            | EnvPhase::Locked { session_gen: s }
            | EnvPhase::Degraded { session_gen: s } => Some(s),
            _ => None,
        };
        let same_session = prev_session == Some(session_gen);
        self.phase = EnvPhase::AgentConnectedAwaitingDesktop {
            session_gen,
            agent_gen,
        };
        self.previews_masked = false;
        self.queued_closes.clear();

        if !same_session {
            // Different user session: drop all previous user's queued/uncertain requests and
            // retire every previous window ID so zero cross-user leakage can occur.
            summary.retired_host_ids.reserve(self.windows.len());
            summary
                .retired_host_ids
                .extend(self.windows.iter().map(|w| w.host_id));
            self.windows.clear();
            self.requests.retain(|r| r.session_gen == session_gen);
            self.queued_launches.clear();
            self.active_grants.clear();
            summary.fresh_host_ids.reserve(live_windows.len());
            for &(run_id, proof) in live_windows {
                let hid = self.map_window(run_id, session_gen, proof);
                summary.fresh_host_ids.push(hid);
            }
            return;
        }

        // Reuse internal window scratch vector so steady-state reconnects allocate 0 bytes.
        let mut old_windows = core::mem::take(&mut self.reconcile_windows_scratch);
        old_windows.clear();
        core::mem::swap(&mut self.windows, &mut old_windows);
        self.windows.reserve(live_windows.len());
        let mut matched_bits: u64 = 0;
        let mut matched_overflow: Option<Vec<bool>> =
            (old_windows.len() > 64).then(|| alloc::vec![false; old_windows.len()]);

        const RECONCILE_STACK_MAX: usize = 64;
        if live_windows.len() <= RECONCILE_STACK_MAX && old_windows.len() <= RECONCILE_STACK_MAX {
            let wlen = live_windows.len();
            let olen = old_windows.len();
            let mut live_tokens = [(0u64, 0u8); RECONCILE_STACK_MAX];
            for (li, &(_, p)) in live_windows.iter().enumerate() {
                live_tokens[li] = (p.win_token_prop, li as u8);
            }
            live_tokens[..wlen].sort_unstable_by_key(|&(tok, _)| tok);
            let mut unique_live_mask = 0u64;
            let mut i = 0usize;
            while i < wlen {
                let tok = live_tokens[i].0;
                let mut end = i + 1;
                while end < wlen && live_tokens[end].0 == tok {
                    end += 1;
                }
                if tok != 0 && end == i + 1 {
                    unique_live_mask |= 1u64 << live_tokens[i].1;
                }
                i = end;
            }

            let mut old_tokens = [(0u64, 0u8); RECONCILE_STACK_MAX];
            for (oi, old) in old_windows.iter().enumerate() {
                old_tokens[oi] = (old.proof.win_token_prop, oi as u8);
            }
            old_tokens[..olen].sort_unstable_by_key(|&(tok, oi)| (tok, oi));

            for (li, &(run_id, proof)) in live_windows.iter().enumerate() {
                let mut matched_idx = None;
                if (unique_live_mask & (1u64 << li)) != 0 {
                    let start =
                        old_tokens[..olen].partition_point(|&(t, _)| t < proof.win_token_prop);
                    for &(t, oi) in &old_tokens[start..olen] {
                        if t != proof.win_token_prop {
                            break;
                        }
                        let idx = usize::from(oi);
                        if (matched_bits & (1u64 << idx)) != 0 {
                            continue;
                        }
                        let old = &old_windows[idx];
                        if old.session_gen == session_gen
                            && old.run_id == run_id
                            && old.proof.pid == proof.pid
                            && old.proof.process_create_time_100ns
                                == proof.process_create_time_100ns
                        {
                            matched_idx = Some(idx);
                            break;
                        }
                    }
                }
                if let Some(idx) = matched_idx {
                    matched_bits |= 1u64 << idx;
                    let hid = old_windows[idx].host_id;
                    summary.survived_host_ids.push(hid);
                    self.windows.push(ManagedWin32Window {
                        host_id: hid,
                        run_id,
                        session_gen,
                        proof,
                        disabled_placeholder: false,
                    });
                } else {
                    let fresh = self.map_window(run_id, session_gen, proof);
                    summary.fresh_host_ids.push(fresh);
                }
            }
        } else {
            for &(run_id, proof) in live_windows {
                let unique_token = is_unique_nonzero_token(live_windows, proof.win_token_prop);
                let matched_idx = if unique_token {
                    old_windows.iter().enumerate().find_map(|(idx, old)| {
                        let already = if let Some(ref bits) = matched_overflow {
                            bits[idx]
                        } else {
                            (matched_bits & (1u64 << idx)) != 0
                        };
                        if !already
                            && old.session_gen == session_gen
                            && old.run_id == run_id
                            && old.proof.win_token_prop == proof.win_token_prop
                            && old.proof.pid == proof.pid
                            && old.proof.process_create_time_100ns
                                == proof.process_create_time_100ns
                        {
                            Some(idx)
                        } else {
                            None
                        }
                    })
                } else {
                    None
                };
                if let Some(idx) = matched_idx {
                    if let Some(ref mut bits) = matched_overflow {
                        bits[idx] = true;
                    } else {
                        matched_bits |= 1u64 << idx;
                    }
                    let hid = old_windows[idx].host_id;
                    summary.survived_host_ids.push(hid);
                    self.windows.push(ManagedWin32Window {
                        host_id: hid,
                        run_id,
                        session_gen,
                        proof,
                        disabled_placeholder: false,
                    });
                } else {
                    let fresh = self.map_window(run_id, session_gen, proof);
                    summary.fresh_host_ids.push(fresh);
                }
            }
        }
        for (idx, old) in old_windows.iter().enumerate() {
            let matched = if let Some(ref bits) = matched_overflow {
                bits[idx]
            } else {
                (matched_bits & (1u64 << idx)) != 0
            };
            if !matched {
                summary.retired_host_ids.push(old.host_id);
            }
        }
        old_windows.clear();
        self.reconcile_windows_scratch = old_windows;

        // Reconcile uncertain requests ONLY with explicit guest receipts; never auto-replay!
        if completed_receipts.len() <= RECONCILE_STACK_MAX {
            let mut receipts = [0u64; RECONCILE_STACK_MAX];
            let rlen = completed_receipts.len();
            for (i, r) in completed_receipts.iter().enumerate() {
                receipts[i] = r.0;
            }
            receipts[..rlen].sort_unstable();
            for req in &mut self.requests {
                if let FileRequestState::UncertainAfterDispatch { .. } = req.state {
                    if receipts[..rlen].binary_search(&req.req_id.0).is_ok() {
                        req.state = FileRequestState::Completed;
                        summary.confirmed_requests.push(req.req_id);
                    } else {
                        summary.uncertain_requests.push(req.req_id);
                    }
                }
            }
        } else {
            for req in &mut self.requests {
                if let FileRequestState::UncertainAfterDispatch { .. } = req.state {
                    if completed_receipts.contains(&req.req_id) {
                        req.state = FileRequestState::Completed;
                        summary.confirmed_requests.push(req.req_id);
                    } else {
                        summary.uncertain_requests.push(req.req_id);
                    }
                }
            }
        }
    }

    /// Reconnects a fresh agent generation `agent_gen` for `session_gen`, reconciling windows via
    /// non-zero, non-duplicated continuity proofs and never auto-replaying `UncertainAfterDispatch`.
    /// Does NOT hijack `InputOwner::RecoveryDesktop` if the user is actively typing in desktop view.
    pub fn on_agent_reconnected(
        &mut self,
        session_gen: SessionGen,
        agent_gen: AgentGen,
        live_windows: &[(RunId, WindowContinuityProof)],
        completed_receipts: &[RequestId],
    ) -> ReconcileSummary {
        let mut summary = ReconcileSummary::default();
        self.on_agent_reconnected_into(
            session_gen,
            agent_gen,
            live_windows,
            completed_receipts,
            &mut summary,
        );
        summary
    }

    /// Leaves `InputOwner::RecoveryDesktop` cleanly, returning every held recovery-desktop key
    /// code that must be released on the desktop seat first.
    ///
    /// - When `Ready { agent_gen, .. }`, immediately switches to `MultiWindowAgent(agent_gen)`.
    /// - When not `Ready` (e.g. `Locked`, `Degraded`, or `AgentConnectedAwaitingDesktop`),
    ///   switches to `InputOwner::None` so the next unlocked matching `on_desktop_ready(..., true)`
    ///   restores `MultiWindowAgent`, while a user who leaves RecoveryDesktop open remains in
    ///   `InputOwner::RecoveryDesktop` across unlock/readiness.
    pub fn leave_recovery_desktop(&mut self) -> Vec<u32> {
        let releases: Vec<u32> = if self.input_owner == InputOwner::RecoveryDesktop {
            let mut out = Vec::with_capacity(self.held_desktop_keys.len());
            out.extend(self.held_desktop_keys.iter().copied());
            self.held_desktop_keys.clear();
            out
        } else {
            Vec::new()
        };
        self.held_agent_keys.clear();
        self.input_owner = match self.phase {
            EnvPhase::Ready { agent_gen, .. } => InputOwner::MultiWindowAgent(agent_gen),
            _ => InputOwner::None,
        };
        releases
    }

    /// Switches input cleanly from `RecoveryDesktop` (or `None`) to the active reconciled
    /// `MultiWindowAgent(agent_gen)`, returning every held desktop key code that must be released
    /// on the working recovery desktop seat BEFORE the agent begins receiving input.
    pub fn focus_reconciled_agent(&mut self) -> Option<Vec<u32>> {
        let EnvPhase::Ready { .. } = self.phase else {
            return None;
        };
        Some(self.leave_recovery_desktop())
    }

    /// Routes a key transition strictly to the current single `InputOwner`.
    pub fn route_key(
        &mut self,
        evdev_code: u32,
        pressed: bool,
        target_app_window: Option<HostWindowId>,
    ) -> InputRouteResult {
        match self.input_owner {
            InputOwner::RecoveryDesktop => {
                if pressed {
                    insert_sorted_unique(&mut self.held_desktop_keys, evdev_code);
                } else if let Ok(idx) = self.held_desktop_keys.binary_search(&evdev_code) {
                    self.held_desktop_keys.remove(idx);
                }
                InputRouteResult::DeliveredToRecoveryDesktop
            }
            InputOwner::MultiWindowAgent(agent_gen) => {
                let Some(wid) = target_app_window else {
                    return InputRouteResult::DroppedDisabledOrUnowned;
                };
                let live = self
                    .windows
                    .iter()
                    .any(|w| w.host_id == wid && !w.disabled_placeholder);
                if !live {
                    return InputRouteResult::DroppedDisabledOrUnowned;
                }
                if pressed {
                    insert_sorted_unique(&mut self.held_agent_keys, (wid, evdev_code));
                } else {
                    self.held_agent_keys.retain(|&(_, code)| code != evdev_code);
                }
                InputRouteResult::DeliveredToAgent(agent_gen, wid)
            }
            InputOwner::None => InputRouteResult::DroppedDisabledOrUnowned,
        }
    }

    /// Requests graceful ACPI shutdown (cancellable while the VM is still alive).
    pub fn request_graceful_shutdown(&mut self) {
        if self.phase != EnvPhase::Stopped {
            self.phase = EnvPhase::ShuttingDownGraceful;
        }
    }

    /// Resets transient session, window, input, and launch state when the Windows VM exits
    /// (normal stop, `cow_overlay_full`, timeout, or early error).
    pub fn on_vm_stopped(&mut self) {
        self.phase = EnvPhase::Stopped;
        self.input_owner = InputOwner::None;
        self.previews_masked = false;
        self.windows.clear();
        self.active_grants.clear();
        self.held_desktop_keys.clear();
        self.held_agent_keys.clear();
        self.queued_launches.clear();
        self.queued_closes.clear();
        self.coalesced_raises.clear();
    }

    /// Force-stops the VM ONLY with explicit user confirmation (required even with 0 grants
    /// because unsaved local work may exist inside guest RAM).
    pub fn request_force_stop(
        &mut self,
        explicit_user_confirmation: bool,
    ) -> Result<(), &'static str> {
        if !explicit_user_confirmation {
            return Err("force-stop requires explicit confirmation to protect unsaved work");
        }
        self.on_vm_stopped();
        Ok(())
    }
}

/// Parsed backing and profile identity of an actively running UEFI/Windows VM instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActiveWindowsBacking {
    /// CranOS-managed Windows image bound to an exact profile, overlay, base revision, sharing
    /// mode, and whether the VM-private multi-window agent endpoint is active.
    ManagedImage {
        profile_id: String,
        image_path: String,
        overlay_id: String,
        base_rev_tag: String,
        shared: bool,
        agent_enabled: bool,
    },
    /// Temporary physical partition backing bound to an exact profile, partition, overlay,
    /// sharing mode, and agent capability.
    PhysicalPartitionEphemeral {
        profile_id: String,
        disk_id: u32,
        partition_guid: [u8; 16],
        overlay_id: String,
        shared: bool,
        agent_enabled: bool,
    },
    /// Explicitly selected whole-disk/mixed desktop VM (never silently reused by individual app launches).
    LegacyWholeDisk { disk_spec: String },
}

impl ActiveWindowsBacking {
    /// Convenience constructor for an agent-enabled shared managed image.
    pub fn managed_shared(
        profile_id: impl Into<String>,
        image_path: impl Into<String>,
        overlay_id: impl Into<String>,
        base_rev_tag: impl Into<String>,
    ) -> Self {
        Self::ManagedImage {
            profile_id: profile_id.into(),
            image_path: image_path.into(),
            overlay_id: overlay_id.into(),
            base_rev_tag: base_rev_tag.into(),
            shared: true,
            agent_enabled: true,
        }
    }

    /// Convenience constructor for a desktop-only (no agent) managed image VM.
    pub fn managed_desktop_only(
        profile_id: impl Into<String>,
        image_path: impl Into<String>,
        overlay_id: impl Into<String>,
        base_rev_tag: impl Into<String>,
    ) -> Self {
        Self::ManagedImage {
            profile_id: profile_id.into(),
            image_path: image_path.into(),
            overlay_id: overlay_id.into(),
            base_rev_tag: base_rev_tag.into(),
            shared: true,
            agent_enabled: false,
        }
    }

    /// Convenience constructor for an agent-enabled dedicated managed image (never shared).
    pub fn managed_dedicated(
        profile_id: impl Into<String>,
        image_path: impl Into<String>,
        overlay_id: impl Into<String>,
        base_rev_tag: impl Into<String>,
    ) -> Self {
        Self::ManagedImage {
            profile_id: profile_id.into(),
            image_path: image_path.into(),
            overlay_id: overlay_id.into(),
            base_rev_tag: base_rev_tag.into(),
            shared: false,
            agent_enabled: true,
        }
    }
}

/// Result of validating whether a Windows launch request may reuse the active UEFI VM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowsReuseDecision {
    /// No Windows VM is currently running; proceed with cold boot validation.
    ColdStart,
    /// An already-running Windows VM matches the exact requested profile & backing boundary; safe to reuse.
    ReuseActive,
}

fn insert_sorted_unique<T: Ord>(vec: &mut Vec<T>, val: T) {
    if let Err(idx) = vec.binary_search(&val) {
        vec.insert(idx, val);
    }
}

fn is_unique_nonzero_token(live_windows: &[(RunId, WindowContinuityProof)], tok: u64) -> bool {
    if tok == 0 {
        return false;
    }
    let mut count = 0usize;
    for &(_, p) in live_windows {
        if p.win_token_prop == tok {
            count += 1;
            if count > 1 {
                return false;
            }
        }
    }
    count == 1
}

fn is_physical_disk_token(tok: &str) -> bool {
    tok.eq_ignore_ascii_case("auto")
        || tok
            .get(..5)
            .is_some_and(|p| p.eq_ignore_ascii_case("disk:"))
        || tok.get(..4).is_some_and(|p| p.eq_ignore_ascii_case("nvme"))
}

/// Borrowed UEFI VM `disk_spec` classification returned with zero heap allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UefiDiskSpecRef<'a> {
    /// Single non-physical managed image path eligible for managed profile sharing checks.
    ManagedImage { image_path: &'a str },
    /// Empty, `auto`, physical `disk:*`/`nvme*`, or multi-disk/mixed comma list.
    LegacyWholeDisk { disk_spec: &'a str },
}

/// Classifies a raw UEFI VM `disk_spec` into [`UefiDiskSpecRef`] with zero heap allocations.
pub fn classify_uefi_disk_spec_ref(disk_spec: Option<&str>) -> UefiDiskSpecRef<'_> {
    let Some(raw) = disk_spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return UefiDiskSpecRef::LegacyWholeDisk { disk_spec: "" };
    };
    if is_physical_disk_token(raw) {
        return UefiDiskSpecRef::LegacyWholeDisk { disk_spec: raw };
    }
    let mut parts = raw.split(',').map(str::trim).filter(|s| !s.is_empty());
    let Some(first) = parts.next() else {
        return UefiDiskSpecRef::LegacyWholeDisk { disk_spec: raw };
    };
    if parts.next().is_some() || is_physical_disk_token(first) {
        return UefiDiskSpecRef::LegacyWholeDisk { disk_spec: raw };
    }
    UefiDiskSpecRef::ManagedImage { image_path: first }
}

/// Classifies a raw UEFI VM `disk_spec` matching `UefiDiskSet::open` semantics:
/// only a single non-physical managed image path qualifies as [`ActiveWindowsBacking::ManagedImage`];
/// `auto` (any case), `disk:*`, `nvme*`, empty, and multi-disk/mixed comma lists classify as
/// [`ActiveWindowsBacking::LegacyWholeDisk`].
pub fn classify_uefi_disk_spec(disk_spec: Option<&str>) -> ActiveWindowsBacking {
    classify_uefi_disk_spec_with_mode(disk_spec, false)
}

/// Classifies a raw UEFI VM `disk_spec` together with whether the VM-private agent endpoint is enabled.
pub fn classify_uefi_disk_spec_with_mode(
    disk_spec: Option<&str>,
    agent_enabled: bool,
) -> ActiveWindowsBacking {
    match classify_uefi_disk_spec_ref(disk_spec) {
        UefiDiskSpecRef::LegacyWholeDisk { disk_spec } => ActiveWindowsBacking::LegacyWholeDisk {
            disk_spec: String::from(disk_spec),
        },
        UefiDiskSpecRef::ManagedImage { image_path } => ActiveWindowsBacking::ManagedImage {
            profile_id: String::from("win11_shared"),
            image_path: String::from(image_path),
            overlay_id: String::from("win11_shared.overlay"),
            base_rev_tag: String::from("unpinned"),
            shared: true,
            agent_enabled,
        },
    }
}

/// Verifies that an active Windows VM matches the exact requested profile and resolved backing
/// boundary before reusing it:
/// - Managed app launches require matching `profile_id`, `image_path`, `overlay_id`, `base_rev_tag`,
///   and `shared == true` on both sides.
/// - Temporary physical partition launches require matching `profile_id`, `disk_id`,
///   `partition_guid`, `overlay_id`, and `shared == true` on both sides.
/// - A dedicated launch (`shared == false`) NEVER silently attaches to a running VM — it returns a
///   clear busy error until multi-VM support exists.
/// - An explicit whole-disk desktop VM matches only an identical explicit whole-disk desktop request.
pub fn check_running_windows_reuse(
    active: Option<&ActiveWindowsBacking>,
    requested: &ActiveWindowsBacking,
) -> Result<WindowsReuseDecision, &'static str> {
    let Some(active) = active else {
        return Ok(WindowsReuseDecision::ColdStart);
    };
    match (active, requested) {
        (
            ActiveWindowsBacking::ManagedImage {
                profile_id: ap,
                image_path: ai,
                overlay_id: ao,
                base_rev_tag: ab,
                shared: ash,
                agent_enabled: a_ag,
            },
            ActiveWindowsBacking::ManagedImage {
                profile_id: rp,
                image_path: ri,
                overlay_id: ro,
                base_rev_tag: rb,
                shared: rsh,
                agent_enabled: r_ag,
            },
        ) => {
            if *r_ag && !*a_ag {
                return Err(
                    "Busy: a desktop-only Windows 11 VM (without multi-window agent) is running; stop it before launching an individual Windows app.",
                );
            }
            if *a_ag != *r_ag {
                return Err(
                    "Busy: a Windows 11 multi-window app VM is running; stop it before opening a desktop-only VM.",
                );
            }
            if !ash || !rsh {
                return Err(
                    "Busy: a Windows 11 VM is already running; stop it before launching a dedicated Windows app.",
                );
            }
            if ap == rp && ai == ri && ao == ro && ab == rb {
                Ok(WindowsReuseDecision::ReuseActive)
            } else {
                Err(
                    "Busy: a different managed Windows profile, overlay, or base revision is currently running; stop it first.",
                )
            }
        }
        (
            ActiveWindowsBacking::PhysicalPartitionEphemeral {
                profile_id: ap,
                disk_id: ad,
                partition_guid: ag,
                overlay_id: ao,
                shared: ash,
                agent_enabled: a_ag,
            },
            ActiveWindowsBacking::PhysicalPartitionEphemeral {
                profile_id: rp,
                disk_id: rd,
                partition_guid: rg,
                overlay_id: ro,
                shared: rsh,
                agent_enabled: r_ag,
            },
        ) => {
            if *r_ag && !*a_ag {
                return Err(
                    "Busy: a desktop-only temporary physical Windows VM (without multi-window agent) is running; stop it first.",
                );
            }
            if *a_ag != *r_ag {
                return Err(
                    "Busy: a temporary physical Windows VM with a different agent mode is running; stop it first.",
                );
            }
            if !ash || !rsh {
                return Err(
                    "Busy: a Windows 11 VM is already running; stop it before launching a dedicated Windows app.",
                );
            }
            if ap == rp && ad == rd && ag == rg && ao == ro {
                Ok(WindowsReuseDecision::ReuseActive)
            } else {
                Err(
                    "Busy: a different temporary physical Windows profile, partition, or overlay is currently running; stop it first.",
                )
            }
        }
        (
            ActiveWindowsBacking::LegacyWholeDisk { disk_spec: ad },
            ActiveWindowsBacking::LegacyWholeDisk { disk_spec: rd },
        ) => {
            if ad == rd {
                Ok(WindowsReuseDecision::ReuseActive)
            } else {
                Err(
                    "Busy: a different explicit Windows desktop disk set is currently running; stop it first.",
                )
            }
        }
        (ActiveWindowsBacking::LegacyWholeDisk { .. }, _) => Err(
            "Temporary Physical Windows Desktop (or mixed disk VM) is running; stop it before launching an individual Windows app.",
        ),
        (_, ActiveWindowsBacking::LegacyWholeDisk { .. }) => Err(
            "A Windows 11 app environment is already running; stop it before opening the explicit whole-disk Windows Desktop.",
        ),
        (
            ActiveWindowsBacking::ManagedImage { .. },
            ActiveWindowsBacking::PhysicalPartitionEphemeral { .. },
        )
        | (
            ActiveWindowsBacking::PhysicalPartitionEphemeral { .. },
            ActiveWindowsBacking::ManagedImage { .. },
        ) => Err(
            "Busy: a Windows 11 VM with a different backing mode is currently running; stop it first.",
        ),
    }
}

/// Live CoW overlay lifetime identifier.
///
/// Allocated once when a fresh temporary disk overlay opens and preserved across in-place warm
/// resets (which keep the same dirty pages) so a dismissed low-space warning stays dismissed
/// across warm resets while a new overlay on the same container profile warns again.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TempDiskOverlayId(pub u64);

/// Host-authored container identity bound to one live temporary disk overlay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TempDiskContainer {
    pub overlay_id: TempDiskOverlayId,
    pub container_name: String,
    pub shared: bool,
}

/// Live temporary CoW overlay dirty-page occupancy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TempDiskUsage {
    pub used_pages: usize,
    pub cap_pages: usize,
}

impl TempDiskUsage {
    /// Percentage threshold at which the shell emits a one-time low-space warning.
    pub const WARN_THRESHOLD_PCT: u128 = 80;

    /// Returns `true` once a nonzero temporary disk cap reaches the 80% warning threshold.
    pub const fn is_low_space(self) -> bool {
        self.cap_pages > 0
            && (self.used_pages as u128).saturating_mul(100)
                >= (self.cap_pages as u128).saturating_mul(Self::WARN_THRESHOLD_PCT)
    }

    /// Upper bound on remaining guest payload bytes (`remaining_pages * 4096`), excluding the
    /// separate 64-byte per-page host index charge.
    pub const fn remaining_payload_bytes_upper_bound(self) -> u64 {
        (self.cap_pages.saturating_sub(self.used_pages) as u64)
            .saturating_mul(COW_PAGE_BYTES as u64)
    }

    /// Guest payload bytes currently occupied in the temporary overlay (`used_pages * 4096`).
    pub const fn used_payload_bytes(self) -> u64 {
        (self.used_pages as u64).saturating_mul(COW_PAGE_BYTES as u64)
    }

    /// Maximum guest payload bytes permitted by the temporary overlay cap (`cap_pages * 4096`).
    pub const fn cap_payload_bytes(self) -> u64 {
        (self.cap_pages as u64).saturating_mul(COW_PAGE_BYTES as u64)
    }

    /// Formats a payload byte count as a compact binary-unit string (`KiB` / `MiB` / `GiB`) into `out` after clearing it.
    pub fn format_bytes_human_into(bytes: u64, out: &mut String) {
        out.clear();
        append_bytes_human(bytes, out);
    }

    /// Formats a payload byte count as a compact binary-unit string (`KiB` / `MiB` / `GiB`).
    pub fn format_bytes_human(bytes: u64) -> String {
        let mut out = String::with_capacity(16);
        Self::format_bytes_human_into(bytes, &mut out);
        out
    }

    /// Appends the Apps-view usage readout into `out` after clearing it (zero extra allocations).
    pub fn format_apps_usage_into(self, out: &mut String) {
        out.clear();
        if self.cap_pages == 0 {
            out.push_str("0 KiB");
            return;
        }
        Self::format_bytes_human_into(self.used_payload_bytes(), out);
        out.push_str(" / ");
        append_bytes_human(self.cap_payload_bytes(), out);
        out.push_str(" (up to ");
        append_bytes_human(self.remaining_payload_bytes_upper_bound(), out);
        out.push_str(" left)");
    }

    /// Persistent one-line usage readout for the Apps view.
    pub fn format_apps_usage(self) -> String {
        let mut out = String::with_capacity(48);
        self.format_apps_usage_into(&mut out);
        out
    }
}

fn push_dec_u64(out: &mut String, mut val: u64) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (val % 10) as u8;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn append_bytes_human(bytes: u64, out: &mut String) {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    if bytes < MIB {
        push_dec_u64(out, bytes / 1024);
        out.push_str(" KiB");
    } else if bytes < GIB {
        push_dec_u64(out, bytes / MIB);
        out.push_str(" MiB");
    } else {
        let tenths = ((bytes as u128) * 10) / (GIB as u128);
        push_dec_u64(out, (tenths / 10) as u64);
        out.push('.');
        out.push((b'0' + (tenths % 10) as u8) as char);
        out.push_str(" GiB");
    }
}

/// Sanitizes a host-authored container or application label into `out` after clearing it (0 allocations when capacity suffices).
pub fn sanitize_host_label_into(raw: &str, max_chars: usize, fallback: &str, out: &mut String) {
    out.clear();
    let trimmed = raw.trim();
    if trimmed.is_ascii() {
        let bytes = trimmed.as_bytes();
        let mut count = 0usize;
        let mut has_more = false;
        let mut clean_start = 0usize;
        for (i, &b) in bytes.iter().enumerate() {
            if b < 0x20 || b == 0x7f {
                out.push_str(&trimmed[clean_start..i]);
                clean_start = i + 1;
                continue;
            }
            if count == max_chars {
                out.push_str(&trimmed[clean_start..i]);
                clean_start = bytes.len();
                has_more = true;
                break;
            }
            count += 1;
        }
        if !has_more && clean_start <= bytes.len() {
            out.push_str(&trimmed[clean_start..]);
        }
        let trimmed_len = out.trim_end().len();
        out.truncate(trimmed_len);
        if out.is_empty() {
            out.push_str(fallback);
        } else if has_more {
            out.push('…');
        }
        return;
    }
    let mut chars = trimmed.chars().filter(|c| !c.is_control());
    for ch in chars.by_ref().take(max_chars) {
        out.push(ch);
    }
    let trimmed_len = out.trim_end().len();
    out.truncate(trimmed_len);
    if out.is_empty() {
        out.push_str(fallback);
        return;
    }
    if chars.next().is_some() {
        out.push('…');
    }
}

/// Sanitizes a host-authored container or application label for shell notices (strips control
/// characters, trims whitespace, truncates cleanly to `max_chars`, and falls back when empty).
pub fn sanitize_host_label(raw: &str, max_chars: usize, fallback: &str) -> String {
    let mut out = String::with_capacity(max_chars.min(raw.len()).max(fallback.len()) + 3);
    sanitize_host_label_into(raw, max_chars, fallback, &mut out);
    out
}

fn format_temp_disk_fatal_notice_into(
    container_name: &str,
    reason: CowRejectReason,
    out: &mut String,
) {
    let suffix = match reason {
        CowRejectReason::BudgetExceeded => " stopped: temporary disk full",
        CowRejectReason::HostMemoryLow => " stopped: low system memory",
        CowRejectReason::AllocFailed => " stopped: out of system memory",
        CowRejectReason::BackingReadFailed | CowRejectReason::InvalidRange => {
            " stopped: disk write failed"
        }
    };
    out.clear();
    out.reserve(24 + suffix.len());
    sanitize_host_label_into(container_name, 18, "Windows", out);
    out.push_str(suffix);
}

/// Formats one host-authored fatal notice distinguishing temporary-disk exhaustion from host
/// memory pressure so a low-heap stop never claims the temporary disk is full.
pub fn format_temp_disk_fatal_notice(container_name: &str, reason: CowRejectReason) -> String {
    let mut out = String::with_capacity(64);
    format_temp_disk_fatal_notice_into(container_name, reason, &mut out);
    out
}

fn write_warning_summary_into(container_name: &str, usage: TempDiskUsage, out: &mut String) {
    out.clear();
    out.push_str(container_name);
    out.push_str(": up to ");
    append_bytes_human(usage.remaining_payload_bytes_upper_bound(), out);
    out.push_str(" left. Save open work elsewhere.");
}

fn write_warning_scope_into(shared: bool, affected_apps: &[String], out: &mut String) {
    out.clear();
    if affected_apps.is_empty() {
        out.push_str(if shared {
            "Shared temporary disk for apps in this container."
        } else {
            "Dedicated temporary disk for this container."
        });
        return;
    }
    out.push_str(if shared { "Shared by: " } else { "App: " });
    let shown = affected_apps.len().min(3);
    for (idx, label) in affected_apps.iter().take(shown).enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push_str(label);
    }
    if affected_apps.len() > shown {
        out.push_str(" +");
        push_dec_u64(out, (affected_apps.len() - shown) as u64);
        out.push_str(" more");
    }
}

/// Borrowed container identity view for zero-allocation UI polling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TempDiskContainerRef<'a> {
    pub overlay_id: TempDiskOverlayId,
    pub container_name: &'a str,
    pub shared: bool,
}

/// Borrowed non-modal shell banner warning view for zero-allocation UI polling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TempDiskWarningRef<'a> {
    pub overlay_id: TempDiskOverlayId,
    pub container_name: &'a str,
    pub shared: bool,
    pub usage: TempDiskUsage,
    pub affected_apps: &'a [String],
}

impl TempDiskWarningRef<'_> {
    /// Banner heading.
    pub const fn title(&self) -> &'static str {
        "Temporary disk almost full"
    }

    /// Formats the warning summary line into `out` after clearing it.
    pub fn summary_line_into(&self, out: &mut String) {
        write_warning_summary_into(self.container_name, self.usage, out);
    }

    /// Formats the warning scope line into `out` after clearing it (zero intermediate allocations).
    pub fn scope_line_into(&self, out: &mut String) {
        write_warning_scope_into(self.shared, self.affected_apps, out);
    }
}

/// Active non-modal shell banner warning that one live temporary overlay is approaching capacity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TempDiskWarning {
    pub overlay_id: TempDiskOverlayId,
    pub container_name: String,
    pub shared: bool,
    pub usage: TempDiskUsage,
    pub affected_apps: Vec<String>,
}

impl TempDiskWarning {
    /// Banner heading.
    pub const fn title(&self) -> &'static str {
        "Temporary disk almost full"
    }

    /// Formats the warning summary line into `out` after clearing it.
    pub fn summary_line_into(&self, out: &mut String) {
        write_warning_summary_into(&self.container_name, self.usage, out);
    }

    /// Names the affected container once and reports remaining payload space upper bound.
    pub fn summary_line(&self) -> String {
        let mut out = String::with_capacity(self.container_name.len() + 56);
        self.summary_line_into(&mut out);
        out
    }

    /// Formats the warning scope line into `out` after clearing it (zero intermediate allocations).
    pub fn scope_line_into(&self, out: &mut String) {
        write_warning_scope_into(self.shared, &self.affected_apps, out);
    }

    /// Explains which apps bound to this container share the temporary disk.
    pub fn scope_line(&self) -> String {
        let mut out = String::with_capacity(72);
        self.scope_line_into(&mut out);
        out
    }
}

/// Tracks once-per-overlay temporary disk warnings, persistent Apps-view usage, and deduplicated
/// fatal stop notices across warm resets and fresh VM launches.
#[derive(Debug, Default)]
pub struct TempDiskWarningTracker {
    active_overlay: Option<TempDiskContainer>,
    usage: TempDiskUsage,
    affected_apps: Vec<String>,
    apps_scratch: Vec<String>,
    label_scratch: String,
    warned_overlay: Option<TempDiskOverlayId>,
    dismissed_overlay: Option<TempDiskOverlayId>,
    fatal_overlay: Option<TempDiskOverlayId>,
    fatal_notice: Option<String>,
    last_reported_mib_bucket: u64,
    revision: u64,
}

impl TempDiskWarningTracker {
    /// Creates an empty tracker with no active overlay.
    pub const fn new() -> Self {
        Self {
            active_overlay: None,
            usage: TempDiskUsage {
                used_pages: 0,
                cap_pages: 0,
            },
            affected_apps: Vec::new(),
            apps_scratch: Vec::new(),
            label_scratch: String::new(),
            warned_overlay: None,
            dismissed_overlay: None,
            fatal_overlay: None,
            fatal_notice: None,
            last_reported_mib_bucket: 0,
            revision: 0,
        }
    }

    /// Monotonic revision bumped whenever visible banner, Apps usage bucket, or fatal notice changes.
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Registers a freshly opened temporary disk overlay (call once per overlay, NOT on warm reset).
    pub fn begin_overlay(&mut self, mut container: TempDiskContainer, cap_pages: usize) {
        sanitize_host_label_into(
            &container.container_name,
            24,
            "Windows",
            &mut self.label_scratch,
        );
        container.container_name.clear();
        container.container_name.push_str(&self.label_scratch);
        self.active_overlay = Some(container);
        self.usage = TempDiskUsage {
            used_pages: 0,
            cap_pages,
        };
        self.affected_apps.clear();
        self.last_reported_mib_bucket = 0;
        self.bump_rev();
    }

    /// Returns `true` only when the low-space banner for `overlay_id` is live and undismissed,
    /// so callers can skip collecting and cloning host app labels on the hot path below 80% or
    /// after dismissal.
    pub fn needs_affected_apps(&self, overlay_id: TempDiskOverlayId, usage: TempDiskUsage) -> bool {
        usage.is_low_space()
            && self.active_overlay.as_ref().map(|c| c.overlay_id) == Some(overlay_id)
            && self.dismissed_overlay != Some(overlay_id)
            && self.fatal_overlay != Some(overlay_id)
    }

    /// Updates live occupancy for `overlay_id` without collecting or allocating app labels.
    /// Intended for the hot path below 80% or after the banner has been dismissed.
    pub fn update_usage_pages_only(
        &mut self,
        overlay_id: TempDiskOverlayId,
        usage: TempDiskUsage,
    ) -> bool {
        self.update_usage_with(overlay_id, usage, core::iter::empty::<&str>)
    }

    /// Updates live occupancy and, only while the low-space banner is active and undismissed,
    /// invokes `collect_apps` to refresh host-authored app labels bound strictly to `overlay_id`.
    /// Returns `true` if the visible warning state, affected apps, or UI reporting bucket changed.
    pub fn update_usage_with<F, I, S>(
        &mut self,
        overlay_id: TempDiskOverlayId,
        usage: TempDiskUsage,
        collect_apps: F,
    ) -> bool
    where
        F: FnOnce() -> I,
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        if self.active_overlay.as_ref().map(|c| c.overlay_id) != Some(overlay_id)
            || self.fatal_overlay == Some(overlay_id)
        {
            return false;
        }
        let banner_visible = usage.is_low_space() && self.dismissed_overlay != Some(overlay_id);
        let apps_changed = if banner_visible {
            let mut next_len = 0usize;
            for raw in collect_apps() {
                sanitize_host_label_into(raw.as_ref(), 18, "", &mut self.label_scratch);
                if self.label_scratch.is_empty()
                    || self.apps_scratch[..next_len]
                        .iter()
                        .any(|existing| existing == &self.label_scratch)
                {
                    continue;
                }
                if next_len < self.apps_scratch.len() {
                    self.apps_scratch[next_len].clear();
                    self.apps_scratch[next_len].push_str(&self.label_scratch);
                } else {
                    self.apps_scratch.push(self.label_scratch.clone());
                }
                next_len += 1;
                if next_len == 16 {
                    break;
                }
            }
            if self.affected_apps.as_slice() != &self.apps_scratch[..next_len] {
                for (idx, src) in self.apps_scratch[..next_len].iter().enumerate() {
                    if idx < self.affected_apps.len() {
                        self.affected_apps[idx].clear();
                        self.affected_apps[idx].push_str(src);
                    } else {
                        self.affected_apps.push(src.clone());
                    }
                }
                self.affected_apps.truncate(next_len);
                true
            } else {
                false
            }
        } else if !self.affected_apps.is_empty() {
            self.affected_apps.clear();
            true
        } else {
            false
        };
        let prev_low = self.usage.is_low_space();
        let prev_cap = self.usage.cap_pages;
        self.usage = usage;
        let newly_warned = if usage.is_low_space() && self.warned_overlay != Some(overlay_id) {
            self.warned_overlay = Some(overlay_id);
            true
        } else {
            false
        };
        let mib_bucket = if usage.is_low_space() {
            let rem = usage.remaining_payload_bytes_upper_bound();
            if rem < 1024 * 1024 {
                rem / (COW_PAGE_BYTES as u64)
            } else {
                (1u64 << 20).saturating_add(rem / (1024 * 1024))
            }
        } else {
            usage.used_payload_bytes() / (16 * 1024 * 1024)
        };
        let bucket_changed =
            mib_bucket != self.last_reported_mib_bucket || usage.cap_pages != prev_cap;
        if bucket_changed {
            self.last_reported_mib_bucket = mib_bucket;
        }
        let low_changed = usage.is_low_space() != prev_low;
        if newly_warned || apps_changed || bucket_changed || low_changed {
            self.bump_rev();
            true
        } else {
            false
        }
    }

    /// Updates live occupancy and host-authored app labels bound strictly to `overlay_id`.
    /// Returns `true` if the visible warning state, affected apps, or 16 MiB UI bucket changed.
    pub fn update_usage<I, S>(
        &mut self,
        overlay_id: TempDiskOverlayId,
        usage: TempDiskUsage,
        affected_apps: I,
    ) -> bool
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.update_usage_with(overlay_id, usage, || affected_apps)
    }

    /// Dismisses the active low-space banner for `overlay_id` until a fresh overlay starts.
    pub fn dismiss(&mut self, overlay_id: TempDiskOverlayId) -> bool {
        if self.active_overlay.as_ref().map(|c| c.overlay_id) != Some(overlay_id)
            || self.warned_overlay != Some(overlay_id)
            || self.dismissed_overlay == Some(overlay_id)
            || self.fatal_overlay == Some(overlay_id)
        {
            return false;
        }
        self.dismissed_overlay = Some(overlay_id);
        self.affected_apps.clear();
        self.bump_rev();
        true
    }

    /// Returns a zero-allocation borrowed view of the visible low-space warning banner, if any.
    pub fn active_warning_ref(&self) -> Option<TempDiskWarningRef<'_>> {
        let c = self.active_overlay.as_ref()?;
        if self.warned_overlay != Some(c.overlay_id)
            || self.dismissed_overlay == Some(c.overlay_id)
            || self.fatal_overlay == Some(c.overlay_id)
        {
            return None;
        }
        Some(TempDiskWarningRef {
            overlay_id: c.overlay_id,
            container_name: &c.container_name,
            shared: c.shared,
            usage: self.usage,
            affected_apps: &self.affected_apps,
        })
    }

    /// Populates `out` with the visible low-space warning banner, reusing `out`'s existing string
    /// capacities for zero steady-state allocations. Returns `false` when no banner is visible.
    pub fn active_warning_into(&self, out: &mut TempDiskWarning) -> bool {
        let Some(wref) = self.active_warning_ref() else {
            return false;
        };
        out.overlay_id = wref.overlay_id;
        out.container_name.clear();
        out.container_name.push_str(wref.container_name);
        out.shared = wref.shared;
        out.usage = wref.usage;
        for (idx, app) in wref.affected_apps.iter().enumerate() {
            if idx < out.affected_apps.len() {
                out.affected_apps[idx].clear();
                out.affected_apps[idx].push_str(app);
            } else {
                out.affected_apps.push(app.clone());
            }
        }
        out.affected_apps.truncate(wref.affected_apps.len());
        true
    }

    /// Returns the currently visible non-modal low-space warning banner, if any.
    pub fn active_warning(&self) -> Option<TempDiskWarning> {
        let c = self.active_overlay.as_ref()?;
        if self.warned_overlay != Some(c.overlay_id)
            || self.dismissed_overlay == Some(c.overlay_id)
            || self.fatal_overlay == Some(c.overlay_id)
        {
            return None;
        }
        Some(TempDiskWarning {
            overlay_id: c.overlay_id,
            container_name: c.container_name.clone(),
            shared: c.shared,
            usage: self.usage,
            affected_apps: self.affected_apps.clone(),
        })
    }

    /// Returns a zero-allocation borrowed container view and usage for the Apps-view readout.
    pub fn active_usage_ref(&self) -> Option<(TempDiskContainerRef<'_>, TempDiskUsage)> {
        let c = self.active_overlay.as_ref()?;
        if self.fatal_overlay == Some(c.overlay_id) {
            return None;
        }
        Some((
            TempDiskContainerRef {
                overlay_id: c.overlay_id,
                container_name: &c.container_name,
                shared: c.shared,
            },
            self.usage,
        ))
    }

    /// Returns the live overlay container and usage for the persistent Apps-view readout.
    pub fn active_usage(&self) -> Option<(TempDiskContainer, TempDiskUsage)> {
        let c = self.active_overlay.as_ref()?;
        if self.fatal_overlay == Some(c.overlay_id) {
            return None;
        }
        Some((c.clone(), self.usage))
    }

    /// Records a fatal stop for the currently active `overlay_id`, replacing any active banner
    /// and emitting at most one notice per overlay lifetime. Stale calls for non-active overlays
    /// are ignored so they cannot overwrite a newer overlay's state or pending notice.
    pub fn record_fatal_stop(
        &mut self,
        overlay_id: TempDiskOverlayId,
        reason: CowRejectReason,
    ) -> bool {
        let Some(active) = self.active_overlay.as_ref() else {
            return false;
        };
        if active.overlay_id != overlay_id || self.fatal_overlay == Some(overlay_id) {
            return false;
        }
        let mut notice = self.fatal_notice.take().unwrap_or_default();
        format_temp_disk_fatal_notice_into(&active.container_name, reason, &mut notice);
        self.fatal_notice = Some(notice);
        self.fatal_overlay = Some(overlay_id);
        self.active_overlay = None;
        self.usage = TempDiskUsage::default();
        self.affected_apps.clear();
        self.last_reported_mib_bucket = 0;
        self.bump_rev();
        true
    }

    /// Clears the active overlay on normal exit while preserving any queued fatal notice.
    pub fn end_overlay(&mut self, overlay_id: TempDiskOverlayId) {
        if self.active_overlay.as_ref().map(|c| c.overlay_id) == Some(overlay_id) {
            self.active_overlay = None;
            self.usage = TempDiskUsage::default();
            self.affected_apps.clear();
            self.last_reported_mib_bucket = 0;
            self.bump_rev();
        }
    }

    /// Returns `true` if any overlay with ID `>= min_overlay_id` already recorded a fatal stop
    /// (even if its toast has already been drained by the desktop loop).
    pub fn had_fatal_since(&self, min_overlay_id: TempDiskOverlayId) -> bool {
        self.fatal_overlay.is_some_and(|id| id >= min_overlay_id)
    }

    /// Takes the pending host-authored fatal notice, if any.
    pub fn take_fatal_notice(&mut self) -> Option<String> {
        self.fatal_notice.take()
    }

    fn bump_rev(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }
}
