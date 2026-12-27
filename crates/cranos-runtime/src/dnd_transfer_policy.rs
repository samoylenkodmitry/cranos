//! Cross-container drag-and-drop transfer broker, magic-byte/MIME verifier, bidi-filename
//! guard, and single-use scoped drop-target lease policy (`#![forbid(unsafe_code)]`, `#![no_std]`).
//!
//! Ensures background containers can never sniff in-flight drags, prevents replay of stale drag
//! generations, blocks disguised executables (`ELF`, `PE/MZ`, shebang) and Unicode bidi/traversal
//! filenames, brokers all cross-container drops through the host, and revokes grants instantly
//! on cancel, participant close, or lock screen.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::block_volume::crc32_ieee_update;

/// Maximum length allowed for a dropped filename or synthetic payload label.
pub const MAX_FILENAME_BYTES: usize = 180;
/// Maximum normalized MIME type length.
pub const MAX_MIME_BYTES: usize = 96;
/// Hard ceiling on files permitted in a single drop batch.
pub const MAX_FILES_PER_DROP_LIMIT: usize = 64;
/// Hard ceiling on a single dropped file size (512 MiB).
pub const MAX_SINGLE_FILE_LIMIT_BYTES: u64 = 512 * 1024 * 1024;
/// Hard ceiling on total bytes across one multi-file drop (1 GiB).
pub const MAX_TOTAL_DROP_LIMIT_BYTES: u64 = 1024 * 1024 * 1024;
/// Maximum number of per-container directional policy overrides retained.
pub const MAX_CONTAINER_DND_POLICIES: usize = 256;
/// Maximum number of recent unconsumed or historical grants retained in memory.
pub const MAX_RETAINED_GRANTS: usize = 128;

const POLICY_MAGIC: &str = "CRNDRG01";
const PNG_MAGIC: &[u8] = b"\x89PNG\r\n\x1A\n";
const JPEG_MAGIC: &[u8] = &[0xFF, 0xD8, 0xFF];
const PDF_MAGIC: &[u8] = b"%PDF-";

/// Typed error returned by DND policy validation, drag state transitions, and persistence codecs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DndError {
    /// Global drag-and-drop broker is disabled by policy.
    DndDisabled,
    /// Operation rejected because the lock screen is active.
    BlockedLockScreen,
    /// Drag operation requires at least one valid item and no more than policy limits.
    QuotaExceeded(&'static str),
    /// Filename failed strict traversal, separator, control, whitespace, or bidi guard.
    UnsafeFilename(&'static str),
    /// Declared MIME type string failed syntactic normalization.
    InvalidMimeType(&'static str),
    /// Payload header did not match declared MIME or size constraints.
    MimeMagicMismatch(&'static str),
    /// Executable magic (`ELF`, `MZ`, `#!`) disguised as document, text, or media MIME type.
    DisguisedExecutablePayload(&'static str),
    /// Drag directional policy forbids the source or target transfer direction.
    DirectionNotPermitted,
    /// No active drag matches the supplied `drag_gen`, or generation is stale/already dropped.
    StaleGeneration,
    /// Calling participant is not the currently hovered drop target.
    NotHoveredTarget,
    /// Dropping onto the same source participant is rejected.
    SelfDropRejected,
    /// Grant identifier was not found.
    UnknownGrant,
    /// Target participant does not match the grant's bound recipient.
    TargetMismatch,
    /// Grant still awaits explicit owner confirmation before transfer may proceed.
    OwnerConfirmationRequired,
    /// Grant was already revoked by cancel, participant close, deny, or lock screen.
    GrantRevoked,
    /// Single-use drop grant was already consumed.
    GrantAlreadyConsumed,
    /// Global policy configuration fields violated hard safety limits.
    InvalidPolicyConfig(&'static str),
    /// Container override map reached [`MAX_CONTAINER_DND_POLICIES`].
    TooManyContainerPolicies,
    /// Persisted `CRNDRG01` store failed header, CRC32 checksum, or field checks.
    CorruptLedger(&'static str),
}

impl DndError {
    fn to_reason_string(&self) -> String {
        let mut out = String::with_capacity(64);
        match self {
            Self::DndDisabled => out.push_str("cross-container drag-and-drop is disabled"),
            Self::BlockedLockScreen => {
                out.push_str("drag-and-drop blocked while lock screen active")
            }
            Self::QuotaExceeded(reason) => {
                out.push_str("drop quota exceeded: ");
                out.push_str(reason);
            }
            Self::UnsafeFilename(reason) => {
                out.push_str("unsafe drop filename: ");
                out.push_str(reason);
            }
            Self::InvalidMimeType(reason) => {
                out.push_str("invalid MIME type: ");
                out.push_str(reason);
            }
            Self::MimeMagicMismatch(reason) => {
                out.push_str("MIME/magic mismatch: ");
                out.push_str(reason);
            }
            Self::DisguisedExecutablePayload(kind) => {
                out.push_str("disguised executable (");
                out.push_str(kind);
                out.push_str(") rejected for non-executable MIME");
            }
            Self::DirectionNotPermitted => {
                out.push_str("DND direction not permitted by container policy")
            }
            Self::StaleGeneration => out.push_str("stale or inactive drag generation"),
            Self::NotHoveredTarget => out.push_str("caller is not the active hovered drop target"),
            Self::SelfDropRejected => {
                out.push_str("drag source and drop target cannot be identical")
            }
            Self::UnknownGrant => out.push_str("unknown drop grant"),
            Self::TargetMismatch => out.push_str("drop grant belongs to another target"),
            Self::OwnerConfirmationRequired => {
                out.push_str("drop requires explicit owner confirmation")
            }
            Self::GrantRevoked => out.push_str("drop grant was revoked"),
            Self::GrantAlreadyConsumed => out.push_str("single-use drop grant already consumed"),
            Self::InvalidPolicyConfig(reason) => {
                out.push_str("invalid DND policy config: ");
                out.push_str(reason);
            }
            Self::TooManyContainerPolicies => out.push_str("too many container DND overrides"),
            Self::CorruptLedger(reason) => {
                out.push_str("corrupt CRNDRG01 ledger: ");
                out.push_str(reason);
            }
        }
        out
    }
}

impl fmt::Display for DndError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DndDisabled => write!(f, "cross-container drag-and-drop is disabled"),
            Self::BlockedLockScreen => write!(f, "drag-and-drop blocked while lock screen active"),
            Self::QuotaExceeded(reason) => write!(f, "drop quota exceeded: {reason}"),
            Self::UnsafeFilename(reason) => write!(f, "unsafe drop filename: {reason}"),
            Self::InvalidMimeType(reason) => write!(f, "invalid MIME type: {reason}"),
            Self::MimeMagicMismatch(reason) => write!(f, "MIME/magic mismatch: {reason}"),
            Self::DisguisedExecutablePayload(kind) => {
                write!(
                    f,
                    "disguised executable ({kind}) rejected for non-executable MIME"
                )
            }
            Self::DirectionNotPermitted => {
                write!(f, "DND direction not permitted by container policy")
            }
            Self::StaleGeneration => write!(f, "stale or inactive drag generation"),
            Self::NotHoveredTarget => write!(f, "caller is not the active hovered drop target"),
            Self::SelfDropRejected => write!(f, "drag source and drop target cannot be identical"),
            Self::UnknownGrant => write!(f, "unknown drop grant"),
            Self::TargetMismatch => write!(f, "drop grant belongs to another target"),
            Self::OwnerConfirmationRequired => {
                write!(f, "drop requires explicit owner confirmation")
            }
            Self::GrantRevoked => write!(f, "drop grant was revoked"),
            Self::GrantAlreadyConsumed => write!(f, "single-use drop grant already consumed"),
            Self::InvalidPolicyConfig(reason) => write!(f, "invalid DND policy config: {reason}"),
            Self::TooManyContainerPolicies => write!(f, "too many container DND overrides"),
            Self::CorruptLedger(reason) => write!(f, "corrupt CRNDRG01 ledger: {reason}"),
        }
    }
}

impl core::error::Error for DndError {}

/// Desktop participant initiating or receiving a drag-and-drop transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DragParticipant {
    /// Host CranOS file manager / desktop shell.
    HostFileManager,
    /// Native CranOS application identified by handle.
    NativeApp(u32),
    /// Isolated Linux or Windows container identified by container ID.
    Container(u32),
}

/// Per-container directional DND capability mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DndDirectionPolicy {
    /// Blocks all inbound and outbound DND transfers for this container.
    Disabled,
    /// Allows receiving drops strictly from host file manager / native apps.
    ReceiveFromHostOnly,
    /// Allows dragging out strictly toward host file manager / native apps.
    SendToHostOnly,
    /// Allows bidirectional transfers with host participants (blocks cross-container drops).
    HostBidirectional,
    /// Allows bidirectional host transfers plus host-brokered cross-container transfers.
    BrokeredAll,
}

impl DndDirectionPolicy {
    /// All supported [`DndDirectionPolicy`] modes.
    pub const ALL: [Self; 5] = [
        Self::Disabled,
        Self::ReceiveFromHostOnly,
        Self::SendToHostOnly,
        Self::HostBidirectional,
        Self::BrokeredAll,
    ];

    /// Returns the canonical lowercase string label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::ReceiveFromHostOnly => "receive_from_host",
            Self::SendToHostOnly => "send_to_host",
            Self::HostBidirectional => "host_bidirectional",
            Self::BrokeredAll => "brokered_all",
        }
    }

    /// Parses a canonical [`DndDirectionPolicy`] label.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "disabled" => Some(Self::Disabled),
            "receive_from_host" => Some(Self::ReceiveFromHostOnly),
            "send_to_host" => Some(Self::SendToHostOnly),
            "host_bidirectional" => Some(Self::HostBidirectional),
            "brokered_all" => Some(Self::BrokeredAll),
            _ => None,
        }
    }

    /// Returns `true` when this container may initiate an outbound drag.
    pub const fn allows_outbound(self) -> bool {
        matches!(
            self,
            Self::SendToHostOnly | Self::HostBidirectional | Self::BrokeredAll
        )
    }

    /// Returns `true` when this container may receive a host-originated drop.
    pub const fn allows_inbound_from_host(self) -> bool {
        matches!(
            self,
            Self::ReceiveFromHostOnly | Self::HostBidirectional | Self::BrokeredAll
        )
    }

    /// Returns `true` when this container may send or receive host-brokered cross-container drops.
    pub const fn allows_cross_container(self) -> bool {
        matches!(self, Self::BrokeredAll)
    }
}

/// Global policy toggles and resource quotas applied across [`DndBroker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DndGlobalPolicy {
    /// Master enable toggle for cross-window drag-and-drop transfers.
    pub dnd_enabled: bool,
    /// When `true`, lock screen activation immediately aborts active drags and revokes all grants.
    pub abort_on_lock_screen: bool,
    /// Requires explicit owner confirmation for host-brokered container-to-container transfers.
    pub require_owner_confirm_cross_container: bool,
    /// Requires explicit owner confirmation whenever a payload declares executable content.
    pub require_owner_confirm_executable: bool,
    /// Maximum files allowed per single drag/drop (`1..=64`).
    pub max_files_per_drop: usize,
    /// Maximum single item byte size (`1..=512 MiB`).
    pub max_single_file_bytes: u64,
    /// Maximum combined byte size for a drop (`max_single_file_bytes..=1 GiB`).
    pub max_total_drop_bytes: u64,
}

impl Default for DndGlobalPolicy {
    fn default() -> Self {
        Self {
            dnd_enabled: true,
            abort_on_lock_screen: true,
            require_owner_confirm_cross_container: true,
            require_owner_confirm_executable: true,
            max_files_per_drop: 16,
            max_single_file_bytes: 64 * 1024 * 1024,
            max_total_drop_bytes: 128 * 1024 * 1024,
        }
    }
}

impl DndGlobalPolicy {
    /// Returns a fail-closed safe policy applied after persistence corruption.
    pub const fn fail_closed() -> Self {
        Self {
            dnd_enabled: false,
            abort_on_lock_screen: true,
            require_owner_confirm_cross_container: true,
            require_owner_confirm_executable: true,
            max_files_per_drop: 8,
            max_single_file_bytes: 16 * 1024 * 1024,
            max_total_drop_bytes: 32 * 1024 * 1024,
        }
    }

    fn validate(&self) -> Result<(), DndError> {
        if self.max_files_per_drop == 0 || self.max_files_per_drop > MAX_FILES_PER_DROP_LIMIT {
            return Err(DndError::InvalidPolicyConfig(
                "max_files_per_drop out of 1..=64 bounds",
            ));
        }
        if self.max_single_file_bytes == 0
            || self.max_single_file_bytes > MAX_SINGLE_FILE_LIMIT_BYTES
        {
            return Err(DndError::InvalidPolicyConfig(
                "max_single_file_bytes out of bounds",
            ));
        }
        if self.max_total_drop_bytes < self.max_single_file_bytes
            || self.max_total_drop_bytes > MAX_TOTAL_DROP_LIMIT_BYTES
        {
            return Err(DndError::InvalidPolicyConfig(
                "max_total_drop_bytes must lie in max_single_file_bytes..=1 GiB",
            ));
        }
        Ok(())
    }
}

/// Unvalidated item metadata submitted when initiating a drag session.
#[derive(Clone, Copy, Debug)]
pub struct DndItemInput<'a> {
    /// Candidate filename or label subject to traversal and bidi checks.
    pub filename: &'a str,
    /// Declared MIME content type (for example `"image/png"`, `"text/plain"`, `"application/pdf"`).
    pub declared_mime: &'a str,
    /// Leading payload header bytes verified against `declared_mime` and executable magic signatures.
    pub header_bytes: &'a [u8],
    /// Declared total payload size in bytes.
    pub declared_size_bytes: u64,
}

/// Sanitized and magic-byte-verified item attached to an active [`DragSession`] or [`DropGrant`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedDndItem {
    /// Sanitized single-segment filename without separators, traversal, control, or bidi chars.
    pub filename: String,
    /// Normalized lowercase MIME type.
    pub mime: String,
    /// Total byte count validated against quotas.
    pub size_bytes: u64,
    /// Whether the verified payload represents declared executable content requiring owner confirm.
    pub is_executable: bool,
}

/// Output of [`verify_payload_header`] describing verified MIME and executability classification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PayloadHeaderVerdict {
    /// Normalized lowercase MIME type.
    pub normalized_mime: String,
    /// `true` when the payload carries an executable MIME type (non-disguised).
    pub is_executable: bool,
}

/// Snapshot of an active pointer-tracked drag session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DragSession {
    /// Monotonic non-reusable drag session generation.
    pub drag_gen: u64,
    /// Origin participant initiating the drag.
    pub source: DragParticipant,
    /// Exact participant currently beneath the desktop pointer (`None` until hovered).
    pub current_hover: Option<DragParticipant>,
    /// Verified items staged on the host broker for this drag.
    pub items: Vec<VerifiedDndItem>,
    /// Sum of item byte lengths.
    pub total_bytes: u64,
    /// `true` if any item in the session is a declared executable payload.
    pub contains_executable: bool,
    /// Monotonic start time in milliseconds.
    pub started_ms: u64,
}

/// Reason a drop requires explicit desktop owner approval before grant consumption.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OwnerConfirmReason {
    /// Transfer crosses between two isolated containers via host staging.
    CrossContainerBrokered,
    /// Drop contains executable content requiring explicit user confirmation.
    ExecutablePayload,
}

/// Single-use scoped authorization lease issued to one exact hovered target on drop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DropGrant {
    /// Monotonic grant handle.
    pub grant_id: u64,
    /// Drag session generation from which this drop originated.
    pub drag_gen: u64,
    /// Drag source participant.
    pub source: DragParticipant,
    /// Exact recipient authorized to consume this grant once.
    pub target: DragParticipant,
    /// Sanitized and magic-verified items authorized for delivery.
    pub items: Vec<VerifiedDndItem>,
    /// Total authorized byte count.
    pub total_bytes: u64,
    /// Always `true` when involving containers (all container transfers stage via host broker).
    pub brokered_via_host: bool,
    /// `true` once explicit owner confirmation was satisfied (or not required).
    pub owner_confirmed: bool,
    /// `true` if cancelled/revoked before consumption.
    pub revoked: bool,
    /// `true` once consumed (single-use enforcement).
    pub consumed: bool,
    /// Monotonic issue timestamp in milliseconds.
    pub issued_ms: u64,
}

/// Decision returned by [`DndBroker::commit_drop`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DropOutcome {
    /// Drop authorized immediately and ready for single-use consumption.
    Granted(DropGrant),
    /// Drop staged pending explicit desktop owner confirmation (`confirm_pending_drop`).
    RequireOwnerConfirm {
        /// Pending grant handle awaiting user approval.
        pending_grant_id: u64,
        /// Originating drag generation.
        drag_gen: u64,
        /// Reason confirmation is required.
        reason: OwnerConfirmReason,
    },
}

/// Persisted `CRNDRG01` snapshot restored by [`decode_policy`] and [`decode_or_default`].
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct PersistedDndPolicy {
    /// Global DND policy and byte/file limits.
    pub global: DndGlobalPolicy,
    /// Explicit per-container directional policies (`(container_id, policy)`).
    pub container_policies: Vec<(u32, DndDirectionPolicy)>,
}

/// Result returned by [`decode_or_default`] when loading a persisted `CRNDRG01` store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DndRecoveryOutcome {
    /// Persisted document passed CRC32 and schema verification.
    Recovered(PersistedDndPolicy),
    /// Persisted document failed validation and fell back strictly fail-closed (`dnd_enabled = false`).
    ResetFailClosed {
        /// Failure diagnostic reason.
        reason: String,
        /// Safe fail-closed policy applied after corruption.
        fallback: PersistedDndPolicy,
    },
}

/// Telemetry returned by [`run_selftest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DndSelftestSummary {
    /// Successful scoped drop transfers completed.
    pub successful_drops: u32,
    /// Background non-hovered container peeks and replay attempts blocked.
    pub blocked_sniff_and_replays: u32,
    /// Disguised executables (`ELF`, `PE/MZ`, shebang) and MIME mismatches blocked.
    pub blocked_disguised_payloads: u32,
    /// Bidi RLO and path-traversal filenames blocked.
    pub blocked_unsafe_filenames: u32,
    /// Grants revoked by cancel, participant close, or lock screen.
    pub revocations: u32,
    /// `CRNDRG01` CRC32 round-trip and tamper rejections verified.
    pub ledger_checks: u32,
}

/// Host-mediated cross-container drag-and-drop transfer broker and policy engine.
#[derive(Clone, Debug)]
pub struct DndBroker {
    policy: DndGlobalPolicy,
    lock_screen_active: bool,
    container_policies: Vec<(u32, DndDirectionPolicy)>,
    active_drag: Option<DragSession>,
    grants: Vec<(u64, DropGrant)>,
    next_drag_gen: u64,
    next_grant_id: u64,
}

impl Default for DndBroker {
    fn default() -> Self {
        Self::new(DndGlobalPolicy::default()).expect("default DND policy is valid")
    }
}

impl DndBroker {
    /// Constructs a new [`DndBroker`] governed by `policy`.
    pub fn new(policy: DndGlobalPolicy) -> Result<Self, DndError> {
        policy.validate()?;
        Ok(Self {
            policy,
            lock_screen_active: false,
            container_policies: Vec::new(),
            active_drag: None,
            grants: Vec::new(),
            next_drag_gen: 1,
            next_grant_id: 1,
        })
    }

    #[inline]
    fn grant_mut(&mut self, grant_id: u64) -> Option<&mut DropGrant> {
        self.grants
            .binary_search_by_key(&grant_id, |&(id, _)| id)
            .ok()
            .map(|idx| &mut self.grants[idx].1)
    }

    /// Returns the active [`DndGlobalPolicy`].
    pub const fn policy(&self) -> DndGlobalPolicy {
        self.policy
    }

    /// Updates [`DndGlobalPolicy`] after strict validation.
    pub fn set_policy(&mut self, policy: DndGlobalPolicy) -> Result<(), DndError> {
        policy.validate()?;
        self.policy = policy;
        Ok(())
    }

    /// Sets the directional DND policy for container `container_id` (default when unset is `Disabled`).
    pub fn set_container_policy(
        &mut self,
        container_id: u32,
        mode: DndDirectionPolicy,
    ) -> Result<(), DndError> {
        match self
            .container_policies
            .binary_search_by_key(&container_id, |&(cid, _)| cid)
        {
            Ok(pos) => {
                self.container_policies[pos].1 = mode;
                Ok(())
            }
            Err(pos) => {
                if self.container_policies.len() >= MAX_CONTAINER_DND_POLICIES {
                    return Err(DndError::TooManyContainerPolicies);
                }
                self.container_policies.insert(pos, (container_id, mode));
                Ok(())
            }
        }
    }

    /// Returns the effective [`DndDirectionPolicy`] for `container_id` (`Disabled` by default).
    pub fn container_policy(&self, container_id: u32) -> DndDirectionPolicy {
        match self
            .container_policies
            .binary_search_by_key(&container_id, |&(cid, _)| cid)
        {
            Ok(pos) => self.container_policies[pos].1,
            Err(_) => DndDirectionPolicy::Disabled,
        }
    }

    /// Starts a new pointer-tracked drag session, verifying source outbound direction, quotas,
    /// filenames, and MIME/magic headers before any participant sees metadata.
    pub fn start_drag(
        &mut self,
        source: DragParticipant,
        raw_items: &[DndItemInput<'_>],
        now_ms: u64,
    ) -> Result<u64, DndError> {
        if !self.policy.dnd_enabled {
            return Err(DndError::DndDisabled);
        }
        if self.lock_screen_active && self.policy.abort_on_lock_screen {
            return Err(DndError::BlockedLockScreen);
        }
        if let DragParticipant::Container(cid) = source
            && !self.container_policy(cid).allows_outbound()
        {
            return Err(DndError::DirectionNotPermitted);
        }
        if raw_items.is_empty() {
            return Err(DndError::QuotaExceeded("drag requires at least one item"));
        }
        if raw_items.len() > self.policy.max_files_per_drop {
            return Err(DndError::QuotaExceeded(
                "file count exceeds max_files_per_drop",
            ));
        }

        let mut verified = Vec::with_capacity(raw_items.len());
        let mut total_bytes = 0u64;
        let mut contains_executable = false;

        for item in raw_items {
            if item.declared_size_bytes > self.policy.max_single_file_bytes {
                return Err(DndError::QuotaExceeded(
                    "single file exceeds max_single_file_bytes",
                ));
            }
            total_bytes = total_bytes
                .checked_add(item.declared_size_bytes)
                .ok_or(DndError::QuotaExceeded("total drop bytes overflow"))?;
            if total_bytes > self.policy.max_total_drop_bytes {
                return Err(DndError::QuotaExceeded(
                    "combined drop bytes exceed max_total_drop_bytes",
                ));
            }
            let filename = sanitize_drop_filename_ref(item.filename)?;
            let mut mime = String::with_capacity(item.declared_mime.len());
            let is_executable = verify_payload_header_into(
                item.declared_mime,
                item.header_bytes,
                item.declared_size_bytes,
                &mut mime,
            )?;
            contains_executable |= is_executable;
            verified.push(VerifiedDndItem {
                filename: String::from(filename),
                mime,
                size_bytes: item.declared_size_bytes,
                is_executable,
            });
        }

        // Any prior abandoned active drag is invalidated cleanly by advancing drag_gen.
        let drag_gen = self.next_drag_gen;
        self.next_drag_gen = self.next_drag_gen.saturating_add(1);
        self.active_drag = Some(DragSession {
            drag_gen,
            source,
            current_hover: None,
            items: verified,
            total_bytes,
            contains_executable,
            started_ms: now_ms,
        });
        Ok(drag_gen)
    }

    /// Updates the exact window participant currently under the pointer for active `drag_gen`.
    pub fn update_hover_target(
        &mut self,
        drag_gen: u64,
        hover: Option<DragParticipant>,
    ) -> Result<(), DndError> {
        let Some(session) = self.active_drag.as_mut() else {
            return Err(DndError::StaleGeneration);
        };
        if session.drag_gen != drag_gen {
            return Err(DndError::StaleGeneration);
        }
        session.current_hover = hover;
        Ok(())
    }

    /// Allows ONLY the exact currently hovered participant to inspect in-flight drag metadata.
    pub fn inspect_hovered_drag(
        &self,
        caller: DragParticipant,
        drag_gen: u64,
    ) -> Result<&DragSession, DndError> {
        let Some(session) = self.active_drag.as_ref() else {
            return Err(DndError::StaleGeneration);
        };
        if session.drag_gen != drag_gen {
            return Err(DndError::StaleGeneration);
        }
        if session.current_hover != Some(caller) {
            return Err(DndError::NotHoveredTarget);
        }
        Ok(session)
    }

    /// Commits a pointer drop onto `claimed_target`, issuing a single-use grant or requiring owner
    /// confirmation when policy mandates confirmation for cross-container or executable payloads.
    pub fn commit_drop(
        &mut self,
        drag_gen: u64,
        claimed_target: DragParticipant,
        now_ms: u64,
    ) -> Result<DropOutcome, DndError> {
        if !self.policy.dnd_enabled {
            return Err(DndError::DndDisabled);
        }
        if self.lock_screen_active && self.policy.abort_on_lock_screen {
            return Err(DndError::BlockedLockScreen);
        }
        let Some(session) = self.active_drag.as_ref() else {
            return Err(DndError::StaleGeneration);
        };
        if session.drag_gen != drag_gen {
            return Err(DndError::StaleGeneration);
        }
        if session.current_hover != Some(claimed_target) {
            return Err(DndError::NotHoveredTarget);
        }
        if session.source == claimed_target {
            return Err(DndError::SelfDropRejected);
        }

        self.check_direction(session.source, claimed_target)?;

        let session = self.active_drag.take().ok_or(DndError::StaleGeneration)?;
        let cross_container = matches!(session.source, DragParticipant::Container(_))
            && matches!(claimed_target, DragParticipant::Container(_));
        let confirm_reason =
            if session.contains_executable && self.policy.require_owner_confirm_executable {
                Some(OwnerConfirmReason::ExecutablePayload)
            } else if cross_container && self.policy.require_owner_confirm_cross_container {
                Some(OwnerConfirmReason::CrossContainerBrokered)
            } else {
                None
            };

        self.prune_old_grants_if_full();
        let grant_id = self.next_grant_id;
        self.next_grant_id = self.next_grant_id.saturating_add(1);
        let grant = DropGrant {
            grant_id,
            drag_gen: session.drag_gen,
            source: session.source,
            target: claimed_target,
            items: session.items,
            total_bytes: session.total_bytes,
            brokered_via_host: matches!(session.source, DragParticipant::Container(_))
                || matches!(claimed_target, DragParticipant::Container(_)),
            owner_confirmed: confirm_reason.is_none(),
            revoked: false,
            consumed: false,
            issued_ms: now_ms,
        };
        match confirm_reason {
            Some(reason) => {
                self.grants.push((grant_id, grant));
                Ok(DropOutcome::RequireOwnerConfirm {
                    pending_grant_id: grant_id,
                    drag_gen,
                    reason,
                })
            }
            None => {
                self.grants.push((grant_id, grant.clone()));
                Ok(DropOutcome::Granted(grant))
            }
        }
    }

    /// Resolves a pending `RequireOwnerConfirm` drop grant as approved or rejected by the desktop owner.
    pub fn confirm_pending_drop(
        &mut self,
        grant_id: u64,
        approved: bool,
    ) -> Result<DropGrant, DndError> {
        if self.lock_screen_active && self.policy.abort_on_lock_screen {
            return Err(DndError::BlockedLockScreen);
        }
        let grant = self.grant_mut(grant_id).ok_or(DndError::UnknownGrant)?;
        if grant.revoked {
            return Err(DndError::GrantRevoked);
        }
        if grant.consumed {
            return Err(DndError::GrantAlreadyConsumed);
        }
        if approved {
            grant.owner_confirmed = true;
            Ok(grant.clone())
        } else {
            grant.revoked = true;
            Err(DndError::GrantRevoked)
        }
    }

    /// Consumes a single-use [`DropGrant`], verifying exact target ownership, generation, and approval.
    pub fn consume_drop_grant(
        &mut self,
        caller: DragParticipant,
        grant_id: u64,
        expected_drag_gen: u64,
    ) -> Result<DropGrant, DndError> {
        if self.lock_screen_active && self.policy.abort_on_lock_screen {
            return Err(DndError::BlockedLockScreen);
        }
        let grant = self.grant_mut(grant_id).ok_or(DndError::UnknownGrant)?;
        if grant.drag_gen != expected_drag_gen {
            return Err(DndError::StaleGeneration);
        }
        if grant.target != caller {
            return Err(DndError::TargetMismatch);
        }
        if grant.revoked {
            return Err(DndError::GrantRevoked);
        }
        if grant.consumed {
            return Err(DndError::GrantAlreadyConsumed);
        }
        if !grant.owner_confirmed {
            return Err(DndError::OwnerConfirmationRequired);
        }
        grant.consumed = true;
        Ok(grant.clone())
    }

    /// Cancels an active drag session matching `drag_gen` and revokes any unconsumed grants from it.
    pub fn cancel_drag(&mut self, drag_gen: u64) -> usize {
        let mut revoked = 0usize;
        if self
            .active_drag
            .as_ref()
            .is_some_and(|s| s.drag_gen == drag_gen)
        {
            self.active_drag = None;
            revoked += 1;
        }
        for (_, grant) in &mut self.grants {
            if grant.drag_gen == drag_gen && !grant.revoked && !grant.consumed {
                grant.revoked = true;
                revoked += 1;
            }
        }
        revoked
    }

    /// Aborts any active drag or unconsumed grant involving a closed/exited participant.
    pub fn on_participant_closed(&mut self, participant: DragParticipant) -> usize {
        let mut count = 0usize;
        if self
            .active_drag
            .as_ref()
            .is_some_and(|s| s.source == participant || s.current_hover == Some(participant))
        {
            self.active_drag = None;
            count += 1;
        }
        for (_, grant) in &mut self.grants {
            if !grant.revoked
                && !grant.consumed
                && (grant.source == participant || grant.target == participant)
            {
                grant.revoked = true;
                count += 1;
            }
        }
        count
    }

    /// Updates lock-screen state; when engaged with `abort_on_lock_screen`, aborts active drags and
    /// revokes all unconsumed drop grants immediately.
    pub fn on_lock_screen(&mut self, active: bool) -> usize {
        self.lock_screen_active = active;
        if !active || !self.policy.abort_on_lock_screen {
            return 0;
        }
        let mut count = 0usize;
        if self.active_drag.take().is_some() {
            count += 1;
        }
        for (_, grant) in &mut self.grants {
            if !grant.revoked && !grant.consumed {
                grant.revoked = true;
                count += 1;
            }
        }
        count
    }

    /// Returns the currently active [`DragSession`], if one is in flight.
    pub fn active_drag(&self) -> Option<&DragSession> {
        self.active_drag.as_ref()
    }

    /// Encodes global DND rules and per-container overrides directly into reusable `out` in
    /// CRC32-signed `CRNDRG01` format with zero heap allocations in steady state.
    pub fn encode_policy_into(&self, out: &mut String) {
        let want = 96 + self.container_policies.len().saturating_mul(32);
        if out.capacity() < out.len().saturating_add(want) {
            out.reserve(want);
        }
        out.push_str(POLICY_MAGIC);
        out.push_str("\ncrc32=");
        let crc_off = out.len();
        out.push_str("00000000\n");
        let body_start = out.len();

        let mut policy_line = [0u8; 128];
        let policy_len = format_policy_line(&self.policy, &mut policy_line);
        if let Ok(s) = core::str::from_utf8(&policy_line[..policy_len]) {
            out.push_str(s);
        }

        let mut container_line = [0u8; 64];
        for &(cid, mode) in &self.container_policies {
            let line_len = format_container_line(cid, mode, &mut container_line);
            if let Ok(s) = core::str::from_utf8(&container_line[..line_len]) {
                out.push_str(s);
            }
        }

        let crc = crc32_ieee_update(0, &out.as_bytes()[body_start..]);
        let mut raw = core::mem::take(out).into_bytes();
        const HEX: &[u8; 16] = b"0123456789abcdef";
        for i in 0..8 {
            raw[crc_off + i] = HEX[((crc >> ((7 - i) * 4)) & 0x0F) as usize];
        }
        *out = String::from_utf8(raw).expect("ASCII header CRC patch preserves UTF-8");
    }

    /// Encodes global DND rules and per-container overrides into CRC32-signed `CRNDRG01` format.
    pub fn encode_policy(&self) -> String {
        let cap = 96 + self.container_policies.len() * 32;
        let mut out = String::with_capacity(cap);
        self.encode_policy_into(&mut out);
        out
    }

    /// Applies a validated [`PersistedDndPolicy`] onto `self`.
    pub fn apply_persisted_policy(
        &mut self,
        persisted: &PersistedDndPolicy,
    ) -> Result<(), DndError> {
        persisted.global.validate()?;
        if persisted.container_policies.len() > MAX_CONTAINER_DND_POLICIES {
            return Err(DndError::TooManyContainerPolicies);
        }
        self.policy = persisted.global;
        self.container_policies.clear();
        for &(cid, mode) in &persisted.container_policies {
            self.set_container_policy(cid, mode)?;
        }
        Ok(())
    }

    fn check_direction(
        &self,
        source: DragParticipant,
        target: DragParticipant,
    ) -> Result<(), DndError> {
        match (source, target) {
            (DragParticipant::Container(s), DragParticipant::Container(t)) => {
                if !self.container_policy(s).allows_cross_container()
                    || !self.container_policy(t).allows_cross_container()
                {
                    return Err(DndError::DirectionNotPermitted);
                }
                Ok(())
            }
            (DragParticipant::Container(s), _) => {
                if !self.container_policy(s).allows_outbound() {
                    return Err(DndError::DirectionNotPermitted);
                }
                Ok(())
            }
            (_, DragParticipant::Container(t)) => {
                if !self.container_policy(t).allows_inbound_from_host() {
                    return Err(DndError::DirectionNotPermitted);
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn prune_old_grants_if_full(&mut self) {
        if self.grants.len() < MAX_RETAINED_GRANTS {
            return;
        }
        self.grants.retain(|(_, g)| !(g.consumed || g.revoked));
        if self.grants.len() >= MAX_RETAINED_GRANTS {
            let excess = self.grants.len() + 1 - MAX_RETAINED_GRANTS;
            self.grants.drain(..excess);
        }
    }
}

#[inline]
const fn swar_has_zero_ascii_u64(x: u64) -> u64 {
    // Valid when every byte of `x` < 0x80: carry-free and borrow-free per lane.
    !((x.wrapping_add(0x7F7F_7F7F_7F7F_7F7F)) | x) & 0x8080_8080_8080_8080
}

/// Validates a dropped filename without allocating, returning the clean borrowed slice.
pub fn sanitize_drop_filename_ref(raw: &str) -> Result<&str, DndError> {
    if raw.is_empty() || raw.len() > MAX_FILENAME_BYTES {
        return Err(DndError::UnsafeFilename("empty or oversized filename"));
    }
    if raw.trim() != raw {
        return Err(DndError::UnsafeFilename(
            "leading or trailing whitespace rejected",
        ));
    }
    if raw == "." {
        return Err(DndError::UnsafeFilename("path traversal '..' rejected"));
    }
    let bytes = raw.as_bytes();
    let (chunks, tail) = bytes.as_chunks::<8>();
    let mut prev_dot = false;
    let mut any_bad = false;
    for &c in chunks {
        let w = u64::from_le_bytes(c);
        // Reject non-ASCII (>=0x80), DEL (0x7F via +0x01 bit 7), ctrl (<0x20 via !(w+0x60) bit 7),
        // '/' (0x2F), and '\\' (0x5C) in one carry-free 8-byte SWAR pass.
        let non_ascii = w & 0x8080_8080_8080_8080;
        if non_ascii != 0 {
            any_bad = true;
            break;
        }
        let ctrl_or_del = (!w.wrapping_add(0x6060_6060_6060_6060)
            | w.wrapping_add(0x0101_0101_0101_0101))
            & 0x8080_8080_8080_8080;
        let seps = swar_has_zero_ascii_u64(w ^ 0x2F2F_2F2F_2F2F_2F2F)
            | swar_has_zero_ascii_u64(w ^ 0x5C5C_5C5C_5C5C_5C5C);
        if (ctrl_or_del | seps) != 0 {
            any_bad = true;
            break;
        }
        let dots = swar_has_zero_ascii_u64(w ^ 0x2E2E_2E2E_2E2E_2E2E);
        if dots != 0 {
            if (dots & (dots >> 8)) != 0 || (prev_dot && (dots as u8) != 0) {
                return Err(DndError::UnsafeFilename("path traversal '..' rejected"));
            }
            prev_dot = (dots >> 56) != 0;
        } else {
            prev_dot = false;
        }
    }
    if !any_bad {
        for &b in tail {
            if b == b'.' && prev_dot {
                return Err(DndError::UnsafeFilename("path traversal '..' rejected"));
            }
            if !(0x20..0x7F).contains(&b) || b == b'/' || b == b'\\' {
                any_bad = true;
                break;
            }
            prev_dot = b == b'.';
        }
    }
    if !any_bad {
        return Ok(raw);
    }

    // Slow path preserves exact error classification priority when any fault or UTF-8 byte is present.
    let mut prev = 0u8;
    let mut has_sep = false;
    let mut has_ctrl = false;
    let mut all_ascii = true;
    for &b in bytes {
        if b == b'.' && prev == b'.' {
            return Err(DndError::UnsafeFilename("path traversal '..' rejected"));
        }
        has_sep |= b == b'/' || b == b'\\';
        has_ctrl |= b < 0x20 || b == 0x7F;
        all_ascii &= b < 0x80;
        prev = b;
    }
    if has_sep {
        return Err(DndError::UnsafeFilename("path separator rejected"));
    }
    if has_ctrl {
        return Err(DndError::UnsafeFilename(
            "control or bidirectional override character rejected",
        ));
    }
    if !all_ascii {
        for ch in raw.chars() {
            if ch.is_control()
                || matches!(
                    ch,
                    '\u{061C}'
                        | '\u{200E}'
                        | '\u{200F}'
                        | '\u{202A}'..='\u{202E}'
                        | '\u{2066}'..='\u{2069}'
                        | '\u{FEFF}'
                )
            {
                return Err(DndError::UnsafeFilename(
                    "control or bidirectional override character rejected",
                ));
            }
        }
    }
    Ok(raw)
}

/// Strictly validates a dropped filename against traversal, separators, NUL/control, whitespace
/// traps, and Unicode bidirectional override characters (such as `U+202E` RLO spoofing).
pub fn sanitize_drop_filename(raw: &str) -> Result<String, DndError> {
    sanitize_drop_filename_ref(raw).map(String::from)
}

#[derive(Clone, Copy)]
enum ExecutableMagic {
    Elf,
    PeMz,
    Shebang,
    MachO,
}

impl ExecutableMagic {
    const fn label(self) -> &'static str {
        match self {
            Self::Elf => "ELF",
            Self::PeMz => "PE/MZ",
            Self::Shebang => "shebang",
            Self::MachO => "Mach-O",
        }
    }
}

fn detect_executable_magic(bytes: &[u8]) -> Option<ExecutableMagic> {
    if bytes.starts_with(b"\x7FELF") {
        return Some(ExecutableMagic::Elf);
    }
    if bytes.starts_with(b"MZ") {
        return Some(ExecutableMagic::PeMz);
    }
    if bytes.starts_with(b"#!") {
        return Some(ExecutableMagic::Shebang);
    }
    if bytes.len() >= 4 {
        let head: [u8; 4] = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if matches!(
            u32::from_be_bytes(head),
            0xFEED_FACE | 0xFEED_FACF | 0xCEFA_EDFE | 0xCFFA_EDFE | 0xCAFE_BABE
        ) {
            return Some(ExecutableMagic::MachO);
        }
    }
    None
}

fn is_declared_executable_mime_bytes(mime: &[u8]) -> bool {
    matches!(
        mime,
        b"application/x-executable"
            | b"application/x-elf"
            | b"application/x-sharedlib"
            | b"application/x-msdownload"
            | b"application/vnd.microsoft.portable-executable"
            | b"application/x-dosexec"
            | b"application/x-sh"
            | b"application/x-shellscript"
            | b"text/x-shellscript"
            | b"application/x-mach-binary"
    )
}

fn verify_payload_header_stack(
    declared_mime: &str,
    header_bytes: &[u8],
    declared_size_bytes: u64,
    mime_buf: &mut [u8; MAX_MIME_BYTES],
) -> Result<(usize, bool), DndError> {
    let trimmed = declared_mime.trim();
    if trimmed != declared_mime || trimmed.is_empty() || trimmed.len() > MAX_MIME_BYTES {
        return Err(DndError::InvalidMimeType(
            "empty, padded, or oversized MIME",
        ));
    }
    let raw = trimmed.as_bytes();
    let mut slash_pos = None;
    for (idx, &b) in raw.iter().enumerate() {
        let lo = b.to_ascii_lowercase();
        if lo == b'/' {
            if slash_pos.is_some() {
                return Err(DndError::InvalidMimeType("invalid MIME characters"));
            }
            slash_pos = Some(idx);
        } else if !matches!(lo, b'a'..=b'z' | b'0'..=b'9' | b'.' | b'+' | b'_' | b'-') {
            return Err(DndError::InvalidMimeType("invalid MIME characters"));
        }
        mime_buf[idx] = lo;
    }
    let Some(slash) = slash_pos else {
        return Err(DndError::InvalidMimeType("MIME must have type/subtype"));
    };
    if slash == 0 || slash + 1 >= raw.len() {
        return Err(DndError::InvalidMimeType("invalid MIME characters"));
    }
    let normalized_bytes = &mime_buf[..raw.len()];

    let header_len_u64 = u64::try_from(header_bytes.len())
        .map_err(|_| DndError::MimeMagicMismatch("header length overflow"))?;
    if header_len_u64 > declared_size_bytes {
        return Err(DndError::MimeMagicMismatch(
            "header prefix exceeds declared byte length",
        ));
    }
    if declared_size_bytes > 0 && header_bytes.is_empty() {
        return Err(DndError::MimeMagicMismatch(
            "non-empty payload missing leading magic bytes",
        ));
    }

    let declared_exec = is_declared_executable_mime_bytes(normalized_bytes);
    if !declared_exec && let Some(exec_magic) = detect_executable_magic(header_bytes) {
        return Err(DndError::DisguisedExecutablePayload(exec_magic.label()));
    }

    match normalized_bytes {
        b"image/png" => {
            if !header_bytes.starts_with(PNG_MAGIC) {
                return Err(DndError::MimeMagicMismatch("missing PNG magic header"));
            }
        }
        b"image/jpeg" => {
            if !header_bytes.starts_with(JPEG_MAGIC) {
                return Err(DndError::MimeMagicMismatch("missing JPEG magic header"));
            }
        }
        b"application/pdf" => {
            if !header_bytes.starts_with(PDF_MAGIC) {
                return Err(DndError::MimeMagicMismatch("missing %PDF- magic header"));
            }
        }
        b"text/plain" => {
            if header_bytes.contains(&0) {
                return Err(DndError::MimeMagicMismatch("text/plain contains NUL byte"));
            }
            if core::str::from_utf8(header_bytes).is_err() {
                return Err(DndError::MimeMagicMismatch("text/plain invalid UTF-8"));
            }
        }
        _ => {}
    }

    let is_executable = declared_exec || detect_executable_magic(header_bytes).is_some();
    Ok((raw.len(), is_executable))
}

/// Validates `header_bytes` and `declared_mime` with zero heap allocations, returning `true`
/// when the payload is an authorized executable type.
pub fn verify_payload_header_check(
    declared_mime: &str,
    header_bytes: &[u8],
    declared_size_bytes: u64,
) -> Result<bool, DndError> {
    let mut buf = [0u8; MAX_MIME_BYTES];
    let (_, is_executable) =
        verify_payload_header_stack(declared_mime, header_bytes, declared_size_bytes, &mut buf)?;
    Ok(is_executable)
}

/// Validates `header_bytes` and writes the normalized lowercase MIME type into `normalized_mime_out`
/// with zero heap allocations in steady state.
pub fn verify_payload_header_into(
    declared_mime: &str,
    header_bytes: &[u8],
    declared_size_bytes: u64,
    normalized_mime_out: &mut String,
) -> Result<bool, DndError> {
    let mut buf = [0u8; MAX_MIME_BYTES];
    let (len, is_executable) =
        verify_payload_header_stack(declared_mime, header_bytes, declared_size_bytes, &mut buf)?;
    normalized_mime_out.clear();
    if let Ok(s) = core::str::from_utf8(&buf[..len]) {
        normalized_mime_out.push_str(s);
    }
    Ok(is_executable)
}

/// Verifies `header_bytes` against `declared_mime`, unconditionally blocking executable binaries
/// disguised as documents, images, text, or media.
pub fn verify_payload_header(
    declared_mime: &str,
    header_bytes: &[u8],
    declared_size_bytes: u64,
) -> Result<PayloadHeaderVerdict, DndError> {
    let mut normalized_mime = String::with_capacity(declared_mime.len());
    let is_executable = verify_payload_header_into(
        declared_mime,
        header_bytes,
        declared_size_bytes,
        &mut normalized_mime,
    )?;
    Ok(PayloadHeaderVerdict {
        normalized_mime,
        is_executable,
    })
}

/// Decodes and validates a CRC32-authenticated `CRNDRG01` policy document directly into `out`,
/// reusing its container policy vector with zero heap allocations in steady state.
pub fn decode_policy_into(raw: &str, out: &mut PersistedDndPolicy) -> Result<(), DndError> {
    let mut lines = raw.lines();
    let Some(magic) = lines.next() else {
        return Err(DndError::CorruptLedger("empty CRNDRG01 ledger"));
    };
    if magic != POLICY_MAGIC {
        return Err(DndError::CorruptLedger("bad CRNDRG01 magic"));
    }
    let Some(crc_line) = lines.next() else {
        return Err(DndError::CorruptLedger("missing crc32 header"));
    };
    let Some(crc_hex) = crc_line.strip_prefix("crc32=") else {
        return Err(DndError::CorruptLedger("malformed crc32 header"));
    };
    let expected_crc = u32::from_str_radix(crc_hex, 16)
        .map_err(|_| DndError::CorruptLedger("invalid crc32 hex"))?;
    let body_start = raw
        .find('\n')
        .and_then(|i| raw[i + 1..].find('\n').map(|j| i + 1 + j + 1))
        .unwrap_or(raw.len());
    if crc32_ieee_update(0, &raw.as_bytes()[body_start..]) != expected_crc {
        return Err(DndError::CorruptLedger("CRC32 checksum mismatch"));
    }

    let Some(policy_line) = lines.next() else {
        return Err(DndError::CorruptLedger("missing POLICY line"));
    };
    let mut ps = policy_line.split(' ');
    if ps.next() != Some("POLICY") {
        return Err(DndError::CorruptLedger("invalid POLICY arity"));
    }
    let f1 = ps
        .next()
        .ok_or(DndError::CorruptLedger("invalid POLICY arity"))?;
    let f2 = ps
        .next()
        .ok_or(DndError::CorruptLedger("invalid POLICY arity"))?;
    let f3 = ps
        .next()
        .ok_or(DndError::CorruptLedger("invalid POLICY arity"))?;
    let f4 = ps
        .next()
        .ok_or(DndError::CorruptLedger("invalid POLICY arity"))?;
    let f5 = ps
        .next()
        .ok_or(DndError::CorruptLedger("invalid POLICY arity"))?;
    let f6 = ps
        .next()
        .ok_or(DndError::CorruptLedger("invalid POLICY arity"))?;
    let f7 = ps
        .next()
        .ok_or(DndError::CorruptLedger("invalid POLICY arity"))?;
    if ps.next().is_some() {
        return Err(DndError::CorruptLedger("invalid POLICY arity"));
    }
    let global = DndGlobalPolicy {
        dnd_enabled: parse_bool_bit(f1)?,
        abort_on_lock_screen: parse_bool_bit(f2)?,
        require_owner_confirm_cross_container: parse_bool_bit(f3)?,
        require_owner_confirm_executable: parse_bool_bit(f4)?,
        max_files_per_drop: f5
            .parse::<usize>()
            .map_err(|_| DndError::CorruptLedger("invalid max_files_per_drop"))?,
        max_single_file_bytes: f6
            .parse::<u64>()
            .map_err(|_| DndError::CorruptLedger("invalid max_single_file_bytes"))?,
        max_total_drop_bytes: f7
            .parse::<u64>()
            .map_err(|_| DndError::CorruptLedger("invalid max_total_drop_bytes"))?,
    };
    global.validate()?;

    out.global = global;
    out.container_policies.clear();
    let mut seen_cids = [0u64; 512];
    const HASH_MASK: usize = 511;

    for line in lines {
        if line.is_empty() {
            continue;
        }
        let mut fs = line.split(' ');
        if fs.next() != Some("CONTAINER") {
            out.container_policies.clear();
            return Err(DndError::CorruptLedger("invalid CONTAINER record"));
        }
        let Some(cid_s) = fs.next() else {
            out.container_policies.clear();
            return Err(DndError::CorruptLedger("invalid CONTAINER record"));
        };
        let Some(mode_s) = fs.next() else {
            out.container_policies.clear();
            return Err(DndError::CorruptLedger("invalid CONTAINER record"));
        };
        if fs.next().is_some() {
            out.container_policies.clear();
            return Err(DndError::CorruptLedger("invalid CONTAINER record"));
        }
        if out.container_policies.len() >= MAX_CONTAINER_DND_POLICIES {
            out.container_policies.clear();
            return Err(DndError::TooManyContainerPolicies);
        }
        let Ok(cid) = cid_s.parse::<u32>() else {
            out.container_policies.clear();
            return Err(DndError::CorruptLedger("invalid container id"));
        };
        let key = u64::from(cid) + 1;
        let mut pos = ((key.wrapping_mul(0x9E37_79B1)) >> 16) as usize & HASH_MASK;
        while seen_cids[pos] != 0 {
            if seen_cids[pos] == key {
                out.container_policies.clear();
                return Err(DndError::CorruptLedger("duplicate CONTAINER record"));
            }
            pos = (pos + 1) & HASH_MASK;
        }
        seen_cids[pos] = key;

        let Some(mode) = DndDirectionPolicy::parse(mode_s) else {
            out.container_policies.clear();
            return Err(DndError::CorruptLedger(
                "unknown container direction policy",
            ));
        };
        out.container_policies.push((cid, mode));
    }

    Ok(())
}

/// Decodes and validates a CRC32-authenticated `CRNDRG01` policy document.
pub fn decode_policy(raw: &str) -> Result<PersistedDndPolicy, DndError> {
    let mut out = PersistedDndPolicy::default();
    decode_policy_into(raw, &mut out)?;
    Ok(out)
}

/// Decodes a `CRNDRG01` store or falls back strictly fail-closed on corruption.
pub fn decode_or_default(raw: &str) -> DndRecoveryOutcome {
    match decode_policy(raw) {
        Ok(ok) => DndRecoveryOutcome::Recovered(ok),
        Err(err) => DndRecoveryOutcome::ResetFailClosed {
            reason: err.to_reason_string(),
            fallback: PersistedDndPolicy {
                global: DndGlobalPolicy::fail_closed(),
                container_policies: Vec::new(),
            },
        },
    }
}

/// Executes a pure-safe offline self-test exercising hover gating, single-use grants, disguised
/// executable blocking, bidi-filename blocking, lock-screen revocation, and `CRNDRG01` round-trip.
pub fn run_selftest() -> Result<DndSelftestSummary, DndError> {
    let mut broker = DndBroker::default();
    broker.set_container_policy(1, DndDirectionPolicy::HostBidirectional)?;
    broker.set_container_policy(2, DndDirectionPolicy::BrokeredAll)?;
    broker.set_container_policy(3, DndDirectionPolicy::BrokeredAll)?;

    // Reject disguised ELF claiming image/png and Bidi RLO filename.
    if !matches!(
        verify_payload_header("image/png", b"\x7FELF\x02\x01\x01\x00", 512),
        Err(DndError::DisguisedExecutablePayload("ELF"))
    ) {
        return Err(DndError::MimeMagicMismatch("selftest ELF disguise failed"));
    }
    if !matches!(
        sanitize_drop_filename("photo_\u{202E}gnp.exe"),
        Err(DndError::UnsafeFilename(_))
    ) {
        return Err(DndError::UnsafeFilename("selftest bidi check failed"));
    }

    // Valid PNG drag from HostFileManager -> Container(1) via exact hover + single-use consume.
    let drag_gen = broker.start_drag(
        DragParticipant::HostFileManager,
        &[DndItemInput {
            filename: "diagram.png",
            declared_mime: "image/png",
            header_bytes: b"\x89PNG\r\n\x1A\nIHDR",
            declared_size_bytes: 2048,
        }],
        100,
    )?;
    broker.update_hover_target(drag_gen, Some(DragParticipant::Container(1)))?;
    if broker.inspect_hovered_drag(DragParticipant::Container(2), drag_gen)
        != Err(DndError::NotHoveredTarget)
    {
        return Err(DndError::NotHoveredTarget);
    }
    let DropOutcome::Granted(grant) =
        broker.commit_drop(drag_gen, DragParticipant::Container(1), 110)?
    else {
        return Err(DndError::OwnerConfirmationRequired);
    };
    let _consumed =
        broker.consume_drop_grant(DragParticipant::Container(1), grant.grant_id, drag_gen)?;
    if broker.consume_drop_grant(DragParticipant::Container(1), grant.grant_id, drag_gen)
        != Err(DndError::GrantAlreadyConsumed)
    {
        return Err(DndError::GrantAlreadyConsumed);
    }

    // Cross-container drag requires owner confirmation and is revoked on lock screen.
    let g2 = broker.start_drag(
        DragParticipant::Container(2),
        &[DndItemInput {
            filename: "report.pdf",
            declared_mime: "application/pdf",
            header_bytes: b"%PDF-1.7\n",
            declared_size_bytes: 4096,
        }],
        200,
    )?;
    broker.update_hover_target(g2, Some(DragParticipant::Container(3)))?;
    let DropOutcome::RequireOwnerConfirm {
        pending_grant_id, ..
    } = broker.commit_drop(g2, DragParticipant::Container(3), 210)?
    else {
        return Err(DndError::OwnerConfirmationRequired);
    };
    let revoked = broker.on_lock_screen(true);
    if revoked != 1
        || broker.consume_drop_grant(DragParticipant::Container(3), pending_grant_id, g2)
            != Err(DndError::BlockedLockScreen)
    {
        return Err(DndError::BlockedLockScreen);
    }
    broker.on_lock_screen(false);

    let encoded = broker.encode_policy();
    let decoded = decode_policy(&encoded)?;
    if decoded.container_policies.len() != 3 {
        return Err(DndError::CorruptLedger("selftest decode count mismatch"));
    }

    Ok(DndSelftestSummary {
        successful_drops: 1,
        blocked_sniff_and_replays: 2,
        blocked_disguised_payloads: 1,
        blocked_unsafe_filenames: 1,
        revocations: 1,
        ledger_checks: 1,
    })
}

fn push_bytes(buf: &mut [u8], pos: &mut usize, src: &[u8]) {
    let end = *pos + src.len();
    buf[*pos..end].copy_from_slice(src);
    *pos = end;
}

fn push_u64_buf(buf: &mut [u8], pos: &mut usize, mut n: u64) {
    let mut tmp = [0u8; 20];
    let mut p = tmp.len();
    loop {
        p -= 1;
        tmp[p] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    push_bytes(buf, pos, &tmp[p..]);
}

fn format_policy_line(p: &DndGlobalPolicy, buf: &mut [u8; 128]) -> usize {
    let mut pos = 0usize;
    push_bytes(buf, &mut pos, b"POLICY ");
    push_bytes(buf, &mut pos, if p.dnd_enabled { b"1 " } else { b"0 " });
    push_bytes(
        buf,
        &mut pos,
        if p.abort_on_lock_screen { b"1 " } else { b"0 " },
    );
    push_bytes(
        buf,
        &mut pos,
        if p.require_owner_confirm_cross_container {
            b"1 "
        } else {
            b"0 "
        },
    );
    push_bytes(
        buf,
        &mut pos,
        if p.require_owner_confirm_executable {
            b"1 "
        } else {
            b"0 "
        },
    );
    push_u64_buf(buf, &mut pos, p.max_files_per_drop as u64);
    push_bytes(buf, &mut pos, b" ");
    push_u64_buf(buf, &mut pos, p.max_single_file_bytes);
    push_bytes(buf, &mut pos, b" ");
    push_u64_buf(buf, &mut pos, p.max_total_drop_bytes);
    push_bytes(buf, &mut pos, b"\n");
    pos
}

fn format_container_line(cid: u32, mode: DndDirectionPolicy, buf: &mut [u8; 64]) -> usize {
    let mut pos = 0usize;
    push_bytes(buf, &mut pos, b"CONTAINER ");
    push_u64_buf(buf, &mut pos, u64::from(cid));
    push_bytes(buf, &mut pos, b" ");
    push_bytes(buf, &mut pos, mode.as_str().as_bytes());
    push_bytes(buf, &mut pos, b"\n");
    pos
}

fn parse_bool_bit(raw: &str) -> Result<bool, DndError> {
    match raw {
        "1" => Ok(true),
        "0" => Ok(false),
        _ => Err(DndError::CorruptLedger("expected bit 0 or 1")),
    }
}
