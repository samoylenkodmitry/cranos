//! App-agnostic container filesystem visibility, bind-mount, and scoped file-portal policy.
//!
//! Enforces default-deny host filesystem isolation for containers with:
//! - explicit per-container [`BindMountRule`] declarations (`Hidden`, `ReadOnly`, `ReadWrite`)
//!   that allow subpath narrowing and reject overlapping or privilege-escalating mounts,
//! - scoped [`PortalGrant`] entries (`/run/cranos/portals/<grant_id>/<basename>`) bound to a
//!   `(container_id, volume, canonical_host_path, scope, access, lifetime)`,
//! - fail-closed path canonicalization rejecting traversal, root escape, NUL bytes, backslashes,
//!   prefix collisions, reserved portal-root shadowing, and symlink escapes outside the granted root,
//! - monotonic non-reused portal IDs, bounded audit receipts, and deterministic persistence codecs.

#![forbid(unsafe_code)]

use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::String;
use alloc::vec::Vec;
use core::borrow::Borrow;
use core::fmt;

use crate::openai_sse::push_u64_dec;

/// Maximum UTF-8 byte length permitted for any host or guest mount path.
pub const MAX_MOUNT_PATH_BYTES: usize = 512;
/// Maximum UTF-8 byte length permitted for container or shared-group identifiers.
pub const MAX_ID_BYTES: usize = 64;
/// Maximum UTF-8 byte length permitted for host volume identifiers.
pub const MAX_VOLUME_ID_BYTES: usize = 32;
/// Maximum static bind-mount rules allowed on a single container specification.
pub const MAX_MOUNTS_PER_CONTAINER: usize = 64;
/// Maximum portal grant entries retained in broker memory before pruning inactive records.
pub const MAX_PORTALS: usize = 256;
/// Maximum structured authorization audit entries retained in broker memory.
pub const MAX_AUDIT_ENTRIES: usize = 512;
/// Reserved guest VFS namespace prefix under which dynamic portal grants are materialized.
pub const PORTAL_GUEST_ROOT: &str = "/run/cranos/portals";

const POLICY_HEADER: &str = "CRANOS-MOUNT-POLICY v1";
const RESERVED_MOUNT_PREFIXES: [&str; 3] = ["/run", "/run/cranos", PORTAL_GUEST_ROOT];

/// Failure reason returned by fail-closed mount policy validation and path authorization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MountPolicyError {
    /// Container identifier was empty, oversized, or contained invalid characters.
    InvalidContainerId,
    /// Volume identifier was empty, oversized, or contained invalid characters.
    InvalidVolumeId,
    /// Shared group identifier was empty, oversized, or contained invalid characters.
    InvalidSharedGroup,
    /// Portal identifier was zero or non-canonical.
    InvalidPortalId,
    /// Path failed strict syntactic validation (empty, relative, NUL, backslash, control char).
    InvalidPath(&'static str),
    /// Path attempted directory traversal outside `/` or through a hidden component.
    PathTraversal,
    /// Bind-mount rule targeted `/` or the reserved portal mount namespace.
    ReservedGuestPath,
    /// Bind-mount rule conflicted with an existing guest mount without strict narrowing.
    OverlappingMount,
    /// Container exceeded [`MAX_MOUNTS_PER_CONTAINER`].
    TooManyMounts,
    /// Active unrevoked portal grants reached [`MAX_PORTALS`].
    TooManyPortals,
    /// Target container is not registered in the broker.
    UnknownContainer,
    /// Guest path did not match any visible mount or matched an explicit [`MountAccess::Hidden`] mask.
    NotMountedOrHidden,
    /// Matched mount or portal access mode does not permit the requested operation.
    AccessDenied {
        /// Operation requested by the container.
        required: AccessOp,
        /// Effective access level granted to that path.
        actual: MountAccess,
    },
    /// Resolved symlink target left the granted bind/portal root or hit a stricter hidden mask.
    SymlinkEscape,
    /// Portal grant ID does not exist.
    UnknownPortal,
    /// Portal grant belongs to a different container than the caller.
    PortalContainerMismatch,
    /// Portal grant has been explicitly revoked or invalidated on container exit.
    PortalRevoked,
    /// Portal TTL expired or query clock preceded portal creation.
    PortalExpired,
    /// Guest path did not satisfy the portal's scope (`SingleFile` vs `DirectoryTree`) or root ops.
    OutsidePortalScope,
    /// Portal grant configuration violated policy invariants (for example `Hidden` or `TtlMs(0)`).
    InvalidPortalConfig(&'static str),
    /// Persisted policy payload failed strict schema or semantic validation.
    MalformedPolicy(&'static str),
}

impl fmt::Display for MountPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidContainerId => write!(f, "invalid container id"),
            Self::InvalidVolumeId => write!(f, "invalid volume id"),
            Self::InvalidSharedGroup => write!(f, "invalid shared group"),
            Self::InvalidPortalId => write!(f, "invalid portal id"),
            Self::InvalidPath(reason) => write!(f, "invalid path: {reason}"),
            Self::PathTraversal => write!(f, "path traversal outside root"),
            Self::ReservedGuestPath => write!(f, "reserved guest mount path"),
            Self::OverlappingMount => write!(f, "overlapping or widening bind mount"),
            Self::TooManyMounts => write!(f, "too many mounts on container"),
            Self::TooManyPortals => write!(f, "too many active portals"),
            Self::UnknownContainer => write!(f, "unknown container"),
            Self::NotMountedOrHidden => write!(f, "path not mounted or hidden"),
            Self::AccessDenied { required, actual } => {
                write!(
                    f,
                    "access denied: {} requires write/higher, effective is {}",
                    required.as_str(),
                    actual.as_str()
                )
            }
            Self::SymlinkEscape => write!(f, "symlink target escapes granted root"),
            Self::UnknownPortal => write!(f, "unknown portal grant"),
            Self::PortalContainerMismatch => write!(f, "portal belongs to another container"),
            Self::PortalRevoked => write!(f, "portal grant revoked"),
            Self::PortalExpired => write!(f, "portal grant expired"),
            Self::OutsidePortalScope => write!(f, "guest path outside portal scope"),
            Self::InvalidPortalConfig(reason) => write!(f, "invalid portal config: {reason}"),
            Self::MalformedPolicy(reason) => write!(f, "malformed mount policy: {reason}"),
        }
    }
}

impl core::error::Error for MountPolicyError {}

fn is_valid_safe_token(raw: &str, max_len: usize) -> bool {
    if raw.is_empty() || raw.len() > max_len || raw.starts_with('.') || raw.contains("..") {
        return false;
    }
    raw.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Validated container identifier (`1..=64` ASCII `[A-Za-z0-9._-]`, no path separators).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContainerId(String);

impl ContainerId {
    /// Validates and constructs a [`ContainerId`].
    pub fn new(raw: &str) -> Result<Self, MountPolicyError> {
        if !is_valid_safe_token(raw, MAX_ID_BYTES) {
            return Err(MountPolicyError::InvalidContainerId);
        }
        Ok(Self(String::from(raw)))
    }

    /// Returns the identifier string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Borrow<str> for ContainerId {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ContainerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Validated host storage volume identifier (`1..=32` ASCII `[A-Za-z0-9._-]`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VolumeId(String);

impl VolumeId {
    /// Validates and constructs a [`VolumeId`].
    pub fn new(raw: &str) -> Result<Self, MountPolicyError> {
        if !is_valid_safe_token(raw, MAX_VOLUME_ID_BYTES) {
            return Err(MountPolicyError::InvalidVolumeId);
        }
        Ok(Self(String::from(raw)))
    }

    /// Returns the volume identifier string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Borrow<str> for VolumeId {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for VolumeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Monotonic non-zero identifier for an issued file or directory portal grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PortalGrantId(u64);

impl PortalGrantId {
    /// Validates and wraps a raw non-zero portal ID.
    pub const fn new(raw: u64) -> Result<Self, MountPolicyError> {
        if raw == 0 {
            return Err(MountPolicyError::InvalidPortalId);
        }
        Ok(Self(raw))
    }

    /// Returns the underlying integer identifier.
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

impl fmt::Display for PortalGrantId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Visibility and mutability mode for a host bind mount or portal grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MountAccess {
    /// Explicitly concealed even when an enclosing parent mount is visible.
    Hidden,
    /// Read and directory-list access only; mutating operations are denied.
    ReadOnly,
    /// Full read, list, write, create, and delete access within the scoped subtree.
    ReadWrite,
}

impl MountAccess {
    /// Returns the canonical lowercase string label (`hidden`, `ro`, `rw`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hidden => "hidden",
            Self::ReadOnly => "ro",
            Self::ReadWrite => "rw",
        }
    }

    /// Parses an access mode label (`hidden`, `ro`/`read_only`, `rw`/`read_write`).
    pub fn parse(raw: &str) -> Result<Self, MountPolicyError> {
        match raw {
            "hidden" => Ok(Self::Hidden),
            "ro" | "read_only" | "readonly" => Ok(Self::ReadOnly),
            "rw" | "read_write" | "readwrite" => Ok(Self::ReadWrite),
            _ => Err(MountPolicyError::MalformedPolicy(
                "unknown mount access mode",
            )),
        }
    }

    /// Returns `true` when this access level authorizes `op`.
    pub const fn allows_op(self, op: AccessOp) -> bool {
        match self {
            Self::Hidden => false,
            Self::ReadOnly => matches!(op, AccessOp::Read | AccessOp::List),
            Self::ReadWrite => true,
        }
    }
}

/// Filesystem operation checked at container-to-host authorization boundaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AccessOp {
    /// Read file bytes or metadata.
    Read,
    /// Write or truncate existing file contents.
    Write,
    /// Enumerate directory entries.
    List,
    /// Create a new file, directory, or node.
    Create,
    /// Unlink a file or remove a directory.
    Delete,
}

impl AccessOp {
    /// Returns the canonical lowercase operation name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Write => "write",
            Self::List => "list",
            Self::Create => "create",
            Self::Delete => "delete",
        }
    }

    /// Parses an operation name (`read`, `write`, `list`, `create`, `delete`).
    pub fn parse(raw: &str) -> Result<Self, MountPolicyError> {
        match raw {
            "read" => Ok(Self::Read),
            "write" => Ok(Self::Write),
            "list" => Ok(Self::List),
            "create" => Ok(Self::Create),
            "delete" => Ok(Self::Delete),
            _ => Err(MountPolicyError::MalformedPolicy("unknown access op")),
        }
    }

    /// Returns `true` when the operation modifies host storage state.
    pub const fn is_mutating(self) -> bool {
        matches!(self, Self::Write | Self::Create | Self::Delete)
    }
}

/// Path scope bound to a dynamic [`PortalGrant`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PortalScope {
    /// Grants access solely to the exact canonical host file.
    SingleFile,
    /// Grants access to the canonical host directory and descendants within that tree.
    DirectoryTree,
}

impl PortalScope {
    /// Returns the canonical lowercase scope label (`single_file`, `directory_tree`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SingleFile => "single_file",
            Self::DirectoryTree => "directory_tree",
        }
    }

    /// Parses a portal scope label (`single_file` or `directory_tree`).
    pub fn parse(raw: &str) -> Result<Self, MountPolicyError> {
        match raw {
            "single_file" | "file" => Ok(Self::SingleFile),
            "directory_tree" | "dir" | "directory" => Ok(Self::DirectoryTree),
            _ => Err(MountPolicyError::MalformedPolicy("unknown portal scope")),
        }
    }
}

/// Expiry and lifecycle policy governing an issued [`PortalGrant`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PortalLifetime {
    /// Automatically revoked when [`ContainerMountBroker::on_container_exit`] runs.
    UntilContainerExit,
    /// Valid while `0 <= now_ms - created_ms < ttl_ms`.
    TtlMs(u64),
    /// Remains valid across container exits until explicitly revoked.
    Persistent,
}

impl PortalLifetime {
    /// Returns `true` when `now_ms` falls within the portal's valid time window.
    pub const fn is_active(self, created_ms: u64, now_ms: u64) -> bool {
        match self {
            Self::UntilContainerExit | Self::Persistent => now_ms >= created_ms,
            Self::TtlMs(ttl) => match now_ms.checked_sub(created_ms) {
                Some(elapsed) => elapsed < ttl,
                None => false,
            },
        }
    }
}

/// Explicit host volume bind mount exposed at a fixed guest mount path inside one container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindMountRule {
    /// Target host storage volume identifier.
    pub volume: VolumeId,
    /// Canonical host subpath on `volume` (`"/"` or `"/a/b"`).
    pub host_subpath: String,
    /// Canonical guest mountpoint inside the container namespace.
    pub guest_mount_path: String,
    /// Effective visibility/mutability mode for this mountpoint.
    pub access: MountAccess,
    /// Whether symlinks resolved within `host_subpath` (and not hitting a hidden mask) are followed.
    pub follow_symlinks_within_root: bool,
}

/// App-agnostic per-container filesystem visibility and capability policy declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContainerIsolationSpec {
    /// Unique identifier of the governed container.
    pub container_id: ContainerId,
    /// Optional explicit workspace sharing group token (informational isolation domain).
    pub shared_group: Option<String>,
    /// Whether network sockets are permitted for this container.
    pub allow_network: bool,
    /// Whether GPU passthrough/service access is permitted.
    pub allow_gpu: bool,
    /// Whether audio streams are permitted.
    pub allow_audio: bool,
    /// Whether USB device forwarding is permitted.
    pub allow_usb: bool,
    /// Whether container private home state persists across restarts.
    pub persist_home: bool,
    /// Explicit bind-mount rules visible inside this container (everything else is default-deny).
    pub mounts: Vec<BindMountRule>,
}

impl ContainerIsolationSpec {
    /// Constructs a minimal default-deny specification with all mounts and device rights disabled.
    pub fn minimal(container_id: ContainerId) -> Self {
        Self {
            container_id,
            shared_group: None,
            allow_network: false,
            allow_gpu: false,
            allow_audio: false,
            allow_usb: false,
            persist_home: false,
            mounts: Vec::new(),
        }
    }
}

/// Input parameters for issuing a scoped [`PortalGrant`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortalGrantRequest {
    /// Registered container receiving the portal grant.
    pub container_id: ContainerId,
    /// Host storage volume containing `host_path`.
    pub volume: VolumeId,
    /// Strict canonical host file or directory path on `volume`.
    pub host_path: String,
    /// Single-file or directory-tree scope.
    pub scope: PortalScope,
    /// Granted access (`ReadOnly` or `ReadWrite`; `Hidden` is rejected).
    pub access: MountAccess,
    /// Lifetime policy (`UntilContainerExit`, `TtlMs`, or `Persistent`).
    pub lifetime: PortalLifetime,
    /// Current monotonic timestamp in milliseconds used as `created_ms`.
    pub now_ms: u64,
}

/// Active or historical dynamic file/directory grant exposed under `/run/cranos/portals/<id>/...`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortalGrant {
    /// Monotonic non-reused grant identifier.
    pub grant_id: PortalGrantId,
    /// Owning container identifier (cross-container reuse is forbidden).
    pub container_id: ContainerId,
    /// Host volume owning the granted object.
    pub volume: VolumeId,
    /// Canonical host path on `volume`.
    pub canonical_host_path: String,
    /// Deterministic guest path `/run/cranos/portals/<grant_id>/<basename>`.
    pub guest_portal_path: String,
    /// Whether access stops at the exact file or covers descendants.
    pub scope: PortalScope,
    /// Access level granted to the container.
    pub access: MountAccess,
    /// Lifetime policy governing automatic expiration or container-exit revocation.
    pub lifetime: PortalLifetime,
    /// Monotonic timestamp in milliseconds when the portal was created.
    pub created_ms: u64,
    /// Whether this grant has been explicitly or lifecycle-revoked.
    pub revoked: bool,
}

/// Canonical host target resolved by [`ContainerMountBroker::authorize_guest_path`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthorizedHostTarget {
    /// Authorized container identifier.
    pub container_id: ContainerId,
    /// Target host volume identifier.
    pub volume: VolumeId,
    /// Resolved canonical host path on `volume`.
    pub host_path: String,
    /// Canonicalized guest path that was authorized.
    pub guest_path: String,
    /// Effective access granted at this target.
    pub effective_access: MountAccess,
    /// Portal grant ID if authorization used a dynamic portal instead of a static bind mount.
    pub via_portal_id: Option<PortalGrantId>,
}

/// Reusable scratch buffers for zero-allocation steady-state mount authorization checks.
#[derive(Clone, Debug, Default)]
pub struct MountPathScratch {
    guest_canon: String,
    host_path: String,
    sym_canon: String,
}

impl MountPathScratch {
    /// Creates empty scratch buffers (pre-warmed automatically on first authorization probe).
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates scratch buffers pre-sized for paths up to `path_bytes` so even the first probe avoids reallocations.
    pub fn with_capacity(path_bytes: usize) -> Self {
        Self {
            guest_canon: String::with_capacity(path_bytes),
            host_path: String::with_capacity(path_bytes),
            sym_canon: String::with_capacity(path_bytes),
        }
    }
}

/// Borrowed authorization target resolved with zero heap allocations by [`ContainerMountBroker::check_guest_path_borrowed`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuthorizedHostTargetRef<'a> {
    /// Authorized container identifier slice.
    pub container_id: &'a str,
    /// Target host volume identifier slice.
    pub volume: &'a str,
    /// Resolved canonical host path on `volume`.
    pub host_path: &'a str,
    /// Canonicalized guest path slice.
    pub guest_path: &'a str,
    /// Effective access granted at this target.
    pub effective_access: MountAccess,
    /// Portal grant ID if authorization used a dynamic portal instead of a static bind mount.
    pub via_portal_id: Option<PortalGrantId>,
}

/// Source kind of an entry returned in [`ContainerVisibilityReport::visible_mounts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisibleMountKind {
    /// Static configured [`BindMountRule`].
    BindMount,
    /// Dynamic [`PortalGrant`].
    Portal(PortalGrantId),
}

/// Single visible mountpoint or active portal exposed to a container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisibleMountSummary {
    /// Canonical guest path visible inside the container.
    pub guest_path: String,
    /// Backing host volume identifier.
    pub volume: VolumeId,
    /// Canonical host subpath on `volume`.
    pub host_subpath: String,
    /// Effective access level (`ReadOnly` or `ReadWrite`).
    pub access: MountAccess,
    /// Whether the entry originates from a bind mount or dynamic portal.
    pub kind: VisibleMountKind,
    /// Portal scope when `kind` is [`VisibleMountKind::Portal`].
    pub scope: Option<PortalScope>,
    /// Whether symlinks resolved within `host_subpath` are permitted.
    pub follow_symlinks_within_root: bool,
}

/// Complete transparent visibility snapshot for one registered container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContainerVisibilityReport {
    /// Registered isolation specification (including explicit `Hidden` mask rules).
    pub spec: ContainerIsolationSpec,
    /// Always `true`: unmounted host paths are denied by default.
    pub default_deny: bool,
    /// Active non-hidden bind mounts and active portals sorted by `guest_path`.
    pub visible_mounts: Vec<VisibleMountSummary>,
}

/// Verdict recorded in a [`MountAuditEntry`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MountAuditDecision {
    /// Path resolution and operation were permitted.
    Allowed,
    /// Request was denied fail-closed with the attached error.
    Denied(MountPolicyError),
}

/// Bounded structured audit receipt appended on every [`ContainerMountBroker::authorize_guest_path`] call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MountAuditEntry {
    /// Monotonic sequence number assigned to this decision.
    pub seq: u64,
    /// Timestamp in milliseconds provided to the authorization call.
    pub now_ms: u64,
    /// Requesting container identifier.
    pub container_id: ContainerId,
    /// Sanitized guest path string from the probe.
    pub guest_path: String,
    /// Filesystem operation requested.
    pub op: AccessOp,
    /// Allow or fail-closed denial verdict.
    pub decision: MountAuditDecision,
    /// Resolved host volume on allow.
    pub volume: Option<VolumeId>,
    /// Resolved canonical host path on allow.
    pub resolved_host_path: Option<String>,
    /// Portal ID used when authorization traveled through a portal grant.
    pub via_portal_id: Option<PortalGrantId>,
}

/// Central policy broker enforcing container mount visibility, portal lifecycle, and fail-closed access.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContainerMountBroker {
    containers: BTreeMap<ContainerId, ContainerIsolationSpec>,
    portals: BTreeMap<PortalGrantId, PortalGrant>,
    next_portal_id: u64,
    audit_log: VecDeque<MountAuditEntry>,
    next_audit_seq: u64,
}

impl Default for ContainerMountBroker {
    fn default() -> Self {
        Self::new()
    }
}

/// Strictly canonicalizes a policy rule or portal host path (rejects `.` and `..`, NUL, `\`, relative paths).
pub fn canonicalize_strict_path(raw: &str) -> Result<String, MountPolicyError> {
    let mut out = String::with_capacity(raw.len().max(1));
    canonicalize_strict_path_into(raw, &mut out)?;
    Ok(out)
}

fn canonicalize_strict_path_into(raw: &str, out: &mut String) -> Result<(), MountPolicyError> {
    validate_raw_path_bytes(raw)?;
    out.clear();
    if raw.len() > 1 && !raw.ends_with('/') && !raw.contains("//") && !raw.contains("/.") {
        out.push_str(raw);
        return Ok(());
    }
    for seg in raw.split('/') {
        if seg.is_empty() {
            continue;
        }
        if seg == "." || seg == ".." {
            return Err(MountPolicyError::PathTraversal);
        }
        out.push('/');
        out.push_str(seg);
    }
    if out.is_empty() {
        out.push('/');
    }
    Ok(())
}

/// Canonicalizes a runtime probe path, collapsing `.` and valid `..` while rejecting escapes above `/`.
pub fn canonicalize_probe_path(raw: &str) -> Result<String, MountPolicyError> {
    let mut out = String::with_capacity(raw.len().max(1));
    canonicalize_segments_into(raw, &mut out, |_| Ok(()))?;
    Ok(out)
}

fn canonicalize_segments_into<F>(
    raw: &str,
    out: &mut String,
    mut on_dotdot: F,
) -> Result<(), MountPolicyError>
where
    F: FnMut(&[&str]) -> Result<(), MountPolicyError>,
{
    validate_raw_path_bytes(raw)?;
    out.clear();
    // Fast path for already-normalized paths with zero empty/dot/dotdot segments.
    if raw.len() == 1 {
        out.push('/');
        return Ok(());
    }
    if !raw.ends_with('/') && !raw.contains("//") && !raw.contains("/.") {
        out.push_str(raw);
        return Ok(());
    }

    let mut inline = [""; 64];
    let mut inline_len = 0usize;
    let mut heap: Option<Vec<&str>> = None;

    for seg in raw.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            if let Some(ref mut vec) = heap {
                on_dotdot(vec.as_slice())?;
                if vec.pop().is_none() {
                    return Err(MountPolicyError::PathTraversal);
                }
            } else {
                on_dotdot(&inline[..inline_len])?;
                if inline_len == 0 {
                    return Err(MountPolicyError::PathTraversal);
                }
                inline_len -= 1;
            }
            continue;
        }
        if let Some(ref mut vec) = heap {
            vec.push(seg);
        } else if inline_len < inline.len() {
            inline[inline_len] = seg;
            inline_len += 1;
        } else {
            let mut vec = Vec::with_capacity(96);
            vec.extend_from_slice(&inline);
            vec.push(seg);
            heap = Some(vec);
        }
    }

    let segs: &[&str] = match heap {
        Some(ref vec) => vec.as_slice(),
        None => &inline[..inline_len],
    };
    write_joined_segments(segs, out);
    Ok(())
}

fn validate_raw_path_bytes(raw: &str) -> Result<(), MountPolicyError> {
    if raw.is_empty() {
        return Err(MountPolicyError::InvalidPath("empty path"));
    }
    if raw.len() > MAX_MOUNT_PATH_BYTES {
        return Err(MountPolicyError::InvalidPath("path too long"));
    }
    if !raw.starts_with('/') {
        return Err(MountPolicyError::InvalidPath("relative path rejected"));
    }
    for b in raw.bytes() {
        if b == 0 {
            return Err(MountPolicyError::InvalidPath("NUL byte rejected"));
        }
        if b == b'\\' {
            return Err(MountPolicyError::InvalidPath("backslash rejected"));
        }
        if b < 0x20 || b == 0x7f {
            return Err(MountPolicyError::InvalidPath("control character rejected"));
        }
    }
    Ok(())
}

fn write_joined_segments(segs: &[&str], out: &mut String) {
    out.clear();
    if segs.is_empty() {
        out.push('/');
        return;
    }
    for seg in segs {
        out.push('/');
        out.push_str(seg);
    }
}

// Component-wise prefix check prevents `/mnt/data2` from matching `/mnt/data`.
#[inline]
fn strip_component_prefix<'a>(path: &'a str, prefix: &str) -> Option<&'a str> {
    if prefix == "/" {
        return Some(path.trim_start_matches('/'));
    }
    if path == prefix {
        return Some("");
    }
    let rest = path.strip_prefix(prefix)?;
    rest.strip_prefix('/')
}

fn strip_prefix_segs<'a>(segs: &'a [&'a str], prefix: &str) -> Option<&'a [&'a str]> {
    if prefix == "/" {
        return Some(segs);
    }
    let trimmed = prefix.trim_start_matches('/');
    if trimmed.is_empty() {
        return Some(segs);
    }
    let mut idx = 0usize;
    for part in trimmed.split('/') {
        if segs.get(idx).copied() != Some(part) {
            return None;
        }
        idx += 1;
    }
    Some(&segs[idx..])
}

fn write_host_path_into(base: &str, rel: &str, out: &mut String) {
    out.clear();
    if rel.is_empty() {
        out.push_str(base);
        return;
    }
    if base == "/" {
        out.push('/');
        out.push_str(rel);
        return;
    }
    out.push_str(base);
    out.push('/');
    out.push_str(rel);
}

fn join_host_path(base: &str, rel: &str) -> String {
    let mut out = String::with_capacity(base.len() + 1 + rel.len());
    write_host_path_into(base, rel, &mut out);
    out
}

fn is_reserved_guest_path(canon_guest: &str) -> bool {
    if canon_guest == "/" {
        return true;
    }
    for reserved in RESERVED_MOUNT_PREFIXES {
        if strip_component_prefix(canon_guest, reserved).is_some() {
            return true;
        }
    }
    false
}

fn validate_and_normalize_spec(
    mut spec: ContainerIsolationSpec,
) -> Result<ContainerIsolationSpec, MountPolicyError> {
    if !is_valid_safe_token(spec.container_id.as_str(), MAX_ID_BYTES) {
        return Err(MountPolicyError::InvalidContainerId);
    }
    if let Some(ref group) = spec.shared_group
        && !is_valid_safe_token(group, MAX_ID_BYTES)
    {
        return Err(MountPolicyError::InvalidSharedGroup);
    }
    if spec.mounts.len() > MAX_MOUNTS_PER_CONTAINER {
        return Err(MountPolicyError::TooManyMounts);
    }
    let mut tmp = if spec.mounts.is_empty() {
        String::new()
    } else {
        String::with_capacity(64)
    };
    for rule in &mut spec.mounts {
        if !is_valid_safe_token(rule.volume.as_str(), MAX_VOLUME_ID_BYTES) {
            return Err(MountPolicyError::InvalidVolumeId);
        }
        canonicalize_strict_path_into(&rule.host_subpath, &mut tmp)?;
        if rule.host_subpath != tmp {
            rule.host_subpath.clear();
            rule.host_subpath.push_str(&tmp);
        }
        canonicalize_strict_path_into(&rule.guest_mount_path, &mut tmp)?;
        if rule.guest_mount_path != tmp {
            rule.guest_mount_path.clear();
            rule.guest_mount_path.push_str(&tmp);
        }
        if is_reserved_guest_path(&rule.guest_mount_path) {
            return Err(MountPolicyError::ReservedGuestPath);
        }
    }
    validate_mount_rule_pairs(&spec.mounts)?;
    Ok(spec)
}

fn validate_mount_rule_pairs(mounts: &[BindMountRule]) -> Result<(), MountPolicyError> {
    for (i, a) in mounts.iter().enumerate() {
        for b in &mounts[i + 1..] {
            if a.guest_mount_path == b.guest_mount_path {
                return Err(MountPolicyError::OverlappingMount);
            }
            if let Some(rel) = strip_component_prefix(&b.guest_mount_path, &a.guest_mount_path) {
                validate_nested_narrowing(a, b, rel)?;
            } else if let Some(rel) =
                strip_component_prefix(&a.guest_mount_path, &b.guest_mount_path)
            {
                validate_nested_narrowing(b, a, rel)?;
            }
        }
    }
    Ok(())
}

// Nested guest mounts are accepted only when narrowing permissions on a consistent host subtree.
fn validate_nested_narrowing(
    parent: &BindMountRule,
    child: &BindMountRule,
    guest_rel: &str,
) -> Result<(), MountPolicyError> {
    if parent.volume != child.volume || child.access >= parent.access {
        return Err(MountPolicyError::OverlappingMount);
    }
    let expected_host = join_host_path(&parent.host_subpath, guest_rel);
    if child.host_subpath != expected_host {
        return Err(MountPolicyError::OverlappingMount);
    }
    Ok(())
}

fn sanitize_audit_path_into(raw: &str, out: &mut String) {
    out.clear();
    for ch in raw.chars() {
        if out.len() >= MAX_MOUNT_PATH_BYTES {
            break;
        }
        if ch.is_control() {
            out.push('?');
        } else {
            out.push(ch);
        }
    }
}

fn canonical_portal_guest_path(
    grant_id: PortalGrantId,
    volume: &VolumeId,
    canon_host_path: &str,
) -> String {
    let basename = match canon_host_path.rsplit('/').next() {
        Some(seg) if !seg.is_empty() => seg,
        _ => volume.as_str(),
    };
    let mut out = String::with_capacity(PORTAL_GUEST_ROOT.len() + 24 + basename.len());
    out.push_str(PORTAL_GUEST_ROOT);
    out.push('/');
    push_u64_dec(&mut out, grant_id.as_u64());
    out.push('/');
    out.push_str(basename);
    out
}

fn parse_canonical_portal_id(raw: &str) -> Result<PortalGrantId, MountPolicyError> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(MountPolicyError::InvalidPortalId);
    }
    if raw.starts_with('0') {
        return Err(MountPolicyError::InvalidPortalId);
    }
    let parsed = raw
        .parse::<u64>()
        .map_err(|_| MountPolicyError::InvalidPortalId)?;
    PortalGrantId::new(parsed)
}

fn most_specific_bind_rule_segs<'a>(
    mounts: &'a [BindMountRule],
    segs: &[&str],
) -> Option<&'a BindMountRule> {
    if segs.is_empty() {
        return None;
    }
    let mut best: Option<&BindMountRule> = None;
    for rule in mounts {
        if strip_prefix_segs(segs, &rule.guest_mount_path).is_some()
            && best.is_none_or(|cur| rule.guest_mount_path.len() > cur.guest_mount_path.len())
        {
            best = Some(rule);
        }
    }
    best
}

fn check_intermediate_traversal_masks_into(
    spec: &ContainerIsolationSpec,
    portals: &BTreeMap<PortalGrantId, PortalGrant>,
    raw: &str,
    out: &mut String,
) -> Result<(), MountPolicyError> {
    canonicalize_segments_into(raw, out, |stack| {
        // Traversing out of a hidden mount mask or single-file portal must fail closed.
        if let Some(rule) = most_specific_bind_rule_segs(&spec.mounts, stack)
            && rule.access == MountAccess::Hidden
        {
            return Err(MountPolicyError::PathTraversal);
        }
        if !stack.is_empty()
            && portals.values().any(|g| {
                g.scope == PortalScope::SingleFile
                    && g.container_id == spec.container_id
                    && strip_prefix_segs(stack, &g.guest_portal_path)
                        .is_some_and(|rest| rest.is_empty())
            })
        {
            return Err(MountPolicyError::OutsidePortalScope);
        }
        Ok(())
    })
}

fn most_specific_bind_rule<'a>(
    mounts: &'a [BindMountRule],
    canon_guest: &str,
) -> Option<&'a BindMountRule> {
    let mut best: Option<&BindMountRule> = None;
    for rule in mounts {
        if strip_component_prefix(canon_guest, &rule.guest_mount_path).is_some()
            && best.is_none_or(|cur| rule.guest_mount_path.len() > cur.guest_mount_path.len())
        {
            best = Some(rule);
        }
    }
    best
}

fn resolve_portal_target_into<'a>(
    portals: &'a BTreeMap<PortalGrantId, PortalGrant>,
    container_id: &str,
    op: AccessOp,
    now_ms: u64,
    resolved_symlink_target: Option<&str>,
    scratch: &mut MountPathScratch,
) -> Result<(&'a str, MountAccess, PortalGrantId), MountPolicyError> {
    let canon_guest = scratch.guest_canon.as_str();
    let Some(rest) = strip_component_prefix(canon_guest, PORTAL_GUEST_ROOT) else {
        return Err(MountPolicyError::NotMountedOrHidden);
    };
    if rest.is_empty() {
        return Err(MountPolicyError::NotMountedOrHidden);
    }
    let id_seg = rest.split('/').next().unwrap_or("");
    let Ok(portal_id) = parse_canonical_portal_id(id_seg) else {
        return Err(MountPolicyError::UnknownPortal);
    };
    let grant = portals
        .get(&portal_id)
        .ok_or(MountPolicyError::UnknownPortal)?;
    if grant.container_id.as_str() != container_id {
        return Err(MountPolicyError::PortalContainerMismatch);
    }
    if grant.revoked {
        return Err(MountPolicyError::PortalRevoked);
    }
    if !grant.lifetime.is_active(grant.created_ms, now_ms) {
        return Err(MountPolicyError::PortalExpired);
    }

    let Some(rel) = strip_component_prefix(canon_guest, &grant.guest_portal_path) else {
        return Err(MountPolicyError::OutsidePortalScope);
    };
    if !grant.access.allows_op(op) {
        return Err(MountPolicyError::AccessDenied {
            required: op,
            actual: grant.access,
        });
    }

    let host_out = &mut scratch.host_path;
    let sym_scratch = &mut scratch.sym_canon;
    host_out.clear();
    match grant.scope {
        PortalScope::SingleFile => {
            if !rel.is_empty() || !matches!(op, AccessOp::Read | AccessOp::Write) {
                return Err(MountPolicyError::OutsidePortalScope);
            }
            if resolved_symlink_target.is_some() {
                return Err(MountPolicyError::SymlinkEscape);
            }
            host_out.push_str(&grant.canonical_host_path);
        }
        PortalScope::DirectoryTree => {
            if rel.is_empty() && op.is_mutating() {
                return Err(MountPolicyError::OutsidePortalScope);
            }
            match resolved_symlink_target {
                None => write_host_path_into(&grant.canonical_host_path, rel, host_out),
                Some(sym_raw) => {
                    canonicalize_segments_into(sym_raw, sym_scratch, |_| Ok(()))
                        .map_err(|_| MountPolicyError::SymlinkEscape)?;
                    if strip_component_prefix(sym_scratch, &grant.canonical_host_path).is_none() {
                        return Err(MountPolicyError::SymlinkEscape);
                    }
                    host_out.push_str(sym_scratch);
                }
            }
        }
    }

    Ok((grant.volume.as_str(), grant.access, grant.grant_id))
}

fn resolve_bind_target_into<'a>(
    spec: &'a ContainerIsolationSpec,
    op: AccessOp,
    resolved_symlink_target: Option<&str>,
    scratch: &mut MountPathScratch,
) -> Result<(&'a str, MountAccess), MountPolicyError> {
    let canon_guest = scratch.guest_canon.as_str();
    let rule = most_specific_bind_rule(&spec.mounts, canon_guest)
        .ok_or(MountPolicyError::NotMountedOrHidden)?;
    if rule.access == MountAccess::Hidden {
        return Err(MountPolicyError::NotMountedOrHidden);
    }
    let rel = strip_component_prefix(canon_guest, &rule.guest_mount_path)
        .ok_or(MountPolicyError::NotMountedOrHidden)?;

    let host_out = &mut scratch.host_path;
    let sym_scratch = &mut scratch.sym_canon;
    host_out.clear();
    let effective_access = match resolved_symlink_target {
        None => {
            write_host_path_into(&rule.host_subpath, rel, host_out);
            rule.access
        }
        Some(sym_raw) => {
            if !rule.follow_symlinks_within_root {
                return Err(MountPolicyError::SymlinkEscape);
            }
            canonicalize_segments_into(sym_raw, sym_scratch, |_| Ok(()))
                .map_err(|_| MountPolicyError::SymlinkEscape)?;
            if strip_component_prefix(sym_scratch, &rule.host_subpath).is_none() {
                return Err(MountPolicyError::SymlinkEscape);
            }
            let access = effective_nested_host_access(spec, rule, sym_scratch)?;
            host_out.push_str(sym_scratch);
            access
        }
    };

    if !effective_access.allows_op(op) {
        return Err(MountPolicyError::AccessDenied {
            required: op,
            actual: effective_access,
        });
    }

    Ok((rule.volume.as_str(), effective_access))
}

fn effective_nested_host_access(
    spec: &ContainerIsolationSpec,
    parent_rule: &BindMountRule,
    resolved_host: &str,
) -> Result<MountAccess, MountPolicyError> {
    let mut best_nested: Option<&BindMountRule> = None;
    for candidate in &spec.mounts {
        if candidate.volume != parent_rule.volume {
            continue;
        }
        let Some(tail) =
            strip_component_prefix(&candidate.guest_mount_path, &parent_rule.guest_mount_path)
        else {
            continue;
        };
        if tail.is_empty() {
            continue;
        }
        if strip_component_prefix(resolved_host, &candidate.host_subpath).is_some()
            && best_nested.is_none_or(|cur| candidate.host_subpath.len() > cur.host_subpath.len())
        {
            best_nested = Some(candidate);
        }
    }
    match best_nested {
        Some(mask) if mask.access == MountAccess::Hidden => Err(MountPolicyError::SymlinkEscape),
        Some(mask) => Ok(core::cmp::min(parent_rule.access, mask.access)),
        None => Ok(parent_rule.access),
    }
}

impl ContainerMountBroker {
    /// Creates an empty default-deny container mount broker.
    pub const fn new() -> Self {
        Self {
            containers: BTreeMap::new(),
            portals: BTreeMap::new(),
            next_portal_id: 1,
            audit_log: VecDeque::new(),
            next_audit_seq: 1,
        }
    }

    /// Registers or replaces a container's visibility and bind-mount policy after strict validation.
    pub fn register_container(
        &mut self,
        spec: ContainerIsolationSpec,
    ) -> Result<(), MountPolicyError> {
        let normalized = validate_and_normalize_spec(spec)?;
        self.containers
            .insert(normalized.container_id.clone(), normalized);
        Ok(())
    }

    /// Removes a container specification and revokes all portal grants owned by that container.
    pub fn unregister_container(&mut self, container_id: &ContainerId) -> bool {
        let existed = self.containers.remove(container_id).is_some();
        for grant in self.portals.values_mut() {
            if &grant.container_id == container_id {
                grant.revoked = true;
            }
        }
        existed
    }

    /// Returns the registered isolation specification for `container_id`, if present.
    pub fn container_spec(&self, container_id: &ContainerId) -> Option<&ContainerIsolationSpec> {
        self.containers.get(container_id)
    }

    /// Returns an iterator over all registered container isolation specifications.
    pub fn containers(&self) -> impl Iterator<Item = &ContainerIsolationSpec> {
        self.containers.values()
    }

    /// Issues a scoped [`PortalGrant`] bound strictly to `(container, volume, canonical_host_path)`.
    pub fn grant_portal(
        &mut self,
        req: PortalGrantRequest,
    ) -> Result<PortalGrant, MountPolicyError> {
        let container_id = ContainerId::new(req.container_id.as_str())?;
        if !self.containers.contains_key(&container_id) {
            return Err(MountPolicyError::UnknownContainer);
        }
        let volume = VolumeId::new(req.volume.as_str())?;
        if req.access == MountAccess::Hidden {
            return Err(MountPolicyError::InvalidPortalConfig(
                "portal cannot have hidden access",
            ));
        }
        if matches!(req.lifetime, PortalLifetime::TtlMs(0)) {
            return Err(MountPolicyError::InvalidPortalConfig(
                "portal TTL must be non-zero",
            ));
        }
        let canonical_host_path = canonicalize_strict_path(&req.host_path)?;
        if req.scope == PortalScope::SingleFile && canonical_host_path == "/" {
            return Err(MountPolicyError::InvalidPath(
                "single-file portal requires non-root path",
            ));
        }
        self.reclaim_inactive_portals_if_full(req.now_ms)?;

        let grant_id = PortalGrantId::new(self.next_portal_id)?;
        self.next_portal_id = self
            .next_portal_id
            .checked_add(1)
            .ok_or(MountPolicyError::TooManyPortals)?;
        let guest_portal_path =
            canonical_portal_guest_path(grant_id, &volume, &canonical_host_path);

        let grant = PortalGrant {
            grant_id,
            container_id,
            volume,
            canonical_host_path,
            guest_portal_path,
            scope: req.scope,
            access: req.access,
            lifetime: req.lifetime,
            created_ms: req.now_ms,
            revoked: false,
        };
        self.portals.insert(grant_id, grant.clone());
        Ok(grant)
    }

    fn reclaim_inactive_portals_if_full(&mut self, now_ms: u64) -> Result<(), MountPolicyError> {
        if self.portals.len() < MAX_PORTALS {
            return Ok(());
        }
        self.portals
            .retain(|_, g| !g.revoked && g.lifetime.is_active(g.created_ms, now_ms));
        if self.portals.len() >= MAX_PORTALS {
            return Err(MountPolicyError::TooManyPortals);
        }
        Ok(())
    }

    /// Explicitly revokes an existing portal grant so future accesses fail closed.
    pub fn revoke_portal(&mut self, grant_id: PortalGrantId) -> Result<(), MountPolicyError> {
        let grant = self
            .portals
            .get_mut(&grant_id)
            .ok_or(MountPolicyError::UnknownPortal)?;
        grant.revoked = true;
        Ok(())
    }

    /// Revokes all [`PortalLifetime::UntilContainerExit`] portals owned by `container_id`,
    /// preserving persistent grants, and returns the count of newly revoked portals.
    pub fn on_container_exit(
        &mut self,
        container_id: &ContainerId,
    ) -> Result<usize, MountPolicyError> {
        if !self.containers.contains_key(container_id) {
            return Err(MountPolicyError::UnknownContainer);
        }
        let mut count = 0usize;
        for grant in self.portals.values_mut() {
            if &grant.container_id == container_id
                && !grant.revoked
                && matches!(grant.lifetime, PortalLifetime::UntilContainerExit)
            {
                grant.revoked = true;
                count += 1;
            }
        }
        Ok(count)
    }

    /// Resolves and authorizes `guest_path` for `container_id` and `op` into reusable `scratch` with zero heap allocations.
    pub fn check_guest_path_borrowed<'a>(
        &'a self,
        container_id: &str,
        guest_path: &str,
        op: AccessOp,
        now_ms: u64,
        resolved_symlink_target: Option<&str>,
        scratch: &'a mut MountPathScratch,
    ) -> Result<AuthorizedHostTargetRef<'a>, MountPolicyError> {
        let spec = self
            .containers
            .get(container_id)
            .ok_or(MountPolicyError::UnknownContainer)?;
        check_intermediate_traversal_masks_into(
            spec,
            &self.portals,
            guest_path,
            &mut scratch.guest_canon,
        )?;
        let canon_guest = scratch.guest_canon.as_str();
        if strip_component_prefix(canon_guest, "/run/cranos").is_some()
            || canon_guest == "/run"
            || canon_guest == "/"
        {
            if strip_component_prefix(canon_guest, PORTAL_GUEST_ROOT).is_some() {
                let (vol, access, portal_id) = resolve_portal_target_into(
                    &self.portals,
                    container_id,
                    op,
                    now_ms,
                    resolved_symlink_target,
                    scratch,
                )?;
                return Ok(AuthorizedHostTargetRef {
                    container_id: spec.container_id.as_str(),
                    volume: vol,
                    host_path: scratch.host_path.as_str(),
                    guest_path: scratch.guest_canon.as_str(),
                    effective_access: access,
                    via_portal_id: Some(portal_id),
                });
            }
            return Err(MountPolicyError::NotMountedOrHidden);
        }
        let (vol, access) = resolve_bind_target_into(spec, op, resolved_symlink_target, scratch)?;
        Ok(AuthorizedHostTargetRef {
            container_id: spec.container_id.as_str(),
            volume: vol,
            host_path: scratch.host_path.as_str(),
            guest_path: scratch.guest_canon.as_str(),
            effective_access: access,
            via_portal_id: None,
        })
    }

    /// Resolves and authorizes `guest_path` for `container_id` and `op` using caller-owned
    /// `scratch`, recording an audit receipt while recycling evicted audit entry buffers.
    pub fn authorize_guest_path_with_scratch(
        &mut self,
        container_id: &ContainerId,
        guest_path: &str,
        op: AccessOp,
        now_ms: u64,
        resolved_symlink_target: Option<&str>,
        scratch: &mut MountPathScratch,
    ) -> Result<AuthorizedHostTarget, MountPolicyError> {
        let result = self
            .check_guest_path_borrowed(
                container_id.as_str(),
                guest_path,
                op,
                now_ms,
                resolved_symlink_target,
                scratch,
            )
            .map(|r| AuthorizedHostTarget {
                container_id: container_id.clone(),
                volume: VolumeId(String::from(r.volume)),
                host_path: String::from(r.host_path),
                guest_path: String::from(r.guest_path),
                effective_access: r.effective_access,
                via_portal_id: r.via_portal_id,
            });
        self.push_audit(container_id, guest_path, op, now_ms, &result);
        result
    }

    /// Resolves and authorizes `guest_path` for `container_id` and `op`, recording an audit receipt.
    pub fn authorize_guest_path(
        &mut self,
        container_id: &ContainerId,
        guest_path: &str,
        op: AccessOp,
        now_ms: u64,
        resolved_symlink_target: Option<&str>,
    ) -> Result<AuthorizedHostTarget, MountPolicyError> {
        let mut scratch = MountPathScratch::new();
        self.authorize_guest_path_with_scratch(
            container_id,
            guest_path,
            op,
            now_ms,
            resolved_symlink_target,
            &mut scratch,
        )
    }

    /// Resolves and authorizes `guest_path` with zero steady-state heap allocations once `scratch`
    /// and the bounded audit ring are warmed, returning a borrowed target view.
    pub fn authorize_guest_path_borrowed<'a>(
        &'a mut self,
        container_id: &str,
        guest_path: &str,
        op: AccessOp,
        now_ms: u64,
        resolved_symlink_target: Option<&str>,
        scratch: &'a mut MountPathScratch,
    ) -> Result<AuthorizedHostTargetRef<'a>, MountPolicyError> {
        let (audit_ok, decision) = match self.check_guest_path_borrowed(
            container_id,
            guest_path,
            op,
            now_ms,
            resolved_symlink_target,
            scratch,
        ) {
            Ok(r) => (
                Some((
                    r.volume.len(),
                    r.effective_access,
                    r.via_portal_id,
                    r.volume,
                )),
                Ok(()),
            ),
            Err(err) => (None, Err(err)),
        };
        match (audit_ok, decision) {
            (Some((_, effective_access, via_portal_id, vol)), Ok(())) => {
                // Copy volume slice onto stack (MAX_VOLUME_ID_BYTES = 32) so immutable borrow ends
                // before pushing into `self.audit_log`.
                let mut vol_buf = [0u8; MAX_VOLUME_ID_BYTES];
                let vol_len = vol.len().min(MAX_VOLUME_ID_BYTES);
                vol_buf[..vol_len].copy_from_slice(&vol.as_bytes()[..vol_len]);
                let vol_str = core::str::from_utf8(&vol_buf[..vol_len]).unwrap_or("");
                self.push_audit_parts(
                    container_id,
                    scratch.guest_canon.as_str(),
                    op,
                    now_ms,
                    Ok((vol_str, scratch.host_path.as_str(), via_portal_id)),
                );
                let spec = self
                    .containers
                    .get(container_id)
                    .expect("validated container exists");
                let vol_ref = match via_portal_id {
                    Some(pid) => self
                        .portals
                        .get(&pid)
                        .expect("validated portal exists")
                        .volume
                        .as_str(),
                    None => {
                        let vol_s = core::str::from_utf8(&vol_buf[..vol_len]).unwrap_or("");
                        spec.mounts
                            .iter()
                            .find(|m| m.volume.as_str() == vol_s)
                            .map_or("", |m| m.volume.as_str())
                    }
                };
                Ok(AuthorizedHostTargetRef {
                    container_id: spec.container_id.as_str(),
                    volume: vol_ref,
                    host_path: scratch.host_path.as_str(),
                    guest_path: scratch.guest_canon.as_str(),
                    effective_access,
                    via_portal_id,
                })
            }
            (_, Err(err)) => {
                self.push_audit_parts(container_id, guest_path, op, now_ms, Err(&err));
                Err(err)
            }
            (None, Ok(())) => unreachable!(),
        }
    }

    fn push_audit_parts(
        &mut self,
        container_id: &str,
        guest_path: &str,
        op: AccessOp,
        now_ms: u64,
        outcome: Result<(&str, &str, Option<PortalGrantId>), &MountPolicyError>,
    ) {
        let recycled = if self.audit_log.len() >= MAX_AUDIT_ENTRIES {
            self.audit_log.pop_front()
        } else {
            None
        };
        let seq = self.next_audit_seq;
        self.next_audit_seq = self.next_audit_seq.saturating_add(1);
        let mut entry = recycled.unwrap_or_else(|| MountAuditEntry {
            seq: 0,
            now_ms: 0,
            container_id: ContainerId(String::new()),
            guest_path: String::new(),
            op,
            decision: MountAuditDecision::Allowed,
            volume: None,
            resolved_host_path: None,
            via_portal_id: None,
        });
        entry.seq = seq;
        entry.now_ms = now_ms;
        entry.container_id.0.clear();
        entry.container_id.0.push_str(container_id);
        entry.op = op;
        match outcome {
            Ok((vol, host_path, via_portal_id)) => {
                entry.guest_path.clear();
                entry.guest_path.push_str(guest_path);
                entry.decision = MountAuditDecision::Allowed;
                match entry.volume.as_mut() {
                    Some(v) => {
                        v.0.clear();
                        v.0.push_str(vol);
                    }
                    None => entry.volume = Some(VolumeId(String::from(vol))),
                }
                match entry.resolved_host_path.as_mut() {
                    Some(h) => {
                        h.clear();
                        h.push_str(host_path);
                    }
                    None => entry.resolved_host_path = Some(String::from(host_path)),
                }
                entry.via_portal_id = via_portal_id;
            }
            Err(err) => {
                entry.guest_path.clear();
                sanitize_audit_path_into(guest_path, &mut entry.guest_path);
                entry.decision = MountAuditDecision::Denied(err.clone());
                entry.volume = None;
                entry.resolved_host_path = None;
                entry.via_portal_id = None;
            }
        }
        self.audit_log.push_back(entry);
    }

    fn push_audit(
        &mut self,
        container_id: &ContainerId,
        guest_path: &str,
        op: AccessOp,
        now_ms: u64,
        result: &Result<AuthorizedHostTarget, MountPolicyError>,
    ) {
        match result {
            Ok(target) => self.push_audit_parts(
                container_id.as_str(),
                &target.guest_path,
                op,
                now_ms,
                Ok((
                    target.volume.as_str(),
                    target.host_path.as_str(),
                    target.via_portal_id,
                )),
            ),
            Err(err) => {
                self.push_audit_parts(container_id.as_str(), guest_path, op, now_ms, Err(err));
            }
        }
    }

    /// Populates `out` with active bind mounts and portals for `container_id`, reusing existing
    /// element `String` capacities for zero steady-state allocations.
    pub fn list_visible_mounts_into(
        &self,
        container_id: &str,
        now_ms: u64,
        out: &mut Vec<VisibleMountSummary>,
    ) -> Result<&ContainerIsolationSpec, MountPolicyError> {
        let spec = self
            .containers
            .get(container_id)
            .ok_or(MountPolicyError::UnknownContainer)?;
        let mut written = 0usize;
        let mut push_or_reuse = |guest_path: &str,
                                 volume: &str,
                                 host_subpath: &str,
                                 access: MountAccess,
                                 kind: VisibleMountKind,
                                 scope: Option<PortalScope>,
                                 follow_symlinks: bool| {
            if let Some(rel_idx) = out[written..]
                .iter()
                .position(|s| s.guest_path == guest_path)
                && rel_idx != 0
            {
                out.swap(written, written + rel_idx);
            }
            if let Some(slot) = out.get_mut(written) {
                if slot.guest_path != guest_path {
                    slot.guest_path.clear();
                    slot.guest_path.push_str(guest_path);
                }
                if slot.volume.0 != volume {
                    slot.volume.0.clear();
                    slot.volume.0.push_str(volume);
                }
                if slot.host_subpath != host_subpath {
                    slot.host_subpath.clear();
                    slot.host_subpath.push_str(host_subpath);
                }
                slot.access = access;
                slot.kind = kind;
                slot.scope = scope;
                slot.follow_symlinks_within_root = follow_symlinks;
            } else {
                out.push(VisibleMountSummary {
                    guest_path: String::from(guest_path),
                    volume: VolumeId(String::from(volume)),
                    host_subpath: String::from(host_subpath),
                    access,
                    kind,
                    scope,
                    follow_symlinks_within_root: follow_symlinks,
                });
            }
            written += 1;
        };
        for rule in &spec.mounts {
            if rule.access == MountAccess::Hidden {
                continue;
            }
            push_or_reuse(
                &rule.guest_mount_path,
                rule.volume.as_str(),
                &rule.host_subpath,
                rule.access,
                VisibleMountKind::BindMount,
                None,
                rule.follow_symlinks_within_root,
            );
        }
        for grant in self.portals.values() {
            if grant.container_id.as_str() != container_id
                || grant.revoked
                || !grant.lifetime.is_active(grant.created_ms, now_ms)
            {
                continue;
            }
            push_or_reuse(
                &grant.guest_portal_path,
                grant.volume.as_str(),
                &grant.canonical_host_path,
                grant.access,
                VisibleMountKind::Portal(grant.grant_id),
                Some(grant.scope),
                grant.scope == PortalScope::DirectoryTree,
            );
        }
        out.truncate(written);
        out.sort_unstable_by(|a, b| a.guest_path.cmp(&b.guest_path));
        Ok(spec)
    }

    /// Returns the transparent active mount and portal visibility view for `container_id`.
    pub fn list_visible_mounts(
        &self,
        container_id: &ContainerId,
        now_ms: u64,
    ) -> Result<ContainerVisibilityReport, MountPolicyError> {
        let cap = self
            .containers
            .get(container_id.as_str())
            .map_or(0, |s| s.mounts.len().saturating_add(4));
        let mut visible_mounts = Vec::with_capacity(cap);
        let spec = self
            .list_visible_mounts_into(container_id.as_str(), now_ms, &mut visible_mounts)?
            .clone();
        Ok(ContainerVisibilityReport {
            spec,
            default_deny: true,
            visible_mounts,
        })
    }

    /// Returns a slice of bounded audit entries recorded since creation (oldest first).
    pub fn audit_log(&self) -> &VecDeque<MountAuditEntry> {
        &self.audit_log
    }

    /// Returns all portal grant records currently tracked (active, expired, or revoked).
    pub fn portals(&self) -> impl Iterator<Item = &PortalGrant> {
        self.portals.values()
    }

    /// Returns the next monotonic portal ID that will be assigned.
    pub const fn next_portal_id(&self) -> u64 {
        self.next_portal_id
    }

    /// Serializes registered container policies and portal grants into `out` after clearing it, with zero intermediate allocations.
    pub fn encode_policy_into(&self, out: &mut String) {
        out.clear();
        let want_cap = 64 + self.containers.len() * 192 + self.portals.len() * 128;
        if out.capacity() < want_cap {
            out.reserve(want_cap);
        }
        out.push_str(POLICY_HEADER);
        out.push_str("\nNEXT_PORTAL_ID ");
        push_u64_dec(out, self.next_portal_id);
        out.push('\n');
        for spec in self.containers.values() {
            out.push_str("CONTAINER ");
            out.push_str(spec.container_id.as_str());
            out.push(' ');
            match spec.shared_group.as_deref() {
                Some(group) => write_percent_encoded(out, group),
                None => out.push('-'),
            }
            for flag in [
                spec.allow_network,
                spec.allow_gpu,
                spec.allow_audio,
                spec.allow_usb,
                spec.persist_home,
            ] {
                out.push(' ');
                out.push(if flag { '1' } else { '0' });
            }
            out.push('\n');
            for rule in &spec.mounts {
                out.push_str("MOUNT ");
                out.push_str(spec.container_id.as_str());
                out.push(' ');
                out.push_str(rule.volume.as_str());
                out.push(' ');
                write_percent_encoded(out, &rule.host_subpath);
                out.push(' ');
                write_percent_encoded(out, &rule.guest_mount_path);
                out.push(' ');
                out.push_str(rule.access.as_str());
                out.push(' ');
                out.push(if rule.follow_symlinks_within_root {
                    '1'
                } else {
                    '0'
                });
                out.push('\n');
            }
        }
        for grant in self.portals.values() {
            let (life_kind, life_val) = match grant.lifetime {
                PortalLifetime::UntilContainerExit => ("until_exit", 0),
                PortalLifetime::TtlMs(ms) => ("ttl_ms", ms),
                PortalLifetime::Persistent => ("persistent", 0),
            };
            out.push_str("PORTAL ");
            push_u64_dec(out, grant.grant_id.as_u64());
            out.push(' ');
            out.push_str(grant.container_id.as_str());
            out.push(' ');
            out.push_str(grant.volume.as_str());
            out.push(' ');
            write_percent_encoded(out, &grant.canonical_host_path);
            out.push(' ');
            out.push_str(grant.scope.as_str());
            out.push(' ');
            out.push_str(grant.access.as_str());
            out.push(' ');
            out.push_str(life_kind);
            out.push(' ');
            push_u64_dec(out, life_val);
            out.push(' ');
            push_u64_dec(out, grant.created_ms);
            out.push(' ');
            out.push(if grant.revoked { '1' } else { '0' });
            out.push('\n');
        }
    }

    /// Serializes registered container policies and portal grants into a deterministic text schema.
    pub fn encode_policy(&self) -> String {
        let mut out =
            String::with_capacity(64 + self.containers.len() * 192 + self.portals.len() * 128);
        self.encode_policy_into(&mut out);
        out
    }

    /// Parses and validates a deterministic policy document produced by [`Self::encode_policy`].
    pub fn decode_policy(raw: &str) -> Result<Self, MountPolicyError> {
        let mut lines = raw.lines().filter(|line| !line.is_empty());
        let Some(header) = lines.next() else {
            return Err(MountPolicyError::MalformedPolicy("empty policy document"));
        };
        if header != POLICY_HEADER {
            return Err(MountPolicyError::MalformedPolicy(
                "unsupported policy header",
            ));
        }

        let Some(next_line) = lines.next() else {
            return Err(MountPolicyError::MalformedPolicy("missing next portal id"));
        };
        let (next_fields, next_len) = split_fields_stack::<3>(next_line).ok_or(
            MountPolicyError::MalformedPolicy("invalid NEXT_PORTAL_ID record"),
        )?;
        if next_len != 2 || next_fields[0] != "NEXT_PORTAL_ID" {
            return Err(MountPolicyError::MalformedPolicy(
                "invalid NEXT_PORTAL_ID record",
            ));
        }
        let next_portal_id = next_fields[1]
            .parse::<u64>()
            .map_err(|_| MountPolicyError::MalformedPolicy("invalid next portal id integer"))?;
        if next_portal_id == 0 {
            return Err(MountPolicyError::InvalidPortalId);
        }

        let mut containers: BTreeMap<ContainerId, ContainerIsolationSpec> = BTreeMap::new();
        let mut portals: BTreeMap<PortalGrantId, PortalGrant> = BTreeMap::new();
        let mut decode_buf = Vec::with_capacity(64);
        let mut decode_str = String::with_capacity(64);

        for line in lines {
            let (fields, n) = match split_fields_stack::<12>(line) {
                Some(pair) => pair,
                None => match line.split(' ').next() {
                    Some("CONTAINER") => {
                        return Err(MountPolicyError::MalformedPolicy("invalid CONTAINER arity"));
                    }
                    Some("MOUNT") => {
                        return Err(MountPolicyError::MalformedPolicy("invalid MOUNT arity"));
                    }
                    Some("PORTAL") => {
                        return Err(MountPolicyError::MalformedPolicy("invalid PORTAL arity"));
                    }
                    _ => return Err(MountPolicyError::MalformedPolicy("unknown record tag")),
                },
            };
            let slice = &fields[..n];
            match slice.first().copied() {
                Some("CONTAINER") => decode_container_record(
                    slice,
                    &mut containers,
                    &mut decode_buf,
                    &mut decode_str,
                )?,
                Some("MOUNT") => {
                    decode_mount_record(slice, &mut containers, &mut decode_buf, &mut decode_str)?
                }
                Some("PORTAL") => decode_portal_record(
                    slice,
                    next_portal_id,
                    &containers,
                    &mut portals,
                    &mut decode_buf,
                    &mut decode_str,
                )?,
                _ => return Err(MountPolicyError::MalformedPolicy("unknown record tag")),
            }
        }

        let mut validated = BTreeMap::new();
        for (id, spec) in containers {
            validated.insert(id, validate_and_normalize_spec(spec)?);
        }

        Ok(Self {
            containers: validated,
            portals,
            next_portal_id,
            audit_log: VecDeque::new(),
            next_audit_seq: 1,
        })
    }
}

fn split_fields_stack<const N: usize>(line: &str) -> Option<([&str; N], usize)> {
    let mut out = [""; N];
    let mut len = 0usize;
    for part in line.split(' ') {
        if len >= N {
            return None;
        }
        out[len] = part;
        len += 1;
    }
    Some((out, len))
}

fn decode_container_record(
    fields: &[&str],
    containers: &mut BTreeMap<ContainerId, ContainerIsolationSpec>,
    decode_buf: &mut Vec<u8>,
    decode_str: &mut String,
) -> Result<(), MountPolicyError> {
    if fields.len() != 8 {
        return Err(MountPolicyError::MalformedPolicy("invalid CONTAINER arity"));
    }
    let container_id = ContainerId::new(fields[1])?;
    if containers.contains_key(&container_id) {
        return Err(MountPolicyError::MalformedPolicy(
            "duplicate CONTAINER record",
        ));
    }
    let shared_group = if fields[2] == "-" {
        None
    } else {
        let decoded = percent_decode_borrowed(fields[2], decode_buf, decode_str)?;
        if !is_valid_safe_token(decoded, MAX_ID_BYTES) {
            return Err(MountPolicyError::InvalidSharedGroup);
        }
        Some(String::from(decoded))
    };
    let spec = ContainerIsolationSpec {
        container_id: container_id.clone(),
        shared_group,
        allow_network: parse_bool_bit(fields[3])?,
        allow_gpu: parse_bool_bit(fields[4])?,
        allow_audio: parse_bool_bit(fields[5])?,
        allow_usb: parse_bool_bit(fields[6])?,
        persist_home: parse_bool_bit(fields[7])?,
        mounts: Vec::new(),
    };
    containers.insert(container_id, spec);
    Ok(())
}

fn decode_mount_record(
    fields: &[&str],
    containers: &mut BTreeMap<ContainerId, ContainerIsolationSpec>,
    decode_buf: &mut Vec<u8>,
    decode_str: &mut String,
) -> Result<(), MountPolicyError> {
    if fields.len() != 7 {
        return Err(MountPolicyError::MalformedPolicy("invalid MOUNT arity"));
    }
    let container_id = ContainerId::new(fields[1])?;
    let spec = containers
        .get_mut(&container_id)
        .ok_or(MountPolicyError::UnknownContainer)?;
    if spec.mounts.len() >= MAX_MOUNTS_PER_CONTAINER {
        return Err(MountPolicyError::TooManyMounts);
    }
    let volume = VolumeId::new(fields[2])?;
    let host_raw = percent_decode_borrowed(fields[3], decode_buf, decode_str)?;
    let host_subpath = canonicalize_strict_path(host_raw)?;
    let guest_raw = percent_decode_borrowed(fields[4], decode_buf, decode_str)?;
    let guest_mount_path = canonicalize_strict_path(guest_raw)?;
    if is_reserved_guest_path(&guest_mount_path) {
        return Err(MountPolicyError::ReservedGuestPath);
    }
    let access = MountAccess::parse(fields[5])?;
    let follow_symlinks_within_root = parse_bool_bit(fields[6])?;
    spec.mounts.push(BindMountRule {
        volume,
        host_subpath,
        guest_mount_path,
        access,
        follow_symlinks_within_root,
    });
    Ok(())
}

fn decode_portal_record(
    fields: &[&str],
    next_portal_id: u64,
    containers: &BTreeMap<ContainerId, ContainerIsolationSpec>,
    portals: &mut BTreeMap<PortalGrantId, PortalGrant>,
    decode_buf: &mut Vec<u8>,
    decode_str: &mut String,
) -> Result<(), MountPolicyError> {
    if fields.len() != 11 {
        return Err(MountPolicyError::MalformedPolicy("invalid PORTAL arity"));
    }
    if portals.len() >= MAX_PORTALS {
        return Err(MountPolicyError::TooManyPortals);
    }
    let raw_id = fields[1]
        .parse::<u64>()
        .map_err(|_| MountPolicyError::InvalidPortalId)?;
    let grant_id = PortalGrantId::new(raw_id)?;
    if raw_id >= next_portal_id {
        return Err(MountPolicyError::MalformedPolicy(
            "portal id must be strictly below NEXT_PORTAL_ID",
        ));
    }
    if portals.contains_key(&grant_id) {
        return Err(MountPolicyError::MalformedPolicy("duplicate PORTAL record"));
    }
    let container_id = ContainerId::new(fields[2])?;
    if !containers.contains_key(&container_id) {
        return Err(MountPolicyError::UnknownContainer);
    }
    let volume = VolumeId::new(fields[3])?;
    let host_raw = percent_decode_borrowed(fields[4], decode_buf, decode_str)?;
    let canonical_host_path = canonicalize_strict_path(host_raw)?;
    let scope = PortalScope::parse(fields[5])?;
    if scope == PortalScope::SingleFile && canonical_host_path == "/" {
        return Err(MountPolicyError::InvalidPath(
            "single-file portal requires non-root path",
        ));
    }
    let access = MountAccess::parse(fields[6])?;
    if access == MountAccess::Hidden {
        return Err(MountPolicyError::InvalidPortalConfig(
            "portal cannot have hidden access",
        ));
    }
    let life_val = fields[8]
        .parse::<u64>()
        .map_err(|_| MountPolicyError::MalformedPolicy("invalid lifetime value"))?;
    let lifetime = match fields[7] {
        "until_exit" => {
            if life_val != 0 {
                return Err(MountPolicyError::MalformedPolicy(
                    "non-zero ttl value for until_exit",
                ));
            }
            PortalLifetime::UntilContainerExit
        }
        "ttl_ms" => {
            if life_val == 0 {
                return Err(MountPolicyError::InvalidPortalConfig(
                    "portal TTL must be non-zero",
                ));
            }
            PortalLifetime::TtlMs(life_val)
        }
        "persistent" => {
            if life_val != 0 {
                return Err(MountPolicyError::MalformedPolicy(
                    "non-zero ttl value for persistent",
                ));
            }
            PortalLifetime::Persistent
        }
        _ => return Err(MountPolicyError::MalformedPolicy("unknown portal lifetime")),
    };
    let created_ms = fields[9]
        .parse::<u64>()
        .map_err(|_| MountPolicyError::MalformedPolicy("invalid portal created_ms"))?;
    let revoked = parse_bool_bit(fields[10])?;
    let guest_portal_path = canonical_portal_guest_path(grant_id, &volume, &canonical_host_path);

    portals.insert(
        grant_id,
        PortalGrant {
            grant_id,
            container_id,
            volume,
            canonical_host_path,
            guest_portal_path,
            scope,
            access,
            lifetime,
            created_ms,
            revoked,
        },
    );
    Ok(())
}

fn parse_bool_bit(raw: &str) -> Result<bool, MountPolicyError> {
    match raw {
        "1" => Ok(true),
        "0" => Ok(false),
        _ => Err(MountPolicyError::MalformedPolicy(
            "expected boolean bit 0 or 1",
        )),
    }
}

fn write_percent_encoded(out: &mut String, raw: &str) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let bytes = raw.as_bytes();
    let mut clean_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-') {
            continue;
        }
        out.push_str(&raw[clean_start..i]);
        let esc = [b'%', HEX[(b >> 4) as usize], HEX[(b & 0x0f) as usize]];
        if let Ok(seq) = core::str::from_utf8(&esc) {
            out.push_str(seq);
        }
        clean_start = i + 1;
    }
    out.push_str(&raw[clean_start..]);
}

fn percent_decode_borrowed<'a>(
    raw: &'a str,
    buf: &mut Vec<u8>,
    scratch: &'a mut String,
) -> Result<&'a str, MountPolicyError> {
    let bytes = raw.as_bytes();
    if !bytes.contains(&b'%') {
        return Ok(raw);
    }
    buf.clear();
    buf.reserve(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(MountPolicyError::MalformedPolicy(
                    "truncated percent escape",
                ));
            }
            let hi = hex_nibble(bytes[i + 1])?;
            let lo = hex_nibble(bytes[i + 2])?;
            buf.push((hi << 4) | lo);
            i += 3;
        } else {
            buf.push(bytes[i]);
            i += 1;
        }
    }
    let s = core::str::from_utf8(buf)
        .map_err(|_| MountPolicyError::MalformedPolicy("invalid UTF-8 escape"))?;
    scratch.clear();
    scratch.push_str(s);
    Ok(scratch.as_str())
}

fn hex_nibble(b: u8) -> Result<u8, MountPolicyError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(MountPolicyError::MalformedPolicy("invalid hex escape")),
    }
}
