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
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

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
    validate_raw_path_bytes(raw)?;
    let mut out = String::new();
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
    Ok(out)
}

/// Canonicalizes a runtime probe path, collapsing `.` and valid `..` while rejecting escapes above `/`.
pub fn canonicalize_probe_path(raw: &str) -> Result<String, MountPolicyError> {
    canonicalize_segments_with(raw, |_| Ok(()))
}

fn canonicalize_segments_with<F>(raw: &str, mut on_dotdot: F) -> Result<String, MountPolicyError>
where
    F: FnMut(&[&str]) -> Result<(), MountPolicyError>,
{
    validate_raw_path_bytes(raw)?;
    let mut stack: Vec<&str> = Vec::new();
    for seg in raw.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            on_dotdot(&stack)?;
            if stack.pop().is_none() {
                return Err(MountPolicyError::PathTraversal);
            }
            continue;
        }
        stack.push(seg);
    }
    Ok(join_segments(&stack))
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

fn join_segments(segs: &[&str]) -> String {
    if segs.is_empty() {
        return String::from("/");
    }
    let mut out = String::new();
    for seg in segs {
        out.push('/');
        out.push_str(seg);
    }
    out
}

// Component-wise prefix check prevents `/mnt/data2` from matching `/mnt/data`.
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

fn join_host_path(base: &str, rel: &str) -> String {
    if rel.is_empty() {
        return String::from(base);
    }
    if base == "/" {
        return format!("/{rel}");
    }
    format!("{base}/{rel}")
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
    spec.container_id = ContainerId::new(spec.container_id.as_str())?;
    if let Some(ref group) = spec.shared_group
        && !is_valid_safe_token(group, MAX_ID_BYTES)
    {
        return Err(MountPolicyError::InvalidSharedGroup);
    }
    if spec.mounts.len() > MAX_MOUNTS_PER_CONTAINER {
        return Err(MountPolicyError::TooManyMounts);
    }
    for rule in &mut spec.mounts {
        rule.volume = VolumeId::new(rule.volume.as_str())?;
        rule.host_subpath = canonicalize_strict_path(&rule.host_subpath)?;
        rule.guest_mount_path = canonicalize_strict_path(&rule.guest_mount_path)?;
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

fn sanitize_audit_path(raw: &str) -> String {
    let mut out = String::new();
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
    out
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
    format!("{PORTAL_GUEST_ROOT}/{}/{basename}", grant_id.as_u64())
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

fn check_intermediate_traversal_masks(
    spec: &ContainerIsolationSpec,
    portals: &BTreeMap<PortalGrantId, PortalGrant>,
    raw: &str,
) -> Result<String, MountPolicyError> {
    canonicalize_segments_with(raw, |stack| {
        // Traversing out of a hidden mount mask or single-file portal must fail closed.
        let current = join_segments(stack);
        if let Some(rule) = most_specific_bind_rule(&spec.mounts, &current)
            && rule.access == MountAccess::Hidden
        {
            return Err(MountPolicyError::PathTraversal);
        }
        if portals.values().any(|g| {
            g.scope == PortalScope::SingleFile
                && g.container_id == spec.container_id
                && g.guest_portal_path == current
        }) {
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

fn resolve_portal_target(
    portals: &BTreeMap<PortalGrantId, PortalGrant>,
    container_id: &ContainerId,
    canon_guest: &str,
    op: AccessOp,
    now_ms: u64,
    resolved_symlink_target: Option<&str>,
) -> Result<AuthorizedHostTarget, MountPolicyError> {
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
    if &grant.container_id != container_id {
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

    let host_path = match grant.scope {
        PortalScope::SingleFile => {
            if !rel.is_empty() || !matches!(op, AccessOp::Read | AccessOp::Write) {
                return Err(MountPolicyError::OutsidePortalScope);
            }
            if resolved_symlink_target.is_some() {
                return Err(MountPolicyError::SymlinkEscape);
            }
            grant.canonical_host_path.clone()
        }
        PortalScope::DirectoryTree => {
            if rel.is_empty() && op.is_mutating() {
                return Err(MountPolicyError::OutsidePortalScope);
            }
            match resolved_symlink_target {
                None => join_host_path(&grant.canonical_host_path, rel),
                Some(sym_raw) => {
                    let sym_canon = canonicalize_probe_path(sym_raw)
                        .map_err(|_| MountPolicyError::SymlinkEscape)?;
                    if strip_component_prefix(&sym_canon, &grant.canonical_host_path).is_none() {
                        return Err(MountPolicyError::SymlinkEscape);
                    }
                    sym_canon
                }
            }
        }
    };

    Ok(AuthorizedHostTarget {
        container_id: container_id.clone(),
        volume: grant.volume.clone(),
        host_path,
        guest_path: String::from(canon_guest),
        effective_access: grant.access,
        via_portal_id: Some(grant.grant_id),
    })
}

fn resolve_bind_target(
    spec: &ContainerIsolationSpec,
    canon_guest: &str,
    op: AccessOp,
    resolved_symlink_target: Option<&str>,
) -> Result<AuthorizedHostTarget, MountPolicyError> {
    let rule = most_specific_bind_rule(&spec.mounts, canon_guest)
        .ok_or(MountPolicyError::NotMountedOrHidden)?;
    if rule.access == MountAccess::Hidden {
        return Err(MountPolicyError::NotMountedOrHidden);
    }
    let rel = strip_component_prefix(canon_guest, &rule.guest_mount_path)
        .ok_or(MountPolicyError::NotMountedOrHidden)?;

    let (host_path, effective_access) = match resolved_symlink_target {
        None => (join_host_path(&rule.host_subpath, rel), rule.access),
        Some(sym_raw) => {
            if !rule.follow_symlinks_within_root {
                return Err(MountPolicyError::SymlinkEscape);
            }
            let sym_canon =
                canonicalize_probe_path(sym_raw).map_err(|_| MountPolicyError::SymlinkEscape)?;
            if strip_component_prefix(&sym_canon, &rule.host_subpath).is_none() {
                return Err(MountPolicyError::SymlinkEscape);
            }
            let access = effective_nested_host_access(spec, rule, &sym_canon)?;
            (sym_canon, access)
        }
    };

    if !effective_access.allows_op(op) {
        return Err(MountPolicyError::AccessDenied {
            required: op,
            actual: effective_access,
        });
    }

    Ok(AuthorizedHostTarget {
        container_id: spec.container_id.clone(),
        volume: rule.volume.clone(),
        host_path,
        guest_path: String::from(canon_guest),
        effective_access,
        via_portal_id: None,
    })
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
        let expired_or_revoked: Vec<PortalGrantId> = self
            .portals
            .iter()
            .filter_map(|(&id, g)| {
                if g.revoked || !g.lifetime.is_active(g.created_ms, now_ms) {
                    Some(id)
                } else {
                    None
                }
            })
            .collect();
        for id in expired_or_revoked {
            self.portals.remove(&id);
        }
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

    /// Resolves and authorizes `guest_path` for `container_id` and `op`, recording an audit receipt.
    pub fn authorize_guest_path(
        &mut self,
        container_id: &ContainerId,
        guest_path: &str,
        op: AccessOp,
        now_ms: u64,
        resolved_symlink_target: Option<&str>,
    ) -> Result<AuthorizedHostTarget, MountPolicyError> {
        let result = self.authorize_inner(
            container_id,
            guest_path,
            op,
            now_ms,
            resolved_symlink_target,
        );
        self.push_audit(container_id, guest_path, op, now_ms, &result);
        result
    }

    fn authorize_inner(
        &self,
        container_id: &ContainerId,
        guest_path: &str,
        op: AccessOp,
        now_ms: u64,
        resolved_symlink_target: Option<&str>,
    ) -> Result<AuthorizedHostTarget, MountPolicyError> {
        let spec = self
            .containers
            .get(container_id)
            .ok_or(MountPolicyError::UnknownContainer)?;
        let canon_guest = check_intermediate_traversal_masks(spec, &self.portals, guest_path)?;
        if strip_component_prefix(&canon_guest, "/run/cranos").is_some()
            || canon_guest == "/run"
            || canon_guest == "/"
        {
            if strip_component_prefix(&canon_guest, PORTAL_GUEST_ROOT).is_some() {
                return resolve_portal_target(
                    &self.portals,
                    container_id,
                    &canon_guest,
                    op,
                    now_ms,
                    resolved_symlink_target,
                );
            }
            return Err(MountPolicyError::NotMountedOrHidden);
        }
        resolve_bind_target(spec, &canon_guest, op, resolved_symlink_target)
    }

    fn push_audit(
        &mut self,
        container_id: &ContainerId,
        guest_path: &str,
        op: AccessOp,
        now_ms: u64,
        result: &Result<AuthorizedHostTarget, MountPolicyError>,
    ) {
        if self.audit_log.len() >= MAX_AUDIT_ENTRIES {
            self.audit_log.pop_front();
        }
        let seq = self.next_audit_seq;
        self.next_audit_seq = self.next_audit_seq.saturating_add(1);
        let entry = match result {
            Ok(target) => MountAuditEntry {
                seq,
                now_ms,
                container_id: container_id.clone(),
                guest_path: target.guest_path.clone(),
                op,
                decision: MountAuditDecision::Allowed,
                volume: Some(target.volume.clone()),
                resolved_host_path: Some(target.host_path.clone()),
                via_portal_id: target.via_portal_id,
            },
            Err(err) => MountAuditEntry {
                seq,
                now_ms,
                container_id: container_id.clone(),
                guest_path: sanitize_audit_path(guest_path),
                op,
                decision: MountAuditDecision::Denied(err.clone()),
                volume: None,
                resolved_host_path: None,
                via_portal_id: None,
            },
        };
        self.audit_log.push_back(entry);
    }

    /// Returns the transparent active mount and portal visibility view for `container_id`.
    pub fn list_visible_mounts(
        &self,
        container_id: &ContainerId,
        now_ms: u64,
    ) -> Result<ContainerVisibilityReport, MountPolicyError> {
        let spec = self
            .containers
            .get(container_id)
            .ok_or(MountPolicyError::UnknownContainer)?
            .clone();
        let mut visible_mounts = Vec::new();
        for rule in &spec.mounts {
            if rule.access == MountAccess::Hidden {
                continue;
            }
            visible_mounts.push(VisibleMountSummary {
                guest_path: rule.guest_mount_path.clone(),
                volume: rule.volume.clone(),
                host_subpath: rule.host_subpath.clone(),
                access: rule.access,
                kind: VisibleMountKind::BindMount,
                scope: None,
                follow_symlinks_within_root: rule.follow_symlinks_within_root,
            });
        }
        for grant in self.portals.values() {
            if &grant.container_id != container_id
                || grant.revoked
                || !grant.lifetime.is_active(grant.created_ms, now_ms)
            {
                continue;
            }
            visible_mounts.push(VisibleMountSummary {
                guest_path: grant.guest_portal_path.clone(),
                volume: grant.volume.clone(),
                host_subpath: grant.canonical_host_path.clone(),
                access: grant.access,
                kind: VisibleMountKind::Portal(grant.grant_id),
                scope: Some(grant.scope),
                follow_symlinks_within_root: grant.scope == PortalScope::DirectoryTree,
            });
        }
        visible_mounts.sort_by(|a, b| a.guest_path.cmp(&b.guest_path));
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

    /// Serializes registered container policies and portal grants into a deterministic text schema.
    pub fn encode_policy(&self) -> String {
        let mut out = format!("{POLICY_HEADER}\nNEXT_PORTAL_ID {}\n", self.next_portal_id);
        for spec in self.containers.values() {
            let group = spec
                .shared_group
                .as_deref()
                .map(percent_encode)
                .unwrap_or_else(|| String::from("-"));
            out.push_str(&format!(
                "CONTAINER {} {} {} {} {} {} {}\n",
                spec.container_id.as_str(),
                group,
                bool_bit(spec.allow_network),
                bool_bit(spec.allow_gpu),
                bool_bit(spec.allow_audio),
                bool_bit(spec.allow_usb),
                bool_bit(spec.persist_home),
            ));
            for rule in &spec.mounts {
                out.push_str(&format!(
                    "MOUNT {} {} {} {} {} {}\n",
                    spec.container_id.as_str(),
                    rule.volume.as_str(),
                    percent_encode(&rule.host_subpath),
                    percent_encode(&rule.guest_mount_path),
                    rule.access.as_str(),
                    bool_bit(rule.follow_symlinks_within_root),
                ));
            }
        }
        for grant in self.portals.values() {
            let (life_kind, life_val) = match grant.lifetime {
                PortalLifetime::UntilContainerExit => ("until_exit", 0),
                PortalLifetime::TtlMs(ms) => ("ttl_ms", ms),
                PortalLifetime::Persistent => ("persistent", 0),
            };
            out.push_str(&format!(
                "PORTAL {} {} {} {} {} {} {} {} {} {}\n",
                grant.grant_id.as_u64(),
                grant.container_id.as_str(),
                grant.volume.as_str(),
                percent_encode(&grant.canonical_host_path),
                grant.scope.as_str(),
                grant.access.as_str(),
                life_kind,
                life_val,
                grant.created_ms,
                bool_bit(grant.revoked),
            ));
        }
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
        let next_fields: Vec<&str> = next_line.split(' ').collect();
        if next_fields.len() != 2 || next_fields[0] != "NEXT_PORTAL_ID" {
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

        for line in lines {
            let fields: Vec<&str> = line.split(' ').collect();
            match fields.first().copied() {
                Some("CONTAINER") => decode_container_record(&fields, &mut containers)?,
                Some("MOUNT") => decode_mount_record(&fields, &mut containers)?,
                Some("PORTAL") => {
                    decode_portal_record(&fields, next_portal_id, &containers, &mut portals)?
                }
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

fn decode_container_record(
    fields: &[&str],
    containers: &mut BTreeMap<ContainerId, ContainerIsolationSpec>,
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
        let decoded = percent_decode(fields[2])?;
        if !is_valid_safe_token(&decoded, MAX_ID_BYTES) {
            return Err(MountPolicyError::InvalidSharedGroup);
        }
        Some(decoded)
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
    let host_subpath = canonicalize_strict_path(&percent_decode(fields[3])?)?;
    let guest_mount_path = canonicalize_strict_path(&percent_decode(fields[4])?)?;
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
    let canonical_host_path = canonicalize_strict_path(&percent_decode(fields[4])?)?;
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

const fn bool_bit(val: bool) -> &'static str {
    if val { "1" } else { "0" }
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

fn percent_encode(raw: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
    }
    out
}

fn percent_decode(raw: &str) -> Result<String, MountPolicyError> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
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
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| MountPolicyError::MalformedPolicy("invalid UTF-8 escape"))
}

fn hex_nibble(b: u8) -> Result<u8, MountPolicyError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(MountPolicyError::MalformedPolicy("invalid hex escape")),
    }
}
