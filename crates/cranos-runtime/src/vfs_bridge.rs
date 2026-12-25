//! Host-mediated VFS protocol (`HC_VFS_RO = 0xC4A0_0012`) with bulk 1 MiB transfers,
//! per-container capability mounts, and unlimited zero-copy file/directory grants.
//!
//! Every Linux container runs with a strictly scoped VFS lease:
//! - `/grants/<id>/<name>[/...]` exposes only files or directory trees explicitly granted
//!   to that container by the user via CranOS Files & Search (zero copying, no size cap).
//! - `/mounts/<alias>[/...]` exposes only host folders configured in that container's policy
//!   (e.g. `steamwin=/ntfs2/steamwin:cow`), preventing traversal outside the configured subtree.
//! - `/vol0..N`, `/ntfs0..N`, `/esp0`, `/data`, `/exfat0..N`, `/iso0..N`, `/ram` are exposed
//!   only when `+vfs=ro` is explicitly granted, with restricted credential paths stripped.

use alloc::{format, string::String, vec::Vec};

use crate::unsaved_files::Unsaved;
use crate::wifi::storage::is_restricted_secret_path;

/// VMMCALL hypercall number for host VFS RPC (`VFS1` RO and `VFS2` POSIX RO+RW).
pub const HC_VFS_RO: u64 = 0xC4A0_0012;
/// Magic word `"VFS1"` in little-endian (`0x5646_5331`, legacy read-only framing).
pub const VFS_MAGIC: u32 = 0x5646_5331;
/// Magic word `"VFS2"` in little-endian (`0x5646_5332`, full POSIX RO+RW framing).
pub const VFS2_MAGIC: u32 = 0x5646_5332;
/// Fixed wire header size in bytes (`magic`, `op`, `status`, `arg0`, `arg1`, `payload_len`, `aux0`, `aux1`).
pub const HEADER_BYTES: usize = 32;
/// Legacy single-page request/response buffer size (4 KiB).
pub const MAX_VFS_BUF_BYTES: usize = 4096;
/// Legacy single-page payload cap.
pub const MAX_VFS_PAYLOAD_BYTES: usize = 3840;
/// Maximum multi-page bulk shared buffer passed across `HC_VFS_RO` (1 MiB).
pub const MAX_VFS_BULK_BUF_BYTES: usize = 1024 * 1024;
/// Maximum payload bytes returned in one bulk `HC_VFS_RO` hypercall.
pub const MAX_VFS_BULK_PAYLOAD_BYTES: usize = MAX_VFS_BULK_BUF_BYTES - HEADER_BYTES;
/// Maximum UTF-8 guest VFS path length.
pub const MAX_VFS_PATH_BYTES: usize = 512;
/// Maximum static host mounts configured on a single container.
pub const MAX_CONTAINER_MOUNTS: usize = 8;
/// Maximum simultaneous on-demand file/directory grants per container session.
pub const MAX_DYNAMIC_GRANTS: usize = 64;

pub const OP_STAT: u16 = 1;
pub const OP_READDIR: u16 = 2;
pub const OP_READ: u16 = 3;
pub const OP_WRITE: u16 = 4;
pub const OP_CREATE: u16 = 5;
pub const OP_MKDIR: u16 = 6;
pub const OP_UNLINK: u16 = 7;
pub const OP_RMDIR: u16 = 8;
pub const OP_RENAME: u16 = 9;
pub const OP_TRUNCATE: u16 = 10;
pub const OP_CHMOD: u16 = 11;
pub const OP_SYMLINK: u16 = 12;
pub const OP_READLINK: u16 = 13;
pub const OP_STATFS: u16 = 14;
pub const OP_FSYNC: u16 = 15;
pub const OP_UTIMENS: u16 = 16;
pub const OP_FALLOCATE: u16 = 17;
/// The desktop asks for the mark of a home folder, see [`crate::home_mark`]. No guest can send it.
pub const OP_HOME_MARK: u16 = 18;
/// The desktop writes this file past its file system, or it stops doing so.
pub const OP_CLAIM_FILE: u16 = 19;
/// Only the desktop sends this request. A new complete file becomes the document in one step.
pub const OP_REPLACE: u16 = 20;
/// `OP_REPLACE`: the old content gets the name of the new file. The answer is 1 when it has it.
pub const REPLACE_KEEP_OLD: u32 = 1;
/// `OP_REPLACE`: the answer can come before a flush of the disk. After a loss of power the document has its old or its
/// new content.
pub const REPLACE_LATER: u32 = 2;
/// Only the desktop sends this request. All changes of the volume from before the first request with the
/// number in `arg0` come to the disk. The answer is [`STATUS_EAGAIN`] until the disk has them.
pub const OP_SYNC_VOLUME: u16 = 21;
/// Asks the storage service to mount a partition after its start, because its disk gave no answer before.
/// The payload is the serial text of the partition. `aux0` of the answer is 1 for a writable volume.
pub const OP_OPEN_VOLUME: u16 = 22;
/// `OP_STAT`: the bridge in the guest can save a document. It says so in each request, because a
/// program from kept memory can come back with an older bridge.
pub const STAT_CAN_SAVE: u64 = 1;
/// Service-internal opcode instructing `storage-service` to `sync()` and cleanly `umount` all volumes.
pub const OP_SYNC_UNMOUNT: u16 = 250;

pub const STATUS_OK: i16 = 0;
pub const STATUS_EPERM: i16 = -1;
pub const STATUS_ENOENT: i16 = -2;
pub const STATUS_EIO: i16 = -5;
pub const STATUS_EAGAIN: i16 = -11;
pub const STATUS_EACCES: i16 = -13;
pub const STATUS_EBUSY: i16 = -16;
pub const STATUS_EEXIST: i16 = -17;
pub const STATUS_EXDEV: i16 = -18;
pub const STATUS_ENOTDIR: i16 = -20;
pub const STATUS_EISDIR: i16 = -21;
pub const STATUS_EINVAL: i16 = -22;
pub const STATUS_ENOSPC: i16 = -28;
pub const STATUS_EROFS: i16 = -30;
pub const STATUS_ENOTEMPTY: i16 = -39;
pub const STATUS_ENOSYS: i16 = -38;
pub const STATUS_ESTALE: i16 = -116;
pub const STATUS_EDQUOT: i16 = -122;

pub const FLAG_IS_DIR: u32 = 1 << 0;
pub const FLAG_IS_SYMLINK: u32 = 1 << 1;
pub const FLAG_WRITABLE: u32 = 1 << 2;
/// Only in the answer for the home of a guest. No other running guest and no other folder of this guest can
/// change this home. The guest can then keep its writes for a moment, as it does for a disk.
pub const FLAG_ONE_WRITER: u32 = 1 << 3;

/// A place on a volume that a running guest can use.
#[derive(Clone, Copy, Debug)]
pub struct UsedPlace<'a> {
    pub vol: &'a str,
    pub path: &'a str,
    pub writable: bool,
    /// The guest of the home has this place too, in another folder.
    pub own: bool,
}

/// Tells if a guest is the only one that can change its home. `others` has the places of all running guests
/// without the home itself. A second folder of the same guest does not see writes that wait in the first one.
pub fn has_one_writer<'a>(vol: &str, home: &str, others: impl IntoIterator<Item = UsedPlace<'a>>) -> bool {
    let holds = |outer: &str, inner: &str| {
        inner.strip_prefix(outer.trim_end_matches('/')).is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
    };
    !others.into_iter().any(|place| {
        place.vol == vol && (place.writable || place.own) && (holds(place.path, home) || holds(home, place.path))
    })
}

/// Access mode for a configured container host mount (`+mount=<alias>=<host_path>:<mode>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MountMode {
    /// Strict read-only bind of the host subtree.
    ReadOnly,
    /// Read-only host subtree layered beneath a container-private writable CoW overlay.
    CopyOnWrite,
    /// Direct host read/write (reserved for single-owner multi-FS RW provider).
    ReadWrite,
}

impl MountMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "ro",
            Self::CopyOnWrite => "cow",
            Self::ReadWrite => "rw",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "ro" => Some(Self::ReadOnly),
            "cow" => Some(Self::CopyOnWrite),
            "rw" => Some(Self::ReadWrite),
            _ => None,
        }
    }
}

/// Static host directory mount explicitly permitted for a container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContainerMount {
    pub alias: String,
    pub host_path: String,
    pub mode: MountMode,
}

impl ContainerMount {
    /// Validates alias syntax, canonical host path safety, and secret-file exclusion.
    pub fn validate(&self) -> Result<(), &'static str> {
        if !valid_mount_alias(&self.alias) {
            return Err("invalid container mount alias");
        }
        if self.host_path.is_empty()
            || self.host_path.len() > 256
            || self
                .host_path
                .bytes()
                .any(|b| b.is_ascii_control() || b == b' ' || b == b'+' || b == b':' || b == b'=')
        {
            return Err("invalid container mount host path");
        }
        let target = parse_host_path(&self.host_path).map_err(|_| "invalid container mount host path")?;
        if matches!(target, HostVfsTarget::VirtualRoot) {
            return Err("container mount must select a specific host volume or directory");
        }
        Ok(())
    }
}

pub fn valid_mount_alias(alias: &str) -> bool {
    !alias.is_empty()
        && alias.len() <= 32
        && alias.as_bytes()[0].is_ascii_alphanumeric()
        && alias
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

/// Live capability grant for one file or directory tree opened into a container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DynamicGrant {
    pub id: u64,
    pub display_name: String,
    pub target: HostVfsTarget,
    pub is_dir: bool,
    pub writable: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VfsRequest {
    Stat { path: String },
    ReadDir { path: String, cursor: u64 },
    Read { path: String, offset: u64, max_len: u32 },
}

/// Full POSIX RO+RW request decoded from a `VFS2` (or legacy `VFS1`) shared-memory RPC buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Vfs2Request {
    /// `can_save` tells if the bridge can save a document.
    Stat { path: String, can_save: bool },
    ReadDir { path: String, cursor: u64 },
    Read { path: String, offset: u64, max_len: u32, unsaved: Unsaved },
    Write { path: String, offset: u64, flags: u32, data: Vec<u8>, unsaved: Unsaved },
    Create { path: String, mode: u32, flags: u32 },
    Mkdir { path: String, mode: u32 },
    Unlink { path: String },
    Rmdir { path: String },
    Rename { old_path: String, new_path: String, flags: u32 },
    Truncate { path: String, size: u64, unsaved: Unsaved },
    Chmod { path: String, mode: u32 },
    Symlink { link_path: String, target: String },
    Readlink { path: String },
    StatFs { path: String },
    Fsync { path: String, unsaved: Unsaved },
    Utimens { path: String, mtime_sec: u64, mtime_nsec: u32 },
    Fallocate { path: String, offset: u64, len: u64, mode: u32, unsaved: Unsaved },
}

impl Vfs2Request {
    /// The changes of the file that no save to the drive followed. A crash of the storage service can take
    /// them. The bridge knows them only for the open file, or for a save of the whole file. An older
    /// bridge sends none.
    pub const fn unsaved(&self) -> Unsaved {
        match self {
            Self::Read { unsaved, .. }
            | Self::Write { unsaved, .. }
            | Self::Truncate { unsaved, .. }
            | Self::Fallocate { unsaved, .. }
            | Self::Fsync { unsaved, .. } => *unsaved,
            _ => Unsaved::NONE,
        }
    }

    pub const fn opcode(&self) -> u16 {
        match self {
            Self::Stat { .. } => OP_STAT,
            Self::ReadDir { .. } => OP_READDIR,
            Self::Read { .. } => OP_READ,
            Self::Write { .. } => OP_WRITE,
            Self::Create { .. } => OP_CREATE,
            Self::Mkdir { .. } => OP_MKDIR,
            Self::Unlink { .. } => OP_UNLINK,
            Self::Rmdir { .. } => OP_RMDIR,
            Self::Rename { .. } => OP_RENAME,
            Self::Truncate { .. } => OP_TRUNCATE,
            Self::Chmod { .. } => OP_CHMOD,
            Self::Symlink { .. } => OP_SYMLINK,
            Self::Readlink { .. } => OP_READLINK,
            Self::StatFs { .. } => OP_STATFS,
            Self::Fsync { .. } => OP_FSYNC,
            Self::Utimens { .. } => OP_UTIMENS,
            Self::Fallocate { .. } => OP_FALLOCATE,
        }
    }

    pub const fn is_mutating(&self) -> bool {
        !matches!(
            self,
            Self::Stat { .. }
                | Self::ReadDir { .. }
                | Self::Read { .. }
                | Self::Readlink { .. }
                | Self::StatFs { .. }
        )
    }
}

/// Filesystem capacity summary returned by `OP_STATFS` (48 bytes LE).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VfsStatFs {
    pub blocks: u64,
    pub bfree: u64,
    pub bavail: u64,
    pub files: u64,
    pub ffree: u64,
    pub bsize: u64,
}

impl VfsStatFs {
    pub fn to_le_bytes(self) -> [u8; 48] {
        let mut out = [0u8; 48];
        out[0..8].copy_from_slice(&self.blocks.to_le_bytes());
        out[8..16].copy_from_slice(&self.bfree.to_le_bytes());
        out[16..24].copy_from_slice(&self.bavail.to_le_bytes());
        out[24..32].copy_from_slice(&self.files.to_le_bytes());
        out[32..40].copy_from_slice(&self.ffree.to_le_bytes());
        out[40..48].copy_from_slice(&self.bsize.to_le_bytes());
        out
    }

    pub fn from_le_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < 48 {
            return None;
        }
        Some(Self {
            blocks: u64::from_le_bytes(src[0..8].try_into().ok()?),
            bfree: u64::from_le_bytes(src[8..16].try_into().ok()?),
            bavail: u64::from_le_bytes(src[16..24].try_into().ok()?),
            files: u64::from_le_bytes(src[24..32].try_into().ok()?),
            ffree: u64::from_le_bytes(src[32..40].try_into().ok()?),
            bsize: u64::from_le_bytes(src[40..48].try_into().ok()?),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VfsDirEntry {
    pub name: String,
    pub is_dir: bool,
    pub size: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostVfsTarget {
    VirtualRoot,
    Ext4 { path: String, is_root: bool },
    Ntfs { path: String, is_root: bool },
    Btrfs { path: String, is_root: bool },
    Xfs { path: String, is_root: bool },
    Vfat { path: String, is_root: bool },
    F2fs { path: String, is_root: bool },
    Esp { rel: String, is_root: bool },
    Data { rel: String, is_root: bool },
    Exfat { path: String, is_root: bool },
    Iso { path: String, is_root: bool },
    /// A volume of a USB stick. Only its storage service can read it. See [`crate::sticks`].
    Usb { path: String, is_root: bool },
    Ram { path: String, is_root: bool },
}

impl HostVfsTarget {
    /// Decomposes a physical-partition host target into `(vol_name, rel_path)` for
    /// routing through the isolated `storage-service` VM (e.g. `("ntfs2", "/steamwin")`).
    /// Returns `None` for virtual/host-only targets (`VirtualRoot`, `Esp`, `Data`, `Ram`).
    pub fn service_path(&self) -> Option<(String, String)> {
        match self {
            Self::Ext4 { path, .. } => {
                let (vol, rest) = path.split_once(':')?;
                let rel = if rest.is_empty() || rest == "/" {
                    String::from("/")
                } else if rest.starts_with('/') {
                    String::from(rest)
                } else {
                    format!("/{rest}")
                };
                Some((String::from(vol), rel))
            }
            Self::Ntfs { path, .. }
            | Self::Btrfs { path, .. }
            | Self::Xfs { path, .. }
            | Self::Vfat { path, .. }
            | Self::F2fs { path, .. }
            | Self::Exfat { path, .. }
            | Self::Iso { path, .. }
            | Self::Usb { path, .. } => {
                let trimmed = path.trim_start_matches('/');
                let (vol, rest) = match trimmed.split_once('/') {
                    Some((v, r)) => (v, r),
                    None => (trimmed, ""),
                };
                if vol.is_empty() {
                    return None;
                }
                let rel = if rest.is_empty() {
                    String::from("/")
                } else {
                    format!("/{rest}")
                };
                Some((String::from(vol), rel))
            }
            Self::VirtualRoot | Self::Esp { .. } | Self::Data { .. } | Self::Ram { .. } => None,
        }
    }
}

/// Resolved target inside a container's scoped VFS namespace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScopedVfsTarget {
    /// Container VFS root (`/`) showing only granted namespaces (`home`, `grants`, `mounts`, and ambient roots if `full_ro`).
    ScopedRoot,
    /// Dynamic Files-open grant directory (`/grants`).
    GrantsRoot,
    /// Per-grant container directory (`/grants/<id>`) holding `<display_name>`.
    GrantIdDir { id: u64 },
    /// Configured container mount directory (`/mounts`).
    MountsRoot,
    /// Resolved host filesystem object (file or directory).
    Host(HostVfsTarget),
}

/// Resolved scoped VFS target paired with its effective container write permission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopedAccess {
    pub target: ScopedVfsTarget,
    pub writable: bool,
    /// How many segments at the end of the target path the guest chose. The segments before them
    /// name the granted folder.
    pub below: usize,
}

/// A path for `storage-service`. The first `base` bytes name the granted folder. The guest chose
/// the rest and can create links there, so the service follows no link after `base`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServicePath {
    pub vol: String,
    pub path: String,
    pub base: u32,
}

impl ScopedAccess {
    /// Returns `None` for a target that `storage-service` cannot hold.
    pub fn service_path(&self) -> Option<ServicePath> {
        let ScopedVfsTarget::Host(host) = &self.target else {
            return None;
        };
        let (vol, rel) = host.service_path()?;
        let path = format!("/{vol}{rel}");
        let base = (0..self.below).try_fold(path.len(), |end, _| path[..end].rfind('/'))?;
        Some(ServicePath { vol, path, base: base as u32 })
    }

    /// Returns the path for a request that writes.
    pub fn writable_path(&self) -> Result<ServicePath, i16> {
        if !self.writable {
            return Err(STATUS_EROFS);
        }
        self.service_path().ok_or(STATUS_EROFS)
    }

    /// Returns the path for a request that creates, removes or renames an entry. The granted folder
    /// belongs to the host. A guest that replaces it by a link could leave it.
    pub fn entry_path(&self) -> Result<ServicePath, i16> {
        let path = self.writable_path()?;
        if self.below == 0 { Err(STATUS_EACCES) } else { Ok(path) }
    }
}

fn split_clean_segments(raw: &str) -> Result<Vec<&str>, i16> {
    if raw.is_empty()
        || raw.len() > MAX_VFS_PATH_BYTES
        || !raw.starts_with('/')
        || raw.bytes().any(|b| b == 0 || b == b'\\')
    {
        return Err(STATUS_EINVAL);
    }
    let mut parts: Vec<&str> = Vec::new();
    for seg in raw.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(STATUS_EACCES);
        }
        parts.push(seg);
    }
    Ok(parts)
}

fn check_secret_segments(segs: &[&str]) -> Result<(), i16> {
    if segs.iter().any(|seg| is_restricted_secret_path(seg)) {
        return Err(STATUS_EACCES);
    }
    let joined = segs.join("/");
    if !joined.is_empty() && is_restricted_secret_path(&joined) {
        return Err(STATUS_EACCES);
    }
    Ok(())
}

/// Normalizes a CranOS host path (`vol0:/...`, `/vol0/...`, `/ntfs/ntfs2/...`, `ntfs2:/...`,
/// `/ntfs2/...`, `/esp0/...`, `/esp/...`, `/data/...`, `/exfat0/...`, `/iso0/...`, `/ram/...`)
/// into a canonical guest-style `/<root>/<tail>` string before validating it.
pub fn parse_host_path(raw: &str) -> Result<HostVfsTarget, i16> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > MAX_VFS_PATH_BYTES
        || trimmed.bytes().any(|b| b == 0 || b == b'\\')
    {
        return Err(STATUS_EINVAL);
    }
    let normalized = if let Some((prefix, rest)) = trimmed.split_once(':') {
        let tail = rest.trim_start_matches('/');
        if tail.is_empty() {
            format!("/{prefix}")
        } else {
            format!("/{prefix}/{tail}")
        }
    } else if let Some(rest) = trimmed.strip_prefix("/ntfs/") {
        if rest.starts_with("ntfs") {
            format!("/{rest}")
        } else {
            String::from(trimmed)
        }
    } else if trimmed == "/esp" {
        String::from("/esp0")
    } else if let Some(rest) = trimmed.strip_prefix("/esp/") {
        format!("/esp0/{rest}")
    } else {
        String::from(trimmed)
    };
    map_guest_vfs_path(&normalized)
}

/// Validates and maps a guest VFS path (`/`, `/vol0/...`, `/ntfs0/...`, `/esp0/...`,
/// `/data/...`, `/exfat0/...`, `/iso0/...`, `/ram/...`) into a CranOS host target,
/// rejecting traversal and restricted secret files.
pub fn map_guest_vfs_path(raw: &str) -> Result<HostVfsTarget, i16> {
    let parts = split_clean_segments(raw)?;
    if parts.is_empty() {
        return Ok(HostVfsTarget::VirtualRoot);
    }
    map_mount_and_tail(parts[0], &parts[1..])
}

fn map_mount_and_tail(mount: &str, tail: &[&str]) -> Result<HostVfsTarget, i16> {
    check_secret_segments(tail)?;
    let joined_tail = tail.join("/");

    if let Some(num) = mount.strip_prefix("vol")
        && is_ascii_digits(num)
    {
        let path = if joined_tail.is_empty() {
            format!("vol{num}:/")
        } else {
            format!("vol{num}:/{joined_tail}")
        };
        return Ok(HostVfsTarget::Ext4 {
            path,
            is_root: joined_tail.is_empty(),
        });
    }
    if let Some(num) = mount.strip_prefix("ntfs")
        && is_ascii_digits(num)
    {
        let path = if joined_tail.is_empty() {
            format!("/ntfs{num}/")
        } else {
            format!("/ntfs{num}/{joined_tail}")
        };
        return Ok(HostVfsTarget::Ntfs {
            path,
            is_root: joined_tail.is_empty(),
        });
    }
    if let Some(num) = mount.strip_prefix("btrfs")
        && is_ascii_digits(num)
    {
        let path = if joined_tail.is_empty() {
            format!("/btrfs{num}/")
        } else {
            format!("/btrfs{num}/{joined_tail}")
        };
        return Ok(HostVfsTarget::Btrfs {
            path,
            is_root: joined_tail.is_empty(),
        });
    }
    if let Some(num) = mount.strip_prefix("xfs")
        && is_ascii_digits(num)
    {
        let path = if joined_tail.is_empty() {
            format!("/xfs{num}/")
        } else {
            format!("/xfs{num}/{joined_tail}")
        };
        return Ok(HostVfsTarget::Xfs {
            path,
            is_root: joined_tail.is_empty(),
        });
    }
    if let Some(num) = mount.strip_prefix("vfat")
        && is_ascii_digits(num)
    {
        let path = if joined_tail.is_empty() {
            format!("/vfat{num}/")
        } else {
            format!("/vfat{num}/{joined_tail}")
        };
        return Ok(HostVfsTarget::Vfat {
            path,
            is_root: joined_tail.is_empty(),
        });
    }
    if let Some(num) = mount.strip_prefix("f2fs")
        && is_ascii_digits(num)
    {
        let path = if joined_tail.is_empty() {
            format!("/f2fs{num}/")
        } else {
            format!("/f2fs{num}/{joined_tail}")
        };
        return Ok(HostVfsTarget::F2fs {
            path,
            is_root: joined_tail.is_empty(),
        });
    }
    if mount == "esp0" {
        let rel = if joined_tail.is_empty() {
            String::from("/")
        } else {
            format!("/{joined_tail}")
        };
        if is_restricted_secret_path(&rel) {
            return Err(STATUS_EACCES);
        }
        return Ok(HostVfsTarget::Esp {
            rel,
            is_root: joined_tail.is_empty(),
        });
    }
    if mount == "data" {
        let rel = if joined_tail.is_empty() {
            String::from("/data")
        } else {
            format!("/data/{joined_tail}")
        };
        if is_restricted_secret_path(&rel) {
            return Err(STATUS_EACCES);
        }
        return Ok(HostVfsTarget::Data {
            rel,
            is_root: joined_tail.is_empty(),
        });
    }
    if let Some(num) = mount.strip_prefix("exfat")
        && is_ascii_digits(num)
    {
        let path = if joined_tail.is_empty() {
            format!("/exfat{num}/")
        } else {
            format!("/exfat{num}/{joined_tail}")
        };
        return Ok(HostVfsTarget::Exfat {
            path,
            is_root: joined_tail.is_empty(),
        });
    }
    if let Some(num) = mount.strip_prefix("iso")
        && is_ascii_digits(num)
    {
        let path = if joined_tail.is_empty() {
            format!("/iso{num}/")
        } else {
            format!("/iso{num}/{joined_tail}")
        };
        return Ok(HostVfsTarget::Iso {
            path,
            is_root: joined_tail.is_empty(),
        });
    }
    if let Some(num) = mount.strip_prefix(crate::sticks::PREFIX)
        && is_ascii_digits(num)
    {
        let path = format!("/{mount}/{joined_tail}");
        return Ok(HostVfsTarget::Usb { path, is_root: joined_tail.is_empty() });
    }
    if mount == "ram" {
        let path = if joined_tail.is_empty() {
            String::from("/ram")
        } else {
            format!("/ram/{joined_tail}")
        };
        return Ok(HostVfsTarget::Ram {
            path,
            is_root: joined_tail.is_empty(),
        });
    }
    Err(STATUS_ENOENT)
}

/// Safely joins validated child segments beneath an existing `HostVfsTarget`.
pub fn join_host_subpath(base: &HostVfsTarget, tail: &[&str]) -> Result<HostVfsTarget, i16> {
    if tail.is_empty() {
        return Ok(base.clone());
    }
    check_secret_segments(tail)?;
    let suffix = tail.join("/");
    match base {
        HostVfsTarget::VirtualRoot => Err(STATUS_EACCES),
        HostVfsTarget::Ext4 { path, is_root } => {
            let joined = if *is_root || path.ends_with('/') {
                format!("{path}{suffix}")
            } else {
                format!("{path}/{suffix}")
            };
            Ok(HostVfsTarget::Ext4 {
                path: joined,
                is_root: false,
            })
        }
        HostVfsTarget::Ntfs { path, is_root } => {
            let joined = if *is_root || path.ends_with('/') {
                format!("{path}{suffix}")
            } else {
                format!("{path}/{suffix}")
            };
            Ok(HostVfsTarget::Ntfs {
                path: joined,
                is_root: false,
            })
        }
        HostVfsTarget::Btrfs { path, is_root } => {
            let joined = if *is_root || path.ends_with('/') {
                format!("{path}{suffix}")
            } else {
                format!("{path}/{suffix}")
            };
            Ok(HostVfsTarget::Btrfs {
                path: joined,
                is_root: false,
            })
        }
        HostVfsTarget::Xfs { path, is_root } => {
            let joined = if *is_root || path.ends_with('/') {
                format!("{path}{suffix}")
            } else {
                format!("{path}/{suffix}")
            };
            Ok(HostVfsTarget::Xfs {
                path: joined,
                is_root: false,
            })
        }
        HostVfsTarget::Vfat { path, is_root } => {
            let joined = if *is_root || path.ends_with('/') {
                format!("{path}{suffix}")
            } else {
                format!("{path}/{suffix}")
            };
            if is_restricted_secret_path(&joined) {
                return Err(STATUS_EACCES);
            }
            Ok(HostVfsTarget::Vfat {
                path: joined,
                is_root: false,
            })
        }
        HostVfsTarget::F2fs { path, is_root } => {
            let joined = if *is_root || path.ends_with('/') {
                format!("{path}{suffix}")
            } else {
                format!("{path}/{suffix}")
            };
            Ok(HostVfsTarget::F2fs {
                path: joined,
                is_root: false,
            })
        }
        HostVfsTarget::Esp { rel, is_root } => {
            let joined = if *is_root || rel == "/" {
                format!("/{suffix}")
            } else {
                format!("{rel}/{suffix}")
            };
            if is_restricted_secret_path(&joined) {
                return Err(STATUS_EACCES);
            }
            Ok(HostVfsTarget::Esp {
                rel: joined,
                is_root: false,
            })
        }
        HostVfsTarget::Data { rel, .. } => {
            let joined = format!("{rel}/{suffix}");
            if is_restricted_secret_path(&joined) {
                return Err(STATUS_EACCES);
            }
            Ok(HostVfsTarget::Data {
                rel: joined,
                is_root: false,
            })
        }
        HostVfsTarget::Exfat { path, is_root } => {
            let joined = if *is_root || path.ends_with('/') {
                format!("{path}{suffix}")
            } else {
                format!("{path}/{suffix}")
            };
            Ok(HostVfsTarget::Exfat {
                path: joined,
                is_root: false,
            })
        }
        HostVfsTarget::Iso { path, is_root } => {
            let joined = if *is_root || path.ends_with('/') {
                format!("{path}{suffix}")
            } else {
                format!("{path}/{suffix}")
            };
            Ok(HostVfsTarget::Iso {
                path: joined,
                is_root: false,
            })
        }
        HostVfsTarget::Usb { path, .. } => Ok(HostVfsTarget::Usb {
            path: format!("{}/{suffix}", path.trim_end_matches('/')),
            is_root: false,
        }),
        HostVfsTarget::Ram { path, .. } => Ok(HostVfsTarget::Ram {
            path: format!("{path}/{suffix}"),
            is_root: false,
        }),
    }
}

/// Resolves a guest VFS path strictly within one container's authorized capability policy.
pub fn resolve_scoped_path(
    raw: &str,
    full_ro: bool,
    allow_grants: bool,
    mounts: &[ContainerMount],
    grants: &[DynamicGrant],
) -> Result<ScopedVfsTarget, i16> {
    resolve_scoped_access(raw, full_ro, allow_grants, mounts, grants, None).map(|a| a.target)
}

/// Resolves a guest VFS path alongside its exact container write authorization (`writable`),
/// supporting native directory container homes (`/home`), `:rw` mounts, and writable grants.
pub fn resolve_scoped_access(
    raw: &str,
    full_ro: bool,
    allow_grants: bool,
    mounts: &[ContainerMount],
    grants: &[DynamicGrant],
    dir_home: Option<&HostVfsTarget>,
) -> Result<ScopedAccess, i16> {
    let parts = split_clean_segments(raw)?;
    if parts.is_empty() {
        return Ok(ScopedAccess {
            target: ScopedVfsTarget::ScopedRoot,
            writable: false,
            below: 0,
        });
    }

    match parts[0] {
        "home" => {
            let base = dir_home.ok_or(STATUS_ENOENT)?;
            let target = join_host_subpath(base, &parts[1..])?;
            Ok(ScopedAccess {
                target: ScopedVfsTarget::Host(target),
                writable: true,
                below: parts.len() - 1,
            })
        }
        "grants" => {
            if !allow_grants && grants.is_empty() {
                return Err(STATUS_EACCES);
            }
            if parts.len() == 1 {
                return Ok(ScopedAccess {
                    target: ScopedVfsTarget::GrantsRoot,
                    writable: false,
                    below: 0,
                });
            }
            let id = parts[1].parse::<u64>().map_err(|_| STATUS_ENOENT)?;
            let grant = grants.iter().find(|g| g.id == id).ok_or(STATUS_ENOENT)?;
            if parts.len() == 2 {
                return Ok(ScopedAccess {
                    target: ScopedVfsTarget::GrantIdDir { id },
                    writable: false,
                    below: 0,
                });
            }
            if parts[2] != grant.display_name {
                return Err(STATUS_ENOENT);
            }
            let sub = &parts[3..];
            if !sub.is_empty() && !grant.is_dir {
                return Err(STATUS_ENOTDIR);
            }
            let target = join_host_subpath(&grant.target, sub)?;
            Ok(ScopedAccess {
                target: ScopedVfsTarget::Host(target),
                writable: grant.writable,
                below: sub.len(),
            })
        }
        "mounts" => {
            if mounts.is_empty() {
                return Err(STATUS_ENOENT);
            }
            if parts.len() == 1 {
                return Ok(ScopedAccess {
                    target: ScopedVfsTarget::MountsRoot,
                    writable: false,
                    below: 0,
                });
            }
            let alias = parts[1];
            let m = mounts
                .iter()
                .find(|m| m.alias == alias)
                .ok_or(STATUS_ENOENT)?;
            let base = parse_host_path(&m.host_path)?;
            let target = join_host_subpath(&base, &parts[2..])?;
            Ok(ScopedAccess {
                target: ScopedVfsTarget::Host(target),
                writable: m.mode == MountMode::ReadWrite,
                below: parts.len() - 2,
            })
        }
        _ => {
            if !full_ro {
                return Err(STATUS_EACCES);
            }
            Ok(ScopedAccess {
                target: ScopedVfsTarget::Host(map_mount_and_tail(parts[0], &parts[1..])?),
                writable: false,
                below: parts.len() - 1,
            })
        }
    }
}

/// Validates a POSIX rename across two guest paths, requiring both to resolve inside writable
/// host subtrees on the same physical volume (`EXDEV` across volumes, `EROFS` if either is RO).
pub fn resolve_scoped_rename(
    old_raw: &str,
    new_raw: &str,
    full_ro: bool,
    allow_grants: bool,
    mounts: &[ContainerMount],
    grants: &[DynamicGrant],
    dir_home: Option<&HostVfsTarget>,
) -> Result<(ServicePath, ServicePath), i16> {
    let old = resolve_scoped_access(old_raw, full_ro, allow_grants, mounts, grants, dir_home)?.entry_path()?;
    let new = resolve_scoped_access(new_raw, full_ro, allow_grants, mounts, grants, dir_home)?.entry_path()?;
    if old.vol != new.vol {
        return Err(STATUS_EXDEV);
    }
    Ok((old, new))
}

/// Sanitizes a file or directory basename for use as a live `/grants/<id>/<name>` entry.
pub fn sanitize_grant_display_name(host_path: &str, is_dir: bool) -> String {
    let trimmed = host_path.trim().trim_end_matches('/');
    let raw_base = trimmed
        .rsplit(['/', ':'])
        .next()
        .unwrap_or("")
        .trim();
    let mut out = String::new();
    for ch in raw_base.chars() {
        if out.len() >= 96 {
            break;
        }
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-' | ' ') {
            out.push(ch);
        } else if !ch.is_control() && ch != '/' && ch != '\\' {
            out.push('_');
        }
    }
    let clean = out.trim().trim_matches('.');
    if clean.is_empty() || clean == "." || clean == ".." {
        if is_dir {
            String::from("folder")
        } else {
            String::from("file")
        }
    } else {
        String::from(clean)
    }
}

fn is_ascii_digits(s: &str) -> bool {
    !s.is_empty() && s.len() <= 3 && s.bytes().all(|b| b.is_ascii_digit())
}

/// Decodes a guest `HC_VFS_RO` request using the legacy 4 KiB single-page payload cap.
pub fn decode_request(buf: &[u8]) -> Result<VfsRequest, i16> {
    decode_request_with_max(buf, MAX_VFS_PAYLOAD_BYTES)
}

/// Decodes a guest `HC_VFS_RO` request with an explicit bulk payload ceiling (up to 1 MiB - 32).
pub fn decode_request_with_max(buf: &[u8], max_payload: usize) -> Result<VfsRequest, i16> {
    if buf.len() < HEADER_BYTES {
        return Err(STATUS_EINVAL);
    }
    let magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    if magic != VFS_MAGIC {
        return Err(STATUS_EINVAL);
    }
    let op = u16::from_le_bytes([buf[4], buf[5]]);
    let arg0 = u64::from_le_bytes(buf[8..16].try_into().map_err(|_| STATUS_EINVAL)?);
    let arg1 = u32::from_le_bytes(buf[16..20].try_into().map_err(|_| STATUS_EINVAL)?);
    let payload_len =
        u32::from_le_bytes(buf[20..24].try_into().map_err(|_| STATUS_EINVAL)?) as usize;
    if payload_len == 0
        || payload_len > MAX_VFS_PATH_BYTES
        || HEADER_BYTES + payload_len > buf.len()
    {
        return Err(STATUS_EINVAL);
    }
    let path = core::str::from_utf8(&buf[HEADER_BYTES..HEADER_BYTES + payload_len])
        .map_err(|_| STATUS_EINVAL)?;
    let cap = max_payload.min(MAX_VFS_BULK_PAYLOAD_BYTES) as u32;
    match op {
        OP_STAT => Ok(VfsRequest::Stat {
            path: String::from(path),
        }),
        OP_READDIR => Ok(VfsRequest::ReadDir {
            path: String::from(path),
            cursor: arg0,
        }),
        OP_READ => Ok(VfsRequest::Read {
            path: String::from(path),
            offset: arg0,
            max_len: arg1.min(cap),
        }),
        _ => Err(STATUS_EROFS),
    }
}

/// Decodes a `VFS2` (or backward-compatible `VFS1`) request up to `max_payload` bytes.
pub fn decode_request_v2(buf: &[u8], max_payload: usize) -> Result<(u32, Vfs2Request), i16> {
    if buf.len() < HEADER_BYTES {
        return Err(STATUS_EINVAL);
    }
    let magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let unsaved = Unsaved::at(u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]));
    if magic == VFS_MAGIC {
        let req = decode_request_with_max(buf, max_payload)?;
        return Ok((
            VFS_MAGIC,
            match req {
                VfsRequest::Stat { path } => Vfs2Request::Stat { path, can_save: false },
                VfsRequest::ReadDir { path, cursor } => Vfs2Request::ReadDir { path, cursor },
                VfsRequest::Read {
                    path,
                    offset,
                    max_len,
                } => Vfs2Request::Read {
                    path,
                    offset,
                    max_len,
                    unsaved,
                },
            },
        ));
    }
    if magic != VFS2_MAGIC {
        return Err(STATUS_EINVAL);
    }
    let op = u16::from_le_bytes([buf[4], buf[5]]);
    let arg0 = u64::from_le_bytes(buf[8..16].try_into().map_err(|_| STATUS_EINVAL)?);
    let arg1 = u32::from_le_bytes(buf[16..20].try_into().map_err(|_| STATUS_EINVAL)?);
    let payload_len =
        u32::from_le_bytes(buf[20..24].try_into().map_err(|_| STATUS_EINVAL)?) as usize;
    let aux0 = u32::from_le_bytes(buf[24..28].try_into().map_err(|_| STATUS_EINVAL)?) as usize;
    let cap = max_payload.min(MAX_VFS_BULK_PAYLOAD_BYTES);
    if payload_len == 0 || payload_len > cap || HEADER_BYTES + payload_len > buf.len() {
        return Err(STATUS_EINVAL);
    }
    let payload = &buf[HEADER_BYTES..HEADER_BYTES + payload_len];
    let single_path = || -> Result<String, i16> {
        if payload_len > MAX_VFS_PATH_BYTES {
            return Err(STATUS_EINVAL);
        }
        core::str::from_utf8(payload)
            .map(String::from)
            .map_err(|_| STATUS_EINVAL)
    };
    let req = match op {
        OP_STAT => Vfs2Request::Stat {
            path: single_path()?,
            can_save: arg0 & STAT_CAN_SAVE != 0,
        },
        OP_READDIR => Vfs2Request::ReadDir {
            path: single_path()?,
            cursor: arg0,
        },
        OP_READ => Vfs2Request::Read {
            path: single_path()?,
            offset: arg0,
            max_len: arg1.min(cap as u32),
            unsaved,
        },
        OP_WRITE => {
            if aux0 == 0 || aux0 > MAX_VFS_PATH_BYTES || aux0 > payload_len {
                return Err(STATUS_EINVAL);
            }
            let path = core::str::from_utf8(&payload[..aux0]).map_err(|_| STATUS_EINVAL)?;
            Vfs2Request::Write {
                path: String::from(path),
                offset: arg0,
                flags: arg1,
                data: payload[aux0..].to_vec(),
                unsaved,
            }
        }
        OP_CREATE => Vfs2Request::Create {
            path: single_path()?,
            mode: arg1,
            flags: aux0 as u32,
        },
        OP_MKDIR => Vfs2Request::Mkdir {
            path: single_path()?,
            mode: arg1,
        },
        OP_UNLINK => Vfs2Request::Unlink {
            path: single_path()?,
        },
        OP_RMDIR => Vfs2Request::Rmdir {
            path: single_path()?,
        },
        OP_RENAME => {
            if aux0 == 0
                || aux0 > MAX_VFS_PATH_BYTES
                || aux0 >= payload_len
                || (payload_len - aux0) > MAX_VFS_PATH_BYTES
            {
                return Err(STATUS_EINVAL);
            }
            let old_path = core::str::from_utf8(&payload[..aux0]).map_err(|_| STATUS_EINVAL)?;
            let new_path = core::str::from_utf8(&payload[aux0..]).map_err(|_| STATUS_EINVAL)?;
            Vfs2Request::Rename {
                old_path: String::from(old_path),
                new_path: String::from(new_path),
                flags: arg1,
            }
        }
        OP_TRUNCATE => Vfs2Request::Truncate {
            path: single_path()?,
            size: arg0,
            unsaved,
        },
        OP_CHMOD => Vfs2Request::Chmod {
            path: single_path()?,
            mode: arg1,
        },
        OP_SYMLINK => {
            if aux0 == 0
                || aux0 > MAX_VFS_PATH_BYTES
                || aux0 >= payload_len
                || (payload_len - aux0) > MAX_VFS_PATH_BYTES
            {
                return Err(STATUS_EINVAL);
            }
            let link_path = core::str::from_utf8(&payload[..aux0]).map_err(|_| STATUS_EINVAL)?;
            let target = core::str::from_utf8(&payload[aux0..]).map_err(|_| STATUS_EINVAL)?;
            if target.bytes().any(|b| b == 0) {
                return Err(STATUS_EINVAL);
            }
            Vfs2Request::Symlink {
                link_path: String::from(link_path),
                target: String::from(target),
            }
        }
        OP_READLINK => Vfs2Request::Readlink {
            path: single_path()?,
        },
        OP_STATFS => Vfs2Request::StatFs {
            path: single_path()?,
        },
        OP_FSYNC => Vfs2Request::Fsync {
            path: single_path()?,
            unsaved: Unsaved { first: aux0 as u32, ..unsaved },
        },
        OP_UTIMENS => Vfs2Request::Utimens {
            path: single_path()?,
            mtime_sec: arg0,
            mtime_nsec: arg1,
        },
        OP_FALLOCATE => {
            if aux0 == 0 || aux0 > MAX_VFS_PATH_BYTES || aux0 + 8 != payload_len {
                return Err(STATUS_EINVAL);
            }
            let path = core::str::from_utf8(&payload[..aux0]).map_err(|_| STATUS_EINVAL)?;
            let len =
                u64::from_le_bytes(payload[aux0..aux0 + 8].try_into().map_err(|_| STATUS_EINVAL)?);
            Vfs2Request::Fallocate {
                path: String::from(path),
                offset: arg0,
                len,
                mode: arg1,
                unsaved,
            }
        }
        _ => return Err(STATUS_ENOSYS),
    };
    Ok((VFS2_MAGIC, req))
}

/// Fields for a 32-byte `VFS1`/`VFS2` wire reply header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VfsReplyHeader {
    pub magic: u32,
    pub op: u16,
    pub status: i16,
    pub arg0: u64,
    pub arg1: u32,
    pub payload_len: usize,
    pub aux0: u32,
    pub aux1: u32,
}

/// Encodes a 32-byte wire reply header for `VFS1` or `VFS2` (including `aux0`/`aux1` metadata).
pub fn encode_reply_header_v2(h: VfsReplyHeader) -> [u8; HEADER_BYTES] {
    let mut hdr = [0u8; HEADER_BYTES];
    hdr[0..4].copy_from_slice(&h.magic.to_le_bytes());
    hdr[4..6].copy_from_slice(&h.op.to_le_bytes());
    hdr[6..8].copy_from_slice(&h.status.to_le_bytes());
    hdr[8..16].copy_from_slice(&h.arg0.to_le_bytes());
    hdr[16..20].copy_from_slice(&h.arg1.to_le_bytes());
    hdr[20..24].copy_from_slice(&(h.payload_len as u32).to_le_bytes());
    hdr[24..28].copy_from_slice(&h.aux0.to_le_bytes());
    hdr[28..32].copy_from_slice(&h.aux1.to_le_bytes());
    hdr
}

/// Encodes a 32-byte wire reply header for `HC_VFS_RO`.
pub fn encode_reply_header(
    op: u16,
    status: i16,
    arg0: u64,
    arg1: u32,
    payload_len: usize,
) -> [u8; HEADER_BYTES] {
    encode_reply_header_v2(VfsReplyHeader {
        magic: VFS_MAGIC,
        op,
        status,
        arg0,
        arg1,
        payload_len,
        aux0: 0,
        aux1: 0,
    })
}

/// Encodes a reply header + optional payload into `buf`, returning total written bytes.
pub fn encode_reply(
    buf: &mut [u8],
    op: u16,
    status: i16,
    arg0: u64,
    arg1: u32,
    payload: &[u8],
) -> usize {
    if buf.len() < HEADER_BYTES {
        return 0;
    }
    let take = payload
        .len()
        .min(buf.len() - HEADER_BYTES)
        .min(MAX_VFS_BULK_PAYLOAD_BYTES);
    let hdr = encode_reply_header(op, status, arg0, arg1, take);
    buf[..HEADER_BYTES].copy_from_slice(&hdr);
    if take > 0 {
        buf[HEADER_BYTES..HEADER_BYTES + take].copy_from_slice(&payload[..take]);
    }
    HEADER_BYTES + take
}

/// Packs a slice of directory entries starting at `cursor` into the binary dirent stream,
/// filtering restricted secret names and returning `(packed_bytes, next_cursor)`.
/// `next_cursor == 0` indicates end of directory.
pub fn pack_readdir_page(entries: &[VfsDirEntry], cursor: u64, cap: usize) -> (Vec<u8>, u32) {
    let limit = cap.min(MAX_VFS_BULK_PAYLOAD_BYTES);
    let mut out = Vec::new();
    let start = usize::try_from(cursor).unwrap_or(entries.len());
    let mut next_cursor: u32 = 0;

    let valid = entries.iter().filter(|entry| {
        !entry.name.is_empty()
            && entry.name != "."
            && entry.name != ".."
            && !entry.name.contains('/')
            && !entry.name.bytes().any(|b| b == 0)
            && !is_restricted_secret_path(&entry.name)
    });

    for (idx, entry) in valid.enumerate().skip(start) {
        let name_bytes = entry.name.as_bytes();
        if name_bytes.len() > u16::MAX as usize {
            continue;
        }
        let rec_len = 12 + name_bytes.len();
        if out.len() + rec_len > limit {
            next_cursor = u32::try_from(idx).unwrap_or(0);
            break;
        }
        out.push(u8::from(entry.is_dir));
        out.push(0);
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&entry.size.to_le_bytes());
        out.extend_from_slice(name_bytes);
    }

    (out, next_cursor)
}

/// Decodes packed dirent records produced by [`pack_readdir_page`].
pub fn unpack_readdir_page(mut bytes: &[u8]) -> Result<Vec<VfsDirEntry>, i16> {
    let mut out = Vec::new();
    while !bytes.is_empty() {
        if bytes.len() < 12 {
            return Err(STATUS_EINVAL);
        }
        let is_dir = bytes[0] != 0;
        let name_len = u16::from_le_bytes([bytes[2], bytes[3]]) as usize;
        let size = u64::from_le_bytes(bytes[4..12].try_into().map_err(|_| STATUS_EINVAL)?);
        if bytes.len() < 12 + name_len {
            return Err(STATUS_EINVAL);
        }
        let name = core::str::from_utf8(&bytes[12..12 + name_len]).map_err(|_| STATUS_EINVAL)?;
        out.push(VfsDirEntry {
            name: String::from(name),
            is_dir,
            size,
        });
        bytes = &bytes[12 + name_len..];
    }
    Ok(out)
}
