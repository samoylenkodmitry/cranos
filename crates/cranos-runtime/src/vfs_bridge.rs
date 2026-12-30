#![forbid(unsafe_code)]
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

use alloc::{string::String, vec::Vec};

use crate::unsaved_files::Unsaved;
use crate::wifi::storage::{is_restricted_secret_path, is_restricted_secret_segments};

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
/// `OP_STAT` also gives the mark of a normal file: its number in the file system and the time of its
/// birth. An older service gives none.
pub const STAT_MARK: u32 = 1;
/// Only the desktop sends this request. All changes of the volume from before the first request with the
/// number in `arg0` come to the disk. The answer is [`STATUS_EAGAIN`] until the disk has them.
pub const OP_SYNC_VOLUME: u16 = 21;
/// Asks the storage service to mount a partition after its start, because its disk gave no answer before.
/// The payload is the serial text of the partition. `aux0` of the answer is 1 for a writable volume.
pub const OP_OPEN_VOLUME: u16 = 22;
/// Only the desktop sends this request, see [`crate::storage_cache`]. The answer comes before the memory. `arg0` is
/// [`CACHE_ONCE`], [`CACHE_LIMIT`] or [`CACHE_GROWS`].
pub const OP_GIVE_CACHE: u16 = 23;
/// The file cache gives its memory back and can grow again.
pub const CACHE_ONCE: u64 = 0;
/// The file cache also stays below a limit from now on. Only for a service with `limit-cache-v1`.
pub const CACHE_LIMIT: u64 = 1;
/// The limit ends. Only for a service with `limit-cache-v1`.
pub const CACHE_GROWS: u64 = 2;
/// `OP_STAT`: the bridge in the guest can save a document. It says so in each request, because a
/// program from kept memory can come back with an older bridge.
pub const STAT_CAN_SAVE: u64 = 1;
/// Service-internal opcode instructing `storage-service` to `sync()` and cleanly `umount` all volumes.
pub const OP_SYNC_UNMOUNT: u16 = 250;

/// The storage service ends with this number when its request hangs for ever. After a crash it ends with 1.
pub const END_REQUEST_HANGS: u64 = 2;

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
pub const STATUS_EOPNOTSUPP: i16 = -95;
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
pub fn has_one_writer<'a>(
    vol: &str,
    home: &str,
    others: impl IntoIterator<Item = UsedPlace<'a>>,
) -> bool {
    let holds = |outer: &str, inner: &str| {
        inner
            .strip_prefix(outer.trim_end_matches('/'))
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
    };
    !others.into_iter().any(|place| {
        place.vol == vol
            && (place.writable || place.own)
            && (holds(place.path, home) || holds(home, place.path))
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
        let segs = split_host_path_segments(&self.host_path)
            .map_err(|_| "invalid container mount host path")?;
        if segs.as_slice().is_empty() {
            return Err("container mount must select a specific host volume or directory");
        }
        let parts = segs.as_slice();
        validate_mount_parts(parts[0], &parts[1..])
            .map_err(|_| "invalid container mount host path")?;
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
    Stat {
        path: String,
    },
    ReadDir {
        path: String,
        cursor: u64,
    },
    Read {
        path: String,
        offset: u64,
        max_len: u32,
    },
}

/// Full POSIX RO+RW request decoded from a `VFS2` (or legacy `VFS1`) shared-memory RPC buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Vfs2Request {
    /// `can_save` tells if the bridge can save a document.
    Stat {
        path: String,
        can_save: bool,
    },
    ReadDir {
        path: String,
        cursor: u64,
    },
    Read {
        path: String,
        offset: u64,
        max_len: u32,
        unsaved: Unsaved,
    },
    Write {
        path: String,
        offset: u64,
        flags: u32,
        data: Vec<u8>,
        unsaved: Unsaved,
    },
    Create {
        path: String,
        mode: u32,
        flags: u32,
    },
    Mkdir {
        path: String,
        mode: u32,
    },
    Unlink {
        path: String,
    },
    Rmdir {
        path: String,
    },
    Rename {
        old_path: String,
        new_path: String,
        flags: u32,
    },
    Truncate {
        path: String,
        size: u64,
        unsaved: Unsaved,
    },
    Chmod {
        path: String,
        mode: u32,
    },
    Symlink {
        link_path: String,
        target: String,
    },
    Readlink {
        path: String,
    },
    StatFs {
        path: String,
    },
    Fsync {
        path: String,
        unsaved: Unsaved,
    },
    Utimens {
        path: String,
        mtime_sec: u64,
        mtime_nsec: u32,
    },
    Fallocate {
        path: String,
        offset: u64,
        len: u64,
        mode: u32,
        unsaved: Unsaved,
    },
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

/// Zero-copy POSIX RO+RW request borrowing paths and write payloads from a `VFS2` (or `VFS1`) RPC buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vfs2RequestRef<'a> {
    /// `can_save` tells if the bridge can save a document.
    Stat {
        path: &'a str,
        can_save: bool,
    },
    ReadDir {
        path: &'a str,
        cursor: u64,
    },
    Read {
        path: &'a str,
        offset: u64,
        max_len: u32,
        unsaved: Unsaved,
    },
    Write {
        path: &'a str,
        offset: u64,
        flags: u32,
        data: &'a [u8],
        unsaved: Unsaved,
    },
    Create {
        path: &'a str,
        mode: u32,
        flags: u32,
    },
    Mkdir {
        path: &'a str,
        mode: u32,
    },
    Unlink {
        path: &'a str,
    },
    Rmdir {
        path: &'a str,
    },
    Rename {
        old_path: &'a str,
        new_path: &'a str,
        flags: u32,
    },
    Truncate {
        path: &'a str,
        size: u64,
        unsaved: Unsaved,
    },
    Chmod {
        path: &'a str,
        mode: u32,
    },
    Symlink {
        link_path: &'a str,
        target: &'a str,
    },
    Readlink {
        path: &'a str,
    },
    StatFs {
        path: &'a str,
    },
    Fsync {
        path: &'a str,
        unsaved: Unsaved,
    },
    Utimens {
        path: &'a str,
        mtime_sec: u64,
        mtime_nsec: u32,
    },
    Fallocate {
        path: &'a str,
        offset: u64,
        len: u64,
        mode: u32,
        unsaved: Unsaved,
    },
}

impl<'a> Vfs2RequestRef<'a> {
    /// Changes not yet flushed to disk, matching [`Vfs2Request::unsaved`].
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

    /// Converts this borrowed request into an owned [`Vfs2Request`].
    pub fn to_owned(&self) -> Vfs2Request {
        match *self {
            Self::Stat { path, can_save } => Vfs2Request::Stat {
                path: String::from(path),
                can_save,
            },
            Self::ReadDir { path, cursor } => Vfs2Request::ReadDir {
                path: String::from(path),
                cursor,
            },
            Self::Read {
                path,
                offset,
                max_len,
                unsaved,
            } => Vfs2Request::Read {
                path: String::from(path),
                offset,
                max_len,
                unsaved,
            },
            Self::Write {
                path,
                offset,
                flags,
                data,
                unsaved,
            } => Vfs2Request::Write {
                path: String::from(path),
                offset,
                flags,
                data: data.to_vec(),
                unsaved,
            },
            Self::Create { path, mode, flags } => Vfs2Request::Create {
                path: String::from(path),
                mode,
                flags,
            },
            Self::Mkdir { path, mode } => Vfs2Request::Mkdir {
                path: String::from(path),
                mode,
            },
            Self::Unlink { path } => Vfs2Request::Unlink {
                path: String::from(path),
            },
            Self::Rmdir { path } => Vfs2Request::Rmdir {
                path: String::from(path),
            },
            Self::Rename {
                old_path,
                new_path,
                flags,
            } => Vfs2Request::Rename {
                old_path: String::from(old_path),
                new_path: String::from(new_path),
                flags,
            },
            Self::Truncate {
                path,
                size,
                unsaved,
            } => Vfs2Request::Truncate {
                path: String::from(path),
                size,
                unsaved,
            },
            Self::Chmod { path, mode } => Vfs2Request::Chmod {
                path: String::from(path),
                mode,
            },
            Self::Symlink { link_path, target } => Vfs2Request::Symlink {
                link_path: String::from(link_path),
                target: String::from(target),
            },
            Self::Readlink { path } => Vfs2Request::Readlink {
                path: String::from(path),
            },
            Self::StatFs { path } => Vfs2Request::StatFs {
                path: String::from(path),
            },
            Self::Fsync { path, unsaved } => Vfs2Request::Fsync {
                path: String::from(path),
                unsaved,
            },
            Self::Utimens {
                path,
                mtime_sec,
                mtime_nsec,
            } => Vfs2Request::Utimens {
                path: String::from(path),
                mtime_sec,
                mtime_nsec,
            },
            Self::Fallocate {
                path,
                offset,
                len,
                mode,
                unsaved,
            } => Vfs2Request::Fallocate {
                path: String::from(path),
                offset,
                len,
                mode,
                unsaved,
            },
        }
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

/// Zero-copy borrowed directory entry decoded from a packed `OP_READDIR` buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VfsDirEntryRef<'a> {
    pub name: &'a str,
    pub is_dir: bool,
    pub size: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostVfsTarget {
    VirtualRoot,
    Ext4 {
        path: String,
        is_root: bool,
    },
    Ntfs {
        path: String,
        is_root: bool,
    },
    Btrfs {
        path: String,
        is_root: bool,
    },
    Xfs {
        path: String,
        is_root: bool,
    },
    Vfat {
        path: String,
        is_root: bool,
    },
    F2fs {
        path: String,
        is_root: bool,
    },
    Esp {
        rel: String,
        is_root: bool,
    },
    Data {
        rel: String,
        is_root: bool,
    },
    Exfat {
        path: String,
        is_root: bool,
    },
    Iso {
        path: String,
        is_root: bool,
    },
    /// A volume of a USB stick. Only its storage service can read it. See [`crate::sticks`].
    Usb {
        path: String,
        is_root: bool,
    },
    Ram {
        path: String,
        is_root: bool,
    },
}

impl HostVfsTarget {
    /// Zero-allocation borrowed decomposition returning `(vol_name, tail_without_leading_slash)`
    /// for physical-partition targets routed through `storage-service`.
    pub fn service_path_ref(&self) -> Option<(&str, &str)> {
        let (vol, tail, _) = target_vol_and_tail(self)?;
        Some((vol, tail))
    }

    /// Writes `(vol_name, rel_path)` directly into caller-owned `vol_out` and `rel_out` with zero
    /// steady-state heap allocations once buffers have capacity. Returns `false` for host-local
    /// targets without mutating either buffer.
    pub fn service_path_into(&self, vol_out: &mut String, rel_out: &mut String) -> bool {
        let Some((vol, tail, _)) = target_vol_and_tail(self) else {
            return false;
        };
        vol_out.clear();
        vol_out.push_str(vol);
        rel_out.clear();
        rel_out.reserve(1 + tail.len());
        rel_out.push('/');
        rel_out.push_str(tail);
        true
    }

    /// Decomposes a physical-partition host target into `(vol_name, rel_path)` for
    /// routing through the isolated `storage-service` VM (e.g. `("ntfs2", "/steamwin")`).
    /// Returns `None` for virtual/host-only targets (`VirtualRoot`, `Esp`, `Data`, `Ram`).
    pub fn service_path(&self) -> Option<(String, String)> {
        let (vol, tail, _) = target_vol_and_tail(self)?;
        let mut rel = String::with_capacity(1 + tail.len());
        rel.push('/');
        rel.push_str(tail);
        Some((String::from(vol), rel))
    }
}

/// Canonical filesystem category for host-local non-service VFS targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostLocalKind {
    VirtualRoot,
    Esp,
    Data,
    Ram,
}

/// Compact metadata describing the target of [`resolve_scoped_access_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopedTargetMeta {
    ScopedRoot,
    GrantsRoot,
    GrantIdDir {
        id: u64,
    },
    MountsRoot,
    /// Target on a `storage-service` volume written into the caller buffer as `/{vol}{rel}`.
    ///
    /// `vol_len` is the byte length of `vol`, and `base` matches [`ServicePath::base`].
    HostService {
        vol_len: u32,
        base: u32,
        is_root: bool,
    },
    /// Virtual or host-local target (`VirtualRoot`, `Esp`, `Data`, `Ram`).
    HostLocal {
        kind: HostLocalKind,
        is_root: bool,
    },
}

/// Borrowed `storage-service` path referencing a caller-owned path buffer, matching [`ServicePath`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceSlice<'a> {
    pub vol: &'a str,
    pub path: &'a str,
    pub base: u32,
}

/// Authorization and target metadata produced by [`resolve_scoped_access_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScopedAccessMeta {
    pub target: ScopedTargetMeta,
    pub writable: bool,
    pub below: usize,
}

impl ScopedAccessMeta {
    /// Extracts a borrowed [`ServiceSlice`] from `buf` if backed by `storage-service`.
    pub fn service_slices<'a>(&self, buf: &'a str) -> Option<ServiceSlice<'a>> {
        match self.target {
            ScopedTargetMeta::HostService { vol_len, base, .. } => {
                let end = 1usize + vol_len as usize;
                Some(ServiceSlice {
                    vol: &buf[1..end],
                    path: buf,
                    base,
                })
            }
            _ => None,
        }
    }

    /// Returns a [`ServiceSlice`] when writable, or [`STATUS_EROFS`].
    pub fn writable_slices<'a>(&self, buf: &'a str) -> Result<ServiceSlice<'a>, i16> {
        if !self.writable {
            return Err(STATUS_EROFS);
        }
        self.service_slices(buf).ok_or(STATUS_EROFS)
    }

    /// Returns a [`ServiceSlice`] for entry-mutating operations below a grant root.
    pub fn entry_slices<'a>(&self, buf: &'a str) -> Result<ServiceSlice<'a>, i16> {
        let slices = self.writable_slices(buf)?;
        if self.below == 0 {
            Err(STATUS_EACCES)
        } else {
            Ok(slices)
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
        let (vol_slice, tail, _) = target_vol_and_tail(host)?;
        let vol = String::from(vol_slice);
        let mut path = String::with_capacity(2 + vol.len() + tail.len());
        path.push('/');
        path.push_str(vol_slice);
        path.push('/');
        path.push_str(tail);
        let base = (0..self.below).try_fold(path.len(), |end, _| path[..end].rfind('/'))?;
        Some(ServicePath {
            vol,
            path,
            base: base as u32,
        })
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
        if self.below == 0 {
            Err(STATUS_EACCES)
        } else {
            Ok(path)
        }
    }
}

const MAX_INLINE_SEGMENTS: usize = 16;

struct CleanSegments<'a> {
    inline: [&'a str; MAX_INLINE_SEGMENTS],
    len: usize,
    heap: Vec<&'a str>,
}

impl<'a> CleanSegments<'a> {
    const fn new() -> Self {
        Self {
            inline: [""; MAX_INLINE_SEGMENTS],
            len: 0,
            heap: Vec::new(),
        }
    }

    fn as_slice(&self) -> &[&'a str] {
        if self.heap.is_empty() {
            &self.inline[..self.len]
        } else {
            self.heap.as_slice()
        }
    }

    fn push(&mut self, seg: &'a str) {
        if self.heap.is_empty() && self.len < MAX_INLINE_SEGMENTS {
            self.inline[self.len] = seg;
            self.len += 1;
        } else {
            if self.heap.is_empty() {
                self.heap.reserve(self.len + 8);
                self.heap.extend_from_slice(&self.inline[..self.len]);
            }
            self.heap.push(seg);
        }
    }
}

fn push_clean_segments<'a>(src: &'a str, out: &mut CleanSegments<'a>) -> Result<(), i16> {
    for seg in src.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(STATUS_EACCES);
        }
        out.push(seg);
    }
    Ok(())
}

fn split_clean_segments(raw: &str) -> Result<CleanSegments<'_>, i16> {
    if raw.is_empty()
        || raw.len() > MAX_VFS_PATH_BYTES
        || !raw.starts_with('/')
        || raw.bytes().any(|b| b == 0 || b == b'\\')
    {
        return Err(STATUS_EINVAL);
    }
    let mut parts = CleanSegments::new();
    push_clean_segments(raw, &mut parts)?;
    Ok(parts)
}

fn split_host_path_segments(raw: &str) -> Result<CleanSegments<'_>, i16> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > MAX_VFS_PATH_BYTES
        || trimmed.bytes().any(|b| b == 0 || b == b'\\')
    {
        return Err(STATUS_EINVAL);
    }
    let mut parts = CleanSegments::new();
    if let Some((prefix, rest)) = trimmed.split_once(':') {
        let tail = rest.trim_start_matches('/');
        let norm_len = 1 + prefix.len() + if tail.is_empty() { 0 } else { 1 + tail.len() };
        if norm_len > MAX_VFS_PATH_BYTES {
            return Err(STATUS_EINVAL);
        }
        push_clean_segments(prefix, &mut parts)?;
        if !tail.is_empty() {
            push_clean_segments(tail, &mut parts)?;
        }
        return Ok(parts);
    }
    if let Some(rest) = trimmed.strip_prefix("/ntfs/")
        && rest.starts_with("ntfs")
    {
        push_clean_segments(rest, &mut parts)?;
        return Ok(parts);
    }
    if trimmed == "/esp" {
        parts.push("esp0");
        return Ok(parts);
    }
    if let Some(rest) = trimmed.strip_prefix("/esp/") {
        if "/esp0/".len() + rest.len() > MAX_VFS_PATH_BYTES {
            return Err(STATUS_EINVAL);
        }
        parts.push("esp0");
        push_clean_segments(rest, &mut parts)?;
        return Ok(parts);
    }
    if !trimmed.starts_with('/') {
        return Err(STATUS_EINVAL);
    }
    push_clean_segments(trimmed, &mut parts)?;
    Ok(parts)
}

fn check_secret_segments(segs: &[&str]) -> Result<(), i16> {
    if is_restricted_secret_segments(segs) {
        Err(STATUS_EACCES)
    } else {
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FsKind {
    Ext4,
    Ntfs,
    Btrfs,
    Xfs,
    Vfat,
    F2fs,
    Exfat,
    Iso,
    Usb,
    Esp,
    Data,
    Ram,
}

impl FsKind {
    const fn local_kind(self) -> Option<HostLocalKind> {
        match self {
            Self::Esp => Some(HostLocalKind::Esp),
            Self::Data => Some(HostLocalKind::Data),
            Self::Ram => Some(HostLocalKind::Ram),
            _ => None,
        }
    }
}

fn classify_mount(mount: &str) -> Option<FsKind> {
    if let Some(num) = mount.strip_prefix("vol")
        && is_ascii_digits(num)
    {
        Some(FsKind::Ext4)
    } else if let Some(num) = mount.strip_prefix("ntfs")
        && is_ascii_digits(num)
    {
        Some(FsKind::Ntfs)
    } else if let Some(num) = mount.strip_prefix("btrfs")
        && is_ascii_digits(num)
    {
        Some(FsKind::Btrfs)
    } else if let Some(num) = mount.strip_prefix("xfs")
        && is_ascii_digits(num)
    {
        Some(FsKind::Xfs)
    } else if let Some(num) = mount.strip_prefix("vfat")
        && is_ascii_digits(num)
    {
        Some(FsKind::Vfat)
    } else if let Some(num) = mount.strip_prefix("f2fs")
        && is_ascii_digits(num)
    {
        Some(FsKind::F2fs)
    } else if mount == "esp0" {
        Some(FsKind::Esp)
    } else if mount == "data" {
        Some(FsKind::Data)
    } else if let Some(num) = mount.strip_prefix("exfat")
        && is_ascii_digits(num)
    {
        Some(FsKind::Exfat)
    } else if let Some(num) = mount.strip_prefix("iso")
        && is_ascii_digits(num)
    {
        Some(FsKind::Iso)
    } else if let Some(num) = mount.strip_prefix(crate::sticks::PREFIX)
        && is_ascii_digits(num)
    {
        Some(FsKind::Usb)
    } else if mount == "ram" {
        Some(FsKind::Ram)
    } else {
        None
    }
}

fn target_vol_and_tail(host: &HostVfsTarget) -> Option<(&str, &str, bool)> {
    match host {
        HostVfsTarget::Ext4 { path, .. } => {
            let (vol, rest) = path.split_once(':')?;
            let tail = if rest.is_empty() || rest == "/" {
                ""
            } else if let Some(s) = rest.strip_prefix('/') {
                s
            } else {
                rest
            };
            Some((vol, tail, false))
        }
        HostVfsTarget::Ntfs { path, .. }
        | HostVfsTarget::Btrfs { path, .. }
        | HostVfsTarget::Xfs { path, .. }
        | HostVfsTarget::F2fs { path, .. }
        | HostVfsTarget::Exfat { path, .. }
        | HostVfsTarget::Iso { path, .. }
        | HostVfsTarget::Usb { path, .. } => {
            let trimmed = path.trim_start_matches('/');
            let (vol, rest) = trimmed.split_once('/').unwrap_or((trimmed, ""));
            if vol.is_empty() {
                return None;
            }
            Some((vol, rest, false))
        }
        HostVfsTarget::Vfat { path, .. } => {
            let trimmed = path.trim_start_matches('/');
            let (vol, rest) = trimmed.split_once('/').unwrap_or((trimmed, ""));
            if vol.is_empty() {
                return None;
            }
            Some((vol, rest, true))
        }
        HostVfsTarget::VirtualRoot
        | HostVfsTarget::Esp { .. }
        | HostVfsTarget::Data { .. }
        | HostVfsTarget::Ram { .. } => None,
    }
}

fn segments_len(segs: &[&str]) -> usize {
    if segs.is_empty() {
        0
    } else {
        segs.iter().map(|s| s.len()).sum::<usize>() + segs.len() - 1
    }
}

fn push_segments_with_leading_slash(out: &mut String, segs: &[&str]) {
    for seg in segs {
        out.push('/');
        out.push_str(seg);
    }
}

fn validate_mount_parts(mount: &str, tail: &[&str]) -> Result<FsKind, i16> {
    check_secret_segments(tail)?;
    let kind = classify_mount(mount).ok_or(STATUS_ENOENT)?;
    if matches!(kind, FsKind::Esp | FsKind::Data) && !tail.is_empty() {
        let mut stack = [0u8; MAX_VFS_PATH_BYTES];
        let mut pos = 0usize;
        if kind == FsKind::Data {
            let prefix = b"/data";
            stack[..prefix.len()].copy_from_slice(prefix);
            pos = prefix.len();
        }
        let need = pos + tail.iter().map(|s| 1 + s.len()).sum::<usize>();
        if need <= stack.len() {
            for seg in tail {
                stack[pos] = b'/';
                pos += 1;
                let sb = seg.as_bytes();
                stack[pos..pos + sb.len()].copy_from_slice(sb);
                pos += sb.len();
            }
            if let Ok(path) = core::str::from_utf8(&stack[..pos])
                && is_restricted_secret_path(path)
            {
                return Err(STATUS_EACCES);
            }
        } else {
            let mut buf = String::new();
            write_mount_and_sub_into(mount, tail, &[], &mut buf)?;
        }
    }
    Ok(kind)
}

fn write_mount_and_sub_into(
    mount: &str,
    base_tail: &[&str],
    sub: &[&str],
    out: &mut String,
) -> Result<ScopedTargetMeta, i16> {
    check_secret_segments(base_tail)?;
    let kind = classify_mount(mount).ok_or(STATUS_ENOENT)?;
    if let Some(local) = kind.local_kind() {
        match kind {
            FsKind::Esp => {
                if base_tail.is_empty() && sub.is_empty() {
                    out.push('/');
                } else {
                    if !base_tail.is_empty() {
                        push_segments_with_leading_slash(out, base_tail);
                        if is_restricted_secret_path(out) {
                            return Err(STATUS_EACCES);
                        }
                    }
                    if !sub.is_empty() {
                        check_secret_segments(sub)?;
                        push_segments_with_leading_slash(out, sub);
                        if is_restricted_secret_path(out) {
                            return Err(STATUS_EACCES);
                        }
                    }
                }
            }
            FsKind::Data => {
                out.push_str("/data");
                if !base_tail.is_empty() {
                    push_segments_with_leading_slash(out, base_tail);
                }
                if is_restricted_secret_path(out) {
                    return Err(STATUS_EACCES);
                }
                if !sub.is_empty() {
                    check_secret_segments(sub)?;
                    push_segments_with_leading_slash(out, sub);
                    if is_restricted_secret_path(out) {
                        return Err(STATUS_EACCES);
                    }
                }
            }
            FsKind::Ram => {
                out.push_str("/ram");
                if !base_tail.is_empty() {
                    push_segments_with_leading_slash(out, base_tail);
                }
                if !sub.is_empty() {
                    check_secret_segments(sub)?;
                    push_segments_with_leading_slash(out, sub);
                }
            }
            _ => unreachable!(),
        }
        return Ok(ScopedTargetMeta::HostLocal {
            kind: local,
            is_root: base_tail.is_empty() && sub.is_empty(),
        });
    }

    if !sub.is_empty() {
        check_secret_segments(sub)?;
    }
    let is_root = base_tail.is_empty() && sub.is_empty();
    out.push('/');
    out.push_str(mount);
    if is_root {
        out.push('/');
        return Ok(ScopedTargetMeta::HostService {
            vol_len: mount.len() as u32,
            base: out.len() as u32,
            is_root: true,
        });
    }
    if !base_tail.is_empty() {
        push_segments_with_leading_slash(out, base_tail);
    }
    let base = out.len() as u32;
    if !sub.is_empty() {
        push_segments_with_leading_slash(out, sub);
        if kind == FsKind::Vfat && is_restricted_secret_path(out) {
            return Err(STATUS_EACCES);
        }
    }
    Ok(ScopedTargetMeta::HostService {
        vol_len: mount.len() as u32,
        base,
        is_root: false,
    })
}

fn write_joined_target_into(
    base: &HostVfsTarget,
    sub: &[&str],
    out: &mut String,
) -> Result<ScopedTargetMeta, i16> {
    if !sub.is_empty() {
        check_secret_segments(sub)?;
    }
    if let Some((vol, tail, is_vfat)) = target_vol_and_tail(base) {
        let base_is_root = match base {
            HostVfsTarget::Ext4 { is_root, .. }
            | HostVfsTarget::Ntfs { is_root, .. }
            | HostVfsTarget::Btrfs { is_root, .. }
            | HostVfsTarget::Xfs { is_root, .. }
            | HostVfsTarget::Vfat { is_root, .. }
            | HostVfsTarget::F2fs { is_root, .. }
            | HostVfsTarget::Exfat { is_root, .. }
            | HostVfsTarget::Iso { is_root, .. }
            | HostVfsTarget::Usb { is_root, .. } => *is_root,
            _ => false,
        };
        out.push('/');
        out.push_str(vol);
        if sub.is_empty() {
            out.push('/');
            out.push_str(tail);
            return Ok(ScopedTargetMeta::HostService {
                vol_len: vol.len() as u32,
                base: out.len() as u32,
                is_root: base_is_root,
            });
        }
        let clean_tail = tail.trim_end_matches('/');
        if !clean_tail.is_empty() {
            out.push('/');
            out.push_str(clean_tail);
        }
        let base_len = out.len() as u32;
        push_segments_with_leading_slash(out, sub);
        if is_vfat && is_restricted_secret_path(out) {
            return Err(STATUS_EACCES);
        }
        return Ok(ScopedTargetMeta::HostService {
            vol_len: vol.len() as u32,
            base: base_len,
            is_root: false,
        });
    }

    match base {
        HostVfsTarget::VirtualRoot => {
            if sub.is_empty() {
                Ok(ScopedTargetMeta::HostLocal {
                    kind: HostLocalKind::VirtualRoot,
                    is_root: true,
                })
            } else {
                Err(STATUS_EACCES)
            }
        }
        HostVfsTarget::Esp { rel, is_root } => {
            if sub.is_empty() {
                out.push_str(rel);
                return Ok(ScopedTargetMeta::HostLocal {
                    kind: HostLocalKind::Esp,
                    is_root: *is_root,
                });
            }
            if !(*is_root || rel == "/") {
                out.push_str(rel);
            }
            push_segments_with_leading_slash(out, sub);
            if is_restricted_secret_path(out) {
                return Err(STATUS_EACCES);
            }
            Ok(ScopedTargetMeta::HostLocal {
                kind: HostLocalKind::Esp,
                is_root: false,
            })
        }
        HostVfsTarget::Data { rel, is_root } => {
            out.push_str(rel);
            if !sub.is_empty() {
                push_segments_with_leading_slash(out, sub);
                if is_restricted_secret_path(out) {
                    return Err(STATUS_EACCES);
                }
            }
            Ok(ScopedTargetMeta::HostLocal {
                kind: HostLocalKind::Data,
                is_root: sub.is_empty() && *is_root,
            })
        }
        HostVfsTarget::Ram { path, is_root } => {
            out.push_str(path);
            if !sub.is_empty() {
                push_segments_with_leading_slash(out, sub);
            }
            Ok(ScopedTargetMeta::HostLocal {
                kind: HostLocalKind::Ram,
                is_root: sub.is_empty() && *is_root,
            })
        }
        _ => Err(STATUS_EINVAL),
    }
}

/// Normalizes a CranOS host path (`vol0:/...`, `/vol0/...`, `/ntfs/ntfs2/...`, `ntfs2:/...`,
/// `/ntfs2/...`, `/esp0/...`, `/esp/...`, `/data/...`, `/exfat0/...`, `/iso0/...`, `/ram/...`)
/// into a canonical [`HostVfsTarget`] after validating traversal and secret paths.
pub fn parse_host_path(raw: &str) -> Result<HostVfsTarget, i16> {
    let parts = split_host_path_segments(raw)?;
    let segs = parts.as_slice();
    if segs.is_empty() {
        return Ok(HostVfsTarget::VirtualRoot);
    }
    map_mount_and_tail(segs[0], &segs[1..])
}

/// Validates and maps a guest VFS path (`/`, `/vol0/...`, `/ntfs0/...`, `/esp0/...`,
/// `/data/...`, `/exfat0/...`, `/iso0/...`, `/ram/...`) into a CranOS host target,
/// rejecting traversal and restricted secret files.
pub fn map_guest_vfs_path(raw: &str) -> Result<HostVfsTarget, i16> {
    let parts = split_clean_segments(raw)?;
    let segs = parts.as_slice();
    if segs.is_empty() {
        return Ok(HostVfsTarget::VirtualRoot);
    }
    map_mount_and_tail(segs[0], &segs[1..])
}

fn build_target_string(prefix1: &str, sep: &str, tail: &[&str]) -> String {
    let tail_len = segments_len(tail);
    let mut s = String::with_capacity(prefix1.len() + sep.len() + tail_len);
    s.push_str(prefix1);
    s.push_str(sep);
    for (i, seg) in tail.iter().enumerate() {
        if i > 0 {
            s.push('/');
        }
        s.push_str(seg);
    }
    s
}

fn map_mount_and_tail(mount: &str, tail: &[&str]) -> Result<HostVfsTarget, i16> {
    check_secret_segments(tail)?;
    let kind = classify_mount(mount).ok_or(STATUS_ENOENT)?;
    let is_root = tail.is_empty();
    match kind {
        FsKind::Ext4 => Ok(HostVfsTarget::Ext4 {
            path: build_target_string(mount, ":/", tail),
            is_root,
        }),
        FsKind::Ntfs => Ok(HostVfsTarget::Ntfs {
            path: build_slash_mount_path(mount, tail),
            is_root,
        }),
        FsKind::Btrfs => Ok(HostVfsTarget::Btrfs {
            path: build_slash_mount_path(mount, tail),
            is_root,
        }),
        FsKind::Xfs => Ok(HostVfsTarget::Xfs {
            path: build_slash_mount_path(mount, tail),
            is_root,
        }),
        FsKind::Vfat => Ok(HostVfsTarget::Vfat {
            path: build_slash_mount_path(mount, tail),
            is_root,
        }),
        FsKind::F2fs => Ok(HostVfsTarget::F2fs {
            path: build_slash_mount_path(mount, tail),
            is_root,
        }),
        FsKind::Esp => {
            let rel = build_target_string("", "/", tail);
            if is_restricted_secret_path(&rel) {
                return Err(STATUS_EACCES);
            }
            Ok(HostVfsTarget::Esp { rel, is_root })
        }
        FsKind::Data => {
            let sep = if is_root { "" } else { "/" };
            let rel = build_target_string("/data", sep, tail);
            if is_restricted_secret_path(&rel) {
                return Err(STATUS_EACCES);
            }
            Ok(HostVfsTarget::Data { rel, is_root })
        }
        FsKind::Exfat => Ok(HostVfsTarget::Exfat {
            path: build_slash_mount_path(mount, tail),
            is_root,
        }),
        FsKind::Iso => Ok(HostVfsTarget::Iso {
            path: build_slash_mount_path(mount, tail),
            is_root,
        }),
        FsKind::Usb => Ok(HostVfsTarget::Usb {
            path: build_slash_mount_path(mount, tail),
            is_root,
        }),
        FsKind::Ram => {
            let sep = if is_root { "" } else { "/" };
            Ok(HostVfsTarget::Ram {
                path: build_target_string("/ram", sep, tail),
                is_root,
            })
        }
    }
}

fn build_slash_mount_path(mount: &str, tail: &[&str]) -> String {
    let mut s = String::with_capacity(2 + mount.len() + segments_len(tail));
    s.push('/');
    s.push_str(mount);
    s.push('/');
    for (i, seg) in tail.iter().enumerate() {
        if i > 0 {
            s.push('/');
        }
        s.push_str(seg);
    }
    s
}

fn join_path_with_segs(base: &str, add_slash: bool, tail: &[&str]) -> String {
    let mut s = String::with_capacity(base.len() + usize::from(add_slash) + segments_len(tail));
    s.push_str(base);
    if add_slash {
        s.push('/');
    }
    for (i, seg) in tail.iter().enumerate() {
        if i > 0 {
            s.push('/');
        }
        s.push_str(seg);
    }
    s
}

/// Safely joins validated child segments beneath an existing `HostVfsTarget`.
pub fn join_host_subpath(base: &HostVfsTarget, tail: &[&str]) -> Result<HostVfsTarget, i16> {
    if tail.is_empty() {
        return Ok(base.clone());
    }
    check_secret_segments(tail)?;
    match base {
        HostVfsTarget::VirtualRoot => Err(STATUS_EACCES),
        HostVfsTarget::Ext4 { path, is_root } => Ok(HostVfsTarget::Ext4 {
            path: join_path_with_segs(path, !(*is_root || path.ends_with('/')), tail),
            is_root: false,
        }),
        HostVfsTarget::Ntfs { path, is_root } => Ok(HostVfsTarget::Ntfs {
            path: join_path_with_segs(path, !(*is_root || path.ends_with('/')), tail),
            is_root: false,
        }),
        HostVfsTarget::Btrfs { path, is_root } => Ok(HostVfsTarget::Btrfs {
            path: join_path_with_segs(path, !(*is_root || path.ends_with('/')), tail),
            is_root: false,
        }),
        HostVfsTarget::Xfs { path, is_root } => Ok(HostVfsTarget::Xfs {
            path: join_path_with_segs(path, !(*is_root || path.ends_with('/')), tail),
            is_root: false,
        }),
        HostVfsTarget::Vfat { path, is_root } => {
            let joined = join_path_with_segs(path, !(*is_root || path.ends_with('/')), tail);
            if is_restricted_secret_path(&joined) {
                return Err(STATUS_EACCES);
            }
            Ok(HostVfsTarget::Vfat {
                path: joined,
                is_root: false,
            })
        }
        HostVfsTarget::F2fs { path, is_root } => Ok(HostVfsTarget::F2fs {
            path: join_path_with_segs(path, !(*is_root || path.ends_with('/')), tail),
            is_root: false,
        }),
        HostVfsTarget::Esp { rel, is_root } => {
            let joined = if *is_root || rel == "/" {
                build_target_string("", "/", tail)
            } else {
                join_path_with_segs(rel, true, tail)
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
            let joined = join_path_with_segs(rel, true, tail);
            if is_restricted_secret_path(&joined) {
                return Err(STATUS_EACCES);
            }
            Ok(HostVfsTarget::Data {
                rel: joined,
                is_root: false,
            })
        }
        HostVfsTarget::Exfat { path, is_root } => Ok(HostVfsTarget::Exfat {
            path: join_path_with_segs(path, !(*is_root || path.ends_with('/')), tail),
            is_root: false,
        }),
        HostVfsTarget::Iso { path, is_root } => Ok(HostVfsTarget::Iso {
            path: join_path_with_segs(path, !(*is_root || path.ends_with('/')), tail),
            is_root: false,
        }),
        HostVfsTarget::Usb { path, .. } => Ok(HostVfsTarget::Usb {
            path: join_path_with_segs(path.trim_end_matches('/'), true, tail),
            is_root: false,
        }),
        HostVfsTarget::Ram { path, .. } => Ok(HostVfsTarget::Ram {
            path: join_path_with_segs(path, true, tail),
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

enum ScopedBranch<'a> {
    Root(ScopedVfsTarget),
    JoinBase {
        base: &'a HostVfsTarget,
        sub_start: usize,
        writable: bool,
        below: usize,
    },
    HostMount {
        host_path: &'a str,
        sub_start: usize,
        writable: bool,
        below: usize,
    },
    Direct {
        writable: bool,
        below: usize,
    },
}

fn resolve_scoped_branch<'a>(
    segs: &[&'a str],
    full_ro: bool,
    allow_grants: bool,
    mounts: &'a [ContainerMount],
    grants: &'a [DynamicGrant],
    dir_home: Option<&'a HostVfsTarget>,
) -> Result<ScopedBranch<'a>, i16> {
    if segs.is_empty() {
        return Ok(ScopedBranch::Root(ScopedVfsTarget::ScopedRoot));
    }
    match segs[0] {
        "home" => {
            let base = dir_home.ok_or(STATUS_ENOENT)?;
            Ok(ScopedBranch::JoinBase {
                base,
                sub_start: 1,
                writable: true,
                below: segs.len() - 1,
            })
        }
        "grants" => {
            if !allow_grants && grants.is_empty() {
                return Err(STATUS_EACCES);
            }
            if segs.len() == 1 {
                return Ok(ScopedBranch::Root(ScopedVfsTarget::GrantsRoot));
            }
            let id = segs[1].parse::<u64>().map_err(|_| STATUS_ENOENT)?;
            let grant = grants.iter().find(|g| g.id == id).ok_or(STATUS_ENOENT)?;
            if segs.len() == 2 {
                return Ok(ScopedBranch::Root(ScopedVfsTarget::GrantIdDir { id }));
            }
            if segs[2] != grant.display_name {
                return Err(STATUS_ENOENT);
            }
            let sub = &segs[3..];
            if !sub.is_empty() && !grant.is_dir {
                return Err(STATUS_ENOTDIR);
            }
            Ok(ScopedBranch::JoinBase {
                base: &grant.target,
                sub_start: 3,
                writable: grant.writable,
                below: sub.len(),
            })
        }
        "mounts" => {
            if mounts.is_empty() {
                return Err(STATUS_ENOENT);
            }
            if segs.len() == 1 {
                return Ok(ScopedBranch::Root(ScopedVfsTarget::MountsRoot));
            }
            let alias = segs[1];
            let m = mounts
                .iter()
                .find(|m| m.alias == alias)
                .ok_or(STATUS_ENOENT)?;
            Ok(ScopedBranch::HostMount {
                host_path: &m.host_path,
                sub_start: 2,
                writable: m.mode == MountMode::ReadWrite,
                below: segs.len() - 2,
            })
        }
        _ => {
            if !full_ro {
                return Err(STATUS_EACCES);
            }
            Ok(ScopedBranch::Direct {
                writable: false,
                below: segs.len() - 1,
            })
        }
    }
}

/// Resolves a guest VFS path into caller-owned path buffer `out` with zero heap allocations
/// once `out` has capacity, returning exact [`ScopedAccessMeta`].
pub fn resolve_scoped_access_into(
    raw: &str,
    full_ro: bool,
    allow_grants: bool,
    mounts: &[ContainerMount],
    grants: &[DynamicGrant],
    dir_home: Option<&HostVfsTarget>,
    out: &mut String,
) -> Result<ScopedAccessMeta, i16> {
    out.clear();
    let parts = split_clean_segments(raw)?;
    let segs = parts.as_slice();
    match resolve_scoped_branch(segs, full_ro, allow_grants, mounts, grants, dir_home)? {
        ScopedBranch::Root(target) => Ok(ScopedAccessMeta {
            target: match target {
                ScopedVfsTarget::ScopedRoot => ScopedTargetMeta::ScopedRoot,
                ScopedVfsTarget::GrantsRoot => ScopedTargetMeta::GrantsRoot,
                ScopedVfsTarget::GrantIdDir { id } => ScopedTargetMeta::GrantIdDir { id },
                ScopedVfsTarget::MountsRoot => ScopedTargetMeta::MountsRoot,
                ScopedVfsTarget::Host(_) => unreachable!(),
            },
            writable: false,
            below: 0,
        }),
        ScopedBranch::JoinBase {
            base,
            sub_start,
            writable,
            below,
        } => Ok(ScopedAccessMeta {
            target: write_joined_target_into(base, &segs[sub_start..], out)?,
            writable,
            below,
        }),
        ScopedBranch::HostMount {
            host_path,
            sub_start,
            writable,
            below,
        } => {
            let base_parts = split_host_path_segments(host_path)?;
            let base_segs = base_parts.as_slice();
            let sub = &segs[sub_start..];
            let target = if base_segs.is_empty() {
                if sub.is_empty() {
                    ScopedTargetMeta::HostLocal {
                        kind: HostLocalKind::VirtualRoot,
                        is_root: true,
                    }
                } else {
                    return Err(STATUS_EACCES);
                }
            } else {
                write_mount_and_sub_into(base_segs[0], &base_segs[1..], sub, out)?
            };
            Ok(ScopedAccessMeta {
                target,
                writable,
                below,
            })
        }
        ScopedBranch::Direct { writable, below } => Ok(ScopedAccessMeta {
            target: write_mount_and_sub_into(segs[0], &[], &segs[1..], out)?,
            writable,
            below,
        }),
    }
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
    let segs = parts.as_slice();
    match resolve_scoped_branch(segs, full_ro, allow_grants, mounts, grants, dir_home)? {
        ScopedBranch::Root(target) => Ok(ScopedAccess {
            target,
            writable: false,
            below: 0,
        }),
        ScopedBranch::JoinBase {
            base,
            sub_start,
            writable,
            below,
        } => Ok(ScopedAccess {
            target: ScopedVfsTarget::Host(join_host_subpath(base, &segs[sub_start..])?),
            writable,
            below,
        }),
        ScopedBranch::HostMount {
            host_path,
            sub_start,
            writable,
            below,
        } => {
            let base = parse_host_path(host_path)?;
            let target = join_host_subpath(&base, &segs[sub_start..])?;
            Ok(ScopedAccess {
                target: ScopedVfsTarget::Host(target),
                writable,
                below,
            })
        }
        ScopedBranch::Direct { writable, below } => Ok(ScopedAccess {
            target: ScopedVfsTarget::Host(map_mount_and_tail(segs[0], &segs[1..])?),
            writable,
            below,
        }),
    }
}

/// Validates a POSIX rename across two guest paths with zero heap allocations once `old_out` and
/// `new_out` have capacity, returning both [`ServiceSlice`] endpoints on the same volume.
#[expect(clippy::too_many_arguments)]
pub fn resolve_scoped_rename_into<'a>(
    old_raw: &str,
    new_raw: &str,
    full_ro: bool,
    allow_grants: bool,
    mounts: &[ContainerMount],
    grants: &[DynamicGrant],
    dir_home: Option<&HostVfsTarget>,
    old_out: &'a mut String,
    new_out: &'a mut String,
) -> Result<(ServiceSlice<'a>, ServiceSlice<'a>), i16> {
    let old_meta = resolve_scoped_access_into(
        old_raw,
        full_ro,
        allow_grants,
        mounts,
        grants,
        dir_home,
        old_out,
    )?;
    let old = old_meta.entry_slices(old_out)?;
    let new_meta = resolve_scoped_access_into(
        new_raw,
        full_ro,
        allow_grants,
        mounts,
        grants,
        dir_home,
        new_out,
    )?;
    let new = new_meta.entry_slices(new_out)?;
    if old.vol != new.vol {
        return Err(STATUS_EXDEV);
    }
    Ok((old, new))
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
    let old = resolve_scoped_access(old_raw, full_ro, allow_grants, mounts, grants, dir_home)?
        .entry_path()?;
    let new = resolve_scoped_access(new_raw, full_ro, allow_grants, mounts, grants, dir_home)?
        .entry_path()?;
    if old.vol != new.vol {
        return Err(STATUS_EXDEV);
    }
    Ok((old, new))
}

/// Sanitizes a file or directory basename directly into caller buffer `out` with zero heap
/// allocations once `out` has sufficient capacity (`>= 96` bytes).
pub fn sanitize_grant_display_name_into(host_path: &str, is_dir: bool, out: &mut String) {
    out.clear();
    let trimmed = host_path.trim().trim_end_matches('/');
    let raw_base = trimmed.rsplit(['/', ':']).next().unwrap_or("").trim();
    out.reserve(96);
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
    let trimmed_end = out.trim_end().trim_end_matches('.').len();
    out.truncate(trimmed_end);
    let stripped = out.trim_start().trim_start_matches('.');
    let leading_trim = out.len() - stripped.len();
    if leading_trim > 0 {
        out.drain(..leading_trim);
    }
    if out.is_empty() || out == "." || out == ".." {
        out.clear();
        out.push_str(if is_dir { "folder" } else { "file" });
    }
}

/// Sanitizes a file or directory basename for use as a live `/grants/<id>/<name>` entry.
pub fn sanitize_grant_display_name(host_path: &str, is_dir: bool) -> String {
    let mut out = String::with_capacity(96);
    sanitize_grant_display_name_into(host_path, is_dir, &mut out);
    out
}

fn is_ascii_digits(s: &str) -> bool {
    !s.is_empty() && s.len() <= 3 && s.bytes().all(|b| b.is_ascii_digit())
}

enum VfsRequestRef<'a> {
    Stat {
        path: &'a str,
    },
    ReadDir {
        path: &'a str,
        cursor: u64,
    },
    Read {
        path: &'a str,
        offset: u64,
        max_len: u32,
    },
}

fn decode_request_v1_ref(buf: &[u8], max_payload: usize) -> Result<VfsRequestRef<'_>, i16> {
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
        OP_STAT => Ok(VfsRequestRef::Stat { path }),
        OP_READDIR => Ok(VfsRequestRef::ReadDir { path, cursor: arg0 }),
        OP_READ => Ok(VfsRequestRef::Read {
            path,
            offset: arg0,
            max_len: arg1.min(cap),
        }),
        _ => Err(STATUS_EROFS),
    }
}

/// Decodes a guest `HC_VFS_RO` request using the legacy 4 KiB single-page payload cap.
pub fn decode_request(buf: &[u8]) -> Result<VfsRequest, i16> {
    decode_request_with_max(buf, MAX_VFS_PAYLOAD_BYTES)
}

/// Decodes a guest `HC_VFS_RO` request with an explicit bulk payload ceiling (up to 1 MiB - 32).
pub fn decode_request_with_max(buf: &[u8], max_payload: usize) -> Result<VfsRequest, i16> {
    Ok(match decode_request_v1_ref(buf, max_payload)? {
        VfsRequestRef::Stat { path } => VfsRequest::Stat {
            path: String::from(path),
        },
        VfsRequestRef::ReadDir { path, cursor } => VfsRequest::ReadDir {
            path: String::from(path),
            cursor,
        },
        VfsRequestRef::Read {
            path,
            offset,
            max_len,
        } => VfsRequest::Read {
            path: String::from(path),
            offset,
            max_len,
        },
    })
}

/// Decodes a `VFS2` (or backward-compatible `VFS1`) request up to `max_payload` bytes, borrowing
/// path strings and write payloads directly from `buf` with zero heap allocations.
pub fn decode_request_v2_ref(
    buf: &[u8],
    max_payload: usize,
) -> Result<(u32, Vfs2RequestRef<'_>), i16> {
    if buf.len() < HEADER_BYTES {
        return Err(STATUS_EINVAL);
    }
    let magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let unsaved = Unsaved::at(u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]));
    if magic == VFS_MAGIC {
        let req = decode_request_v1_ref(buf, max_payload)?;
        return Ok((
            VFS_MAGIC,
            match req {
                VfsRequestRef::Stat { path } => Vfs2RequestRef::Stat {
                    path,
                    can_save: false,
                },
                VfsRequestRef::ReadDir { path, cursor } => Vfs2RequestRef::ReadDir { path, cursor },
                VfsRequestRef::Read {
                    path,
                    offset,
                    max_len,
                } => Vfs2RequestRef::Read {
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
    let single_path = || -> Result<&str, i16> {
        if payload_len > MAX_VFS_PATH_BYTES {
            return Err(STATUS_EINVAL);
        }
        core::str::from_utf8(payload).map_err(|_| STATUS_EINVAL)
    };
    let req = match op {
        OP_STAT => Vfs2RequestRef::Stat {
            path: single_path()?,
            can_save: arg0 & STAT_CAN_SAVE != 0,
        },
        OP_READDIR => Vfs2RequestRef::ReadDir {
            path: single_path()?,
            cursor: arg0,
        },
        OP_READ => Vfs2RequestRef::Read {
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
            Vfs2RequestRef::Write {
                path,
                offset: arg0,
                flags: arg1,
                data: &payload[aux0..],
                unsaved,
            }
        }
        OP_CREATE => Vfs2RequestRef::Create {
            path: single_path()?,
            mode: arg1,
            flags: aux0 as u32,
        },
        OP_MKDIR => Vfs2RequestRef::Mkdir {
            path: single_path()?,
            mode: arg1,
        },
        OP_UNLINK => Vfs2RequestRef::Unlink {
            path: single_path()?,
        },
        OP_RMDIR => Vfs2RequestRef::Rmdir {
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
            Vfs2RequestRef::Rename {
                old_path,
                new_path,
                flags: arg1,
            }
        }
        OP_TRUNCATE => Vfs2RequestRef::Truncate {
            path: single_path()?,
            size: arg0,
            unsaved,
        },
        OP_CHMOD => Vfs2RequestRef::Chmod {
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
            Vfs2RequestRef::Symlink { link_path, target }
        }
        OP_READLINK => Vfs2RequestRef::Readlink {
            path: single_path()?,
        },
        OP_STATFS => Vfs2RequestRef::StatFs {
            path: single_path()?,
        },
        OP_FSYNC => Vfs2RequestRef::Fsync {
            path: single_path()?,
            unsaved: Unsaved {
                first: aux0 as u32,
                ..unsaved
            },
        },
        OP_UTIMENS => Vfs2RequestRef::Utimens {
            path: single_path()?,
            mtime_sec: arg0,
            mtime_nsec: arg1,
        },
        OP_FALLOCATE => {
            if aux0 == 0 || aux0 > MAX_VFS_PATH_BYTES || aux0 + 8 != payload_len {
                return Err(STATUS_EINVAL);
            }
            let path = core::str::from_utf8(&payload[..aux0]).map_err(|_| STATUS_EINVAL)?;
            let len = u64::from_le_bytes(
                payload[aux0..aux0 + 8]
                    .try_into()
                    .map_err(|_| STATUS_EINVAL)?,
            );
            Vfs2RequestRef::Fallocate {
                path,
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

/// Decodes a `VFS2` (or backward-compatible `VFS1`) request up to `max_payload` bytes.
pub fn decode_request_v2(buf: &[u8], max_payload: usize) -> Result<(u32, Vfs2Request), i16> {
    let (magic, req) = decode_request_v2_ref(buf, max_payload)?;
    Ok((magic, req.to_owned()))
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

#[inline]
fn is_valid_dirent_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes == b"." || bytes == b".." {
        return false;
    }
    let mut has_backslash = false;
    for &b in bytes {
        if b == b'/' || b == 0 {
            return false;
        }
        if b == b'\\' {
            has_backslash = true;
        }
    }
    // Without `/` or `\`, `name` is a single component so `boot_secret_matches` (`EFI/cranos/*`)
    // cannot match, and `is_real_credential_segment` only matches `WIFI.{KEY,BAK,DAT}*` (>= 8 B).
    if !has_backslash {
        let trimmed = name.trim();
        let tb = trimmed.as_bytes();
        if tb.len() < 8 || (tb[0] | 0x20) != b'w' {
            return true;
        }
    }
    !is_restricted_secret_path(name)
}

fn pack_readdir_iter_into<'a>(
    entries: impl Iterator<Item = (&'a str, bool, u64)>,
    total_hint: usize,
    cursor: u64,
    cap: usize,
    out: &mut Vec<u8>,
) -> u32 {
    out.clear();
    let limit = cap.min(MAX_VFS_BULK_PAYLOAD_BYTES);
    let start = usize::try_from(cursor).unwrap_or(usize::MAX);
    let reserve_hint = limit.min(
        total_hint
            .saturating_sub(start)
            .saturating_mul(40)
            .saturating_add(16),
    );
    out.reserve(reserve_hint);
    let mut next_cursor: u32 = 0;

    let valid = entries.filter(|&(name, _, _)| is_valid_dirent_name(name));
    for (idx, (name, is_dir, size)) in valid.enumerate().skip(start) {
        let name_bytes = name.as_bytes();
        if name_bytes.len() > u16::MAX as usize {
            continue;
        }
        let rec_len = 12 + name_bytes.len();
        if out.len() + rec_len > limit {
            next_cursor = u32::try_from(idx).unwrap_or(0);
            break;
        }
        let mut rec_hdr = [0u8; 12];
        rec_hdr[0] = u8::from(is_dir);
        rec_hdr[2..4].copy_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        rec_hdr[4..12].copy_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&rec_hdr);
        out.extend_from_slice(name_bytes);
    }

    next_cursor
}

/// Packs directory entries starting at `cursor` into caller buffer `out` with zero heap allocations
/// once `out` has capacity, returning `next_cursor` (`0` indicates end of directory).
pub fn pack_readdir_page_into(
    entries: &[VfsDirEntry],
    cursor: u64,
    cap: usize,
    out: &mut Vec<u8>,
) -> u32 {
    pack_readdir_iter_into(
        entries.iter().map(|e| (e.name.as_str(), e.is_dir, e.size)),
        entries.len(),
        cursor,
        cap,
        out,
    )
}

/// Packs borrowed [`VfsDirEntryRef`] entries starting at `cursor` directly into `out` with zero
/// heap allocations once `out` has capacity, returning `next_cursor` (`0` indicates end of
/// directory).
pub fn pack_readdir_page_refs_into(
    entries: &[VfsDirEntryRef<'_>],
    cursor: u64,
    cap: usize,
    out: &mut Vec<u8>,
) -> u32 {
    pack_readdir_iter_into(
        entries.iter().map(|e| (e.name, e.is_dir, e.size)),
        entries.len(),
        cursor,
        cap,
        out,
    )
}

/// Packs a slice of directory entries starting at `cursor` into the binary dirent stream,
/// filtering restricted secret names and returning `(packed_bytes, next_cursor)`.
/// `next_cursor == 0` indicates end of directory.
pub fn pack_readdir_page(entries: &[VfsDirEntry], cursor: u64, cap: usize) -> (Vec<u8>, u32) {
    let mut out = Vec::with_capacity(
        cap.min(MAX_VFS_BULK_PAYLOAD_BYTES)
            .min(entries.len() * 40 + 16),
    );
    let next_cursor = pack_readdir_page_into(entries, cursor, cap, &mut out);
    (out, next_cursor)
}

/// Zero-allocation streaming directory decoder yielding borrowed [`VfsDirEntryRef`] slices to
/// `on_entry` without retaining an invariant lifetime across calls.
pub fn visit_readdir_page_refs<'a>(
    mut bytes: &'a [u8],
    mut on_entry: impl FnMut(VfsDirEntryRef<'a>),
) -> Result<(), i16> {
    while !bytes.is_empty() {
        if bytes.len() < 12 {
            return Err(STATUS_EINVAL);
        }
        let is_dir = bytes[0] != 0;
        let name_len = u16::from_le_bytes([bytes[2], bytes[3]]) as usize;
        let size = u64::from_le_bytes([
            bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11],
        ]);
        if bytes.len() < 12 + name_len {
            return Err(STATUS_EINVAL);
        }
        let name = core::str::from_utf8(&bytes[12..12 + name_len]).map_err(|_| STATUS_EINVAL)?;
        on_entry(VfsDirEntryRef { name, is_dir, size });
        bytes = &bytes[12 + name_len..];
    }
    Ok(())
}

/// Zero-allocation directory stream decoder pushing borrowed [`VfsDirEntryRef`] slices into
/// caller buffer `out` once `out` has capacity.
pub fn unpack_readdir_page_refs_into<'a>(
    bytes: &'a [u8],
    out: &mut Vec<VfsDirEntryRef<'a>>,
) -> Result<(), i16> {
    out.clear();
    visit_readdir_page_refs(bytes, |entry| out.push(entry))
}

/// Decodes packed dirent records directly into caller vector `out`, recycling existing
/// `VfsDirEntry` name buffers via `spare` for zero steady-state allocations.
pub fn unpack_readdir_page_into(
    mut bytes: &[u8],
    out: &mut Vec<VfsDirEntry>,
    spare: &mut Vec<VfsDirEntry>,
) -> Result<(), i16> {
    spare.append(out);
    while !bytes.is_empty() {
        if bytes.len() < 12 {
            return Err(STATUS_EINVAL);
        }
        let is_dir = bytes[0] != 0;
        let name_len = u16::from_le_bytes([bytes[2], bytes[3]]) as usize;
        let size = u64::from_le_bytes([
            bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11],
        ]);
        if bytes.len() < 12 + name_len {
            return Err(STATUS_EINVAL);
        }
        let name = core::str::from_utf8(&bytes[12..12 + name_len]).map_err(|_| STATUS_EINVAL)?;
        if let Some(mut reused) = spare.pop() {
            reused.name.clear();
            reused.name.push_str(name);
            reused.is_dir = is_dir;
            reused.size = size;
            out.push(reused);
        } else {
            out.push(VfsDirEntry {
                name: String::from(name),
                is_dir,
                size,
            });
        }
        bytes = &bytes[12 + name_len..];
    }
    Ok(())
}

/// Decodes packed dirent records produced by [`pack_readdir_page`].
pub fn unpack_readdir_page(mut bytes: &[u8]) -> Result<Vec<VfsDirEntry>, i16> {
    let mut out = Vec::with_capacity(bytes.len() / 24);
    while !bytes.is_empty() {
        if bytes.len() < 12 {
            return Err(STATUS_EINVAL);
        }
        let is_dir = bytes[0] != 0;
        let name_len = u16::from_le_bytes([bytes[2], bytes[3]]) as usize;
        let size = u64::from_le_bytes([
            bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11],
        ]);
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
