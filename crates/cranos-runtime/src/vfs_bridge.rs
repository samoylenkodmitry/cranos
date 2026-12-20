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

use crate::wifi::storage::is_restricted_secret_path;

/// VMMCALL hypercall number for host VFS RPC.
pub const HC_VFS_RO: u64 = 0xC4A0_0012;
/// Magic word `"VFS1"` in little-endian (`0x5646_5331`).
pub const VFS_MAGIC: u32 = 0x5646_5331;
/// Fixed wire header size in bytes.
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

pub const STATUS_OK: i16 = 0;
pub const STATUS_ENOENT: i16 = -2;
pub const STATUS_EIO: i16 = -5;
pub const STATUS_EACCES: i16 = -13;
pub const STATUS_ENOTDIR: i16 = -20;
pub const STATUS_EISDIR: i16 = -21;
pub const STATUS_EINVAL: i16 = -22;
pub const STATUS_EROFS: i16 = -30;

pub const FLAG_IS_DIR: u32 = 1 << 0;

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
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VfsRequest {
    Stat { path: String },
    ReadDir { path: String, cursor: u64 },
    Read { path: String, offset: u64, max_len: u32 },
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
    Esp { rel: String, is_root: bool },
    Data { rel: String, is_root: bool },
    Exfat { path: String, is_root: bool },
    Iso { path: String, is_root: bool },
    Ram { path: String, is_root: bool },
}

/// Resolved target inside a container's scoped VFS namespace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScopedVfsTarget {
    /// Container VFS root (`/`) showing only granted namespaces (`grants`, `mounts`, and ambient roots if `full_ro`).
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
    let parts = split_clean_segments(raw)?;
    if parts.is_empty() {
        return Ok(ScopedVfsTarget::ScopedRoot);
    }

    match parts[0] {
        "grants" => {
            if !allow_grants && grants.is_empty() {
                return Err(STATUS_EACCES);
            }
            if parts.len() == 1 {
                return Ok(ScopedVfsTarget::GrantsRoot);
            }
            let id = parts[1].parse::<u64>().map_err(|_| STATUS_ENOENT)?;
            let grant = grants.iter().find(|g| g.id == id).ok_or(STATUS_ENOENT)?;
            if parts.len() == 2 {
                return Ok(ScopedVfsTarget::GrantIdDir { id });
            }
            if parts[2] != grant.display_name {
                return Err(STATUS_ENOENT);
            }
            let sub = &parts[3..];
            if !sub.is_empty() && !grant.is_dir {
                return Err(STATUS_ENOTDIR);
            }
            let target = join_host_subpath(&grant.target, sub)?;
            Ok(ScopedVfsTarget::Host(target))
        }
        "mounts" => {
            if mounts.is_empty() {
                return Err(STATUS_ENOENT);
            }
            if parts.len() == 1 {
                return Ok(ScopedVfsTarget::MountsRoot);
            }
            let alias = parts[1];
            let m = mounts
                .iter()
                .find(|m| m.alias == alias)
                .ok_or(STATUS_ENOENT)?;
            let base = parse_host_path(&m.host_path)?;
            let target = join_host_subpath(&base, &parts[2..])?;
            Ok(ScopedVfsTarget::Host(target))
        }
        _ => {
            if !full_ro {
                return Err(STATUS_EACCES);
            }
            Ok(ScopedVfsTarget::Host(map_mount_and_tail(
                parts[0],
                &parts[1..],
            )?))
        }
    }
}

/// Sanitizes a file or directory basename for use as a live `/mnt/grants/<id>/<name>` entry.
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

/// Encodes a 32-byte wire reply header for `HC_VFS_RO`.
pub fn encode_reply_header(
    op: u16,
    status: i16,
    arg0: u64,
    arg1: u32,
    payload_len: usize,
) -> [u8; HEADER_BYTES] {
    let mut hdr = [0u8; HEADER_BYTES];
    hdr[0..4].copy_from_slice(&VFS_MAGIC.to_le_bytes());
    hdr[4..6].copy_from_slice(&op.to_le_bytes());
    hdr[6..8].copy_from_slice(&status.to_le_bytes());
    hdr[8..16].copy_from_slice(&arg0.to_le_bytes());
    hdr[16..20].copy_from_slice(&arg1.to_le_bytes());
    hdr[20..24].copy_from_slice(&(payload_len as u32).to_le_bytes());
    hdr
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
