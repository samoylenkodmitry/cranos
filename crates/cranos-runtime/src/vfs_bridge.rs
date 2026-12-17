//! Read-only host-mediated VFS protocol (`+vfs=ro`, `HC_VFS_RO = 0xC4A0_0012`).
//!
//! Allows explicitly granted Linux file-manager containers (such as `ranger`) to browse
//! CranOS's mounted filesystems (`/mnt/cranos/{vol0..N, ntfs0..N, esp0, ram}`) without
//! exposing raw block devices or restricted credential files.

use alloc::{format, string::String, vec::Vec};

use crate::wifi::storage::is_restricted_secret_path;

/// VMMCALL hypercall number for read-only host VFS RPC.
pub const HC_VFS_RO: u64 = 0xC4A0_0012;
/// Magic word `"VFS1"` in little-endian (`0x5646_5331`).
pub const VFS_MAGIC: u32 = 0x5646_5331;
/// Fixed wire header size in bytes.
pub const HEADER_BYTES: usize = 32;
/// Maximum shared request/response buffer passed across `HC_VFS_RO` (one 4 KiB guest page).
pub const MAX_VFS_BUF_BYTES: usize = 4096;
/// Maximum file payload or dirent block returned in one 4 KiB page call.
pub const MAX_VFS_PAYLOAD_BYTES: usize = 3840;
/// Maximum UTF-8 guest VFS path length.
pub const MAX_VFS_PATH_BYTES: usize = 512;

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
    Ram { path: String, is_root: bool },
}

/// Validates and maps a guest VFS path (`/`, `/vol0/...`, `/ntfs0/...`, `/esp0/...`, `/ram/...`)
/// into a CranOS host target, rejecting traversal and restricted secret files.
pub fn map_guest_vfs_path(raw: &str) -> Result<HostVfsTarget, i16> {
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

    if parts.is_empty() {
        return Ok(HostVfsTarget::VirtualRoot);
    }

    let mount = parts[0];
    let tail = &parts[1..];
    if tail.iter().any(|seg| is_restricted_secret_path(seg)) {
        return Err(STATUS_EACCES);
    }
    let joined_tail = tail.join("/");
    if !joined_tail.is_empty() && is_restricted_secret_path(&joined_tail) {
        return Err(STATUS_EACCES);
    }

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

fn is_ascii_digits(s: &str) -> bool {
    !s.is_empty() && s.len() <= 3 && s.bytes().all(|b| b.is_ascii_digit())
}

/// Decodes a guest `HC_VFS_RO` request from the shared page buffer.
pub fn decode_request(buf: &[u8]) -> Result<VfsRequest, i16> {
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
            max_len: arg1.min(MAX_VFS_PAYLOAD_BYTES as u32),
        }),
        _ => Err(STATUS_EROFS),
    }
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
    let take = payload.len().min(buf.len() - HEADER_BYTES).min(MAX_VFS_PAYLOAD_BYTES);
    buf[0..4].copy_from_slice(&VFS_MAGIC.to_le_bytes());
    buf[4..6].copy_from_slice(&op.to_le_bytes());
    buf[6..8].copy_from_slice(&status.to_le_bytes());
    buf[8..16].copy_from_slice(&arg0.to_le_bytes());
    buf[16..20].copy_from_slice(&arg1.to_le_bytes());
    buf[20..24].copy_from_slice(&(take as u32).to_le_bytes());
    buf[24..32].fill(0);
    if take > 0 {
        buf[HEADER_BYTES..HEADER_BYTES + take].copy_from_slice(&payload[..take]);
    }
    HEADER_BYTES + take
}

/// Packs a slice of directory entries starting at `cursor` into the binary dirent stream,
/// filtering restricted secret names and returning `(packed_bytes, next_cursor)`.
/// `next_cursor == 0` indicates end of directory.
pub fn pack_readdir_page(entries: &[VfsDirEntry], cursor: u64, cap: usize) -> (Vec<u8>, u32) {
    let limit = cap.min(MAX_VFS_PAYLOAD_BYTES);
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
