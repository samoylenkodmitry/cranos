//! Kernel read-only host VFS service (`+vfs=ro`, `HC_VFS_RO = 0xC4A0_0012`).
//!
//! Strictly capability-gated per running guest [`Binding`] via [`Lease`].
//! Exposes mounted CranOS filesystems (`/vol0..N`, `/ntfs0..N`, `/esp0`, `/ram`)
//! read-only with restricted secret paths stripped at every operation.

use alloc::{format, string::String, vec::Vec};

use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::{
    FLAG_IS_DIR, HostVfsTarget, MAX_VFS_PAYLOAD_BYTES, OP_READ, OP_READDIR, OP_STAT, STATUS_EACCES,
    STATUS_EIO, STATUS_EISDIR, STATUS_ENOENT, STATUS_ENOTDIR, STATUS_OK, VfsDirEntry, VfsRequest,
    decode_request, encode_reply, map_guest_vfs_path, pack_readdir_page,
};

use crate::sync::SpinMutex;

const MAX_VFS_LEASES: usize = 4;

static GRANTS: SpinMutex<Vec<Binding>> = SpinMutex::new(Vec::new());

/// Scoped read-only VFS capability lease tied to one Linux container's lifetime.
pub struct Lease(Binding);

impl Lease {
    pub fn open(id: Binding) -> Result<Self, String> {
        let mut guard = GRANTS.lock();
        if guard.contains(&id) {
            return Err(String::from("VFS lease already active for session"));
        }
        if guard.len() >= MAX_VFS_LEASES {
            return Err(String::from("too many active VFS leases"));
        }
        guard.push(id);
        Ok(Self(id))
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        GRANTS.lock().retain(|&b| b != self.0);
    }
}

/// Returns `true` only when `id` currently holds an active `+vfs=ro` [`Lease`].
pub fn is_authorized(id: Binding) -> bool {
    GRANTS.lock().contains(&id)
}

/// Handles one page-aligned `HC_VFS_RO` request/response buffer in place.
pub fn handle_rpc(page: &mut [u8]) -> u64 {
    let req = match decode_request(page) {
        Ok(req) => req,
        Err(status) => {
            encode_reply(page, 0, status, 0, 0, &[]);
            return 0;
        }
    };

    match req {
        VfsRequest::Stat { path } => match stat_path(&path) {
            Ok((is_dir, size)) => {
                let flags = if is_dir { FLAG_IS_DIR } else { 0 };
                encode_reply(page, OP_STAT, STATUS_OK, size, flags, &[]);
            }
            Err(status) => {
                encode_reply(page, OP_STAT, status, 0, 0, &[]);
            }
        },
        VfsRequest::ReadDir { path, cursor } => match list_path(&path) {
            Ok(entries) => {
                let (packed, next_cursor) =
                    pack_readdir_page(&entries, cursor, MAX_VFS_PAYLOAD_BYTES);
                encode_reply(page, OP_READDIR, STATUS_OK, 0, next_cursor, &packed);
            }
            Err(status) => {
                encode_reply(page, OP_READDIR, status, 0, 0, &[]);
            }
        },
        VfsRequest::Read {
            path,
            offset,
            max_len,
        } => {
            let cap = (max_len as usize).min(MAX_VFS_PAYLOAD_BYTES);
            match read_path(&path, offset, cap) {
                Ok(bytes) => {
                    encode_reply(page, OP_READ, STATUS_OK, bytes.len() as u64, 0, &bytes);
                }
                Err(status) => {
                    encode_reply(page, OP_READ, status, 0, 0, &[]);
                }
            }
        }
    }
    0
}

fn virtual_root_entries() -> Vec<VfsDirEntry> {
    let mut out = Vec::new();
    for vi in 0..crate::ext4::volume_count() {
        out.push(VfsDirEntry {
            name: format!("vol{vi}"),
            is_dir: true,
            size: 0,
        });
    }
    for ni in 0..crate::ntfs::volume_count() {
        out.push(VfsDirEntry {
            name: format!("ntfs{ni}"),
            is_dir: true,
            size: 0,
        });
    }
    if crate::fat32::list_dir("/").is_ok() {
        out.push(VfsDirEntry {
            name: String::from("esp0"),
            is_dir: true,
            size: 0,
        });
    }
    out.push(VfsDirEntry {
        name: String::from("ram"),
        is_dir: true,
        size: 0,
    });
    out
}

fn list_path(guest_path: &str) -> Result<Vec<VfsDirEntry>, i16> {
    match map_guest_vfs_path(guest_path)? {
        HostVfsTarget::VirtualRoot => Ok(virtual_root_entries()),
        HostVfsTarget::Ext4 { path, .. } => {
            let list = crate::ext4::list_dir(&path).map_err(|_| STATUS_ENOENT)?;
            Ok(list
                .into_iter()
                .map(|e| VfsDirEntry {
                    name: e.name,
                    is_dir: e.is_dir,
                    size: e.size,
                })
                .collect())
        }
        HostVfsTarget::Ntfs { path, .. } => {
            let list = crate::ntfs::list_dir(&path).map_err(|_| STATUS_ENOENT)?;
            Ok(list
                .into_iter()
                .map(|e| VfsDirEntry {
                    name: e.name,
                    is_dir: e.is_dir,
                    size: e.size,
                })
                .collect())
        }
        HostVfsTarget::Esp { rel, .. } => {
            let list = crate::fat32::list_dir(&rel).map_err(|_| STATUS_ENOENT)?;
            Ok(list
                .into_iter()
                .filter(|(name, _, _)| !crate::wifi::is_restricted_secret_path(name))
                .map(|(name, is_dir, size)| VfsDirEntry {
                    name,
                    is_dir,
                    size: size as u64,
                })
                .collect())
        }
        HostVfsTarget::Ram { is_root: true, .. } => {
            let mut out: Vec<VfsDirEntry> = crate::cranscript::ram_list()
                .into_iter()
                .map(|(name, sz)| VfsDirEntry {
                    name: String::from(name.trim_start_matches("/ram/")),
                    is_dir: false,
                    size: sz as u64,
                })
                .collect();
            out.sort_by(|a, b| a.name.cmp(&b.name));
            Ok(out)
        }
        HostVfsTarget::Ram { is_root: false, .. } => Err(STATUS_ENOTDIR),
    }
}

fn stat_path(guest_path: &str) -> Result<(bool, u64), i16> {
    match map_guest_vfs_path(guest_path)? {
        HostVfsTarget::VirtualRoot => Ok((true, 0)),
        HostVfsTarget::Ext4 { path, is_root } => {
            if is_root {
                return crate::ext4::list_dir(&path)
                    .map(|_| (true, 0))
                    .map_err(|_| STATUS_ENOENT);
            }
            if let Ok((_, total)) = crate::ext4::read_file_range(&path, 0, 0) {
                return Ok((false, total));
            }
            crate::ext4::list_dir(&path)
                .map(|_| (true, 0))
                .map_err(|_| STATUS_ENOENT)
        }
        HostVfsTarget::Ntfs { path, is_root } => {
            if is_root {
                return crate::ntfs::list_dir(&path)
                    .map(|_| (true, 0))
                    .map_err(|_| STATUS_ENOENT);
            }
            if let Ok((_, total)) = crate::ntfs::read_file_range(&path, 0, 0) {
                return Ok((false, total));
            }
            crate::ntfs::list_dir(&path)
                .map(|_| (true, 0))
                .map_err(|_| STATUS_ENOENT)
        }
        HostVfsTarget::Esp { rel, is_root } => {
            if crate::wifi::is_restricted_secret_path(&rel) {
                return Err(STATUS_EACCES);
            }
            if is_root {
                return crate::fat32::list_dir("/")
                    .map(|_| (true, 0))
                    .map_err(|_| STATUS_ENOENT);
            }
            let (parent, name) = split_parent_name(&rel);
            let list = crate::fat32::list_dir(parent).map_err(|_| STATUS_ENOENT)?;
            let Some((_, is_dir, size)) = list
                .into_iter()
                .find(|(n, _, _)| n.eq_ignore_ascii_case(name))
            else {
                return Err(STATUS_ENOENT);
            };
            Ok((is_dir, size as u64))
        }
        HostVfsTarget::Ram { path, is_root } => {
            if is_root {
                return Ok((true, 0));
            }
            let txt = crate::cranscript::ram_read(&path).ok_or(STATUS_ENOENT)?;
            Ok((false, txt.len() as u64))
        }
    }
}

fn read_path(guest_path: &str, offset: u64, cap: usize) -> Result<Vec<u8>, i16> {
    match map_guest_vfs_path(guest_path)? {
        HostVfsTarget::VirtualRoot => Err(STATUS_EISDIR),
        HostVfsTarget::Ext4 { is_root: true, .. }
        | HostVfsTarget::Ntfs { is_root: true, .. }
        | HostVfsTarget::Esp { is_root: true, .. }
        | HostVfsTarget::Ram { is_root: true, .. } => Err(STATUS_EISDIR),
        HostVfsTarget::Ext4 { path, .. } => {
            let (bytes, _) =
                crate::ext4::read_file_range(&path, offset, cap).map_err(|_| STATUS_ENOENT)?;
            Ok(bytes)
        }
        HostVfsTarget::Ntfs { path, .. } => {
            let (bytes, _) =
                crate::ntfs::read_file_range(&path, offset, cap).map_err(|_| STATUS_ENOENT)?;
            Ok(bytes)
        }
        HostVfsTarget::Esp { rel, .. } => {
            if crate::wifi::is_restricted_secret_path(&rel) {
                return Err(STATUS_EACCES);
            }
            let want_end = usize::try_from(offset)
                .ok()
                .and_then(|o| o.checked_add(cap))
                .ok_or(STATUS_EIO)?;
            // Bound ESP read to 16 MiB so large files fail cleanly rather than exhausting heap.
            if want_end > 16 * 1024 * 1024 {
                return Err(STATUS_EIO);
            }
            let raw = crate::fat32::read_file(&rel, want_end.max(1)).map_err(|_| STATUS_ENOENT)?;
            let start = (offset as usize).min(raw.len());
            let end = start.saturating_add(cap).min(raw.len());
            Ok(raw[start..end].to_vec())
        }
        HostVfsTarget::Ram { path, .. } => {
            let txt = crate::cranscript::ram_read(&path).ok_or(STATUS_ENOENT)?;
            let raw = txt.as_bytes();
            let start = usize::try_from(offset).unwrap_or(raw.len()).min(raw.len());
            let end = start.saturating_add(cap).min(raw.len());
            Ok(raw[start..end].to_vec())
        }
    }
}

fn split_parent_name(rel: &str) -> (&str, &str) {
    let trimmed = rel.trim_end_matches('/');
    match trimmed.rfind('/') {
        Some(0) | None => ("/", trimmed.trim_start_matches('/')),
        Some(idx) => (&trimmed[..idx], &trimmed[idx + 1..]),
    }
}
