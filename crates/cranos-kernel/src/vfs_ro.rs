//! Kernel host-mediated VFS service (`HC_VFS_RO = 0xC4A0_0012`).
//!
//! Strictly capability-gated per running guest [`Binding`] via [`Lease`]:
//! - `/grants/<id>/<name>[/...]` exposes only files or directories explicitly granted
//!   to that container by the user (zero copying, unlimited file size).
//! - `/mounts/<alias>[/...]` exposes only host folders configured on that container.
//! - `/vol0..N`, `/ntfs0..N`, `/esp0`, `/data`, `/exfat0..N`, `/iso0..N`, `/ram` are
//!   exposed only when `+vfs=ro` is granted, with restricted secret paths stripped.

use alloc::{format, string::String, vec::Vec};

use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::{
    ContainerMount, DynamicGrant, FLAG_IS_DIR, HostVfsTarget, MAX_DYNAMIC_GRANTS,
    MAX_VFS_BULK_PAYLOAD_BYTES, OP_READ, OP_READDIR, OP_STAT, STATUS_EACCES, STATUS_EIO,
    STATUS_EISDIR, STATUS_ENOENT, STATUS_ENOTDIR, STATUS_OK, ScopedVfsTarget, VfsDirEntry,
    VfsRequest, pack_readdir_page, parse_host_path, resolve_scoped_path,
    sanitize_grant_display_name,
};

use crate::sync::SpinMutex;

const MAX_VFS_LEASES: usize = 32;

/// Initial live file/directory grant pre-registered when launching a container.
#[derive(Clone, Debug)]
pub struct PendingGrant {
    pub host_path: String,
    pub is_dir: bool,
}

struct SessionLease {
    id: Binding,
    full_ro: bool,
    allow_grants: bool,
    mounts: Vec<ContainerMount>,
    next_grant_id: u64,
    grants: Vec<DynamicGrant>,
}

static GRANTS: SpinMutex<Vec<SessionLease>> = SpinMutex::new(Vec::new());

/// Scoped host VFS capability lease tied to one Linux container's lifetime.
pub struct Lease(Binding);

impl Lease {
    /// Opens a per-container scoped VFS lease, optionally pre-registering one initial
    /// live grant and returning its guest path (`/mnt/grants/1/<name>`).
    pub fn open_scoped(
        id: Binding,
        full_ro: bool,
        allow_grants: bool,
        mounts: Vec<ContainerMount>,
        initial_grant: Option<PendingGrant>,
    ) -> Result<(Self, Option<String>), String> {
        let mut grants = Vec::new();
        let mut next_grant_id = 1u64;
        let mut initial_guest_path = None;
        if let Some(pending) = initial_grant {
            if !allow_grants {
                return Err(String::from("container disables Files open grants"));
            }
            let target = parse_host_path(&pending.host_path)
                .map_err(|_| String::from("invalid or restricted host grant path"))?;
            if matches!(target, HostVfsTarget::VirtualRoot) {
                return Err(String::from("cannot grant virtual filesystem root"));
            }
            let display_name = sanitize_grant_display_name(&pending.host_path, pending.is_dir);
            let gid = next_grant_id;
            next_grant_id += 1;
            initial_guest_path = Some(format!("/mnt/grants/{gid}/{display_name}"));
            grants.push(DynamicGrant {
                id: gid,
                display_name,
                target,
                is_dir: pending.is_dir,
            });
        }

        let mut guard = GRANTS.lock();
        if guard.iter().any(|s| s.id == id) {
            return Err(String::from("VFS lease already active for session"));
        }
        if guard.len() >= MAX_VFS_LEASES {
            return Err(String::from("too many active VFS leases"));
        }
        guard.push(SessionLease {
            id,
            full_ro,
            allow_grants,
            mounts,
            next_grant_id,
            grants,
        });
        Ok((Self(id), initial_guest_path))
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        GRANTS.lock().retain(|s| s.id != self.0);
    }
}

/// Returns `true` when `id` currently holds an active VFS [`Lease`].
pub fn is_authorized(id: Binding) -> bool {
    GRANTS.lock().iter().any(|s| s.id == id)
}

/// Mints a new live file or directory grant for a running container, returning its
/// zero-copy guest path (`/mnt/grants/<id>/<name>`).
pub fn add_live_grant(id: Binding, host_path: &str, is_dir: bool) -> Result<String, String> {
    let target = parse_host_path(host_path)
        .map_err(|_| String::from("invalid or restricted host grant path"))?;
    if matches!(target, HostVfsTarget::VirtualRoot) {
        return Err(String::from("cannot grant virtual filesystem root"));
    }
    let display_name = sanitize_grant_display_name(host_path, is_dir);
    let mut guard = GRANTS.lock();
    let sess = guard
        .iter_mut()
        .find(|s| s.id == id)
        .ok_or_else(|| String::from("container has no active VFS lease"))?;
    if !sess.allow_grants {
        return Err(String::from("container policy disables Files open grants"));
    }
    if let Some(existing) = sess
        .grants
        .iter()
        .find(|g| g.target == target && g.is_dir == is_dir)
    {
        return Ok(format!("/mnt/grants/{}/{}", existing.id, existing.display_name));
    }
    let gid = sess.next_grant_id;
    sess.next_grant_id = sess.next_grant_id.saturating_add(1);
    if sess.grants.len() >= MAX_DYNAMIC_GRANTS {
        sess.grants.remove(0);
    }
    sess.grants.push(DynamicGrant {
        id: gid,
        display_name: display_name.clone(),
        target,
        is_dir,
    });
    Ok(format!("/mnt/grants/{gid}/{display_name}"))
}

struct SessionSnapshot {
    full_ro: bool,
    allow_grants: bool,
    mounts: Vec<ContainerMount>,
    grants: Vec<DynamicGrant>,
}

fn snapshot_session(id: Binding) -> Option<SessionSnapshot> {
    let guard = GRANTS.lock();
    let sess = guard.iter().find(|s| s.id == id)?;
    Some(SessionSnapshot {
        full_ro: sess.full_ro,
        allow_grants: sess.allow_grants,
        mounts: sess.mounts.clone(),
        grants: sess.grants.clone(),
    })
}

/// Executes one decoded `HC_VFS_RO` request against `id`'s scoped lease with up to
/// `max_payload` bytes returned (up to `MAX_VFS_BULK_PAYLOAD_BYTES`, 1 MiB - 32).
pub fn handle_rpc_bulk(
    id: Binding,
    req: VfsRequest,
    max_payload: usize,
) -> (u16, i16, u64, u32, Vec<u8>) {
    let Some(snap) = snapshot_session(id) else {
        return (0, STATUS_EACCES, 0, 0, Vec::new());
    };
    let max_pay = max_payload.min(MAX_VFS_BULK_PAYLOAD_BYTES);

    match req {
        VfsRequest::Stat { path } => match stat_scoped(&snap, &path) {
            Ok((is_dir, size)) => {
                let flags = if is_dir { FLAG_IS_DIR } else { 0 };
                (OP_STAT, STATUS_OK, size, flags, Vec::new())
            }
            Err(status) => (OP_STAT, status, 0, 0, Vec::new()),
        },
        VfsRequest::ReadDir { path, cursor } => match list_scoped(&snap, &path) {
            Ok(entries) => {
                let (packed, next_cursor) = pack_readdir_page(&entries, cursor, max_pay);
                (OP_READDIR, STATUS_OK, 0, next_cursor, packed)
            }
            Err(status) => (OP_READDIR, status, 0, 0, Vec::new()),
        },
        VfsRequest::Read {
            path,
            offset,
            max_len,
        } => {
            let cap = (max_len as usize).min(max_pay);
            match read_scoped(&snap, &path, offset, cap) {
                Ok(bytes) => {
                    let n = bytes.len() as u64;
                    (OP_READ, STATUS_OK, n, 0, bytes)
                }
                Err(status) => (OP_READ, status, 0, 0, Vec::new()),
            }
        }
    }
}

fn ambient_root_entries() -> Vec<VfsDirEntry> {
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
    for ei in 0..crate::exfat::volume_count() {
        out.push(VfsDirEntry {
            name: format!("exfat{ei}"),
            is_dir: true,
            size: 0,
        });
    }
    for ii in 0..crate::iso9660::volume_count() {
        out.push(VfsDirEntry {
            name: format!("iso{ii}"),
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
    if crate::fat32::list_dir("/data").is_ok() {
        out.push(VfsDirEntry {
            name: String::from("data"),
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

fn list_scoped(snap: &SessionSnapshot, guest_path: &str) -> Result<Vec<VfsDirEntry>, i16> {
    match resolve_scoped_path(
        guest_path,
        snap.full_ro,
        snap.allow_grants,
        &snap.mounts,
        &snap.grants,
    )? {
        ScopedVfsTarget::ScopedRoot => {
            let mut out = if snap.full_ro {
                ambient_root_entries()
            } else {
                Vec::new()
            };
            if snap.allow_grants || !snap.grants.is_empty() {
                out.push(VfsDirEntry {
                    name: String::from("grants"),
                    is_dir: true,
                    size: 0,
                });
            }
            if !snap.mounts.is_empty() {
                out.push(VfsDirEntry {
                    name: String::from("mounts"),
                    is_dir: true,
                    size: 0,
                });
            }
            Ok(out)
        }
        ScopedVfsTarget::GrantsRoot => Ok(snap
            .grants
            .iter()
            .map(|g| VfsDirEntry {
                name: format!("{}", g.id),
                is_dir: true,
                size: 0,
            })
            .collect()),
        ScopedVfsTarget::GrantIdDir { id } => {
            let g = snap
                .grants
                .iter()
                .find(|g| g.id == id)
                .ok_or(STATUS_ENOENT)?;
            let (is_dir, size) = stat_host_target(&g.target).unwrap_or((g.is_dir, 0));
            Ok(alloc::vec![VfsDirEntry {
                name: g.display_name.clone(),
                is_dir,
                size,
            }])
        }
        ScopedVfsTarget::MountsRoot => Ok(snap
            .mounts
            .iter()
            .map(|m| VfsDirEntry {
                name: m.alias.clone(),
                is_dir: true,
                size: 0,
            })
            .collect()),
        ScopedVfsTarget::Host(target) => list_host_target(&target),
    }
}

fn stat_scoped(snap: &SessionSnapshot, guest_path: &str) -> Result<(bool, u64), i16> {
    match resolve_scoped_path(
        guest_path,
        snap.full_ro,
        snap.allow_grants,
        &snap.mounts,
        &snap.grants,
    )? {
        ScopedVfsTarget::ScopedRoot
        | ScopedVfsTarget::GrantsRoot
        | ScopedVfsTarget::GrantIdDir { .. }
        | ScopedVfsTarget::MountsRoot => Ok((true, 0)),
        ScopedVfsTarget::Host(target) => stat_host_target(&target),
    }
}

fn read_scoped(
    snap: &SessionSnapshot,
    guest_path: &str,
    offset: u64,
    cap: usize,
) -> Result<Vec<u8>, i16> {
    match resolve_scoped_path(
        guest_path,
        snap.full_ro,
        snap.allow_grants,
        &snap.mounts,
        &snap.grants,
    )? {
        ScopedVfsTarget::ScopedRoot
        | ScopedVfsTarget::GrantsRoot
        | ScopedVfsTarget::GrantIdDir { .. }
        | ScopedVfsTarget::MountsRoot => Err(STATUS_EISDIR),
        ScopedVfsTarget::Host(target) => read_host_target(&target, offset, cap),
    }
}

fn list_host_target(target: &HostVfsTarget) -> Result<Vec<VfsDirEntry>, i16> {
    match target {
        HostVfsTarget::VirtualRoot => Ok(ambient_root_entries()),
        HostVfsTarget::Ext4 { path, .. } => {
            let list = crate::ext4::list_dir(path).map_err(|_| STATUS_ENOENT)?;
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
            let list = crate::ntfs::list_dir(path).map_err(|_| STATUS_ENOENT)?;
            Ok(list
                .into_iter()
                .map(|e| VfsDirEntry {
                    name: e.name,
                    is_dir: e.is_dir,
                    size: e.size,
                })
                .collect())
        }
        HostVfsTarget::Exfat { path, .. } => {
            let list = crate::exfat::list_dir(path).map_err(|_| STATUS_ENOENT)?;
            Ok(list
                .into_iter()
                .map(|e| VfsDirEntry {
                    name: e.name,
                    is_dir: e.is_dir,
                    size: e.size,
                })
                .collect())
        }
        HostVfsTarget::Iso { path, .. } => {
            let list = crate::iso9660::list_dir(path).map_err(|_| STATUS_ENOENT)?;
            Ok(list
                .into_iter()
                .map(|e| VfsDirEntry {
                    name: e.name,
                    is_dir: e.is_dir,
                    size: e.size,
                })
                .collect())
        }
        HostVfsTarget::Esp { rel, .. } | HostVfsTarget::Data { rel, .. } => {
            let list = crate::fat32::list_dir(rel).map_err(|_| STATUS_ENOENT)?;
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

fn stat_host_target(target: &HostVfsTarget) -> Result<(bool, u64), i16> {
    match target {
        HostVfsTarget::VirtualRoot => Ok((true, 0)),
        HostVfsTarget::Ext4 { path, is_root } => {
            if *is_root {
                return crate::ext4::list_dir(path)
                    .map(|_| (true, 0))
                    .map_err(|_| STATUS_ENOENT);
            }
            if let Ok((_, total)) = crate::ext4::read_file_range(path, 0, 0) {
                return Ok((false, total));
            }
            crate::ext4::list_dir(path)
                .map(|_| (true, 0))
                .map_err(|_| STATUS_ENOENT)
        }
        HostVfsTarget::Ntfs { path, is_root } => {
            if *is_root {
                return crate::ntfs::list_dir(path)
                    .map(|_| (true, 0))
                    .map_err(|_| STATUS_ENOENT);
            }
            if let Ok((_, total)) = crate::ntfs::read_file_range(path, 0, 0) {
                return Ok((false, total));
            }
            crate::ntfs::list_dir(path)
                .map(|_| (true, 0))
                .map_err(|_| STATUS_ENOENT)
        }
        HostVfsTarget::Exfat { path, is_root } => {
            if *is_root {
                return crate::exfat::list_dir(path)
                    .map(|_| (true, 0))
                    .map_err(|_| STATUS_ENOENT);
            }
            if let Ok((_, total)) = crate::exfat::read_file_range(path, 0, 0) {
                return Ok((false, total));
            }
            crate::exfat::list_dir(path)
                .map(|_| (true, 0))
                .map_err(|_| STATUS_ENOENT)
        }
        HostVfsTarget::Iso { path, is_root } => {
            if *is_root {
                return crate::iso9660::list_dir(path)
                    .map(|_| (true, 0))
                    .map_err(|_| STATUS_ENOENT);
            }
            if let Ok((_, total)) = crate::iso9660::read_file_range(path, 0, 0) {
                return Ok((false, total));
            }
            crate::iso9660::list_dir(path)
                .map(|_| (true, 0))
                .map_err(|_| STATUS_ENOENT)
        }
        HostVfsTarget::Esp { rel, is_root } | HostVfsTarget::Data { rel, is_root } => {
            if crate::wifi::is_restricted_secret_path(rel) {
                return Err(STATUS_EACCES);
            }
            if *is_root {
                return crate::fat32::list_dir(rel)
                    .map(|_| (true, 0))
                    .map_err(|_| STATUS_ENOENT);
            }
            let (parent, name) = split_parent_name(rel);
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
            if *is_root {
                return Ok((true, 0));
            }
            let txt = crate::cranscript::ram_read(path).ok_or(STATUS_ENOENT)?;
            Ok((false, txt.len() as u64))
        }
    }
}

fn read_host_target(target: &HostVfsTarget, offset: u64, cap: usize) -> Result<Vec<u8>, i16> {
    match target {
        HostVfsTarget::VirtualRoot => Err(STATUS_EISDIR),
        HostVfsTarget::Ext4 { is_root: true, .. }
        | HostVfsTarget::Ntfs { is_root: true, .. }
        | HostVfsTarget::Exfat { is_root: true, .. }
        | HostVfsTarget::Iso { is_root: true, .. }
        | HostVfsTarget::Esp { is_root: true, .. }
        | HostVfsTarget::Data { is_root: true, .. }
        | HostVfsTarget::Ram { is_root: true, .. } => Err(STATUS_EISDIR),
        HostVfsTarget::Ext4 { path, .. } => {
            let (bytes, _) =
                crate::ext4::read_file_range(path, offset, cap).map_err(|_| STATUS_ENOENT)?;
            Ok(bytes)
        }
        HostVfsTarget::Ntfs { path, .. } => {
            let (bytes, _) =
                crate::ntfs::read_file_range(path, offset, cap).map_err(|_| STATUS_ENOENT)?;
            Ok(bytes)
        }
        HostVfsTarget::Exfat { path, .. } => {
            let (bytes, _) =
                crate::exfat::read_file_range(path, offset, cap).map_err(|_| STATUS_ENOENT)?;
            Ok(bytes)
        }
        HostVfsTarget::Iso { path, .. } => {
            let (bytes, _) =
                crate::iso9660::read_file_range(path, offset, cap).map_err(|_| STATUS_ENOENT)?;
            Ok(bytes)
        }
        HostVfsTarget::Esp { rel, .. } | HostVfsTarget::Data { rel, .. } => {
            if crate::wifi::is_restricted_secret_path(rel) {
                return Err(STATUS_EACCES);
            }
            let want_end = usize::try_from(offset)
                .ok()
                .and_then(|o| o.checked_add(cap))
                .ok_or(STATUS_EIO)?;
            if want_end > 64 * 1024 * 1024 {
                return Err(STATUS_EIO);
            }
            let raw = crate::fat32::read_file(rel, want_end.max(1)).map_err(|_| STATUS_ENOENT)?;
            let start = (offset as usize).min(raw.len());
            let end = start.saturating_add(cap).min(raw.len());
            Ok(raw[start..end].to_vec())
        }
        HostVfsTarget::Ram { path, .. } => {
            let txt = crate::cranscript::ram_read(path).ok_or(STATUS_ENOENT)?;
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
