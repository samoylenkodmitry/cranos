//! Kernel host-mediated VFS service (`HC_VFS_RO = 0xC4A0_0012`, `VFS1` RO + `VFS2` POSIX RO+RW).
//!
//! Strictly capability-gated per running guest [`Binding`] via [`Lease`]:
//! - `/home[/...]` exposes a container's native host directory home (writable when configured).
//! - `/grants/<id>/<name>[/...]` exposes only files or directories explicitly granted
//!   to that container by the user (zero copying, unlimited file size).
//! - `/mounts/<alias>[/...]` exposes only host folders configured on that container (`ro`/`cow`/`rw`).
//! - Ambient `/vol0..N`, `/ntfs0..N`, `/btrfs0..N`, `/xfs0..N`, `/exfat0..N`, `/vfat0..N`,
//!   `/f2fs0..N`, `/iso0..N`, `/esp0`, `/data`, `/ram` are exposed strictly read-only when
//!   `+vfs=ro` is granted, with restricted secret paths stripped.
//!
//! For any physical volume owned by the single-owner `storage-service` VM, both reads and
//! capability-authorized writes forward through [`crate::storage_bridge::execute_vfs2_rpc`]
//! so host RO caches are bypassed and concurrent containers share one POSIX VFS safely.

use alloc::{format, string::String, vec::Vec};

use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::{
    ContainerMount, DynamicGrant, FLAG_IS_DIR, FLAG_WRITABLE, HostVfsTarget, MAX_DYNAMIC_GRANTS,
    MAX_VFS_BULK_PAYLOAD_BYTES, OP_CHMOD, OP_CREATE, OP_FALLOCATE, OP_FSYNC, OP_MKDIR, OP_READ,
    OP_READDIR, OP_READLINK, OP_RENAME, OP_RMDIR, OP_STAT, OP_STATFS, OP_SYMLINK, OP_TRUNCATE,
    OP_UNLINK, OP_UTIMENS, OP_WRITE, STATUS_EACCES, STATUS_EIO, STATUS_EISDIR, STATUS_EINVAL,
    STATUS_ENOENT, STATUS_ENOTDIR, STATUS_EROFS, STATUS_OK, ScopedVfsTarget, Vfs2Request,
    VfsDirEntry, VfsStatFs, pack_readdir_page, parse_host_path,
    resolve_scoped_access, resolve_scoped_rename, sanitize_grant_display_name,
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
    dir_home: Option<HostVfsTarget>,
    mounts: Vec<ContainerMount>,
    next_grant_id: u64,
    grants: Vec<DynamicGrant>,
}

static GRANTS: SpinMutex<Vec<SessionLease>> = SpinMutex::new(Vec::new());

/// Scoped host VFS capability lease tied to one Linux container's lifetime.
pub struct Lease(Binding);

impl Lease {
    /// Opens a per-container scoped VFS lease, optionally pre-registering one initial
    /// live grant and returning its guest path (`/grants/1/<name>`).
    pub fn open_scoped(
        id: Binding,
        full_ro: bool,
        allow_grants: bool,
        mounts: Vec<ContainerMount>,
        initial_grant: Option<PendingGrant>,
    ) -> Result<(Self, Option<String>), String> {
        Self::open_scoped_with_home(id, full_ro, allow_grants, None, mounts, initial_grant)
    }

    /// Opens a per-container scoped VFS lease with an optional native writable host directory home.
    pub fn open_scoped_with_home(
        id: Binding,
        full_ro: bool,
        allow_grants: bool,
        dir_home: Option<HostVfsTarget>,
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
            initial_guest_path = Some(format!("/grants/{gid}/{display_name}"));
            grants.push(DynamicGrant {
                id: gid,
                display_name,
                target,
                is_dir: pending.is_dir,
                writable: false,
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
            dir_home,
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
/// zero-copy guest path (`/grants/<id>/<name>`).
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
        return Ok(format!("/grants/{}/{}", existing.id, existing.display_name));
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
        writable: false,
    });
    Ok(format!("/grants/{gid}/{display_name}"))
}

struct SessionSnapshot {
    full_ro: bool,
    allow_grants: bool,
    dir_home: Option<HostVfsTarget>,
    mounts: Vec<ContainerMount>,
    grants: Vec<DynamicGrant>,
}

fn snapshot_session(id: Binding) -> Option<SessionSnapshot> {
    let guard = GRANTS.lock();
    let sess = guard.iter().find(|s| s.id == id)?;
    Some(SessionSnapshot {
        full_ro: sess.full_ro,
        allow_grants: sess.allow_grants,
        dir_home: sess.dir_home.clone(),
        mounts: sess.mounts.clone(),
        grants: sess.grants.clone(),
    })
}

/// Executes one decoded `VFS2` (or `VFS1`) request against `id`'s scoped lease, returning
/// `(op, status, arg0, arg1, aux0, aux1, payload)`.
pub fn handle_rpc_v2(
    id: Binding,
    req: Vfs2Request,
    max_payload: usize,
) -> (u16, i16, u64, u32, u32, u32, Vec<u8>) {
    let op = req.opcode();
    let Some(snap) = snapshot_session(id) else {
        return (op, STATUS_EACCES, 0, 0, 0, 0, Vec::new());
    };
    let max_pay = max_payload.min(MAX_VFS_BULK_PAYLOAD_BYTES);

    match req {
        Vfs2Request::Stat { path } => match stat_scoped(&snap, &path) {
            Ok((size, flags, mode, mtime)) => (OP_STAT, STATUS_OK, size, flags, mode, mtime, Vec::new()),
            Err(status) => (OP_STAT, status, 0, 0, 0, 0, Vec::new()),
        },
        Vfs2Request::ReadDir { path, cursor } => {
            if let Ok(acc) = resolve_scoped_access(
                &path,
                snap.full_ro,
                snap.allow_grants,
                &snap.mounts,
                &snap.grants,
                snap.dir_home.as_ref(),
            ) && let ScopedVfsTarget::Host(ref host) = acc.target
                && let Some((vol, rel)) = host.service_path()
                && crate::storage_bridge::active_service_vol(&vol).is_some()
            {
                let svc_path = format!("/{vol}{rel}");
                return match crate::storage_bridge::execute_vfs2_rpc(
                    &vol,
                    false,
                    OP_READDIR,
                    cursor,
                    max_pay as u32,
                    0,
                    0,
                    svc_path.into_bytes(),
                ) {
                    Ok(r) => (OP_READDIR, r.status, r.arg0, r.arg1, r.aux0, r.aux1, r.payload),
                    Err(st) => (OP_READDIR, st, 0, 0, 0, 0, Vec::new()),
                };
            }
            match list_scoped(&snap, &path) {
                Ok(entries) => {
                    let (packed, next_cursor) = pack_readdir_page(&entries, cursor, max_pay);
                    (OP_READDIR, STATUS_OK, 0, next_cursor, 0, 0, packed)
                }
                Err(status) => (OP_READDIR, status, 0, 0, 0, 0, Vec::new()),
            }
        }
        Vfs2Request::Read {
            path,
            offset,
            max_len,
        } => {
            let cap = (max_len as usize).min(max_pay);
            match read_scoped(&snap, &path, offset, cap) {
                Ok(bytes) => {
                    let n = bytes.len() as u64;
                    (OP_READ, STATUS_OK, n, 0, 0, 0, bytes)
                }
                Err(status) => (OP_READ, status, 0, 0, 0, 0, Vec::new()),
            }
        }
        Vfs2Request::Readlink { path } => {
            let acc = match resolve_scoped_access(
                &path,
                snap.full_ro,
                snap.allow_grants,
                &snap.mounts,
                &snap.grants,
                snap.dir_home.as_ref(),
            ) {
                Ok(a) => a,
                Err(st) => return (OP_READLINK, st, 0, 0, 0, 0, Vec::new()),
            };
            let ScopedVfsTarget::Host(host) = acc.target else {
                return (OP_READLINK, STATUS_EINVAL, 0, 0, 0, 0, Vec::new());
            };
            let Some((vol, rel)) = host.service_path() else {
                return (OP_READLINK, STATUS_EINVAL, 0, 0, 0, 0, Vec::new());
            };
            if crate::storage_bridge::active_service_vol(&vol).is_none() {
                return (OP_READLINK, STATUS_EINVAL, 0, 0, 0, 0, Vec::new());
            }
            let svc_path = format!("/{vol}{rel}");
            match crate::storage_bridge::execute_vfs2_rpc(
                &vol,
                false,
                OP_READLINK,
                0,
                max_pay as u32,
                0,
                0,
                svc_path.into_bytes(),
            ) {
                Ok(r) => (OP_READLINK, r.status, r.arg0, r.arg1, r.aux0, r.aux1, r.payload),
                Err(st) => (OP_READLINK, st, 0, 0, 0, 0, Vec::new()),
            }
        }
        Vfs2Request::StatFs { path } => {
            let acc = match resolve_scoped_access(
                &path,
                snap.full_ro,
                snap.allow_grants,
                &snap.mounts,
                &snap.grants,
                snap.dir_home.as_ref(),
            ) {
                Ok(a) => a,
                Err(st) => return (OP_STATFS, st, 0, 0, 0, 0, Vec::new()),
            };
            if let ScopedVfsTarget::Host(ref host) = acc.target
                && let Some((vol, rel)) = host.service_path()
                && crate::storage_bridge::active_service_vol(&vol).is_some()
            {
                let svc_path = format!("/{vol}{rel}");
                return match crate::storage_bridge::execute_vfs2_rpc(
                    &vol,
                    false,
                    OP_STATFS,
                    0,
                    0,
                    0,
                    0,
                    svc_path.into_bytes(),
                ) {
                    Ok(r) => (OP_STATFS, r.status, r.arg0, r.arg1, r.aux0, r.aux1, r.payload),
                    Err(st) => (OP_STATFS, st, 0, 0, 0, 0, Vec::new()),
                };
            }
            let synth = VfsStatFs {
                blocks: 1 << 20,
                bfree: 0,
                bavail: 0,
                files: 1 << 16,
                ffree: 0,
                bsize: 4096,
            };
            (OP_STATFS, STATUS_OK, 0, 0, 0, 0, synth.to_le_bytes().to_vec())
        }
        Vfs2Request::Rename {
            old_path,
            new_path,
            flags,
        } => {
            let (vol, old_rel, new_rel) = match resolve_scoped_rename(
                &old_path,
                &new_path,
                snap.full_ro,
                snap.allow_grants,
                &snap.mounts,
                &snap.grants,
                snap.dir_home.as_ref(),
            ) {
                Ok(v) => v,
                Err(st) => return (OP_RENAME, st, 0, 0, 0, 0, Vec::new()),
            };
            let old_svc = format!("/{vol}{old_rel}");
            let new_svc = format!("/{vol}{new_rel}");
            let mut pay = Vec::with_capacity(old_svc.len() + new_svc.len());
            pay.extend_from_slice(old_svc.as_bytes());
            pay.extend_from_slice(new_svc.as_bytes());
            match crate::storage_bridge::execute_vfs2_rpc(
                &vol,
                true,
                OP_RENAME,
                0,
                flags,
                old_svc.len() as u32,
                0,
                pay,
            ) {
                Ok(r) => (OP_RENAME, r.status, r.arg0, r.arg1, r.aux0, r.aux1, r.payload),
                Err(st) => (OP_RENAME, st, 0, 0, 0, 0, Vec::new()),
            }
        }
        Vfs2Request::Write {
            path,
            offset,
            flags,
            data,
        } => {
            let (vol, svc_path) = match resolve_writable_service_path(&snap, &path) {
                Ok(v) => v,
                Err(st) => return (OP_WRITE, st, 0, 0, 0, 0, Vec::new()),
            };
            let mut pay = Vec::with_capacity(svc_path.len() + data.len());
            pay.extend_from_slice(svc_path.as_bytes());
            pay.extend_from_slice(&data);
            match crate::storage_bridge::execute_vfs2_rpc(
                &vol,
                true,
                OP_WRITE,
                offset,
                flags,
                svc_path.len() as u32,
                0,
                pay,
            ) {
                Ok(r) => (OP_WRITE, r.status, r.arg0, r.arg1, r.aux0, r.aux1, r.payload),
                Err(st) => (OP_WRITE, st, 0, 0, 0, 0, Vec::new()),
            }
        }
        Vfs2Request::Create { path, mode, flags } => {
            forward_writable_simple(&snap, &path, OP_CREATE, 0, mode, flags, 0)
        }
        Vfs2Request::Mkdir { path, mode } => {
            forward_writable_simple(&snap, &path, OP_MKDIR, 0, mode, 0, 0)
        }
        Vfs2Request::Unlink { path } => {
            forward_writable_simple(&snap, &path, OP_UNLINK, 0, 0, 0, 0)
        }
        Vfs2Request::Rmdir { path } => forward_writable_simple(&snap, &path, OP_RMDIR, 0, 0, 0, 0),
        Vfs2Request::Truncate { path, size } => {
            forward_writable_simple(&snap, &path, OP_TRUNCATE, size, 0, 0, 0)
        }
        Vfs2Request::Chmod { path, mode } => {
            forward_writable_simple(&snap, &path, OP_CHMOD, 0, mode, 0, 0)
        }
        Vfs2Request::Fsync { path } => forward_writable_simple(&snap, &path, OP_FSYNC, 0, 0, 0, 0),
        Vfs2Request::Utimens {
            path,
            mtime_sec,
            mtime_nsec,
        } => forward_writable_simple(&snap, &path, OP_UTIMENS, mtime_sec, mtime_nsec, 0, 0),
        Vfs2Request::Symlink { link_path, target } => {
            let (vol, svc_link) = match resolve_writable_service_path(&snap, &link_path) {
                Ok(v) => v,
                Err(st) => return (OP_SYMLINK, st, 0, 0, 0, 0, Vec::new()),
            };
            let mut pay = Vec::with_capacity(svc_link.len() + target.len());
            pay.extend_from_slice(svc_link.as_bytes());
            pay.extend_from_slice(target.as_bytes());
            match crate::storage_bridge::execute_vfs2_rpc(
                &vol,
                true,
                OP_SYMLINK,
                0,
                0,
                svc_link.len() as u32,
                0,
                pay,
            ) {
                Ok(r) => (OP_SYMLINK, r.status, r.arg0, r.arg1, r.aux0, r.aux1, r.payload),
                Err(st) => (OP_SYMLINK, st, 0, 0, 0, 0, Vec::new()),
            }
        }
        Vfs2Request::Fallocate {
            path,
            offset,
            len,
            mode,
        } => {
            let (vol, svc_path) = match resolve_writable_service_path(&snap, &path) {
                Ok(v) => v,
                Err(st) => return (OP_FALLOCATE, st, 0, 0, 0, 0, Vec::new()),
            };
            let mut pay = Vec::with_capacity(svc_path.len() + 8);
            pay.extend_from_slice(svc_path.as_bytes());
            pay.extend_from_slice(&len.to_le_bytes());
            match crate::storage_bridge::execute_vfs2_rpc(
                &vol,
                true,
                OP_FALLOCATE,
                offset,
                mode,
                svc_path.len() as u32,
                0,
                pay,
            ) {
                Ok(r) => (OP_FALLOCATE, r.status, r.arg0, r.arg1, r.aux0, r.aux1, r.payload),
                Err(st) => (OP_FALLOCATE, st, 0, 0, 0, 0, Vec::new()),
            }
        }
    }
}

fn resolve_writable_service_path(
    snap: &SessionSnapshot,
    guest_path: &str,
) -> Result<(String, String), i16> {
    let acc = resolve_scoped_access(
        guest_path,
        snap.full_ro,
        snap.allow_grants,
        &snap.mounts,
        &snap.grants,
        snap.dir_home.as_ref(),
    )?;
    if !acc.writable {
        return Err(STATUS_EROFS);
    }
    let ScopedVfsTarget::Host(host) = acc.target else {
        return Err(STATUS_EROFS);
    };
    let (vol, rel) = host.service_path().ok_or(STATUS_EROFS)?;
    let Some((_, svc_rw)) = crate::storage_bridge::active_service_vol(&vol) else {
        return Err(STATUS_EROFS);
    };
    if !svc_rw {
        return Err(STATUS_EROFS);
    }
    Ok((vol.clone(), format!("/{vol}{rel}")))
}

fn forward_writable_simple(
    snap: &SessionSnapshot,
    guest_path: &str,
    op: u16,
    arg0: u64,
    arg1: u32,
    aux0: u32,
    aux1: u32,
) -> (u16, i16, u64, u32, u32, u32, Vec<u8>) {
    let (vol, svc_path) = match resolve_writable_service_path(snap, guest_path) {
        Ok(v) => v,
        Err(st) => return (op, st, 0, 0, 0, 0, Vec::new()),
    };
    match crate::storage_bridge::execute_vfs2_rpc(
        &vol,
        true,
        op,
        arg0,
        arg1,
        aux0,
        aux1,
        svc_path.into_bytes(),
    ) {
        Ok(r) => (op, r.status, r.arg0, r.arg1, r.aux0, r.aux1, r.payload),
        Err(st) => (op, st, 0, 0, 0, 0, Vec::new()),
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
    // Include any additional multi-FS volumes (`btrfs*`, `xfs*`, `vfat*`, `f2fs*`) mounted by `storage-service`.
    for prefix in ["btrfs", "xfs", "vfat", "f2fs"] {
        for idx in 0..8usize {
            let name = format!("{prefix}{idx}");
            if crate::storage_bridge::active_service_vol(&name).is_some()
                && !out.iter().any(|e| e.name == name)
            {
                out.push(VfsDirEntry {
                    name,
                    is_dir: true,
                    size: 0,
                });
            }
        }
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
    let acc = resolve_scoped_access(
        guest_path,
        snap.full_ro,
        snap.allow_grants,
        &snap.mounts,
        &snap.grants,
        snap.dir_home.as_ref(),
    )?;
    match acc.target {
        ScopedVfsTarget::ScopedRoot => {
            let mut out = if snap.full_ro {
                ambient_root_entries()
            } else {
                Vec::new()
            };
            if snap.dir_home.is_some() {
                out.push(VfsDirEntry {
                    name: String::from("home"),
                    is_dir: true,
                    size: 0,
                });
            }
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

fn stat_scoped(snap: &SessionSnapshot, guest_path: &str) -> Result<(u64, u32, u32, u32), i16> {
    let acc = resolve_scoped_access(
        guest_path,
        snap.full_ro,
        snap.allow_grants,
        &snap.mounts,
        &snap.grants,
        snap.dir_home.as_ref(),
    )?;
    match acc.target {
        ScopedVfsTarget::ScopedRoot
        | ScopedVfsTarget::GrantsRoot
        | ScopedVfsTarget::GrantIdDir { .. }
        | ScopedVfsTarget::MountsRoot => Ok((0, FLAG_IS_DIR, 0o040555, 0)),
        ScopedVfsTarget::Host(target) => {
            if let Some((vol, rel)) = target.service_path()
                && let Some((_, svc_rw)) = crate::storage_bridge::active_service_vol(&vol)
            {
                let svc_path = format!("/{vol}{rel}");
                let r = crate::storage_bridge::execute_vfs2_rpc(
                    &vol,
                    false,
                    OP_STAT,
                    0,
                    0,
                    0,
                    0,
                    svc_path.into_bytes(),
                )?;
                if r.status != STATUS_OK {
                    return Err(r.status);
                }
                let mut flags = r.arg1 & !FLAG_WRITABLE;
                if acc.writable && svc_rw {
                    flags |= FLAG_WRITABLE;
                }
                return Ok((r.arg0, flags, r.aux0, r.aux1));
            }
            let (is_dir, size) = stat_host_target(&target)?;
            let flags = if is_dir { FLAG_IS_DIR } else { 0 };
            let mode = if is_dir { 0o040555 } else { 0o100444 };
            Ok((size, flags, mode, 0))
        }
    }
}

fn read_scoped(
    snap: &SessionSnapshot,
    guest_path: &str,
    offset: u64,
    cap: usize,
) -> Result<Vec<u8>, i16> {
    let acc = resolve_scoped_access(
        guest_path,
        snap.full_ro,
        snap.allow_grants,
        &snap.mounts,
        &snap.grants,
        snap.dir_home.as_ref(),
    )?;
    match acc.target {
        ScopedVfsTarget::ScopedRoot
        | ScopedVfsTarget::GrantsRoot
        | ScopedVfsTarget::GrantIdDir { .. }
        | ScopedVfsTarget::MountsRoot => Err(STATUS_EISDIR),
        ScopedVfsTarget::Host(target) => {
            if let Some((vol, rel)) = target.service_path()
                && crate::storage_bridge::active_service_vol(&vol).is_some()
            {
                let svc_path = format!("/{vol}{rel}");
                let r = crate::storage_bridge::execute_vfs2_rpc(
                    &vol,
                    false,
                    OP_READ,
                    offset,
                    cap as u32,
                    0,
                    0,
                    svc_path.into_bytes(),
                )?;
                if r.status != STATUS_OK {
                    return Err(r.status);
                }
                return Ok(r.payload);
            }
            read_host_target(&target, offset, cap)
        }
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
        HostVfsTarget::Btrfs { .. }
        | HostVfsTarget::Xfs { .. }
        | HostVfsTarget::Vfat { .. }
        | HostVfsTarget::F2fs { .. } => Err(STATUS_ENOENT),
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
        HostVfsTarget::Btrfs { .. }
        | HostVfsTarget::Xfs { .. }
        | HostVfsTarget::Vfat { .. }
        | HostVfsTarget::F2fs { .. } => Err(STATUS_ENOENT),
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
        | HostVfsTarget::Btrfs { is_root: true, .. }
        | HostVfsTarget::Xfs { is_root: true, .. }
        | HostVfsTarget::Vfat { is_root: true, .. }
        | HostVfsTarget::F2fs { is_root: true, .. }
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
        HostVfsTarget::Btrfs { .. }
        | HostVfsTarget::Xfs { .. }
        | HostVfsTarget::Vfat { .. }
        | HostVfsTarget::F2fs { .. } => Err(STATUS_ENOENT),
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
