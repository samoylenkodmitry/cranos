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
    MAX_VFS_BULK_PAYLOAD_BYTES, MountMode, OP_CHMOD, OP_CREATE, OP_FALLOCATE, OP_FSYNC, OP_MKDIR, OP_READ,
    OP_READDIR, OP_READLINK, OP_RENAME, OP_RMDIR, OP_STAT, OP_STATFS, OP_SYMLINK, OP_TRUNCATE,
    OP_UNLINK, OP_UTIMENS, OP_WRITE, STATUS_EACCES, STATUS_EIO, STATUS_EISDIR, STATUS_EINVAL,
    STATUS_ENOENT, STATUS_ENOTDIR, STATUS_EROFS, STATUS_OK, ScopedAccess, ScopedVfsTarget,
    ServicePath, Vfs2Request, VfsDirEntry, VfsStatFs, pack_readdir_page, parse_host_path,
    resolve_scoped_access, resolve_scoped_rename, sanitize_grant_display_name,
};

use crate::sync::SpinMutex;
use cranos_runtime::storage_rpc::{RpcTicket, VfsMessage};

const MAX_VFS_LEASES: usize = 32;

/// Initial live file/directory grant pre-registered when launching a container.
#[derive(Clone, Debug)]
pub struct PendingGrant {
    pub host_path: String,
    pub is_dir: bool,
}

impl PendingGrant {
    /// The path of this file in the guest that starts with it.
    pub fn guest_path(&self) -> String {
        format!("/grants/1/{}", sanitize_grant_display_name(&self.host_path, self.is_dir))
    }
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
            next_grant_id += 1;
            initial_guest_path = Some(pending.guest_path());
            grants.push(DynamicGrant {
                id: 1,
                display_name: sanitize_grant_display_name(&pending.host_path, pending.is_dir),
                target,
                is_dir: pending.is_dir,
                writable: false,
            });
        }

        let mut guard = GRANTS.lock();
        if guard.iter().any(|s| s.id == id) {
            return Err(String::from("VFS lease already active for session"));
        }
        // Applications in two guests see no locks of each other and can damage their files.
        if dir_home.is_some() && guard.iter().any(|s| s.dir_home == dir_home) {
            return Err(String::from(
                "The saved home is open in another container. Close that container first.",
            ));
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

/// A place on a volume that a running guest can use now.
pub struct GuestPath {
    pub id: Binding,
    pub vol: String,
    /// The path on the volume. It starts with "/".
    pub path: String,
    pub writable: bool,
}

/// Lists the homes, folders and granted files of all running guests. A program that moves, deletes
/// or formats something asks here who uses it.
pub fn guest_paths() -> Vec<GuestPath> {
    let mut out = Vec::new();
    for s in GRANTS.lock().iter() {
        let home = s.dir_home.iter().map(|target| (target.clone(), true));
        let mounts = s.mounts.iter().filter_map(|m| {
            Some((parse_host_path(&m.host_path).ok()?, m.mode == MountMode::ReadWrite))
        });
        let grants = s.grants.iter().map(|g| (g.target.clone(), g.writable));
        out.extend(home.chain(mounts).chain(grants).filter_map(|(target, writable)| {
            let (vol, path) = target.service_path()?;
            Some(GuestPath { id: s.id, vol, path, writable })
        }));
    }
    out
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

impl SessionSnapshot {
    fn access(&self, guest_path: &str) -> Result<ScopedAccess, i16> {
        resolve_scoped_access(
            guest_path,
            self.full_ro,
            self.allow_grants,
            &self.mounts,
            &self.grants,
            self.dir_home.as_ref(),
        )
    }
}

/// Returns the path of a target on a volume of `storage-service`.
fn live_service_path(acc: &ScopedAccess) -> Option<ServicePath> {
    acc.service_path().filter(|p| crate::storage_bridge::active_service_vol(&p.vol).is_some())
}

/// Checks a target before the kernel reads it from the disk. That reader follows links, so the file
/// must still be in the granted folder.
fn check_direct_read(acc: &ScopedAccess) -> Result<(), i16> {
    let ScopedVfsTarget::Host(HostVfsTarget::Ext4 { path, .. }) = &acc.target else {
        return Ok(());
    };
    let mut folder = path.trim_end_matches('/');
    for _ in 0..acc.below {
        folder = folder.rfind('/').map_or(folder, |end| &folder[..end]);
    }
    if acc.below > 0 && crate::ext4::leaves(path, folder) { Err(STATUS_EACCES) } else { Ok(()) }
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

/// Decoded host reply fields for one `VFS1`/`VFS2` hypercall.
pub struct VfsReply {
    pub op: u16,
    pub status: i16,
    pub arg0: u64,
    pub arg1: u32,
    pub aux0: u32,
    pub aux1: u32,
    pub payload: Vec<u8>,
}

impl VfsReply {
    pub fn error(op: u16, status: i16) -> Self {
        Self {
            op,
            status,
            arg0: 0,
            arg1: 0,
            aux0: 0,
            aux1: 0,
            payload: Vec::new(),
        }
    }

    fn from_raw(op: u16, res: Result<VfsMessage, i16>) -> Self {
        match res {
            Ok(r) => Self {
                op,
                status: r.status,
                arg0: r.arg0,
                arg1: r.arg1,
                aux0: r.aux0,
                aux1: r.aux1,
                payload: r.payload,
            },
            Err(st) => Self::error(op, st),
        }
    }
}

#[derive(Clone, Copy)]
enum StorageReplyKind {
    Raw,
    Stat { writable: bool },
    Read,
}

/// Post-processing context converting a completed `storage-service` reply into a [`VfsReply`].
#[derive(Clone, Copy)]
pub struct PendingStorageReply {
    op: u16,
    kind: StorageReplyKind,
}

impl PendingStorageReply {
    /// Finalizes a completed `storage-service` RPC result into a guest [`VfsReply`].
    pub fn finish(self, res: Result<VfsMessage, i16>) -> VfsReply {
        match self.kind {
            StorageReplyKind::Raw => VfsReply::from_raw(self.op, res),
            StorageReplyKind::Stat { writable } => match res {
                Ok(r) if r.status == STATUS_OK => {
                    let mut flags = r.arg1 & !FLAG_WRITABLE;
                    if writable {
                        flags |= FLAG_WRITABLE;
                    }
                    VfsReply {
                        op: OP_STAT,
                        status: STATUS_OK,
                        arg0: r.arg0,
                        arg1: flags,
                        aux0: r.aux0,
                        aux1: r.aux1,
                        payload: Vec::new(),
                    }
                }
                Ok(r) => VfsReply::error(OP_STAT, r.status),
                Err(st) => VfsReply::error(OP_STAT, st),
            },
            StorageReplyKind::Read => match res {
                Ok(r) if r.status == STATUS_OK => {
                    let n = r.payload.len() as u64;
                    VfsReply {
                        op: OP_READ,
                        status: STATUS_OK,
                        arg0: n,
                        arg1: 0,
                        aux0: 0,
                        aux1: 0,
                        payload: r.payload,
                    }
                }
                Ok(r) => VfsReply::error(OP_READ, r.status),
                Err(st) => VfsReply::error(OP_READ, st),
            },
        }
    }
}

/// Validated `VFS2` request ready to submit to `storage-service` either synchronously or via the
/// non-blocking pooled broker.
pub struct StorageVfsForward {
    vol: String,
    require_rw: bool,
    op: u16,
    arg0: u64,
    arg1: u32,
    aux0: u32,
    aux1: u32,
    payload: Vec<u8>,
    kind: StorageReplyKind,
}

impl StorageVfsForward {
    /// Submits this request of the guest `id` to the single-owner storage RPC broker without blocking
    /// BSP.
    pub fn submit(self, id: Binding) -> Result<(RpcTicket, PendingStorageReply), i16> {
        self.submit_while(id, None).unwrap_or(Err(STATUS_EIO))
    }

    /// Like [`Self::submit`] for the processor of a guest. Returns `None` without a request when
    /// `go_on` ends the wait for the broker.
    pub fn submit_while(
        self,
        id: Binding,
        go_on: Option<&mut dyn FnMut() -> bool>,
    ) -> Option<Result<(RpcTicket, PendingStorageReply), i16>> {
        let request = VfsMessage {
            status: cranos_runtime::home_mark::origin(id) as i16,
            arg0: self.arg0,
            arg1: self.arg1,
            aux0: self.aux0,
            aux1: self.aux1,
            payload: self.payload,
        };
        let reply = PendingStorageReply { op: self.op, kind: self.kind };
        let sent =
            crate::storage_bridge::submit_while(&self.vol, self.require_rw, self.op, request, go_on)?;
        Some(sent.map(|ticket| (ticket, reply)))
    }

    /// Executes this request synchronously on BSP (used by non-pooled / BSP-sliced guests).
    pub fn execute_sync(self, id: Binding) -> VfsReply {
        let pending = PendingStorageReply {
            op: self.op,
            kind: self.kind,
        };
        let res = self
            .submit(id)
            .and_then(|(ticket, _)| crate::storage_bridge::wait_for_rpc(ticket));
        pending.finish(res)
    }

    /// Returns the `VFS2` opcode carried by this forward request.
    pub const fn opcode(&self) -> u16 {
        self.op
    }
}

/// Dispatch decision for one decoded `VFS2` guest hypercall.
pub enum VfsRpcDispatch {
    /// Completed immediately on host. The answer needed no disk.
    Immediate(VfsReply),
    /// Must be forwarded to `storage-service`.
    StorageService(StorageVfsForward),
    /// Reads a disk with the drivers of the kernel. Only the desktop core may run it.
    Local(LocalRequest),
}

/// A request on the desktop core, after its local work.
pub enum DesktopDispatch {
    Reply(VfsReply),
    StorageService(StorageVfsForward),
}

impl VfsRpcDispatch {
    /// Reads the disk of a local request. Only the desktop core may call this.
    pub fn run_local(self) -> DesktopDispatch {
        match self {
            Self::Immediate(reply) => DesktopDispatch::Reply(reply),
            Self::Local(request) => DesktopDispatch::Reply(request.run()),
            Self::StorageService(forward) => DesktopDispatch::StorageService(forward),
        }
    }
}

/// A request for a disk that the storage service does not have.
pub struct LocalRequest(LocalWork);

enum LocalWork {
    Stat(ScopedAccess),
    Read { acc: ScopedAccess, offset: u64, cap: usize },
    List { snap: SessionSnapshot, path: String, cursor: u64, cap: usize },
}

impl LocalRequest {
    fn run(self) -> VfsReply {
        match self.0 {
            LocalWork::Stat(acc) => match local_target(&acc).and_then(stat_host_target) {
                Ok((is_dir, size)) => VfsReply {
                    op: OP_STAT,
                    status: STATUS_OK,
                    arg0: size,
                    arg1: if is_dir { FLAG_IS_DIR } else { 0 },
                    aux0: if is_dir { 0o040555 } else { 0o100444 },
                    aux1: 0,
                    payload: Vec::new(),
                },
                Err(st) => VfsReply::error(OP_STAT, st),
            },
            LocalWork::Read { acc, offset, cap } => {
                match local_target(&acc).and_then(|target| read_host_target(target, offset, cap)) {
                    Ok(bytes) => VfsReply {
                        op: OP_READ,
                        status: STATUS_OK,
                        arg0: bytes.len() as u64,
                        arg1: 0,
                        aux0: 0,
                        aux1: 0,
                        payload: bytes,
                    },
                    Err(st) => VfsReply::error(OP_READ, st),
                }
            }
            LocalWork::List { snap, path, cursor, cap } => match list_scoped(&snap, &path) {
                Ok(entries) => {
                    let (packed, next_cursor) = pack_readdir_page(&entries, cursor, cap);
                    VfsReply {
                        op: OP_READDIR,
                        status: STATUS_OK,
                        arg0: 0,
                        arg1: next_cursor,
                        aux0: 0,
                        aux1: 0,
                        payload: packed,
                    }
                }
                Err(status) => VfsReply::error(OP_READDIR, status),
            },
        }
    }
}

/// The checked target of a request that the kernel answers from its own disk.
fn local_target(acc: &ScopedAccess) -> Result<&HostVfsTarget, i16> {
    check_direct_read(acc)?;
    match &acc.target {
        ScopedVfsTarget::Host(target) => Ok(target),
        _ => Err(STATUS_EINVAL),
    }
}

/// Validates and prepares one decoded `VFS2` (or `VFS1`) request against `id`'s scoped lease.
///
/// Each core can call this, because it reads no disk. Virtual folders and errors return
/// [`VfsRpcDispatch::Immediate`], requests for a disk of the kernel [`VfsRpcDispatch::Local`].
/// Requests backed by `storage-service` return [`VfsRpcDispatch::StorageService`] so pooled guests
/// can submit and poll them without blocking BSP.
pub fn prepare_rpc_v2(id: Binding, req: Vfs2Request, max_payload: usize) -> VfsRpcDispatch {
    let op = req.opcode();
    let Some(snap) = snapshot_session(id) else {
        return VfsRpcDispatch::Immediate(VfsReply::error(op, STATUS_EACCES));
    };
    let max_pay = max_payload.min(MAX_VFS_BULK_PAYLOAD_BYTES);

    match req {
        Vfs2Request::Stat { path } => prepare_stat_scoped(&snap, &path),
        Vfs2Request::ReadDir { path, cursor } => {
            if let Ok(acc) = snap.access(&path)
                && let Some(p) = live_service_path(&acc)
            {
                return VfsRpcDispatch::StorageService(StorageVfsForward {
                    vol: p.vol,
                    require_rw: false,
                    op: OP_READDIR,
                    arg0: cursor,
                    arg1: max_pay as u32,
                    aux0: 0,
                    aux1: p.base,
                    payload: p.path.into_bytes(),
                    kind: StorageReplyKind::Raw,
                });
            }
            VfsRpcDispatch::Local(LocalRequest(LocalWork::List { snap, path, cursor, cap: max_pay }))
        }
        Vfs2Request::Read {
            path,
            offset,
            max_len,
        } => {
            let cap = (max_len as usize).min(max_pay);
            prepare_read_scoped(&snap, &path, offset, cap)
        }
        Vfs2Request::Readlink { path } => {
            let acc = match snap.access(&path) {
                Ok(a) => a,
                Err(st) => return VfsRpcDispatch::Immediate(VfsReply::error(OP_READLINK, st)),
            };
            let Some(p) = live_service_path(&acc) else {
                return VfsRpcDispatch::Immediate(VfsReply::error(OP_READLINK, STATUS_EINVAL));
            };
            VfsRpcDispatch::StorageService(StorageVfsForward {
                vol: p.vol,
                require_rw: false,
                op: OP_READLINK,
                arg0: 0,
                arg1: max_pay as u32,
                aux0: 0,
                aux1: p.base,
                payload: p.path.into_bytes(),
                kind: StorageReplyKind::Raw,
            })
        }
        Vfs2Request::StatFs { path } => {
            let acc = match snap.access(&path) {
                Ok(a) => a,
                Err(st) => return VfsRpcDispatch::Immediate(VfsReply::error(OP_STATFS, st)),
            };
            if let Some(p) = live_service_path(&acc) {
                return VfsRpcDispatch::StorageService(StorageVfsForward {
                    vol: p.vol,
                    require_rw: false,
                    op: OP_STATFS,
                    arg0: 0,
                    arg1: 0,
                    aux0: 0,
                    aux1: p.base,
                    payload: p.path.into_bytes(),
                    kind: StorageReplyKind::Raw,
                });
            }
            let synth = VfsStatFs {
                blocks: 1 << 20,
                bfree: 0,
                bavail: 0,
                files: 1 << 16,
                ffree: 0,
                bsize: 4096,
            };
            VfsRpcDispatch::Immediate(VfsReply {
                op: OP_STATFS,
                status: STATUS_OK,
                arg0: 0,
                arg1: 0,
                aux0: 0,
                aux1: 0,
                payload: synth.to_le_bytes().to_vec(),
            })
        }
        Vfs2Request::Rename {
            old_path,
            new_path,
            flags,
        } => {
            let (old, new) = match resolve_scoped_rename(
                &old_path,
                &new_path,
                snap.full_ro,
                snap.allow_grants,
                &snap.mounts,
                &snap.grants,
                snap.dir_home.as_ref(),
            ) {
                Ok(v) => v,
                Err(st) => return VfsRpcDispatch::Immediate(VfsReply::error(OP_RENAME, st)),
            };
            let mut pay = Vec::with_capacity(old.path.len() + new.path.len());
            pay.extend_from_slice(old.path.as_bytes());
            pay.extend_from_slice(new.path.as_bytes());
            VfsRpcDispatch::StorageService(StorageVfsForward {
                vol: old.vol,
                require_rw: true,
                op: OP_RENAME,
                arg0: 0,
                arg1: flags,
                aux0: old.path.len() as u32,
                aux1: old.base | new.base << 16,
                payload: pay,
                kind: StorageReplyKind::Raw,
            })
        }
        Vfs2Request::Write {
            path,
            offset,
            flags,
            data,
        } => {
            let p = match writable_place(&snap, &path, OP_WRITE) {
                Ok(v) => v,
                Err(st) => return VfsRpcDispatch::Immediate(VfsReply::error(OP_WRITE, st)),
            };
            let mut pay = Vec::with_capacity(p.path.len() + data.len());
            pay.extend_from_slice(p.path.as_bytes());
            pay.extend_from_slice(&data);
            VfsRpcDispatch::StorageService(StorageVfsForward {
                vol: p.vol,
                require_rw: true,
                op: OP_WRITE,
                arg0: offset,
                arg1: flags,
                aux0: p.path.len() as u32,
                aux1: p.base,
                payload: pay,
                kind: StorageReplyKind::Raw,
            })
        }
        Vfs2Request::Create { path, mode, flags } => {
            prepare_writable_simple(&snap, &path, OP_CREATE, 0, mode, flags)
        }
        Vfs2Request::Mkdir { path, mode } => {
            prepare_writable_simple(&snap, &path, OP_MKDIR, 0, mode, 0)
        }
        Vfs2Request::Unlink { path } => prepare_writable_simple(&snap, &path, OP_UNLINK, 0, 0, 0),
        Vfs2Request::Rmdir { path } => prepare_writable_simple(&snap, &path, OP_RMDIR, 0, 0, 0),
        Vfs2Request::Truncate { path, size } => {
            prepare_writable_simple(&snap, &path, OP_TRUNCATE, size, 0, 0)
        }
        Vfs2Request::Chmod { path, mode } => {
            prepare_writable_simple(&snap, &path, OP_CHMOD, 0, mode, 0)
        }
        Vfs2Request::Fsync { path } => prepare_writable_simple(&snap, &path, OP_FSYNC, 0, 0, 0),
        Vfs2Request::Utimens {
            path,
            mtime_sec,
            mtime_nsec,
        } => prepare_writable_simple(&snap, &path, OP_UTIMENS, mtime_sec, mtime_nsec, 0),
        Vfs2Request::Symlink { link_path, target } => {
            let p = match writable_place(&snap, &link_path, OP_SYMLINK) {
                Ok(v) => v,
                Err(st) => return VfsRpcDispatch::Immediate(VfsReply::error(OP_SYMLINK, st)),
            };
            let mut pay = Vec::with_capacity(p.path.len() + target.len());
            pay.extend_from_slice(p.path.as_bytes());
            pay.extend_from_slice(target.as_bytes());
            VfsRpcDispatch::StorageService(StorageVfsForward {
                vol: p.vol,
                require_rw: true,
                op: OP_SYMLINK,
                arg0: 0,
                arg1: 0,
                aux0: p.path.len() as u32,
                aux1: p.base,
                payload: pay,
                kind: StorageReplyKind::Raw,
            })
        }
        Vfs2Request::Fallocate {
            path,
            offset,
            len,
            mode,
        } => {
            let p = match writable_place(&snap, &path, OP_FALLOCATE) {
                Ok(v) => v,
                Err(st) => return VfsRpcDispatch::Immediate(VfsReply::error(OP_FALLOCATE, st)),
            };
            let mut pay = Vec::with_capacity(p.path.len() + 8);
            pay.extend_from_slice(p.path.as_bytes());
            pay.extend_from_slice(&len.to_le_bytes());
            VfsRpcDispatch::StorageService(StorageVfsForward {
                vol: p.vol,
                require_rw: true,
                op: OP_FALLOCATE,
                arg0: offset,
                arg1: mode,
                aux0: p.path.len() as u32,
                aux1: p.base,
                payload: pay,
                kind: StorageReplyKind::Raw,
            })
        }
    }
}

/// Executes one decoded `VFS2` (or `VFS1`) request synchronously against `id`'s scoped lease.
pub fn handle_rpc_v2(id: Binding, req: Vfs2Request, max_payload: usize) -> VfsReply {
    match prepare_rpc_v2(id, req, max_payload).run_local() {
        DesktopDispatch::Reply(reply) => reply,
        DesktopDispatch::StorageService(fwd) => fwd.execute_sync(id),
    }
}

fn writable_place(snap: &SessionSnapshot, guest_path: &str, op: u16) -> Result<ServicePath, i16> {
    let acc = snap.access(guest_path)?;
    let place = match op {
        OP_CREATE | OP_MKDIR | OP_UNLINK | OP_RMDIR | OP_SYMLINK => acc.entry_path()?,
        _ => acc.writable_path()?,
    };
    match crate::storage_bridge::active_service_vol(&place.vol) {
        Some((_, true)) => Ok(place),
        _ => Err(STATUS_EROFS),
    }
}

fn prepare_writable_simple(
    snap: &SessionSnapshot,
    guest_path: &str,
    op: u16,
    arg0: u64,
    arg1: u32,
    aux0: u32,
) -> VfsRpcDispatch {
    let place = match writable_place(snap, guest_path, op) {
        Ok(v) => v,
        Err(st) => return VfsRpcDispatch::Immediate(VfsReply::error(op, st)),
    };
    VfsRpcDispatch::StorageService(StorageVfsForward {
        vol: place.vol,
        require_rw: true,
        op,
        arg0,
        arg1,
        aux0,
        aux1: place.base,
        payload: place.path.into_bytes(),
        kind: StorageReplyKind::Raw,
    })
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
    out.extend(crate::sticks::open_volumes().into_iter().map(|name| VfsDirEntry { name, is_dir: true, size: 0 }));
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
    let acc = snap.access(guest_path)?;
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
        ScopedVfsTarget::Host(ref target) => {
            check_direct_read(&acc)?;
            list_host_target(target)
        }
    }
}

fn prepare_stat_scoped(snap: &SessionSnapshot, guest_path: &str) -> VfsRpcDispatch {
    let acc = match snap.access(guest_path) {
        Ok(a) => a,
        Err(st) => return VfsRpcDispatch::Immediate(VfsReply::error(OP_STAT, st)),
    };
    match acc.target {
        ScopedVfsTarget::ScopedRoot
        | ScopedVfsTarget::GrantsRoot
        | ScopedVfsTarget::GrantIdDir { .. }
        | ScopedVfsTarget::MountsRoot => VfsRpcDispatch::Immediate(VfsReply {
            op: OP_STAT,
            status: STATUS_OK,
            arg0: 0,
            arg1: FLAG_IS_DIR,
            aux0: 0o040555,
            aux1: 0,
            payload: Vec::new(),
        }),
        ScopedVfsTarget::Host(_) => {
            if let Some(p) = acc.service_path()
                && let Some((_, svc_rw)) = crate::storage_bridge::active_service_vol(&p.vol)
            {
                return VfsRpcDispatch::StorageService(StorageVfsForward {
                    vol: p.vol,
                    require_rw: false,
                    op: OP_STAT,
                    arg0: 0,
                    arg1: 0,
                    aux0: 0,
                    aux1: p.base,
                    payload: p.path.into_bytes(),
                    kind: StorageReplyKind::Stat {
                        writable: acc.writable && svc_rw,
                    },
                });
            }
            VfsRpcDispatch::Local(LocalRequest(LocalWork::Stat(acc)))
        }
    }
}

fn prepare_read_scoped(
    snap: &SessionSnapshot,
    guest_path: &str,
    offset: u64,
    cap: usize,
) -> VfsRpcDispatch {
    let acc = match snap.access(guest_path) {
        Ok(a) => a,
        Err(st) => return VfsRpcDispatch::Immediate(VfsReply::error(OP_READ, st)),
    };
    match acc.target {
        ScopedVfsTarget::ScopedRoot
        | ScopedVfsTarget::GrantsRoot
        | ScopedVfsTarget::GrantIdDir { .. }
        | ScopedVfsTarget::MountsRoot => VfsRpcDispatch::Immediate(VfsReply::error(OP_READ, STATUS_EISDIR)),
        ScopedVfsTarget::Host(_) => {
            if let Some(p) = live_service_path(&acc) {
                return VfsRpcDispatch::StorageService(StorageVfsForward {
                    vol: p.vol,
                    require_rw: false,
                    op: OP_READ,
                    arg0: offset,
                    arg1: cap as u32,
                    aux0: 0,
                    aux1: p.base,
                    payload: p.path.into_bytes(),
                    kind: StorageReplyKind::Read,
                });
            }
            VfsRpcDispatch::Local(LocalRequest(LocalWork::Read { acc, offset, cap }))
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
        | HostVfsTarget::F2fs { .. }
        | HostVfsTarget::Usb { .. } => Err(STATUS_ENOENT),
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
        | HostVfsTarget::F2fs { .. }
        | HostVfsTarget::Usb { .. } => Err(STATUS_ENOENT),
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
        | HostVfsTarget::Usb { is_root: true, .. }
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
        // A program has the file open and the stick is gone.
        HostVfsTarget::Usb { .. } => Err(STATUS_EIO),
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
