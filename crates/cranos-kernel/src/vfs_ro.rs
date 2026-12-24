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

use cranos_runtime::document::{Change, Document, Step, grant_place};
use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::{
    ContainerMount, DynamicGrant, FLAG_IS_DIR, FLAG_WRITABLE, HostVfsTarget, MAX_DYNAMIC_GRANTS,
    MAX_VFS_BULK_PAYLOAD_BYTES, MountMode, OP_CREATE, OP_MKDIR, OP_READ, OP_RENAME, OP_REPLACE,
    OP_RMDIR, OP_STAT, OP_SYMLINK, OP_UNLINK, REPLACE_KEEP_OLD, STATUS_EACCES, STATUS_EIO,
    STATUS_EISDIR, STATUS_EINVAL, STATUS_ENOENT, STATUS_ENOTDIR, STATUS_EEXIST, STATUS_EROFS, STATUS_EXDEV,
    STATUS_OK, ScopedAccess, ScopedVfsTarget,
    ServicePath, Vfs2Request, VfsDirEntry, VfsStatFs, pack_readdir_page, parse_host_path,
    resolve_scoped_access, resolve_scoped_rename, sanitize_grant_display_name,
};

use crate::sync::SpinMutex;
use cranos_runtime::storage_rpc::{RpcTicket, VfsMessage};

const MAX_VFS_LEASES: usize = 32;
const O_EXCL: u32 = 0o200;

/// Initial live file/directory grant pre-registered when launching a container.
#[derive(Clone, Debug)]
pub struct PendingGrant {
    pub host_path: String,
    pub is_dir: bool,
    /// The number in its address. See `documents::number_of`.
    pub number: u64,
    /// The program can change this file. See `documents::access`.
    pub change: bool,
}

impl PendingGrant {
    /// The path of this file in the guest that starts with it.
    pub fn guest_path(&self) -> String {
        format!("/grants/{}/{}", self.number, sanitize_grant_display_name(&self.host_path, self.is_dir))
    }
}

struct SessionLease {
    id: Binding,
    full_ro: bool,
    allow_grants: bool,
    dir_home: Option<HostVfsTarget>,
    mounts: Vec<ContainerMount>,
    grants: Vec<DynamicGrant>,
    documents: Vec<OpenDocument>,
    /// Grants of files that the person opened in an earlier session. See `opened_files`.
    remembered: Vec<u64>,
    /// The file bridge of this guest came from an earlier CranOS. It cannot save a document.
    old_bridge: bool,
}

/// A granted file that the guest can change.
struct OpenDocument {
    grant: u64,
    vol: String,
    /// The folder of the document in the storage service.
    folder: String,
    rules: Document,
}

impl OpenDocument {
    fn forget(mut self) {
        let hidden = self.rules.end();
        crate::documents::remove(&self.vol, &self.folder, hidden);
    }

    /// A slow volume keeps the files in the list of the document. The list has a limit.
    fn clean(&mut self) {
        if crate::documents::has_room() {
            crate::documents::remove(&self.vol, &self.folder, self.rules.take_waste());
        }
    }
}

impl SessionLease {
    /// Lets the guest change a granted file, or shows it again when the guest can already do it.
    fn allow_changes(&mut self, grant: u64) {
        if self.old_bridge {
            return;
        }
        if let Some(open) = self.documents.iter_mut().find(|d| d.grant == grant) {
            return open.rules.show_again();
        }
        let Some(g) = self.grants.iter_mut().find(|g| g.id == grant && !g.is_dir) else { return };
        let Some((vol, folder, name)) = crate::documents::place(&g.target) else { return };
        g.writable = true;
        crate::documents::search(&vol, &folder, &name, (self.id, grant));
        let rules = Document::new(&g.display_name, &name, crate::cpu::now_nanos());
        self.documents.push(OpenDocument { grant, vol, folder, rules });
    }

    /// The oldest file that the program cannot change leaves a full list.
    fn add(&mut self, grant: DynamicGrant) {
        if self.grants.len() >= MAX_DYNAMIC_GRANTS {
            let at = self.grants.iter().position(|g| !g.writable).unwrap_or(0);
            self.stop_changes(self.grants[at].id);
            self.grants.remove(at);
        }
        self.grants.push(grant);
    }

    fn stop_changes(&mut self, grant: u64) {
        if let Some(g) = self.grants.iter_mut().find(|g| g.id == grant) {
            g.writable = false;
        }
        if let Some(at) = self.documents.iter().position(|d| d.grant == grant) {
            self.documents.remove(at).forget();
        }
    }
}

/// Tells if another guest can change this file: through a grant, a folder or its home.
fn other_writer(sessions: &[SessionLease], id: Binding, target: &HostVfsTarget) -> bool {
    let Some((vol, path)) = target.service_path() else { return false };
    paths_of(sessions).any(|p| p.id != id && p.writable && p.vol == vol && p.holds(&path))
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
        let change = initial_grant.as_ref().is_some_and(|g| g.change);
        let mut grants = Vec::new();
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
            initial_guest_path = Some(pending.guest_path());
            grants.push(DynamicGrant {
                id: pending.number,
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
        let mut session = SessionLease {
            id,
            full_ro,
            allow_grants,
            dir_home,
            mounts,
            grants,
            documents: Vec::new(),
            remembered: Vec::new(),
            old_bridge: false,
        };
        if change && !other_writer(&guard, id, &session.grants[0].target) {
            session.allow_changes(session.grants[0].id);
        }
        guard.push(session);
        Ok((Self(id), initial_guest_path))
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut guard = GRANTS.lock();
        if let Some(at) = guard.iter().position(|s| s.id == self.0) {
            let session = guard.remove(at);
            drop(guard);
            session.documents.into_iter().for_each(OpenDocument::forget);
        }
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

impl GuestPath {
    /// Returns `true` for this path and for everything in it.
    pub fn holds(&self, path: &str) -> bool {
        let folder = self.path.trim_end_matches('/');
        path.strip_prefix(folder).is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
    }
}

/// Lists the homes, folders and granted files of all running guests. A program that moves, deletes
/// or formats something asks here who uses it.
pub fn guest_paths() -> Vec<GuestPath> {
    paths_of(&GRANTS.lock()).collect()
}

fn paths_of(sessions: &[SessionLease]) -> impl Iterator<Item = GuestPath> + '_ {
    sessions.iter().flat_map(|s| {
        let home = s.dir_home.iter().map(|target| (target.clone(), true));
        let mounts = s.mounts.iter().filter_map(|m| {
            Some((parse_host_path(&m.host_path).ok()?, m.mode == MountMode::ReadWrite))
        });
        let grants = s.grants.iter().map(|g| (g.target.clone(), g.writable));
        home.chain(mounts).chain(grants).filter_map(|(target, writable)| {
            let (vol, path) = target.service_path()?;
            Some(GuestPath { id: s.id, vol, path, writable })
        })
    })
}

/// Returns `true` when a running guest works with this hidden file.
pub fn uses_hidden(name: &str) -> bool {
    GRANTS.lock().iter().any(|s| s.documents.iter().any(|d| d.rules.owns(name)))
}

/// The guest that can change this file now.
pub fn writer_of(target: &HostVfsTarget) -> Option<Binding> {
    let (vol, path) = target.service_path()?;
    paths_of(&GRANTS.lock()).find(|p| p.writable && p.vol == vol && p.holds(&path)).map(|p| p.id)
}

/// A file that a person gave to a running guest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenFile {
    pub guest: Binding,
    pub grant: u64,
    pub name: String,
    pub path: String,
    pub change: bool,
}

/// Lists the files that the person opened in running guests.
pub fn open_files() -> Vec<OpenFile> {
    let guard = GRANTS.lock();
    let files = guard.iter().flat_map(|s| s.grants.iter().filter(|g| !g.is_dir).map(|g| (s.id, g)));
    files
        .map(|(guest, g)| {
            let path = g.target.service_path().map(|(vol, path)| format!("/{vol}{path}")).unwrap_or_default();
            OpenFile { guest, grant: g.id, name: g.display_name.clone(), path, change: g.writable }
        })
        .collect()
}

/// Returns `true` when the bridge of this guest cannot save a document.
pub fn has_old_bridge(guest: Binding) -> bool {
    GRANTS.lock().iter().any(|s| s.id == guest && s.old_bridge)
}

/// Returns `true` when this guest keeps its home. A temporary session gets no file of an earlier one.
pub fn keeps_home(guest: Binding) -> bool {
    GRANTS.lock().iter().any(|s| s.id == guest && s.dir_home.is_some())
}

/// The person takes a file of an earlier session back from the guests that `is_in` names.
pub fn take_back(number: u64, is_in: impl Fn(Binding) -> bool) {
    let guests: Vec<Binding> =
        GRANTS.lock().iter().filter(|s| s.remembered.contains(&number)).map(|s| s.id).collect();
    for guest in guests.into_iter().filter(|guest| is_in(*guest)) {
        if let Some(session) = GRANTS.lock().iter_mut().find(|s| s.id == guest) {
            session.remembered.retain(|n| *n != number);
            session.grants.retain(|g| g.id != number);
        }
    }
}

/// The person takes back the right to change this file. An open from Files gives it again.
pub fn stop_changes(guest: Binding, grant: u64) {
    if let Some(session) = GRANTS.lock().iter_mut().find(|s| s.id == guest) {
        session.stop_changes(grant);
    }
}

/// Mints a new live file or directory grant for a running container, returning its
/// zero-copy guest path (`/grants/<id>/<name>`).
pub fn add_live_grant(id: Binding, grant: &PendingGrant) -> Result<String, String> {
    let PendingGrant { host_path, is_dir, change, number } = grant;
    let (host_path, is_dir) = (host_path.as_str(), *is_dir);
    let target = parse_host_path(host_path)
        .map_err(|_| String::from("invalid or restricted host grant path"))?;
    if matches!(target, HostVfsTarget::VirtualRoot) {
        return Err(String::from("cannot grant virtual filesystem root"));
    }
    let display_name = sanitize_grant_display_name(host_path, is_dir);
    let mut guard = GRANTS.lock();
    let change = *change && !other_writer(&guard, id, &target);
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
        let (grant, path) = (existing.id, format!("/grants/{}/{}", existing.id, existing.display_name));
        // The person opened it in this session too, so it stays until the end of the session.
        sess.remembered.retain(|number| *number != grant);
        if change {
            sess.allow_changes(grant);
        }
        return Ok(path);
    }
    // Two files never share one address.
    let mut gid = *number;
    while sess.grants.iter().any(|g| g.id == gid) {
        gid += 1;
    }
    sess.add(DynamicGrant {
        id: gid,
        display_name: display_name.clone(),
        target,
        is_dir,
        writable: false,
    });
    if change {
        sess.allow_changes(gid);
    }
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
    fn error(op: u16, status: i16) -> Self {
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

enum StorageReplyKind {
    Raw,
    Stat { writable: bool },
    Read,
    /// A file of an earlier session. The guest gets it only when it has this mark.
    Remembered { guest: Binding, grant: DynamicGrant, mark: Vec<u8> },
}

/// Post-processing context converting a completed `storage-service` reply into a [`VfsReply`].
pub struct PendingStorageReply {
    op: u16,
    kind: StorageReplyKind,
    after: Option<AfterStep>,
}

/// The names in a document folder change only after the volume did its part.
struct AfterStep {
    guest: Binding,
    grant: u64,
    change: Change,
}

impl AfterStep {
    fn run(self, op: u16, res: &Result<VfsMessage, i16>) {
        let mut saved = None;
        let mut guard = GRANTS.lock();
        let session = guard.iter_mut().find(|s| s.id == self.guest);
        if let Some(open) = session.and_then(|s| s.documents.iter_mut().find(|d| d.grant == self.grant)) {
            match res {
                Ok(answer) if answer.status == STATUS_OK => {
                    open.rules.done(self.change, op == OP_REPLACE && answer.arg0 == 1);
                    if op == OP_REPLACE {
                        let folder = open.folder.strip_prefix(&format!("/{}", open.vol)).unwrap_or(&open.folder);
                        saved = Some((open.vol.clone(), format!("{folder}/{}", open.rules.real())));
                    }
                }
                Ok(answer) if answer.status != STATUS_EEXIST => open.rules.refused(&self.change),
                // Nobody knows if the volume made the file. The rules keep its name for the cleaning.
                _ => {}
            }
            open.clean();
        }
        drop(guard);
        if let Some((vol, path)) = saved {
            crate::opened_files::saved(self.guest, &vol, &path, self.grant);
        }
    }
}

/// Gives a file of an earlier session to the guest, when it is still the same normal file.
fn give_back(guest: Binding, grant: DynamicGrant, mark: &[u8], res: Result<VfsMessage, i16>) -> VfsReply {
    let answer = match res {
        Ok(answer) if answer.status == STATUS_OK && answer.payload == mark => answer,
        Ok(_) => return VfsReply::error(OP_STAT, STATUS_ENOENT),
        Err(status) => return VfsReply::error(OP_STAT, status),
    };
    if let Some(session) = GRANTS.lock().iter_mut().find(|s| s.id == guest)
        && session.grants.iter().all(|g| g.id != grant.id)
    {
        session.remembered.push(grant.id);
        session.add(grant);
    }
    VfsReply { arg1: answer.arg1 & !FLAG_WRITABLE, payload: Vec::new(), ..VfsReply::from_raw(OP_STAT, Ok(answer)) }
}

impl PendingStorageReply {
    /// Finalizes a completed `storage-service` RPC result into a guest [`VfsReply`].
    pub fn finish(&mut self, res: Result<VfsMessage, i16>) -> VfsReply {
        if let Some(after) = self.after.take() {
            after.run(self.op, &res);
        }
        match core::mem::replace(&mut self.kind, StorageReplyKind::Raw) {
            StorageReplyKind::Remembered { guest, grant, mark } => give_back(guest, grant, &mark, res),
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
    after: Option<AfterStep>,
}

impl StorageVfsForward {
    /// Submits this request of the guest `id` to the single-owner storage RPC broker without blocking
    /// BSP.
    pub fn submit(self, id: Binding) -> Result<(RpcTicket, PendingStorageReply), i16> {
        let request = VfsMessage {
            status: cranos_runtime::home_mark::origin(id) as i16,
            arg0: self.arg0,
            arg1: self.arg1,
            aux0: self.aux0,
            aux1: self.aux1,
            payload: self.payload,
        };
        let ticket =
            crate::storage_bridge::submit_message(&self.vol, self.require_rw, self.op, request)?;
        Ok((
            ticket,
            PendingStorageReply {
                op: self.op,
                kind: self.kind,
                after: self.after,
            },
        ))
    }

    /// Executes this request synchronously on BSP (used by non-pooled / BSP-sliced guests).
    pub fn execute_sync(self, id: Binding) -> VfsReply {
        let op = self.op;
        match self.submit(id) {
            Ok((ticket, mut pending)) => pending.finish(crate::storage_bridge::wait_for_rpc(ticket)),
            Err(status) => VfsReply::error(op, status),
        }
    }

    /// Returns the `VFS2` opcode carried by this forward request.
    pub const fn opcode(&self) -> u16 {
        self.op
    }
}

/// Dispatch decision for one decoded `VFS2` guest hypercall.
pub enum VfsRpcDispatch {
    /// Completed immediately on host without contacting `storage-service`.
    Immediate(VfsReply),
    /// Must be forwarded to `storage-service`.
    StorageService(StorageVfsForward),
}

/// Validates and prepares one decoded `VFS2` (or `VFS1`) request against `id`'s scoped lease.
///
/// Local/virtual/read-only-fallback requests return [`VfsRpcDispatch::Immediate`]; requests backed
/// by `storage-service` return [`VfsRpcDispatch::StorageService`] so pooled guests can submit and
/// poll them without blocking BSP or pinning a pooled AP core.
pub fn prepare_rpc_v2(id: Binding, req: Vfs2Request, max_payload: usize) -> VfsRpcDispatch {
    let op = req.opcode();
    let max_pay = max_payload.min(MAX_VFS_BULK_PAYLOAD_BYTES);
    if let Some(out) = prepare_document(id, &req, max_pay) {
        return out;
    }
    if let Vfs2Request::Stat { path, .. } = &req
        && let Some(out) = prepare_remembered(id, path)
    {
        return out;
    }
    let Some(snap) = snapshot_session(id) else {
        return VfsRpcDispatch::Immediate(VfsReply::error(op, STATUS_EACCES));
    };

    match req {
        Vfs2Request::Rename {
            old_path,
            new_path,
            flags,
        } => match resolve_scoped_rename(
            &old_path,
            &new_path,
            snap.full_ro,
            snap.allow_grants,
            &snap.mounts,
            &snap.grants,
            snap.dir_home.as_ref(),
        ) {
            Ok((old, new)) => VfsRpcDispatch::StorageService(two_paths(OP_RENAME, old, new, flags)),
            Err(st) => VfsRpcDispatch::Immediate(VfsReply::error(OP_RENAME, st)),
        },
        req if req.is_mutating() => match writable_place(&snap, one_path(&req), op) {
            Ok(place) => VfsRpcDispatch::StorageService(one_file(place, req, true, max_pay)),
            Err(st) => VfsRpcDispatch::Immediate(VfsReply::error(op, st)),
        },
        req => {
            let acc = match snap.access(one_path(&req)) {
                Ok(acc) => acc,
                Err(st) => return VfsRpcDispatch::Immediate(VfsReply::error(op, st)),
            };
            if let Some(place) = live_service_path(&acc) {
                return VfsRpcDispatch::StorageService(one_file(place, req, acc.writable, max_pay));
            }
            VfsRpcDispatch::Immediate(read_on_host(&snap, &acc, req, max_pay))
        }
    }
}

/// Answers a request that reads a file which `storage-service` does not hold.
fn read_on_host(snap: &SessionSnapshot, acc: &ScopedAccess, req: Vfs2Request, max_pay: usize) -> VfsReply {
    let op = req.opcode();
    let done = |arg0: u64, arg1: u32, aux0: u32, payload: Vec<u8>| VfsReply {
        op,
        status: STATUS_OK,
        arg0,
        arg1,
        aux0,
        aux1: 0,
        payload,
    };
    let reply = match req {
        Vfs2Request::Stat { .. } => stat_on_host(acc).map(|(is_dir, size)| {
            let (flags, mode) = if is_dir { (FLAG_IS_DIR, 0o040555) } else { (0, 0o100444) };
            done(size, flags, mode, Vec::new())
        }),
        Vfs2Request::ReadDir { cursor, .. } => list_scoped(snap, acc).map(|entries| {
            let (packed, next) = pack_readdir_page(&entries, cursor, max_pay);
            done(0, next, 0, packed)
        }),
        Vfs2Request::Read { offset, max_len, .. } => match &acc.target {
            ScopedVfsTarget::Host(target) => check_direct_read(acc)
                .and_then(|()| read_host_target(target, offset, (max_len as usize).min(max_pay)))
                .map(|bytes| done(bytes.len() as u64, 0, 0, bytes)),
            _ => Err(STATUS_EISDIR),
        },
        Vfs2Request::StatFs { .. } => {
            let synth = VfsStatFs {
                blocks: 1 << 20,
                bfree: 0,
                bavail: 0,
                files: 1 << 16,
                ffree: 0,
                bsize: 4096,
            };
            Ok(done(0, 0, 0, synth.to_le_bytes().to_vec()))
        }
        _ => Err(STATUS_EINVAL),
    };
    reply.unwrap_or_else(|status| VfsReply::error(op, status))
}

/// The path of a request for one file.
fn one_path(req: &Vfs2Request) -> &str {
    match req {
        Vfs2Request::Stat { path, .. }
        | Vfs2Request::ReadDir { path, .. }
        | Vfs2Request::Read { path, .. }
        | Vfs2Request::Write { path, .. }
        | Vfs2Request::Create { path, .. }
        | Vfs2Request::Mkdir { path, .. }
        | Vfs2Request::Unlink { path }
        | Vfs2Request::Rmdir { path }
        | Vfs2Request::Truncate { path, .. }
        | Vfs2Request::Chmod { path, .. }
        | Vfs2Request::Readlink { path }
        | Vfs2Request::StatFs { path }
        | Vfs2Request::Fsync { path }
        | Vfs2Request::Utimens { path, .. }
        | Vfs2Request::Fallocate { path, .. }
        | Vfs2Request::Symlink { link_path: path, .. }
        | Vfs2Request::Rename { old_path: path, .. } => path,
    }
}

/// Builds the request for one file on a volume of `storage-service`.
fn one_file(place: ServicePath, req: Vfs2Request, writable: bool, max_pay: usize) -> StorageVfsForward {
    let (op, require_rw) = (req.opcode(), req.is_mutating());
    let mut payload = place.path.into_bytes();
    let path_len = payload.len() as u32;
    let mut kind = StorageReplyKind::Raw;
    let (arg0, arg1, aux0) = match req {
        Vfs2Request::Stat { .. } => {
            let rw = crate::storage_bridge::active_service_vol(&place.vol).is_some_and(|(_, rw)| rw);
            kind = StorageReplyKind::Stat { writable: writable && rw };
            (0, 0, 0)
        }
        Vfs2Request::ReadDir { cursor, .. } => (cursor, max_pay as u32, 0),
        Vfs2Request::Read { offset, max_len, .. } => {
            kind = StorageReplyKind::Read;
            (offset, (max_len as usize).min(max_pay) as u32, 0)
        }
        Vfs2Request::Readlink { .. } => (0, max_pay as u32, 0),
        Vfs2Request::Write { offset, flags, data, .. } => {
            payload.extend_from_slice(&data);
            (offset, flags, path_len)
        }
        Vfs2Request::Create { mode, flags, .. } => (0, mode, flags),
        Vfs2Request::Mkdir { mode, .. } | Vfs2Request::Chmod { mode, .. } => (0, mode, 0),
        Vfs2Request::Truncate { size, .. } => (size, 0, 0),
        Vfs2Request::Utimens { mtime_sec, mtime_nsec, .. } => (mtime_sec, mtime_nsec, 0),
        Vfs2Request::Symlink { target, .. } => {
            payload.extend_from_slice(target.as_bytes());
            (0, 0, path_len)
        }
        Vfs2Request::Fallocate { offset, len, mode, .. } => {
            payload.extend_from_slice(&len.to_le_bytes());
            (offset, mode, path_len)
        }
        Vfs2Request::Unlink { .. }
        | Vfs2Request::Rmdir { .. }
        | Vfs2Request::Fsync { .. }
        | Vfs2Request::StatFs { .. }
        | Vfs2Request::Rename { .. } => (0, 0, 0),
    };
    let (vol, aux1) = (place.vol, place.base);
    StorageVfsForward { vol, require_rw, op, arg0, arg1, aux0, aux1, payload, kind, after: None }
}

/// Builds a request for two files on one volume.
fn two_paths(op: u16, old: ServicePath, new: ServicePath, arg1: u32) -> StorageVfsForward {
    let mut payload = old.path.into_bytes();
    let aux0 = payload.len() as u32;
    payload.extend_from_slice(new.path.as_bytes());
    StorageVfsForward {
        vol: old.vol,
        require_rw: true,
        op,
        arg0: 0,
        arg1,
        aux0,
        aux1: old.base | new.base << 16,
        payload,
        kind: StorageReplyKind::Raw,
        after: None,
    }
}

/// Answers the first look at a file that the person opened in an earlier session of this program. Linux
/// looks at each part of a path before it opens the file. Returns `None` for any other path.
fn prepare_remembered(guest: Binding, path: &str) -> Option<VfsRpcDispatch> {
    let (number, name) = grant_place(path)?;
    {
        let guard = GRANTS.lock();
        let session = guard.iter().find(|s| s.id == guest)?;
        if session.dir_home.is_none() || !session.allow_grants || session.grants.iter().any(|g| g.id == number) {
            return None;
        }
    }
    let file = crate::opened_files::find(guest, number)?;
    if name.is_empty() {
        let folder = VfsReply { arg1: FLAG_IS_DIR, aux0: 0o040555, ..VfsReply::error(OP_STAT, STATUS_OK) };
        return Some(VfsRpcDispatch::Immediate(folder));
    }
    let vol = crate::storage_bridge::service_vol_with(&file.volume)?;
    let host_path = format!("/{vol}{}", file.path);
    let display_name = sanitize_grant_display_name(&host_path, false);
    let target = parse_host_path(&host_path).ok()?;
    if name != display_name {
        return None;
    }
    let grant = DynamicGrant { id: number, display_name, target, is_dir: false, writable: false };
    // The last part must be no link. A folder on the way was the choice of the person.
    Some(VfsRpcDispatch::StorageService(StorageVfsForward {
        vol,
        require_rw: false,
        op: OP_STAT,
        arg0: 0,
        arg1: 0,
        aux0: 0,
        aux1: host_path.len() as u32,
        payload: host_path.into_bytes(),
        kind: StorageReplyKind::Remembered { guest, grant, mark: file.mark },
        after: None,
    }))
}

/// Answers a request for a document that the guest can change. Returns `None` for any other path.
fn prepare_document(guest: Binding, req: &Vfs2Request, max_pay: usize) -> Option<VfsRpcDispatch> {
    let op = req.opcode();
    let refuse = |status| Some(VfsRpcDispatch::Immediate(VfsReply::error(op, status)));
    let mut guard = GRANTS.lock();
    let session = guard.iter_mut().find(|s| s.id == guest)?;
    let first = grant_place(one_path(req));
    if let Vfs2Request::Stat { can_save: false, .. } = req
        && session.documents.iter().any(|d| first.is_some_and(|(grant, _)| d.grant == grant))
    {
        session.old_bridge = true;
        while let Some(grant) = session.documents.first().map(|d| d.grant) {
            session.stop_changes(grant);
        }
        crate::documents::tell_old_bridge(guest);
        return None;
    }
    let documents = &mut session.documents;
    let open_at = |place: Option<(u64, &str)>| {
        place.and_then(|(grant, _)| documents.iter().position(|d| d.grant == grant))
    };
    let at = if let Vfs2Request::Rename { new_path, .. } = req {
        let second = grant_place(new_path);
        let (a, b) = (open_at(first), open_at(second));
        if a != b {
            return refuse(STATUS_EXDEV);
        }
        a?
    } else {
        open_at(first)?
    };
    let open = &mut documents[at];
    let (grant, name) = first?;
    // The program can read a document that is a link, as before. A change follows no link.
    let document = String::from(open.rules.real());
    let service = |real: &str| {
        let path = format!("{}/{real}", open.folder);
        let only_reads = !req.is_mutating() && real == document;
        let base = if only_reads { path.len() } else { open.folder.len() };
        ServicePath { vol: open.vol.clone(), base: base as u32, path }
    };
    let reply = |arg1: u32, aux0: u32, payload: Vec<u8>| {
        Some(VfsRpcDispatch::Immediate(VfsReply { op, status: STATUS_OK, arg0: 0, arg1, aux0, aux1: 0, payload }))
    };
    if let Vfs2Request::StatFs { .. } = req {
        let folder = ServicePath { vol: open.vol.clone(), path: open.folder.clone(), base: open.folder.len() as u32 };
        return Some(VfsRpcDispatch::StorageService(one_file(folder, req.clone(), true, max_pay)));
    }
    if name.is_empty() {
        return match req {
            Vfs2Request::Stat { .. } => reply(FLAG_IS_DIR | FLAG_WRITABLE, 0o040755, Vec::new()),
            Vfs2Request::ReadDir { cursor, .. } => {
                let file = |name: &str| VfsDirEntry { name: name.into(), is_dir: false, size: 0 };
                let files: Vec<_> = open.rules.list().into_iter().map(file).collect();
                let (packed, next) = pack_readdir_page(&files, *cursor, max_pay);
                reply(next, 0, packed)
            }
            // The folder has nothing of its own that needs a flush.
            Vfs2Request::Fsync { .. } => reply(0, 0, Vec::new()),
            _ => refuse(STATUS_EACCES),
        };
    }
    if let Vfs2Request::ReadDir { .. } = req {
        return refuse(STATUS_ENOTDIR);
    }
    let plan = match req {
        Vfs2Request::Rename { new_path, flags, .. } => {
            let to = grant_place(new_path).map_or("", |(_, name)| name);
            open.rules.plan_rename(name, to, *flags)
        }
        _ => open.rules.plan(name, req),
    };
    let plan = match plan {
        Ok(plan) => plan,
        Err(status) => {
            open.clean();
            return refuse(status);
        }
    };
    let mut forward = match plan.step {
        Step::Nothing => return reply(0, 0, Vec::new()),
        Step::Same(real) => one_file(service(&real), req.clone(), true, max_pay),
        Step::Create(hidden) => {
            let mut new = req.clone();
            if let Vfs2Request::Create { flags, .. } = &mut new {
                *flags |= O_EXCL;
            }
            one_file(service(&hidden), new, true, max_pay)
        }
        Step::Remove(hidden) => one_file(service(&hidden), req.clone(), true, max_pay),
        Step::Replace { hidden, keep_old } => {
            let keep = if keep_old { REPLACE_KEEP_OLD } else { 0 };
            two_paths(OP_REPLACE, service(&hidden), service(&document), keep)
        }
    };
    if plan.change != Change::None {
        forward.after = Some(AfterStep { guest, grant, change: plan.change });
    }
    Some(VfsRpcDispatch::StorageService(forward))
}

/// Executes one decoded `VFS2` (or `VFS1`) request synchronously against `id`'s scoped lease.
pub fn handle_rpc_v2(id: Binding, req: Vfs2Request, max_payload: usize) -> VfsReply {
    match prepare_rpc_v2(id, req, max_payload) {
        VfsRpcDispatch::Immediate(reply) => reply,
        VfsRpcDispatch::StorageService(fwd) => fwd.execute_sync(id),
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

fn list_scoped(snap: &SessionSnapshot, acc: &ScopedAccess) -> Result<Vec<VfsDirEntry>, i16> {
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
            check_direct_read(acc)?;
            list_host_target(target)
        }
    }
}

fn stat_on_host(acc: &ScopedAccess) -> Result<(bool, u64), i16> {
    match &acc.target {
        ScopedVfsTarget::Host(target) => {
            check_direct_read(acc)?;
            stat_host_target(target)
        }
        _ => Ok((true, 0)),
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
