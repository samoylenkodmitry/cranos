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

use alloc::{string::String, sync::Arc, vec::Vec};

pub mod unified;

use cranos_runtime::disk_space::is_full;
use cranos_runtime::document::{Change, Document, Step, grant_place};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    CompactVolName, vfs_ancestor_folder, vfs_checked_read_end, vfs_pack_two_bases,
    vfs_path_buf_capacity, vfs_slice_bounds, vfs_stat_reply_flags,
};
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::{
    pack_readdir_names_page_into, vfs_needs_lease_snapshot, vfs_replace_payload_capacity,
};
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    write_vfs_doc_path_into, write_vfs_doc_payload_into, write_vfs_doc_replace_payload_into,
};
use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    write_u64_string_into, write_vfs_grant_path_into, write_vfs_service_path_into,
};
use cranos_runtime::storage_vfs_hotpath::{
    format_vol_name_stack, parse_canonical_service_vol_tail, service_tail_holds,
    target_vol_and_tail,
};
use cranos_runtime::surface::Binding;
use cranos_runtime::unsaved_files::{Time, Unsaved, time};
use cranos_runtime::vfs_bridge::{
    ContainerMount, DynamicGrant, FLAG_IS_DIR, FLAG_ONE_WRITER, FLAG_WRITABLE, HostVfsTarget,
    MAX_DYNAMIC_GRANTS, MAX_VFS_BULK_PAYLOAD_BYTES, MountMode, OP_CREATE, OP_FALLOCATE, OP_FSYNC,
    OP_MKDIR, OP_READ, OP_RENAME, OP_REPLACE, OP_RMDIR, OP_STAT, OP_SYMLINK, OP_TRUNCATE,
    OP_UNLINK, OP_WRITE, REPLACE_KEEP_OLD, STATUS_EACCES, STATUS_EEXIST, STATUS_EINVAL, STATUS_EIO,
    STATUS_EISDIR, STATUS_ENOENT, STATUS_ENOTDIR, STATUS_EROFS, STATUS_EXDEV, STATUS_OK,
    ScopedAccess, ScopedVfsTarget, Vfs2Request, VfsDirEntry, VfsStatFs, pack_readdir_page,
    parse_host_path, resolve_scoped_access, resolve_scoped_access_into, resolve_scoped_rename_into,
    sanitize_grant_display_name,
};

use crate::storage_bridge::{Direct, active_service_vol, comes_back, direct_read, lost_changes};
use crate::sync::SpinMutex;
use crate::unsaved_files::Touch;
use cranos_runtime::storage_rpc::{RpcTicket, STATUS_NOT_SENT, VfsMessage};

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
        let name = sanitize_grant_display_name(&self.host_path, self.is_dir);
        let mut out = String::with_capacity(30 + name.len());
        write_vfs_grant_path_into(self.number, &name, &mut out);
        out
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
    old_bridge: bool,
    cached_snapshot: Option<Arc<SessionSnapshot>>,
}

struct OpenDocument {
    grant: u64,
    vol: String,
    folder: String,
    rules: Document,
}

impl OpenDocument {
    fn forget(mut self) {
        let hidden = self.rules.end();
        crate::documents::remove(&self.vol, &self.folder, hidden);
    }

    fn clean(&mut self) {
        if crate::documents::has_room() {
            crate::documents::remove(&self.vol, &self.folder, self.rules.take_waste());
        }
    }
}

impl SessionLease {
    fn snapshot_arc(&mut self) -> Arc<SessionSnapshot> {
        if let Some(ref snap) = self.cached_snapshot {
            return Arc::clone(snap);
        }
        let snap = Arc::new(SessionSnapshot {
            full_ro: self.full_ro,
            allow_grants: self.allow_grants,
            dir_home: self.dir_home.clone(),
            mounts: self.mounts.clone(),
            grants: self.grants.clone(),
        });
        self.cached_snapshot = Some(Arc::clone(&snap));
        snap
    }

    fn allow_changes(&mut self, grant: u64) {
        if self.old_bridge {
            return;
        }
        let Some(g) = self.grants.iter_mut().find(|g| g.id == grant && !g.is_dir) else {
            return;
        };
        if let Some(open) = self.documents.iter_mut().find(|d| d.grant == grant) {
            g.writable = true;
            self.cached_snapshot = None;
            return open.rules.show_again();
        }
        let Some((vol, folder, name)) = crate::documents::place(&g.target) else {
            return;
        };
        g.writable = true;
        self.cached_snapshot = None;
        crate::documents::search(&vol, &folder, &name, (self.id, grant));
        let rules = Document::new(&g.display_name, &name, crate::cpu::now_nanos());
        self.documents.push(OpenDocument {
            grant,
            vol,
            folder,
            rules,
        });
    }

    fn stop_changes(&mut self, grant: u64) {
        if let Some(g) = self.grants.iter_mut().find(|g| g.id == grant) {
            g.writable = false;
            self.cached_snapshot = None;
        }
        if let Some(at) = self.documents.iter().position(|d| d.grant == grant)
            && self.documents[at].rules.stop()
        {
            self.documents.remove(at).forget();
        }
    }

    fn changes(&self, grant: u64) -> bool {
        self.documents.iter().any(|d| d.grant == grant)
    }
}

// Visits every physical service `(vol, tail_without_leading_slash, writable)` held by `session`
// without heap allocation on canonical mount paths.
fn visit_session_places(
    session: &SessionLease,
    skip_home: bool,
    mut f: impl FnMut(&str, &str, bool) -> bool,
) -> bool {
    if !skip_home
        && let Some(home) = session.dir_home.as_ref()
        && let Some((vol, tail)) = target_vol_and_tail(home)
        && f(vol, tail, true)
    {
        return true;
    }
    for m in &session.mounts {
        let writable = m.mode == MountMode::ReadWrite;
        if let Some((vol, tail)) = parse_canonical_service_vol_tail(&m.host_path) {
            if f(vol, tail, writable) {
                return true;
            }
        } else if let Ok(target) = parse_host_path(&m.host_path)
            && let Some((vol, tail)) = target_vol_and_tail(&target)
            && f(vol, tail, writable)
        {
            return true;
        }
    }
    for g in &session.grants {
        if let Some((vol, tail)) = target_vol_and_tail(&g.target)
            && f(vol, tail, session.changes(g.id))
        {
            return true;
        }
    }
    false
}

fn other_writer(sessions: &[SessionLease], id: Binding, target: &HostVfsTarget) -> bool {
    let Some((vol, tail)) = target_vol_and_tail(target) else {
        return false;
    };
    sessions.iter().any(|s| {
        s.id != id
            && visit_session_places(s, false, |p_vol, p_tail, writable| {
                writable && p_vol == vol && service_tail_holds(p_tail, tail)
            })
    })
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
        let mut grants = Vec::with_capacity(usize::from(initial_grant.is_some()));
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
            let mut guest_path = String::with_capacity(30 + display_name.len());
            write_vfs_grant_path_into(pending.number, &display_name, &mut guest_path);
            initial_guest_path = Some(guest_path);
            grants.push(DynamicGrant {
                id: pending.number,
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
            old_bridge: false,
            cached_snapshot: None,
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
            crate::last_save::guest_ended(self.0);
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

/// Lists the homes, folders and granted files of all running guests. A program that moves, deletes
/// or formats something asks here who uses it.
pub fn guest_paths() -> Vec<GuestPath> {
    let guard = GRANTS.lock();
    let mut out = Vec::with_capacity(guard.len().saturating_mul(2));
    for session in guard.iter() {
        let _ = visit_session_places(session, false, |vol, tail, writable| {
            let mut path = String::with_capacity(1 + tail.len());
            path.push('/');
            path.push_str(tail);
            out.push(GuestPath {
                id: session.id,
                vol: String::from(vol),
                path,
                writable,
            });
            false
        });
    }
    out
}

fn is_only_writer(sessions: &[SessionLease], id: Binding) -> bool {
    let Some((vol, home_tail)) = sessions
        .iter()
        .find(|s| s.id == id)
        .and_then(|s| target_vol_and_tail(s.dir_home.as_ref()?))
    else {
        return false;
    };
    !sessions.iter().any(|session| {
        let own = session.id == id;
        visit_session_places(session, own, |p_vol, p_tail, writable| {
            p_vol == vol
                && (writable || own)
                && (service_tail_holds(p_tail, home_tail) || service_tail_holds(home_tail, p_tail))
        })
    })
}

/// Returns `true` when a running guest works with this hidden file.
pub fn uses_hidden(name: &str) -> bool {
    GRANTS
        .lock()
        .iter()
        .any(|s| s.documents.iter().any(|d| d.rules.owns(name)))
}

/// The guest that can change this file now.
pub fn writer_of(target: &HostVfsTarget) -> Option<Binding> {
    let (vol, tail) = target_vol_and_tail(target)?;
    let guard = GRANTS.lock();
    guard
        .iter()
        .find(|s| {
            visit_session_places(s, false, |p_vol, p_tail, writable| {
                writable && p_vol == vol && service_tail_holds(p_tail, tail)
            })
        })
        .map(|s| s.id)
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
    if guard.is_empty() {
        return Vec::new();
    }
    let count: usize = guard
        .iter()
        .map(|s| s.grants.iter().filter(|g| !g.is_dir).count())
        .sum();
    if count == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count);
    for s in guard.iter() {
        for g in s.grants.iter().filter(|g| !g.is_dir) {
            let path = if let Some((vol, tail)) = target_vol_and_tail(&g.target) {
                let mut p = String::with_capacity(2 + vol.len() + tail.len());
                write_vfs_service_path_into(vol, tail, &mut p);
                p
            } else {
                String::new()
            };
            out.push(OpenFile {
                guest: s.id,
                grant: g.id,
                name: g.display_name.clone(),
                path,
                change: s.changes(g.id),
            });
        }
    }
    out
}

/// Returns `true` when the bridge of this guest cannot save a document.
pub fn has_old_bridge(guest: Binding) -> bool {
    GRANTS.lock().iter().any(|s| s.id == guest && s.old_bridge)
}

/// The person takes back the right to change this file. An open from Files gives it again. A change that
/// already runs ends first, and `open_files` tells until then that the guest can change the file.
pub fn stop_changes(guest: Binding, grant: u64) {
    if let Some(session) = GRANTS.lock().iter_mut().find(|s| s.id == guest) {
        session.stop_changes(grant);
    }
}

/// Mints a new live file or directory grant for a running container, returning its
/// zero-copy guest path (`/grants/<id>/<name>`).
pub fn add_live_grant(id: Binding, grant: &PendingGrant) -> Result<String, String> {
    let PendingGrant {
        host_path,
        is_dir,
        change,
        number,
    } = grant;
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
        let grant = existing.id;
        let mut path = String::with_capacity(30 + existing.display_name.len());
        write_vfs_grant_path_into(existing.id, &existing.display_name, &mut path);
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
    if sess.grants.len() >= MAX_DYNAMIC_GRANTS {
        // The oldest file that the program cannot change goes first.
        let at = sess.grants.iter().position(|g| !g.writable).unwrap_or(0);
        sess.stop_changes(sess.grants[at].id);
        sess.grants.remove(at);
    }
    let mut out = String::with_capacity(30 + display_name.len());
    write_vfs_grant_path_into(gid, &display_name, &mut out);
    sess.grants.push(DynamicGrant {
        id: gid,
        display_name,
        target,
        is_dir,
        writable: false,
    });
    sess.cached_snapshot = None;
    if change {
        sess.allow_changes(gid);
    }
    Ok(out)
}

struct SessionSnapshot {
    full_ro: bool,
    allow_grants: bool,
    dir_home: Option<HostVfsTarget>,
    mounts: Vec<ContainerMount>,
    grants: Vec<DynamicGrant>,
}

fn check_direct_read(acc: &ScopedAccess) -> Result<(), i16> {
    let ScopedVfsTarget::Host(HostVfsTarget::Ext4 { path, .. }) = &acc.target else {
        return Ok(());
    };
    let folder = vfs_ancestor_folder(path, acc.below);
    if acc.below > 0 && crate::ext4::leaves(path, folder) {
        Err(STATUS_EACCES)
    } else {
        Ok(())
    }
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
    Changed,
    Stat { writable: bool, one_writer: bool },
    Read,
}

/// Post-processing context converting a completed `storage-service` reply into a [`VfsReply`].
pub struct PendingStorageReply {
    op: u16,
    kind: StorageReplyKind,
    guest: Binding,
    vol: CompactVolName,
    sent: Time,
    after: Option<AfterStep>,
    save: Option<String>,
}

struct AfterStep {
    guest: Binding,
    grant: u64,
    change: Change,
}

impl AfterStep {
    fn run(mut self, op: u16, res: &Result<VfsMessage, i16>) {
        let change = core::mem::replace(&mut self.change, Change::None);
        if change == Change::None {
            return;
        }
        // The lock ends with this function, before the end of `self`.
        let mut guard = GRANTS.lock();
        let session = guard.iter_mut().find(|s| s.id == self.guest);
        if let Some(open) =
            session.and_then(|s| s.documents.iter_mut().find(|d| d.grant == self.grant))
        {
            match res {
                Ok(answer) if answer.status == STATUS_OK => {
                    open.rules
                        .done(change, op == OP_REPLACE && answer.arg0 == 1);
                }
                Ok(answer) if answer.status != STATUS_EEXIST => open.rules.refused(&change),
                // Nobody knows if the volume made the file. The rules keep its name for the cleaning.
                _ => {}
            }
            open.clean();
        }
    }
}

impl Drop for AfterStep {
    fn drop(&mut self) {
        let mut guard = GRANTS.lock();
        let Some(session) = guard.iter_mut().find(|s| s.id == self.guest) else {
            return;
        };
        let Some(at) = session.documents.iter().position(|d| d.grant == self.grant) else {
            return;
        };
        if session.documents[at].rules.ended() {
            session.documents.remove(at).forget();
            crate::documents::tell_end();
        }
    }
}

impl PendingStorageReply {
    /// The service never got the request, so nothing changed.
    pub fn not_sent(&mut self) {
        if let Some(after) = self.after.take() {
            let refusal = VfsMessage {
                status: STATUS_EIO,
                arg0: 0,
                arg1: 0,
                aux0: 0,
                aux1: 0,
                payload: Vec::new(),
            };
            after.run(self.op, &Ok(refusal));
        }
    }

    /// Finalizes a completed `storage-service` RPC result into a guest [`VfsReply`].
    pub fn finish(&mut self, res: Result<VfsMessage, i16>) -> VfsReply {
        if let Some(after) = self.after.take() {
            after.run(self.op, &res);
        }
        let status = res
            .as_ref()
            .map_or_else(|&status| status, |reply| reply.status);
        if is_full(status) {
            crate::disk_space::failed(self.guest, &self.vol);
        }
        if status == STATUS_OK
            && let Some(path) = self.save.take()
        {
            crate::unsaved_files::saved(self.guest, &self.vol, &path, self.sent);
        }
        match self.kind {
            StorageReplyKind::Raw => VfsReply::from_raw(self.op, res),
            // This answer has the time of the file in the usual place.
            StorageReplyKind::Changed if self.op == OP_CREATE => VfsReply {
                payload: self.sent.to_le_bytes().to_vec(),
                ..VfsReply::from_raw(self.op, res)
            },
            StorageReplyKind::Changed => VfsReply {
                aux1: self.sent,
                ..VfsReply::from_raw(self.op, res)
            },
            StorageReplyKind::Stat {
                writable,
                one_writer,
            } => match res {
                Ok(r) if r.status == STATUS_OK => {
                    let flags = vfs_stat_reply_flags(
                        r.arg1,
                        writable,
                        one_writer,
                        FLAG_WRITABLE,
                        FLAG_ONE_WRITER,
                    );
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
    vol: CompactVolName,
    require_rw: bool,
    op: u16,
    arg0: u64,
    arg1: u32,
    aux0: u32,
    aux1: u32,
    payload: Vec<u8>,
    kind: StorageReplyKind,
    after: Option<AfterStep>,
    touch: Option<Touch>,
}

impl StorageVfsForward {
    /// Submits this request of the guest `id` to the single-owner storage RPC broker without blocking
    /// BSP.
    pub fn submit(self, id: Binding) -> Result<(RpcTicket, PendingStorageReply), i16> {
        self.submit_while(id, None).unwrap_or(Err(STATUS_EIO))
    }

    /// Like [`Self::submit`] for the processor of a guest. Returns `None` without a request when
    /// `go_on` ends the wait for the broker. After [`STATUS_NOT_SENT`] the caller asks again.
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
        let sent = time(crate::cpu::now_nanos());
        let mut result = crate::storage_bridge::submit_while(
            &self.vol,
            self.require_rw,
            self.op,
            request,
            go_on,
        )?;
        // The service ended after the look at the volume.
        if result.is_err() && comes_back(&self.vol) {
            result = Err(STATUS_NOT_SENT);
        }
        if let (Ok(_), Some(touch)) = (&result, &self.touch) {
            crate::unsaved_files::sent(id, &self.vol, touch);
        }
        if result.is_ok() && self.require_rw && self.op != OP_FSYNC {
            crate::last_save::changed(id, &self.vol);
        }
        let save = if let Some(Touch::Saved(path)) = self.touch {
            Some(path)
        } else {
            None
        };
        let mut reply = PendingStorageReply {
            op: self.op,
            kind: self.kind,
            guest: id,
            vol: self.vol,
            sent,
            after: self.after,
            save,
        };
        Some(match result {
            Ok(ticket) => Ok((ticket, reply)),
            Err(status) => {
                reply.not_sent();
                Err(status)
            }
        })
    }

    /// Executes this request synchronously on BSP (used by non-pooled / BSP-sliced guests).
    pub fn execute_sync(self, id: Binding) -> VfsReply {
        let op = self.op;
        match self.submit(id) {
            Ok((ticket, mut pending)) => {
                pending.finish(crate::storage_bridge::wait_for_rpc(ticket))
            }
            Err(STATUS_NOT_SENT) => VfsReply::error(op, STATUS_EIO),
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
    /// Completed immediately on host. The answer needed no disk.
    Immediate(VfsReply),
    /// Must be forwarded to `storage-service`.
    StorageService(StorageVfsForward),
    /// Reads a disk with the drivers of the kernel. Only the desktop core may run it.
    Local(LocalRequest),
    /// The drivers of the kernel can read this disk after its unmount. The caller asks again.
    Later { op: u16 },
}

/// A request on the desktop core, after its local work.
pub enum DesktopDispatch {
    Reply(VfsReply),
    StorageService(StorageVfsForward),
    /// See [`VfsRpcDispatch::Later`].
    Later {
        op: u16,
    },
}

impl VfsRpcDispatch {
    /// Reads the disk of a local request. Only the desktop core may call this.
    pub fn run_local(self) -> DesktopDispatch {
        match self {
            Self::Immediate(reply) => DesktopDispatch::Reply(reply),
            Self::Local(request) => DesktopDispatch::Reply(request.run()),
            Self::StorageService(forward) => DesktopDispatch::StorageService(forward),
            Self::Later { op } => DesktopDispatch::Later { op },
        }
    }
}

/// A request for a disk that the storage service does not have.
pub struct LocalRequest {
    snap: Option<Arc<SessionSnapshot>>,
    acc: ScopedAccess,
    req: Vfs2Request,
    max_pay: usize,
}

impl LocalRequest {
    fn run(self) -> VfsReply {
        read_on_host(self.snap.as_deref(), &self.acc, self.req, self.max_pay)
    }
}

/// Validates and prepares one decoded `VFS2` (or `VFS1`) request against `id`'s scoped lease.
///
/// Each core can call this, because it reads no disk. Virtual folders and errors return
/// [`VfsRpcDispatch::Immediate`], requests for a disk of the kernel [`VfsRpcDispatch::Local`].
/// Requests backed by `storage-service` return [`VfsRpcDispatch::StorageService`] so pooled guests
/// can submit and poll them without blocking BSP.
pub fn prepare_rpc_v2(id: Binding, req: Vfs2Request, max_payload: usize) -> VfsRpcDispatch {
    let (op, unsaved) = (req.opcode(), req.unsaved());
    match prepare_request(id, req, max_payload) {
        VfsRpcDispatch::StorageService(forward) => wait_or_refuse(op, &forward.vol, unsaved)
            .unwrap_or(VfsRpcDispatch::StorageService(forward)),
        dispatch => dispatch,
    }
}

fn wait_or_refuse(op: u16, vol: &str, unsaved: Unsaved) -> Option<VfsRpcDispatch> {
    if comes_back(vol) {
        return Some(VfsRpcDispatch::Later { op });
    }
    lost_changes(vol, unsaved).then(|| VfsRpcDispatch::Immediate(VfsReply::error(op, STATUS_EIO)))
}

fn prepare_request(id: Binding, req: Vfs2Request, max_payload: usize) -> VfsRpcDispatch {
    let op = req.opcode();
    let max_pay = max_payload.min(MAX_VFS_BULK_PAYLOAD_BYTES);

    let mut guard = GRANTS.lock();
    let Some(sess_idx) = guard.iter().position(|s| s.id == id) else {
        return VfsRpcDispatch::Immediate(VfsReply::error(op, STATUS_EACCES));
    };
    if let Some(out) = prepare_document_locked(&mut guard[sess_idx], id, &req, max_pay) {
        return out;
    }

    match req {
        Vfs2Request::Rename {
            old_path,
            new_path,
            flags,
        } => {
            let sess = &guard[sess_idx];
            let mut old_buf = String::with_capacity(old_path.len().saturating_add(32));
            let mut new_buf = String::with_capacity(new_path.len().saturating_add(32));
            match resolve_scoped_rename_into(
                &old_path,
                &new_path,
                sess.full_ro,
                sess.allow_grants,
                &sess.mounts,
                &sess.grants,
                sess.dir_home.as_ref(),
                &mut old_buf,
                &mut new_buf,
            ) {
                Ok((old, new)) => {
                    let vol = CompactVolName::from_str_inline(old.vol);
                    let (old_base, new_base) = (old.base, new.base);
                    drop(guard);
                    VfsRpcDispatch::StorageService(two_paths_from_bufs(
                        OP_RENAME, vol, old_base, old_buf, new_base, new_buf, flags,
                    ))
                }
                Err(st) => VfsRpcDispatch::Immediate(VfsReply::error(OP_RENAME, st)),
            }
        }
        req if req.is_mutating() => {
            let sess = &guard[sess_idx];
            let req_path = one_path(&req);
            let mut path_buf = String::with_capacity(vfs_path_buf_capacity(
                req_path.len(),
                extra_payload_len(&req),
            ));
            let meta = match resolve_scoped_access_into(
                req_path,
                sess.full_ro,
                sess.allow_grants,
                &sess.mounts,
                &sess.grants,
                sess.dir_home.as_ref(),
                &mut path_buf,
            ) {
                Ok(meta) => meta,
                Err(st) => return VfsRpcDispatch::Immediate(VfsReply::error(op, st)),
            };
            let slice = match op {
                OP_CREATE | OP_MKDIR | OP_UNLINK | OP_RMDIR | OP_SYMLINK => {
                    meta.entry_slices(&path_buf)
                }
                _ => meta.writable_slices(&path_buf),
            };
            let slice = match slice {
                Ok(slice) => slice,
                Err(st) => return VfsRpcDispatch::Immediate(VfsReply::error(op, st)),
            };
            let rw_allowed = match active_service_vol(slice.vol) {
                Some((_, true)) => true,
                _ => comes_back(slice.vol),
            };
            if !rw_allowed {
                return VfsRpcDispatch::Immediate(VfsReply::error(op, STATUS_EROFS));
            }
            let vol = CompactVolName::from_str_inline(slice.vol);
            let base = slice.base;
            drop(guard);
            VfsRpcDispatch::StorageService(one_file_from_buf(
                vol, base, path_buf, req, true, true, max_pay,
            ))
        }
        req => {
            let sess = &guard[sess_idx];
            let req_path = one_path(&req);
            let mut path_buf = String::with_capacity(vfs_path_buf_capacity(req_path.len(), 0));
            let meta = match resolve_scoped_access_into(
                req_path,
                sess.full_ro,
                sess.allow_grants,
                &sess.mounts,
                &sess.grants,
                sess.dir_home.as_ref(),
                &mut path_buf,
            ) {
                Ok(meta) => meta,
                Err(st) => return VfsRpcDispatch::Immediate(VfsReply::error(op, st)),
            };
            if let Some(slice) = meta.service_slices(&path_buf) {
                if let Some((_, vol_rw)) = active_service_vol(slice.vol) {
                    let is_home = matches!(&req, Vfs2Request::Stat { path, .. } if path == "/home");
                    let one_writer = is_home && is_only_writer(&guard, id);
                    let vol = CompactVolName::from_str_inline(slice.vol);
                    let base = slice.base;
                    drop(guard);
                    let mut forward =
                        one_file_from_buf(vol, base, path_buf, req, meta.writable, vol_rw, max_pay);
                    if let StorageReplyKind::Stat { one_writer: ow, .. } = &mut forward.kind {
                        *ow = one_writer;
                    }
                    return VfsRpcDispatch::StorageService(forward);
                }
                let reads_disk = matches!(
                    req,
                    Vfs2Request::ReadDir { .. }
                        | Vfs2Request::Stat { .. }
                        | Vfs2Request::Read { .. }
                );
                if reads_disk {
                    match direct_read(slice.vol) {
                        Direct::Now => {}
                        Direct::Later => return VfsRpcDispatch::Later { op },
                        Direct::Never => {
                            return VfsRpcDispatch::Immediate(VfsReply::error(op, STATUS_EIO));
                        }
                    }
                }
            }
            let acc = match resolve_scoped_access(
                one_path(&req),
                sess.full_ro,
                sess.allow_grants,
                &sess.mounts,
                &sess.grants,
                sess.dir_home.as_ref(),
            ) {
                Ok(acc) => acc,
                Err(st) => return VfsRpcDispatch::Immediate(VfsReply::error(op, st)),
            };
            // The list of a virtual folder reads disks too.
            let reads_disk = match req {
                Vfs2Request::ReadDir { .. } => true,
                Vfs2Request::Stat { .. } | Vfs2Request::Read { .. } => {
                    matches!(acc.target, ScopedVfsTarget::Host(_))
                }
                _ => false,
            };
            let snap = vfs_needs_lease_snapshot(
                matches!(req, Vfs2Request::ReadDir { .. }),
                matches!(acc.target, ScopedVfsTarget::Host(_)),
            )
            .then(|| guard[sess_idx].snapshot_arc());
            drop(guard);
            let request = LocalRequest {
                snap,
                acc,
                req,
                max_pay,
            };
            if reads_disk {
                VfsRpcDispatch::Local(request)
            } else {
                VfsRpcDispatch::Immediate(request.run())
            }
        }
    }
}

fn read_on_host(
    snap: Option<&SessionSnapshot>,
    acc: &ScopedAccess,
    req: Vfs2Request,
    max_pay: usize,
) -> VfsReply {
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
            let (flags, mode) = if is_dir {
                (FLAG_IS_DIR, 0o040555)
            } else {
                (0, 0o100444)
            };
            done(size, flags, mode, Vec::new())
        }),
        Vfs2Request::ReadDir { cursor, .. } => match &acc.target {
            ScopedVfsTarget::Host(target) => check_direct_read(acc)
                .and_then(|()| list_host_target(target))
                .map(|entries| {
                    let (packed, next) = pack_readdir_page(&entries, cursor, max_pay);
                    done(0, next, 0, packed)
                }),
            _ => snap
                .ok_or(STATUS_EACCES)
                .and_then(|s| list_scoped(s, acc))
                .map(|entries| {
                    let (packed, next) = pack_readdir_page(&entries, cursor, max_pay);
                    done(0, next, 0, packed)
                }),
        },
        Vfs2Request::Read {
            offset, max_len, ..
        } => match &acc.target {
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
        | Vfs2Request::Fsync { path, .. }
        | Vfs2Request::Utimens { path, .. }
        | Vfs2Request::Fallocate { path, .. }
        | Vfs2Request::Symlink {
            link_path: path, ..
        }
        | Vfs2Request::Rename { old_path: path, .. } => path,
    }
}

fn extra_payload_len(req: &Vfs2Request) -> usize {
    match req {
        Vfs2Request::Write { data, .. } => data.len(),
        Vfs2Request::Symlink { target, .. } => target.len(),
        Vfs2Request::Fallocate { .. } => 8,
        _ => 0,
    }
}

// Builds the request for one file on a volume of `storage-service` from an already-resolved
// path buffer, avoiding extra `String` and write-payload reallocations.
fn one_file_from_buf(
    vol: CompactVolName,
    base: u32,
    path: String,
    req: Vfs2Request,
    writable: bool,
    vol_rw: bool,
    max_pay: usize,
) -> StorageVfsForward {
    let (op, require_rw) = (req.opcode(), req.is_mutating());
    let touch = match op {
        OP_WRITE | OP_TRUNCATE | OP_FALLOCATE => Some(Touch::Changed(path.clone())),
        OP_UNLINK | OP_RMDIR => Some(Touch::Removed(path.clone())),
        OP_FSYNC => Some(Touch::Saved(path.clone())),
        // A new empty file has no content that a crash can take.
        _ => None,
    };
    let changes = op == OP_CREATE || matches!(touch, Some(Touch::Changed(_)));
    let mut kind = if changes {
        StorageReplyKind::Changed
    } else {
        StorageReplyKind::Raw
    };
    let mut payload = path.into_bytes();
    let path_len = payload.len() as u32;
    let (arg0, arg1, aux0) = match req {
        Vfs2Request::Stat { .. } => {
            kind = StorageReplyKind::Stat {
                writable: writable && vol_rw,
                one_writer: false,
            };
            (0, 0, 0)
        }
        Vfs2Request::ReadDir { cursor, .. } => (cursor, max_pay as u32, 0),
        Vfs2Request::Read {
            offset, max_len, ..
        } => {
            kind = StorageReplyKind::Read;
            (offset, (max_len as usize).min(max_pay) as u32, 0)
        }
        Vfs2Request::Readlink { .. } => (0, max_pay as u32, 0),
        Vfs2Request::Write {
            offset,
            flags,
            data,
            ..
        } => {
            payload.reserve_exact(data.len());
            payload.extend_from_slice(&data);
            (offset, flags, path_len)
        }
        Vfs2Request::Create { mode, flags, .. } => (0, mode, flags),
        Vfs2Request::Mkdir { mode, .. } | Vfs2Request::Chmod { mode, .. } => (0, mode, 0),
        Vfs2Request::Truncate { size, .. } => (size, 0, 0),
        Vfs2Request::Utimens {
            mtime_sec,
            mtime_nsec,
            ..
        } => (mtime_sec, mtime_nsec, 0),
        Vfs2Request::Symlink { target, .. } => {
            payload.reserve_exact(target.len());
            payload.extend_from_slice(target.as_bytes());
            (0, 0, path_len)
        }
        Vfs2Request::Fallocate {
            offset, len, mode, ..
        } => {
            payload.reserve_exact(8);
            payload.extend_from_slice(&len.to_le_bytes());
            (offset, mode, path_len)
        }
        Vfs2Request::Unlink { .. }
        | Vfs2Request::Rmdir { .. }
        | Vfs2Request::Fsync { .. }
        | Vfs2Request::StatFs { .. }
        | Vfs2Request::Rename { .. } => (0, 0, 0),
    };
    StorageVfsForward {
        vol,
        require_rw,
        op,
        arg0,
        arg1,
        aux0,
        aux1: base,
        payload,
        kind,
        after: None,
        touch,
    }
}

struct DocTarget<'a> {
    vol: CompactVolName,
    base: u32,
    folder: &'a str,
    name: Option<&'a str>,
    vol_rw: bool,
    extra_create_flags: u32,
}

// Builds the request for one document file directly from `&Vfs2Request` without cloning the
// request payload, volume name, intermediate path `String`, or throwaway `Touch` paths.
fn one_doc_file_from_ref(
    target: DocTarget<'_>,
    req: &Vfs2Request,
    max_pay: usize,
    touch: Option<Touch>,
) -> StorageVfsForward {
    let DocTarget {
        vol,
        base,
        folder,
        name,
        vol_rw,
        extra_create_flags,
    } = target;
    let (op, require_rw) = (req.opcode(), req.is_mutating());
    let changes = op == OP_CREATE || matches!(op, OP_WRITE | OP_TRUNCATE | OP_FALLOCATE);
    let mut kind = if changes {
        StorageReplyKind::Changed
    } else {
        StorageReplyKind::Raw
    };
    let path_bytes = folder.len() + name.map_or(0, |n| 1 + n.len());
    let mut payload = Vec::with_capacity(path_bytes + extra_payload_len(req));
    let (arg0, arg1, aux0) = match req {
        Vfs2Request::Stat { .. } => {
            write_vfs_doc_payload_into(folder, name, &[], &mut payload);
            kind = StorageReplyKind::Stat {
                writable: vol_rw,
                one_writer: false,
            };
            (0, 0, 0)
        }
        Vfs2Request::ReadDir { cursor, .. } => {
            write_vfs_doc_payload_into(folder, name, &[], &mut payload);
            (*cursor, max_pay as u32, 0)
        }
        Vfs2Request::Read {
            offset, max_len, ..
        } => {
            write_vfs_doc_payload_into(folder, name, &[], &mut payload);
            kind = StorageReplyKind::Read;
            (*offset, (*max_len as usize).min(max_pay) as u32, 0)
        }
        Vfs2Request::Readlink { .. } => {
            write_vfs_doc_payload_into(folder, name, &[], &mut payload);
            (0, max_pay as u32, 0)
        }
        Vfs2Request::Write {
            offset,
            flags,
            data,
            ..
        } => {
            let path_len = write_vfs_doc_payload_into(folder, name, data, &mut payload);
            (*offset, *flags, path_len)
        }
        Vfs2Request::Create { mode, flags, .. } => {
            write_vfs_doc_payload_into(folder, name, &[], &mut payload);
            (0, *mode, *flags | extra_create_flags)
        }
        Vfs2Request::Mkdir { mode, .. } | Vfs2Request::Chmod { mode, .. } => {
            write_vfs_doc_payload_into(folder, name, &[], &mut payload);
            (0, *mode, 0)
        }
        Vfs2Request::Truncate { size, .. } => {
            write_vfs_doc_payload_into(folder, name, &[], &mut payload);
            (*size, 0, 0)
        }
        Vfs2Request::Utimens {
            mtime_sec,
            mtime_nsec,
            ..
        } => {
            write_vfs_doc_payload_into(folder, name, &[], &mut payload);
            (*mtime_sec, *mtime_nsec, 0)
        }
        Vfs2Request::Symlink { target, .. } => {
            let path_len =
                write_vfs_doc_payload_into(folder, name, target.as_bytes(), &mut payload);
            (0, 0, path_len)
        }
        Vfs2Request::Fallocate {
            offset, len, mode, ..
        } => {
            let len_bytes = len.to_le_bytes();
            let path_len = write_vfs_doc_payload_into(folder, name, &len_bytes, &mut payload);
            (*offset, *mode, path_len)
        }
        Vfs2Request::Unlink { .. }
        | Vfs2Request::Rmdir { .. }
        | Vfs2Request::Fsync { .. }
        | Vfs2Request::StatFs { .. }
        | Vfs2Request::Rename { .. } => {
            write_vfs_doc_payload_into(folder, name, &[], &mut payload);
            (0, 0, 0)
        }
    };
    StorageVfsForward {
        vol,
        require_rw,
        op,
        arg0,
        arg1,
        aux0,
        aux1: base,
        payload,
        kind,
        after: None,
        touch,
    }
}

// Builds a request for two files on one volume from resolved path buffers.
fn two_paths_from_bufs(
    op: u16,
    vol: CompactVolName,
    old_base: u32,
    old_path: String,
    new_base: u32,
    new_path: String,
    arg1: u32,
) -> StorageVfsForward {
    let mut payload = Vec::with_capacity(old_path.len() + new_path.len());
    payload.extend_from_slice(old_path.as_bytes());
    let aux0 = payload.len() as u32;
    payload.extend_from_slice(new_path.as_bytes());
    StorageVfsForward {
        vol,
        require_rw: true,
        op,
        arg0: 0,
        arg1,
        aux0,
        aux1: vfs_pack_two_bases(old_base, new_base),
        payload,
        kind: StorageReplyKind::Changed,
        after: None,
        touch: Some(Touch::Moved {
            from: old_path,
            to: new_path,
        }),
    }
}

// Answers a request for a document that the guest can change while `GRANTS` is already locked.
// Returns `None` for any other path.
fn prepare_document_locked(
    session: &mut SessionLease,
    guest: Binding,
    req: &Vfs2Request,
    max_pay: usize,
) -> Option<VfsRpcDispatch> {
    if session.documents.is_empty() {
        return None;
    }
    let op = req.opcode();
    let refuse = |status| Some(VfsRpcDispatch::Immediate(VfsReply::error(op, status)));
    let first = grant_place(one_path(req));
    if first.is_none() && !matches!(req, Vfs2Request::Rename { .. }) {
        return None;
    }
    if let Vfs2Request::Stat {
        can_save: false, ..
    } = req
        && session
            .documents
            .iter()
            .any(|d| first.is_some_and(|(grant, _)| d.grant == grant))
    {
        session.old_bridge = true;
        for idx in (0..session.documents.len()).rev() {
            let grant = session.documents[idx].grant;
            session.stop_changes(grant);
        }
        crate::documents::tell_old_bridge(guest);
        return None;
    }
    let documents = &mut session.documents;
    let open_at = |place: Option<(u64, &str)>| {
        place.and_then(|(grant, _)| {
            documents
                .iter()
                .position(|d| d.grant == grant && !d.rules.is_stopped())
        })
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
    if let Some(answer) = wait_or_refuse(op, &open.vol, req.unsaved()) {
        return Some(answer);
    }
    let (grant, name) = first?;
    let reply = |arg1: u32, aux0: u32, payload: Vec<u8>| {
        Some(VfsRpcDispatch::Immediate(VfsReply {
            op,
            status: STATUS_OK,
            arg0: 0,
            arg1,
            aux0,
            aux1: 0,
            payload,
        }))
    };
    if let Vfs2Request::StatFs { .. } = req {
        return Some(VfsRpcDispatch::StorageService(one_doc_file_from_ref(
            DocTarget {
                vol: CompactVolName::from_str_inline(&open.vol),
                base: open.folder.len() as u32,
                folder: &open.folder,
                name: None,
                vol_rw: true,
                extra_create_flags: 0,
            },
            req,
            max_pay,
            None,
        )));
    }
    if name.is_empty() {
        return match req {
            Vfs2Request::Stat { .. } => reply(FLAG_IS_DIR | FLAG_WRITABLE, 0o040755, Vec::new()),
            Vfs2Request::ReadDir { cursor, .. } => {
                let names = open.rules.list();
                let mut packed = Vec::with_capacity(
                    max_pay.min(names.len().saturating_mul(40).saturating_add(16)),
                );
                let next = pack_readdir_names_page_into(names, *cursor, max_pay, &mut packed);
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
        Vfs2Request::Rename {
            new_path, flags, ..
        } => {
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
    // The program can read a document that is a link, as before. A change follows no link.
    let document = open.rules.real();
    let vol = CompactVolName::from_str_inline(&open.vol);
    let vol_rw = matches!(req, Vfs2Request::Stat { .. })
        .then(|| active_service_vol(&open.vol).is_some_and(|(_, rw)| rw))
        .unwrap_or(true);
    let shown_path = || {
        let mut shown = String::with_capacity(open.folder.len() + 1 + document.len());
        write_vfs_doc_path_into(&open.folder, document, &mut shown);
        shown
    };
    let doc_base = |real: &str| {
        let path_len = open.folder.len() + 1 + real.len();
        let only_reads = !req.is_mutating() && real == document;
        if only_reads {
            path_len as u32
        } else {
            open.folder.len() as u32
        }
    };
    let doc_touch = match op {
        OP_WRITE | OP_TRUNCATE | OP_FALLOCATE => Some(Touch::Changed(shown_path())),
        OP_FSYNC => Some(Touch::Saved(shown_path())),
        _ => None,
    };
    let mut forward = match plan.step {
        Step::Nothing => return reply(0, 0, Vec::new()),
        Step::Same(ref real) | Step::Remove(ref real) => one_doc_file_from_ref(
            DocTarget {
                vol,
                base: doc_base(real),
                folder: &open.folder,
                name: Some(real),
                vol_rw,
                extra_create_flags: 0,
            },
            req,
            max_pay,
            doc_touch,
        ),
        Step::Create(ref hidden) => one_doc_file_from_ref(
            DocTarget {
                vol,
                base: doc_base(hidden),
                folder: &open.folder,
                name: Some(hidden),
                vol_rw,
                extra_create_flags: O_EXCL,
            },
            req,
            max_pay,
            doc_touch,
        ),
        Step::Replace {
            ref hidden,
            keep_old,
        } => {
            let keep = if keep_old { REPLACE_KEEP_OLD } else { 0 };
            let mut payload = Vec::with_capacity(vfs_replace_payload_capacity(
                open.folder.len(),
                hidden.len(),
                document.len(),
            ));
            let aux0 =
                write_vfs_doc_replace_payload_into(&open.folder, hidden, document, &mut payload);
            StorageVfsForward {
                vol,
                require_rw: true,
                op: OP_REPLACE,
                arg0: 0,
                arg1: keep,
                aux0,
                aux1: vfs_pack_two_bases(doc_base(hidden), doc_base(document)),
                payload,
                kind: StorageReplyKind::Changed,
                after: None,
                touch: Some(Touch::Saved(shown_path())),
            }
        }
    };
    if plan.change != Change::None || req.is_mutating() {
        open.rules.began();
        forward.after = Some(AfterStep {
            guest,
            grant,
            change: plan.change,
        });
    }
    Some(VfsRpcDispatch::StorageService(forward))
}

/// Executes one decoded `VFS2` (or `VFS1`) request synchronously against `id`'s scoped lease.
pub fn handle_rpc_v2(id: Binding, req: Vfs2Request, max_payload: usize) -> VfsReply {
    match prepare_rpc_v2(id, req, max_payload).run_local() {
        DesktopDispatch::Reply(reply) => reply,
        DesktopDispatch::StorageService(fwd) => fwd.execute_sync(id),
        // The desktop core itself runs this guest, so it cannot wait here.
        DesktopDispatch::Later { op } => VfsReply::error(op, STATUS_EIO),
    }
}

fn ambient_root_entries() -> Vec<VfsDirEntry> {
    use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::vfs_ambient_root_capacity;
    let ext4_count = crate::ext4::volume_count();
    let ntfs_count = crate::ntfs::volume_count();
    let exfat_count = crate::exfat::volume_count();
    let iso_count = crate::iso9660::volume_count();
    let sticks = crate::sticks::open_volumes();
    let has_esp = crate::fat32::esp_count() > 0;
    let has_data = crate::fat32::data_count() > 0;
    let mut out = Vec::with_capacity(vfs_ambient_root_capacity(
        ext4_count,
        ntfs_count,
        exfat_count,
        iso_count,
        sticks.len(),
        has_esp,
        has_data,
    ));
    let mut name_buf = [0u8; 24];
    for (prefix, count) in [
        ("vol", ext4_count),
        ("ntfs", ntfs_count),
        ("exfat", exfat_count),
        ("iso", iso_count),
    ] {
        for idx in 0..count {
            let mounted = match prefix {
                "vol" => crate::ext4::has_volume(idx),
                "ntfs" => crate::ntfs::has_volume(idx),
                "exfat" => crate::exfat::has_volume(idx),
                _ => true,
            };
            if mounted && let Some(name) = format_vol_name_stack(prefix, idx, &mut name_buf) {
                out.push(VfsDirEntry {
                    name: String::from(name),
                    is_dir: true,
                    size: 0,
                });
            }
        }
    }
    // Include any additional multi-FS volumes (`btrfs*`, `xfs*`, `vfat*`, `f2fs*`) mounted by `storage-service`.
    for prefix in ["btrfs", "xfs", "vfat", "f2fs"] {
        for idx in 0..8usize {
            if let Some(name) = format_vol_name_stack(prefix, idx, &mut name_buf)
                && active_service_vol(name).is_some()
                && !out.iter().any(|e| e.name == name)
            {
                out.push(VfsDirEntry {
                    name: String::from(name),
                    is_dir: true,
                    size: 0,
                });
            }
        }
    }
    out.extend(sticks.into_iter().map(|name| VfsDirEntry {
        name,
        is_dir: true,
        size: 0,
    }));
    if has_esp {
        out.push(VfsDirEntry {
            name: String::from("esp0"),
            is_dir: true,
            size: 0,
        });
    }
    if has_data {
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
    use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
        vfs_scoped_root_extra_len, vfs_u64_dec_len,
    };
    match acc.target {
        ScopedVfsTarget::ScopedRoot => {
            let has_home = snap.dir_home.is_some();
            let has_grants = snap.allow_grants || !snap.grants.is_empty();
            let has_mounts = !snap.mounts.is_empty();
            let extra = vfs_scoped_root_extra_len(has_home, has_grants, has_mounts);
            let mut out = if snap.full_ro {
                let mut entries = ambient_root_entries();
                entries.reserve(extra);
                entries
            } else {
                Vec::with_capacity(extra)
            };
            if has_home {
                out.push(VfsDirEntry {
                    name: String::from("home"),
                    is_dir: true,
                    size: 0,
                });
            }
            if has_grants {
                out.push(VfsDirEntry {
                    name: String::from("grants"),
                    is_dir: true,
                    size: 0,
                });
            }
            if has_mounts {
                out.push(VfsDirEntry {
                    name: String::from("mounts"),
                    is_dir: true,
                    size: 0,
                });
            }
            Ok(out)
        }
        ScopedVfsTarget::GrantsRoot => {
            let mut out = Vec::with_capacity(snap.grants.len());
            for g in &snap.grants {
                let mut name = String::with_capacity(vfs_u64_dec_len(g.id));
                write_u64_string_into(g.id, &mut name);
                out.push(VfsDirEntry {
                    name,
                    is_dir: true,
                    size: 0,
                });
            }
            Ok(out)
        }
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
        ScopedVfsTarget::MountsRoot => {
            let mut out = Vec::with_capacity(snap.mounts.len());
            for m in &snap.mounts {
                out.push(VfsDirEntry {
                    name: m.alias.clone(),
                    is_dir: true,
                    size: 0,
                });
            }
            Ok(out)
        }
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

fn convert_dir_entries<T>(list: Vec<T>, mut f: impl FnMut(T) -> VfsDirEntry) -> Vec<VfsDirEntry> {
    let mut out = Vec::with_capacity(list.len());
    for entry in list {
        out.push(f(entry));
    }
    out
}

fn list_host_target(target: &HostVfsTarget) -> Result<Vec<VfsDirEntry>, i16> {
    match target {
        HostVfsTarget::VirtualRoot => Ok(ambient_root_entries()),
        HostVfsTarget::Ext4 { path, .. } => {
            let list = crate::ext4::list_dir(path).map_err(|_| STATUS_ENOENT)?;
            Ok(convert_dir_entries(list, |e| VfsDirEntry {
                name: e.name,
                is_dir: e.is_dir,
                size: e.size,
            }))
        }
        HostVfsTarget::Ntfs { path, .. } => {
            let list = crate::ntfs::list_dir(path).map_err(|_| STATUS_ENOENT)?;
            Ok(convert_dir_entries(list, |e| VfsDirEntry {
                name: e.name,
                is_dir: e.is_dir,
                size: e.size,
            }))
        }
        HostVfsTarget::Exfat { path, .. } => {
            let list = crate::exfat::list_dir(path).map_err(|_| STATUS_ENOENT)?;
            Ok(convert_dir_entries(list, |e| VfsDirEntry {
                name: e.name,
                is_dir: e.is_dir,
                size: e.size,
            }))
        }
        HostVfsTarget::Iso { path, .. } => {
            let list = crate::iso9660::list_dir(path).map_err(|_| STATUS_ENOENT)?;
            Ok(convert_dir_entries(list, |e| VfsDirEntry {
                name: e.name,
                is_dir: e.is_dir,
                size: e.size,
            }))
        }
        HostVfsTarget::Btrfs { .. }
        | HostVfsTarget::Xfs { .. }
        | HostVfsTarget::Vfat { .. }
        | HostVfsTarget::F2fs { .. } => Err(STATUS_ENOENT),
        // The stick is gone. A program can still have files or folders of it open.
        HostVfsTarget::Usb { .. } => Err(STATUS_EIO),
        HostVfsTarget::Esp { rel, .. } | HostVfsTarget::Data { rel, .. } => {
            let list = crate::fat32::list_dir(rel).map_err(|_| STATUS_ENOENT)?;
            let mut out = Vec::with_capacity(list.len());
            for (name, is_dir, size) in list {
                if !crate::wifi::is_restricted_secret_path(&name) {
                    out.push(VfsDirEntry {
                        name,
                        is_dir,
                        size: size as u64,
                    });
                }
            }
            Ok(out)
        }
        HostVfsTarget::Ram { is_root: true, .. } => {
            use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::vfs_ram_entry_name;
            let raw = crate::cranscript::ram_list();
            let mut out = Vec::with_capacity(raw.len());
            for (name, sz) in raw {
                out.push(VfsDirEntry {
                    name: String::from(vfs_ram_entry_name(&name)),
                    is_dir: false,
                    size: sz as u64,
                });
            }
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
        HostVfsTarget::Ntfs { path, .. } => crate::ntfs::stat_path(path).map_err(|_| STATUS_ENOENT),
        HostVfsTarget::Exfat { path, .. } => {
            crate::exfat::stat_path(path).map_err(|_| STATUS_ENOENT)
        }
        HostVfsTarget::Iso { path, .. } => {
            crate::iso9660::stat_path(path).map_err(|_| STATUS_ENOENT)
        }
        HostVfsTarget::Btrfs { .. }
        | HostVfsTarget::Xfs { .. }
        | HostVfsTarget::Vfat { .. }
        | HostVfsTarget::F2fs { .. } => Err(STATUS_ENOENT),
        // The stick is gone. A program can still have files or folders of it open.
        HostVfsTarget::Usb { .. } => Err(STATUS_EIO),
        HostVfsTarget::Esp { rel, .. } | HostVfsTarget::Data { rel, .. } => {
            if crate::wifi::is_restricted_secret_path(rel) {
                return Err(STATUS_EACCES);
            }
            crate::fat32::stat_path(rel)
                .map(|(is_dir, size)| (is_dir, size as u64))
                .map_err(|_| STATUS_ENOENT)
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
            let want_end = vfs_checked_read_end(offset, cap, 64 * 1024 * 1024).ok_or(STATUS_EIO)?;
            let mut raw =
                crate::fat32::read_file(rel, want_end.max(1)).map_err(|_| STATUS_ENOENT)?;
            let (start, end) = vfs_slice_bounds(raw.len(), offset, cap);
            if start == 0 {
                raw.truncate(end);
                Ok(raw)
            } else {
                raw.drain(..start);
                raw.truncate(end - start);
                Ok(raw)
            }
        }
        HostVfsTarget::Ram { path, .. } => {
            let txt = crate::cranscript::ram_read(path).ok_or(STATUS_ENOENT)?;
            let raw = txt.as_bytes();
            let (start, end) = vfs_slice_bounds(raw.len(), offset, cap);
            Ok(raw[start..end].to_vec())
        }
    }
}
