use alloc::{string::String, sync::Arc, vec::Vec};

use cranos_runtime::document::Document;
use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    write_vfs_grant_path_into, write_vfs_service_path_into,
};
use cranos_runtime::storage_vfs_hotpath::{
    parse_canonical_service_vol_tail, service_tail_holds, target_vol_and_tail,
};
use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::{
    ContainerMount, DynamicGrant, HostVfsTarget, MAX_DYNAMIC_GRANTS, MountMode, parse_host_path,
    sanitize_grant_display_name,
};

use crate::sync::SpinMutex;

const MAX_VFS_LEASES: usize = 32;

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

pub(super) struct SessionLease {
    pub(super) id: Binding,
    pub(super) full_ro: bool,
    pub(super) allow_grants: bool,
    pub(super) dir_home: Option<HostVfsTarget>,
    pub(super) mounts: Vec<ContainerMount>,
    pub(super) grants: Vec<DynamicGrant>,
    pub(super) documents: Vec<OpenDocument>,
    pub(super) old_bridge: bool,
    pub(super) cached_snapshot: Option<Arc<SessionSnapshot>>,
}

pub(super) struct OpenDocument {
    pub(super) grant: u64,
    pub(super) vol: String,
    pub(super) folder: String,
    pub(super) rules: Document,
}

impl OpenDocument {
    pub(super) fn forget(mut self) {
        let hidden = self.rules.end();
        crate::documents::remove(&self.vol, &self.folder, hidden);
    }

    pub(super) fn clean(&mut self) {
        if crate::documents::has_room() {
            crate::documents::remove(&self.vol, &self.folder, self.rules.take_waste());
        }
    }
}

impl SessionLease {
    pub(super) fn snapshot_arc(&mut self) -> Arc<SessionSnapshot> {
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

    pub(super) fn allow_changes(&mut self, grant: u64) {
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

    pub(super) fn stop_changes(&mut self, grant: u64) {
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

pub(super) static GRANTS: SpinMutex<Vec<SessionLease>> = SpinMutex::new(Vec::new());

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

pub(super) fn is_only_writer(sessions: &[SessionLease], id: Binding) -> bool {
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

pub(super) struct SessionSnapshot {
    pub(super) full_ro: bool,
    pub(super) allow_grants: bool,
    pub(super) dir_home: Option<HostVfsTarget>,
    pub(super) mounts: Vec<ContainerMount>,
    pub(super) grants: Vec<DynamicGrant>,
}
