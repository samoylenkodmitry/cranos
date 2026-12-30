use alloc::{string::String, vec::Vec};

use cranos_runtime::stbridge_vfs_iommu_hotpath::write_vfs_service_path_into;
use cranos_runtime::storage_vfs_hotpath::{
    parse_canonical_service_vol_tail, service_tail_holds, target_vol_and_tail,
};
use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::{HostVfsTarget, MountMode, parse_host_path};

use super::session::{GRANTS, SessionLease};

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

pub(super) fn other_writer(sessions: &[SessionLease], id: Binding, target: &HostVfsTarget) -> bool {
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

/// Returns `true` when `id` currently holds an active VFS [`Lease`](super::Lease).
pub fn is_authorized(id: Binding) -> bool {
    GRANTS.lock().iter().any(|s| s.id == id)
}

/// Returns `true` when this guest keeps its home in a folder. A temporary session gets no file of an
/// earlier one.
pub fn keeps_home(id: Binding) -> bool {
    GRANTS
        .lock()
        .iter()
        .any(|s| s.id == id && s.dir_home.is_some())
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

pub(in super::super) fn is_only_writer(sessions: &[SessionLease], id: Binding) -> bool {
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
