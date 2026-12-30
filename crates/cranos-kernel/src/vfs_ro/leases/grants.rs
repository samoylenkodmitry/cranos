use alloc::{string::String, vec::Vec};

use cranos_runtime::stbridge_vfs_iommu_hotpath::write_vfs_grant_path_into;
use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::{
    DynamicGrant, HostVfsTarget, parse_host_path, sanitize_grant_display_name,
};

use super::queries::other_writer;
use super::session::GRANTS;

/// Initial live file/directory grant pre-registered when launching a container.
#[derive(Clone, Debug)]
pub struct PendingGrant {
    pub host_path: String,
    pub is_dir: bool,
    /// The number in its address. See `documents::number_of`.
    pub number: u64,
    /// The program can change this file. See `documents::access`.
    pub change: bool,
    /// The key of the program in which the person opens the file.
    pub program: String,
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

/// The person takes back the right to change this file. An open from Files gives it again. A change that
/// already runs ends first, and `open_files` tells until then that the guest can change the file.
pub fn stop_changes(guest: Binding, grant: u64) {
    if let Some(session) = GRANTS.lock().iter_mut().find(|s| s.id == guest) {
        session.stop_changes(grant);
    }
}

/// The person takes a file from the guests that `is_in` names. A guest that can change the file keeps it
/// until its end, so no save fails.
pub fn take_back(number: u64, is_in: impl Fn(Binding) -> bool) {
    let taken = |g: &DynamicGrant| g.id == number && !g.writable;
    let guests: Vec<Binding> = GRANTS
        .lock()
        .iter()
        .filter(|s| s.grants.iter().any(taken))
        .map(|s| s.id)
        .collect();
    for guest in guests.into_iter().filter(|guest| is_in(*guest)) {
        if let Some(session) = GRANTS.lock().iter_mut().find(|s| s.id == guest) {
            session.grants.retain(|g| !taken(g));
            session.cached_snapshot = None;
        }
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
        program,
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
            sess.allow_changes(grant, program);
        }
        return Ok(path);
    }
    // Two files never share one address.
    let mut gid = *number;
    while sess.grants.iter().any(|g| g.id == gid) {
        gid += 1;
    }
    let mut out = String::with_capacity(30 + display_name.len());
    write_vfs_grant_path_into(gid, &display_name, &mut out);
    sess.add(DynamicGrant {
        id: gid,
        display_name,
        target,
        is_dir,
        writable: false,
    });
    if change {
        sess.allow_changes(gid, program);
    }
    Ok(out)
}
