use alloc::{string::String, vec::Vec};

use cranos_runtime::stbridge_vfs_iommu_hotpath::write_vfs_grant_path_into;
use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::{
    ContainerMount, DynamicGrant, HostVfsTarget, parse_host_path, sanitize_grant_display_name,
};

use super::grants::PendingGrant;
use super::queries::other_writer;
use super::session::{GRANTS, OpenDocument, SessionLease};

const MAX_VFS_LEASES: usize = 32;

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
        let mut program = String::new();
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
            program = pending.program;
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
            session.allow_changes(session.grants[0].id, &program);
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
