use alloc::{string::String, sync::Arc, vec::Vec};

use cranos_runtime::document::{Document, grant_place};
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::write_vfs_doc_path_into;
use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::{ContainerMount, DynamicGrant, HostVfsTarget, MAX_DYNAMIC_GRANTS};

use crate::sync::SpinMutex;

pub(in super::super) static GRANTS: SpinMutex<Vec<SessionLease>> = SpinMutex::new(Vec::new());

pub(in super::super) struct SessionLease {
    pub(in super::super) id: Binding,
    pub(in super::super) full_ro: bool,
    pub(in super::super) allow_grants: bool,
    pub(in super::super) dir_home: Option<HostVfsTarget>,
    pub(in super::super) mounts: Vec<ContainerMount>,
    pub(in super::super) grants: Vec<DynamicGrant>,
    pub(in super::super) documents: Vec<OpenDocument>,
    pub(in super::super) old_bridge: bool,
    pub(in super::super) cached_snapshot: Option<Arc<SessionSnapshot>>,
}

pub(in super::super) struct OpenDocument {
    pub(in super::super) grant: u64,
    pub(in super::super) vol: String,
    pub(in super::super) folder: String,
    pub(in super::super) rules: Document,
    /// The programs of this guest in which the person opened the document.
    pub(in super::super) programs: Vec<String>,
}

impl OpenDocument {
    pub(in super::super) fn forget(mut self) {
        let hidden = self.rules.end();
        crate::documents::remove(&self.vol, &self.folder, hidden);
    }

    /// The path of the document on the host.
    pub(in super::super) fn path(&self) -> String {
        let real = self.rules.real();
        let mut path = String::with_capacity(self.folder.len() + 1 + real.len());
        write_vfs_doc_path_into(&self.folder, real, &mut path);
        path
    }

    pub(in super::super) fn clean(&mut self) {
        if crate::documents::has_room() {
            crate::documents::remove(&self.vol, &self.folder, self.rules.take_waste());
        }
    }
}

impl SessionLease {
    pub(in super::super) fn snapshot_arc(&mut self) -> Arc<SessionSnapshot> {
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

    pub(super) fn allow_changes(&mut self, grant: u64, program: &str) {
        if self.old_bridge {
            return;
        }
        let Some(g) = self.grants.iter_mut().find(|g| g.id == grant && !g.is_dir) else {
            return;
        };
        if let Some(open) = self.documents.iter_mut().find(|d| d.grant == grant) {
            g.writable = true;
            self.cached_snapshot = None;
            if open.programs.iter().all(|known| known != program) {
                open.programs.push(String::from(program));
            }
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
            programs: Vec::from([String::from(program)]),
        });
    }

    // The oldest file that the program cannot change leaves a full list.
    pub(in super::super) fn add(&mut self, grant: DynamicGrant) {
        if self.grants.len() >= MAX_DYNAMIC_GRANTS {
            let at = self.grants.iter().position(|g| !g.writable).unwrap_or(0);
            self.stop_changes(self.grants[at].id);
            self.grants.remove(at);
        }
        self.grants.push(grant);
        self.cached_snapshot = None;
    }

    // The guest has no such file now, and it could have it from an earlier session. A temporary
    // session gets no file of an earlier one.
    pub(in super::super) fn can_get_back(&self, guest_path: &str) -> bool {
        self.dir_home.is_some()
            && self.allow_grants
            && grant_place(guest_path)
                .is_some_and(|(number, _)| self.grants.iter().all(|g| g.id != number))
    }

    pub(in super::super) fn stop_changes(&mut self, grant: u64) {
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

    pub(super) fn changes(&self, grant: u64) -> bool {
        self.documents.iter().any(|d| d.grant == grant)
    }
}

pub(in super::super) struct SessionSnapshot {
    pub(in super::super) full_ro: bool,
    pub(in super::super) allow_grants: bool,
    pub(in super::super) dir_home: Option<HostVfsTarget>,
    pub(in super::super) mounts: Vec<ContainerMount>,
    pub(in super::super) grants: Vec<DynamicGrant>,
}
