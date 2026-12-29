use alloc::string::String;

use cranos_runtime::kernel_boot_s3_search_hotpath::{
    format_prefixed_str, write_group_container_key_into, write_service_home_path_into,
};
use cranos_runtime::linux_app::Entry;

use crate::{live_window, tools};

use super::state::FRESH;

/// Starts a program that does not run without its kept memory. Returns the answer of
/// [`tools::start_guest`].
pub fn start_fresh(app: usize) -> String {
    if let Some(entry) = live_window::catalog().get(app) {
        let name = memory_name(entry);
        crate::prepare::start_fresh(entry);
        delete_memory(&name);
    }
    tools::start_guest(Some(app), false)
}

/// The name of the kept memory of a program. Programs with one home have one guest and one name.
pub fn memory_name(entry: &Entry) -> String {
    if crate::app_registry::shares_home(entry)
        && let Some(host) = entry.group_host()
    {
        return own_name(&host);
    }
    own_name(entry)
}

/// The name of the prepared memory for the next Temporary start.
pub fn temporary_name(entry: &Entry) -> String {
    cranos_runtime::vm_snapshot::temporary_slot(&cranos_runtime::system_config::container_key(
        entry,
    ))
}

/// All names that a copy of this program can have: alone, with the other programs of its home and for a Temporary
/// start. The profiles and the catalog do not change at the same moment.
pub fn memory_names(entry: &Entry) -> impl Iterator<Item = String> + use<> {
    let host = entry.group_host().filter(|host| host.home_dir.is_some());
    let temporary = entry.has_persistent_home().then(|| temporary_name(entry));
    [
        Some(own_name(entry)),
        host.map(|host| own_name(&host)),
        temporary,
    ]
    .into_iter()
    .flatten()
}

/// The name of one program, also when it shares its guest with others.
pub fn own_name(entry: &Entry) -> String {
    use cranos_runtime::{
        system_config::container_key, vfs_bridge::parse_host_path, vm_snapshot::app_slot,
    };
    let home = entry
        .home_dir
        .as_deref()
        .and_then(|path| parse_host_path(path).ok());
    let home = home
        .and_then(|path| path.service_path())
        .map(|(volume, path)| {
            let mut s = String::with_capacity(1 + volume.len() + path.len());
            write_service_home_path_into(&mut s, &volume, &path);
            s
        });
    let group = entry
        .share_group
        .as_deref()
        .filter(|_| entry.program() == "zygote");
    let key = match group {
        None => container_key(entry),
        Some(group) => {
            let base = container_key(entry);
            let mut s = String::with_capacity(base.len() + 1 + group.len());
            write_group_container_key_into(&mut s, &base, group);
            s
        }
    };
    app_slot(&key, home.as_deref())
}

fn forget_memory(name: &str) {
    crate::prepare::look_again();
    // A program without a home starts from its prepared copy again.
    if crate::vm_snapshot_host::is_prepared(name) {
        return;
    }
    delete_memory(name);
}

pub fn delete_memory(name: &str) {
    let snap = format_prefixed_str("app:", name);
    let _ = crate::vm_snapshot_host::delete_snapshot(&snap);
    let _ = crate::vm_snapshot_store::delete_slot(name);
}

/// Deletes the kept memory of a program at its end when the person has quit it.
pub struct KeptMemory {
    surface: u64,
    name: String,
}

impl KeptMemory {
    pub fn new(surface: u64, name: &str) -> Self {
        Self {
            surface,
            name: name.into(),
        }
    }
}

impl Drop for KeptMemory {
    fn drop(&mut self) {
        let mut fresh = FRESH.lock();
        let count = fresh.len();
        fresh.retain(|id| *id != self.surface);
        if fresh.len() == count {
            return;
        }
        drop(fresh);
        forget_memory(&self.name);
    }
}
