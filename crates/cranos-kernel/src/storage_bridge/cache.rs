//! The memory that the storage services can give back, see [`cranos_runtime::storage_cache`].

use super::*;
use cranos_runtime::storage_cache::{NOTHING_TO_GIVE, SHORT};
use cranos_runtime::vfs_bridge::OP_GIVE_CACHE;

impl Service {
    fn held_bytes(&self) -> usize {
        crate::mem::guest_frames(SparseVmId(self.ram.load(Ordering::Acquire))).now * FRAME_2M
    }

    // A service of an earlier version gives its cache back only after a minute without work.
    fn takes_request(&self) -> bool {
        self.is_ready() && self.gives_cache.load(Ordering::Acquire)
    }

    fn ask_for_cache(&self, now_ns: u64, needed: bool) -> bool {
        let held = self.held_bytes();
        if !self.takes_request() || !self.cache.lock().ask(now_ns, held, needed) {
            return false;
        }
        crate::kprintln!(
            "[storage] CranOS asks a storage service with {} MiB for its file cache, {} MiB are free",
            held >> 20,
            crate::mem::free_guest_ram_bytes() >> 20
        );
        let request = VfsMessage {
            status: STATUS_OK,
            arg0: 0,
            arg1: 0,
            aux0: 0,
            aux1: 0,
            payload: Vec::new(),
        };
        leave_message(self.generation(), OP_GIVE_CACHE, request);
        true
    }
}

/// The memory of all storage guests. It grows with the files that they keep in their cache.
pub fn guest_ram_bytes() -> usize {
    SERVICES.iter().map(Service::held_bytes).sum()
}

fn ask_all(needed: bool) -> bool {
    let now_ns = crate::cpu::now_nanos();
    SERVICES.iter().fold(false, |asked, service| {
        service.ask_for_cache(now_ns, needed) || asked
    })
}

/// Somebody needs memory. The services give their file cache back some seconds later. Only the desktop calls this.
/// Returns true when a request leaves now. The last one can be too young for the next one.
pub fn ask_for_cache() -> bool {
    ask_all(true)
}

/// Returns true when a service can take a request now or after the last one.
pub fn has_cache() -> bool {
    SERVICES
        .iter()
        .any(|service| service.takes_request() && service.held_bytes() >= NOTHING_TO_GIVE)
}

/// Asks before a program has to wait.
pub fn ask_when_short() {
    if crate::mem::free_guest_ram_bytes() < SHORT {
        ask_all(false);
    }
}

/// The time in which more memory of the file cache can come. None: nobody asked, or all of it is there.
pub fn cache_comes_ns() -> Option<u64> {
    let now_ns = crate::cpu::now_nanos();
    SERVICES
        .iter()
        .filter_map(|service| service.cache.lock().comes_ns(now_ns, service.held_bytes()))
        .max()
}
