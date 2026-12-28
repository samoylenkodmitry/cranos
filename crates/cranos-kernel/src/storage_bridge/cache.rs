//! The memory that the storage services can give back, see [`cranos_runtime::storage_cache`].

use super::*;
use cranos_runtime::storage_cache::{NOTHING_TO_GIVE, SHORT};
use cranos_runtime::vfs_bridge::OP_GIVE_CACHE;

impl Service {
    fn held_bytes(&self) -> usize {
        crate::mem::guest_frames(SparseVmId(self.ram.load(Ordering::Acquire))).now * FRAME_2M
    }

    // A service of an earlier version gives its cache back only after a minute without work. A service without memory
    // cannot answer.
    fn takes_request(&self) -> bool {
        self.is_ready()
            && self.gives_cache.load(Ordering::Acquire)
            && self.clock.stands_ns(0).is_none()
    }

    /// No memory is left for the service. `pause` holds its processors. Returns the state before.
    pub(crate) fn stands_still(&self, pause: &AtomicBool) -> bool {
        let _turn = self.pause_turn.lock();
        self.clock.stop(crate::cpu::now_nanos());
        pause.swap(true, Ordering::SeqCst)
    }

    /// Ends the pause and starts the clock of the time limits. Returns the state before.
    pub(crate) fn goes_on(&self, pause: &AtomicBool) -> bool {
        let _turn = self.pause_turn.lock();
        self.clock.go_on(crate::cpu::now_nanos());
        pause.swap(false, Ordering::SeqCst)
    }

    /// True during a pause and until the desktop has told its end.
    pub(super) fn tells_memory_wait(&self) -> bool {
        self.clock.stands_ns(0).is_some() || self.told_wait.load(Ordering::Relaxed) != 0
    }

    /// The desktop tells a long pause of the service. The programs that wait for a file cannot do it.
    pub(crate) fn tell_memory_wait(&self) {
        const LOG_NS: u64 = 100_000_000;
        const PERSON_NS: u64 = 3_000_000_000;
        let free_mib = || crate::mem::free_guest_ram_bytes() >> 20;
        let told = self.told_wait.load(Ordering::Relaxed);
        match self.clock.stands_ns(crate::cpu::now_nanos()) {
            None if told == 0 => {}
            None => {
                crate::kprintln!("[storage] the service has memory and goes on, {} MiB are free", free_mib());
                self.told_wait.store(0, Ordering::Relaxed);
            }
            Some(ns) if told == 0 && ns >= LOG_NS => {
                crate::kprintln!("[storage] the service stands still: {} MiB are free", free_mib());
                self.told_wait.store(1, Ordering::Relaxed);
            }
            Some(ns) if told == 1 && ns >= PERSON_NS => {
                crate::zygote_bridge::set_notice(String::from(user_message::FILES_WAIT_FOR_MEMORY));
                self.told_wait.store(2, Ordering::Relaxed);
            }
            Some(_) => {}
        }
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
