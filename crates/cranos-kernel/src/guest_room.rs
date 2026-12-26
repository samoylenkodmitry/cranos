//! The memory for the start of a guest. See [`cranos_runtime::guest_room`].

use alloc::string::String;

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_room::{Memory, Need, Reserves};
use cranos_runtime::surface::Binding;
use cranos_runtime::user_message::memory_is_missing;

use crate::cpu::now_nanos;
use crate::sync::SpinMutex;
use crate::{mem, prepare, vm_snapshot_host as copies};

/// Each processor can take this lock at any time, also with other locks. So the code that holds it takes
/// no other lock, and it asks for the free memory before.
static RESERVES: SpinMutex<Reserves> = SpinMutex::new(Reserves::new());

/// The reserve of a guest. It ends with the guest.
pub struct Lease {
    id: u64,
    /// The free memory that this guest needs. The reserves of the other guests are part of it.
    pub room: usize,
}

impl Drop for Lease {
    fn drop(&mut self) {
        RESERVES.lock().release(self.id);
    }
}

/// CranOS can prepare the stored Windows again, so its memory counts like a copy on the disk.
fn memory(own: &[&str]) -> Memory {
    let saved_copies = copies::spare_bytes(own) + crate::svm_uefi::stored::unused_bytes();
    Memory { free: mem::free_guest_ram_bytes() as u64, saved_copies }
}

/// The memory that no program needs, also not later.
pub fn free_bytes() -> u64 {
    let Memory { free, saved_copies } = memory(&[]);
    (free + saved_copies).saturating_sub(RESERVES.lock().held())
}

/// Takes the memory for a guest with this instance, or explains to a person why it does not start. A
/// refusal ends no program and changes nothing. `own` names the copies that the guest uses. With
/// `waits` a person wants the guest: work in the background gives its memory, and a copy of a closed
/// program gets the time for its way to the disk.
pub async fn claim(id: u64, need: Need, own: &[&str], waits: bool) -> Result<Lease, String> {
    let limit = now_nanos() + copies::SAVE_WAIT_NS;
    loop {
        let memory = memory(own);
        let (claimed, held) = {
            let mut reserves = RESERVES.lock();
            let held = reserves.held();
            (reserves.claim(id, need, memory), held)
        };
        let missing = match claimed {
            Ok(()) => {
                if waits {
                    crate::ended_programs::forget_refusal();
                }
                return Ok(Lease { id, room: (need.total() + held) as usize });
            }
            Err(missing) => missing,
        };
        let time_left = limit.saturating_sub(now_nanos());
        let comes = || prepare::gives_memory() || crate::svm_uefi::gives_memory() || copies::saves_within(time_left);
        if !waits || time_left == 0 || !comes() {
            crate::kprintln!("[guest-room] refused: {} MiB are missing, {} MiB are free", missing >> 20, mem::free_guest_ram_bytes() >> 20);
            return Err(memory_is_missing(missing));
        }
        cranos_runtime::checkpoint().await;
    }
}

/// Follows the memory of a running guest.
pub struct Watch {
    guest: Option<(Binding, SparseVmId)>,
    shown: bool,
}

impl Watch {
    pub fn of(window: Option<Binding>, memory: Option<SparseVmId>) -> Self {
        Self { guest: window.zip(memory), shown: false }
    }

    /// One look in each pass of the loop of the guest. Returns true once, at the first picture.
    pub fn look(&mut self) -> bool {
        let Some((id, memory)) = self.guest else { return false };
        let before = self.shown;
        if !self.shown && crate::live_window::has_shown(id, None) {
            self.shown = true;
            mem::guest_shows_picture(memory);
            started(id.instance);
        }
        if self.shown {
            let grown = mem::guest_frames(memory).grown_now_bytes() as u64;
            RESERVES.lock().set_grown(id.instance, grown);
        }
        self.shown != before
    }
}

/// The guest with this instance has the memory for its start.
pub fn started(id: u64) {
    RESERVES.lock().started(id);
}

/// Refuses a guest that no person waits for, or one more program in a running guest, under the same
/// rule. It holds no reserve.
pub fn check(need: Need) -> Result<(), String> {
    let memory = memory(&[]);
    let missing = RESERVES.lock().missing(need, memory);
    match missing {
        0 => Ok(()),
        missing => Err(memory_is_missing(missing)),
    }
}

/// The free memory for work that needs `bytes` and leaves the reserves of the guests alone.
pub fn with_reserves(bytes: usize) -> usize {
    bytes + RESERVES.lock().held() as usize
}

/// So many programs run in the shared guest with this instance.
pub fn set_programs(id: u64, programs: usize) {
    RESERVES.lock().set_programs(id, programs);
}
