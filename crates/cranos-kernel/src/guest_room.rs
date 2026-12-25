//! The memory for the start of a guest. See [`cranos_runtime::guest_room`].

use alloc::string::String;

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_room::{Memory, Need, Reserves};
use cranos_runtime::surface::Binding;
use cranos_runtime::user_message::memory_is_missing;

use crate::cpu::now_nanos;
use crate::sync::SpinMutex;
use crate::{mem, prepare, vm_snapshot_host as copies};

static RESERVES: SpinMutex<Reserves> = SpinMutex::new(Reserves::new());

/// The reserve of a guest. It ends with the guest.
pub struct Lease {
    id: u64,
    /// The free memory that this start needs. The reserves of the other guests are part of it.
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

/// Takes the memory for a guest with this instance, or explains to a person why it does not start. A
/// refusal ends no program and changes nothing. `own` names the copies that the guest uses. With
/// `waits` a person wants the guest: work in the background gives its memory, and a copy of a closed
/// program gets the time for its way to the disk.
pub async fn claim(id: u64, need: Need, own: &[&str], waits: bool) -> Result<Lease, String> {
    let limit = now_nanos() + copies::SAVE_WAIT_NS;
    loop {
        let missing = {
            let mut reserves = RESERVES.lock();
            let room = (need.start + reserves.held()) as usize;
            match reserves.claim(id, need, memory(own)) {
                Ok(()) => {
                    if waits {
                        crate::ended_programs::forget_refusal();
                    }
                    return Ok(Lease { id, room });
                }
                Err(missing) => missing,
            }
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

/// Waits for the first picture of a guest. The guest then has the memory for its start.
pub struct FirstPicture(Option<(Binding, SparseVmId)>);

impl FirstPicture {
    pub fn of(window: Option<Binding>, memory: Option<SparseVmId>) -> Self {
        Self(window.zip(memory))
    }

    pub fn look(&mut self) {
        if let Some((id, memory)) = self.0.take_if(|(id, _)| crate::live_window::has_shown(*id, None)) {
            mem::guest_shows_picture(memory);
            started(id.instance);
        }
    }
}

/// The guest with this instance has the memory for its start.
pub fn started(id: u64) {
    RESERVES.lock().started(id);
}

/// Refuses a guest that no person waits for, or one more program in a running guest, under the same
/// rule. It holds no reserve.
pub fn check(start: u64) -> Result<(), String> {
    match RESERVES.lock().missing(start, memory(&[])) {
        0 => Ok(()),
        missing => Err(memory_is_missing(missing)),
    }
}

/// So many programs run in the shared guest with this instance.
pub fn set_programs(id: u64, programs: usize) {
    RESERVES.lock().set_programs(id, programs);
}
