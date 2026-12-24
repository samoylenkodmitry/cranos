//! The start data of the guests that start from a stored container.
//! See [`cranos_runtime::start_items`].

use alloc::{string::String, vec::Vec};

use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::start_items::{PAGE_TAKES_ITEMS, StartItems};
use cranos_runtime::surface::Binding;

use crate::sync::SpinMutex;
use crate::vm_snapshot_host::LiveVmSnapshot;

static GUESTS: SpinMutex<Vec<(Binding, StartItems)>> = SpinMutex::new(Vec::new());

/// The items of one guest. They end with the guest.
pub struct Lease(Binding);

impl Lease {
    pub fn open(id: Binding, items: StartItems) -> Self {
        GUESTS.lock().push((id, items));
        Self(id)
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        GUESTS.lock().retain(|(id, _)| *id != self.0);
    }
}

/// Returns the name and the length of the first item of a guest.
pub fn first(id: Binding) -> Option<(String, u32)> {
    let guests = GUESTS.lock();
    let (_, items) = guests.iter().find(|(guest, _)| *guest == id)?;
    items.first().map(|(name, len)| (String::from(name), len))
}

/// Returns a part of the first item of a guest. Returns `None` for a guest without start items.
pub fn read(id: Binding, offset: usize, max: usize) -> Option<Vec<u8>> {
    let mut guests = GUESTS.lock();
    let (_, items) = guests.iter_mut().find(|(guest, _)| *guest == id)?;
    items.read(offset, max)
}

/// Returns true when the wake helper of a stored container takes start items. An image with its own
/// older helper does not.
pub fn fit(snap: &LiveVmSnapshot) -> bool {
    const FLAGS: usize = 12;
    let Some(platform) = snap.manifest.platform.as_ref() else { return false };
    let place = GuestRamLayout::new(snap.guest_ram_bytes).gpa_to_offset(platform.cookie_gpa + FLAGS as u64, 4);
    let Some(place) = place.filter(|_| platform.cookie_gpa != 0) else { return false };
    let frame = snap.chunk_frames.iter().find(|(chunk, _)| *chunk == place >> 21);
    // The page of the guest is aligned, so its flags lie in one frame.
    let Some((_, frame)) = frame else { return false };
    let flags = unsafe { ((*frame as usize + (place & 0x1F_FFFF)) as *const u32).read() };
    flags & PAGE_TAKES_ITEMS != 0
}
