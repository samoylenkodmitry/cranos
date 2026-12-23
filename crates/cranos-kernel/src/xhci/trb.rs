use core::sync::atomic::{Ordering, fence};

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct Trb {
    pub(super) param: u64,
    pub(super) status: u32,
    pub(super) control: u32,
}

impl Trb {
    /// The controller publishes an event with the cycle bit in the last word.
    /// An earlier read of the address can pair an old pointer with a new completion.
    #[inline]
    pub(super) fn read_event(cycle: bool, mut read: impl FnMut(usize) -> u32) -> Option<Self> {
        let control = read(3);
        if control & 1 != u32::from(cycle) {
            return None;
        }
        fence(Ordering::Acquire);
        let param = u64::from(read(0)) | (u64::from(read(1)) << 32);
        let status = read(2);
        Some(Self {
            param,
            status,
            control,
        })
    }
}
