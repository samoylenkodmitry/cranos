//! A `virtio-blk` device. It takes one request at a time in the order of the queue.
//!
//! A request to a disk of the desktop core runs there. The guest CPU returns to the guest
//! meanwhile. The device touches the memory of the guest only in [`BlkDevice::pump`].

mod advance;
mod backing;
mod device;
mod guest_io;
mod pump;

pub use backing::BlkBacking;
pub(super) use device::{BlkDevice, Counters};
