//! Networking on the BSP. A lease owns both the return path and its pending
//! packets. Closing the window drops the lease even in the middle of a transfer.

mod dataplane;
mod lease;
mod slots;

pub(super) use dataplane::incoming;
pub use dataplane::{has_asked, next_look_ns, readable, transfer};
pub use lease::{Lease, can_open, has_web, status};
pub use slots::has_bound_slots;
