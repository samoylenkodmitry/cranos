//! USB sticks and disks. [`cranos_runtime::usb_storage`] knows the requests. This module carries
//! them out on the rings of a controller.
//!
//! The work on a stick is one future. It leaves an order for the controller, and a later turn of the
//! desktop core brings the answer. So a slow or broken stick does not stop the desktop.

mod controller;
mod host;
mod io;
mod stick;

pub use host::Reply;
pub use io::{
    attached_count, disk_count, disk_info, is_opening, keeps_awake, numbers, read, read_bytes,
    read_bytes_phys,
};
pub(super) use stick::{FoundMsc, Memory, Place, Stick};
