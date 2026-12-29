//! The stored guest. CranOS stops a started Windows between two instructions and keeps its memory, its processor,
//! its devices and its changed disk blocks. Each new container goes on from this copy.
//!
//! A container reads the memory and the disk blocks of the copy. A write makes a private piece first,
//! so the copy never changes and two containers never see each other. No firmware and no Windows
//! starts for a container. A reset inside a container starts the firmware on the disk of the container.
//!
//! The copy fits only the disk from which it came, because the memory of the guest holds parts of its
//! file system. [`find`] compares the [`cranos_runtime::win_snapshot::WinSourceFingerprint`] before each start.
//!
//! The copy lies in RAM. It can hold the logins of a person, so it goes to a disk only encrypted, see [`disk`].

mod capture;
pub(super) mod disk;
mod fingerprint;
mod memory;
mod restore;
mod state;

use super::api::{GuestNetwork, UefiVmLaunchConfig};
use cranos_runtime::page_copies::{PageSet, StartPages};

pub(super) use capture::{Stopped, keep};
pub(super) use fingerprint::{find, source_of};
use state::STORED;
pub(super) use state::{StoredGuest, current, is_current, processors};
pub use state::{
    forget, forget_saved, forget_unused, is_quiet, is_there, status_json, unused_bytes,
};
