//! The stored guest on the disk, so that a Windows program does not wait for a start of Windows after a cold
//! power-on. The copy is encrypted, see [`crate::store_key`]. The chunks have the RAM of the guest first, then
//! its picture and then the changed pages of its disks.
//!
//! Only a quiet copy goes to the disk. An early one would repeat the work after a start of Windows in each
//! container, on every day.
//!
//! The pages that the containers change at their start lie in a small copy of their own. They come from the
//! containers, so CranOS knows them later than the stored guest.

mod layout;
mod load;
mod save;

pub(in crate::svm_uefi) use load::load;
pub(super) use save::{cancel, delete, has_pages, is_saved, is_saving, state};
pub(in crate::svm_uefi) use save::{save, save_again, save_pages, waits_for_key};
