//! Closes the copies from the time before the password of the computer (#415 point 110).
//!
//! Such a copy lies open, or its main key lay open for some time. CranOS does this work when no program starts and
//! no other copy is on its way:
//! 1. The copy goes to a free place with a new key, one chunk after the other. Flush.
//! 2. The entry in the index changes to the new place. Flush. A power cut before that leaves the old copy, a
//!    later one the new copy.
//! 3. After the last copy the index gets a mark for the present main key. This starts a wipe of all free blocks, see
//!    [`super::wipe`]. They can have the old copies.
//!
//! A copy without a free place stays where it is, and CranOS tries it again after the next change of the store. A
//! save ends this work. It begins again with the first old copy, and each try takes a new key.

mod driver;
mod move_copy;
mod scan;
mod state;

pub(super) use driver::step;
pub(super) use state::{look_again, mark, stop};
pub use state::{open_copies, progress};
