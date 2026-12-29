//! Writes the memory of closed programs into the store. The desktop core does it in short steps.
//!
//! Every index on the disk stays true, also when the power fails between two writes:
//! 1. The old entry of a program leaves the index. A free place that holds the unpacked copy needs no more.
//!    Without such a place all chunks are packed one time for their size, and the entries in the way leave
//!    too. The older copy of a started system leaves only when the store has no place for both. Flush.
//! 2. The packed chunks go to the free place. Flush. Then the header with their hashes. Flush.
//! 3. The new entry goes into the index. The older copy of a started system leaves it in the same step. Flush.
//!
//! A started system can hold the sign-in of a person, so its copy is encrypted, see [`cranos_runtime::sealed`].
//! On a computer with a password the copies of programs are encrypted too. The common Linux holds nothing of a
//! person and starts programs before the unlock, so it stays open. Each job takes a new key at its start and
//! encrypts each chunk once.
//!
//! No index names the new chunks before step 3. A failure ends the job, and the copy in the RAM stays.
//! A cancelled job can leave commands in the drive. An old write never lands on a newer copy or on the zeros
//! of a wipe:
//! - The first queue ends its old command before the next one. Each job changes the index there before its
//!   chunks go to the second queue.
//! - The second queue takes no write before the end of a write without a user. [`Output::write`] waits for
//!   it too.

#[path = "save/head.rs"]
mod head;
#[path = "save/output.rs"]
mod output;
#[path = "save/queue.rs"]
mod queue;
#[path = "save/room.rs"]
mod room;
#[path = "save/writer.rs"]
mod writer;

pub(super) use output::{FLUSH_BYTES, Output, PIECE};
#[allow(unused_imports)] // Used by `cranos-kernel`, not `tests/vm_snapshot_store.rs`.
pub use queue::cancel_prepared;
pub use queue::{
    Copy, System, abandon, busy, cancel, holds, is_saved, start, start_system, step, time_left_ns,
};
pub(super) use queue::{cancel_all, remove_later};
