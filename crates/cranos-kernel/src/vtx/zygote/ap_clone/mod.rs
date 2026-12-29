mod ept;
mod exits;
mod run;
mod verify;

pub(in crate::vtx) use ept::{Phase20CloneOutcome, build_sparse_linux_cow_ept};
pub(in crate::vtx) use run::run_phase20_clone_on_ap;
