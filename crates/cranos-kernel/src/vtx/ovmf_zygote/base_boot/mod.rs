mod memory;
mod persist;
mod run;
mod setup;
mod types;

pub(in crate::vtx) use run::boot_and_persist_ovmf_zygote;
pub(in crate::vtx) use types::ZygoteBaseBootResult;
