//! Packs memory for the store and encrypts it when it has a key. Free processors do it, see
//! [`crate::spare_work`].

mod chunks;
mod memory;
mod packed;
mod worker;

pub(super) use chunks::Chunks;
#[allow(unused_imports)] // Used by `cranos-kernel`, not `tests/vm_snapshot_store.rs`.
pub use memory::Bytes;
pub use memory::Memory;
pub(super) use packed::Packed;
