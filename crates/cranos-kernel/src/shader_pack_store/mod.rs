//! Kernel host wrapper for [`cranos_runtime::shader_pack_store`]: ESP FAT32 two-bank
//! persistence (`CRANSHD0.DAT` / `CRANSHD1.DAT`), boot recovery, and HTTP diagnostics.

mod self_check;
mod store;
mod verify;

pub use store::{restore, status_json};
pub use verify::verify_self_check_json;
