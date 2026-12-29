mod diagnostics;
mod displays;
mod network;
mod sound;
mod wifi;

pub(super) use diagnostics::{diagnostics_page, snapshot_store_row};
pub(super) use displays::displays_page;
pub(super) use network::network_page;
pub(super) use sound::sound_page;
