//! Unified CranOS audio stream mixer poll.
//!
//! Producers (native apps and container guests via `vmmcall 0xC4A0_0011`) only enqueue 48 kHz
//! stereo S16LE samples. One render feeds the local Intel HDA speakers and the CranVR headset.
//! The desktop core starts, stops and restores the device. Each guest packet also moves the
//! clock and refills the DMA buffer, because a long task can block the desktop core. An idle core
//! does the same for native programs while sound plays.

mod engine;
mod guest;
mod poll;
mod sources;
mod status;

pub(super) use engine::RUNNING;
pub use guest::{Guest, packet};
pub use poll::{needs_spare_core, spare_core_looks};
pub(super) use poll::{poll, poll_headset_only};
pub(crate) use sources::{
    CHIME_SOURCE_ID, VR_GAME_SOURCE_ID, release_vr_audio, set_container_gain, set_source_gain,
    submit_vr_audio,
};
pub(super) use sources::{release, submit, submit_chime};
pub(super) use status::with_player_and_device;
pub use status::{Status, gaps, spare_core, status};
