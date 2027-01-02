use alloc::vec::Vec;

use cranos_runtime::audio::{
    gaps::{Causes, Gap, KEPT},
    mixer::ActiveSource,
    player::Player,
    spare_core::Counts,
};

use super::super::{DEVICE, HdaController};
use super::engine::{PLAYER, SPARE};

pub struct Status {
    pub sources: Vec<ActiveSource>,
    pub active_sources: usize,
    pub underruns: u64,
    pub causes: Causes,
    pub dropped_frames: u64,
    pub frames_mixed: u64,
    pub silence_frames_after_exit: u64,
    pub exit_flushes: u64,
    pub post_exit_silent: bool,
    pub start_ahead: Option<i64>,
    pub peak: u16,
}

pub fn status() -> Status {
    let player = PLAYER.lock();
    let sources = player.mixer.active_sources();
    let active_sources = sources.len();
    Status {
        sources,
        active_sources,
        underruns: player.mixer.underruns,
        causes: player.mixer.causes,
        dropped_frames: player.mixer.dropped_frames,
        frames_mixed: player.mixer.frames_mixed,
        silence_frames_after_exit: player.silence_frames_after_exit,
        exit_flushes: player.exit_flushes,
        post_exit_silent: player.post_exit_silent,
        start_ahead: player.start_ahead,
        peak: player.peak,
    }
}

pub(in crate::hda) fn with_player_and_device<T>(
    f: impl FnOnce(&mut Player, &mut HdaController) -> T,
) -> Option<T> {
    let mut player = PLAYER.lock();
    let mut device = DEVICE.lock();
    let c = device.as_mut()?;
    Some(f(&mut player, c))
}

/// The last gaps. The oldest one comes first.
pub fn gaps() -> Vec<Gap> {
    let mut gaps = Vec::with_capacity(KEPT);
    gaps.extend(PLAYER.lock().mixer.gaps.iter());
    gaps
}

pub fn spare_core() -> Counts {
    SPARE.counts()
}
