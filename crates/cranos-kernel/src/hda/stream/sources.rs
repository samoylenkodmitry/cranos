use core::sync::atomic::Ordering;

use cranos_runtime::{
    audio::{
        FRAME_BYTES,
        mixer::{CHUNK_FRAMES, Source},
    },
    kernel_io_pass2_fs_hda_uefi_hotpath::{HdaContainerSourceSlots, hda_stream_valid_pcm_len},
};

use super::super::{ASYNC_STOP_NS, OutputError};
use super::engine::{PLAYER, drain_headset_batch, flush_headset_batch, service};

pub(crate) const VR_GAME_SOURCE_ID: u64 = u64::MAX;
pub(crate) const CHIME_SOURCE_ID: u64 = u64::MAX - 1;

pub(in crate::hda) fn submit(id: u64, pcm: &[u8]) -> Result<(), OutputError> {
    if id == 0 || ASYNC_STOP_NS.load(Ordering::Acquire) != 0 {
        return Err(OutputError::Busy);
    }
    let mut player = PLAYER.lock();
    let now = crate::cpu::now_nanos();
    let owner = Source::Process(id);
    let written = if let Some(n) = player.mixer.write(now, owner, pcm) {
        Some(n)
    } else if player.open(owner) {
        player.mixer.write(now, owner, pcm)
    } else {
        return Err(OutputError::Busy);
    };
    match written {
        Some(0) => Err(OutputError::Busy),
        Some(_) => Ok(()),
        None => Err(OutputError::Invalid),
    }
}

pub(in crate::hda) fn release(id: u64) {
    PLAYER.lock().close(Source::Process(id));
}

pub(crate) fn submit_vr_audio(now_ns: u64, pcm: &[u8]) {
    if !hda_stream_valid_pcm_len(pcm.len(), FRAME_BYTES) {
        return;
    }
    let max_chunk = CHUNK_FRAMES * FRAME_BYTES;
    let route = crate::audio::route();
    let batch = {
        let mut player = PLAYER.lock();
        let owner = Source::Process(VR_GAME_SOURCE_ID);
        for chunk in pcm.chunks(max_chunk) {
            if player.mixer.write_or_drop(now_ns, owner, chunk).is_none() && player.open(owner) {
                let _ = player.mixer.write_or_drop(now_ns, owner, chunk);
            }
        }
        service(&mut player, route, now_ns, false);
        drain_headset_batch(&mut player)
    };
    flush_headset_batch(&batch, now_ns);
}

pub(crate) fn release_vr_audio() {
    PLAYER.lock().close(Source::Process(VR_GAME_SOURCE_ID));
}

pub(in crate::hda) fn submit_chime(pcm: &[u8]) -> bool {
    if !hda_stream_valid_pcm_len(pcm.len(), FRAME_BYTES) {
        return false;
    }
    let now_ns = crate::cpu::now_nanos();
    let max_chunk = CHUNK_FRAMES * FRAME_BYTES;
    let route = crate::audio::route();
    let batch = {
        let mut player = PLAYER.lock();
        let owner = Source::Process(CHIME_SOURCE_ID);
        player.mixer.close(owner);
        if !player.open(owner) {
            return false;
        }
        for chunk in pcm.chunks(max_chunk) {
            if player.mixer.write(now_ns, owner, chunk).is_none() {
                return false;
            }
        }
        service(&mut player, route, now_ns, false);
        drain_headset_batch(&mut player)
    };
    flush_headset_batch(&batch, now_ns);
    true
}

pub(crate) fn set_source_gain(owner: Source, gain_pct: u8, muted: bool) -> bool {
    PLAYER.lock().mixer.set_source_gain(owner, gain_pct, muted)
}

pub(crate) fn set_container_gain(surface: u64, gain_pct: u8, muted: bool) -> bool {
    let mut player = PLAYER.lock();
    let active = player.mixer.active_sources();
    let mut slots = HdaContainerSourceSlots::new();
    if slots.collect_for_surface(&active, surface) == 0 {
        return false;
    }
    slots.for_each(|owner| {
        let _ = player.mixer.set_source_gain(owner, gain_pct, muted);
    });
    true
}
