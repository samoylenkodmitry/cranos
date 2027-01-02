use core::sync::atomic::{AtomicBool, Ordering, fence};

use cranos_runtime::{
    audio::{
        FRAME_BYTES, PACKET_BYTES, RATE,
        player::{Action, Frame, Player, Route},
        spare_core::SpareCore,
    },
    kernel_hda_i2c_pci_boot_hotpath::HeadsetPacketBatch,
};

use crate::sync::SpinMutex;

use super::super::{DEVICE, PCM_BUF_BYTES};

const PACKET_NS: u64 = (PACKET_BYTES / FRAME_BYTES) as u64 * 1_000_000_000 / RATE as u64;

pub(in crate::hda) static RUNNING: AtomicBool = AtomicBool::new(false);
// Lock order: the player, then the device or the audio settings. Never hold PLAYER across VR_RUNTIME.
pub(super) static PLAYER: SpinMutex<Player> = SpinMutex::new(Player::new());
pub(super) static SPARE: SpareCore = SpareCore::new();

pub(super) fn drain_headset_batch(player: &mut Player) -> HeadsetPacketBatch {
    HeadsetPacketBatch::drain_from(|packet| player.headset_packet(packet))
}

pub(super) fn flush_headset_batch(batch: &HeadsetPacketBatch, now_ns: u64) {
    batch.flush_with(now_ns, PACKET_NS, crate::vr_runtime::push_mixed_audio_s16le);
}

pub(super) fn service(player: &mut Player, route: Route, now: u64, desktop: bool) -> bool {
    let Some(mut device) = DEVICE.try_lock() else {
        return false;
    };
    let Some(c) = device.as_mut().filter(|c| c.dma_verified) else {
        if desktop {
            player.step(now, route, None, &mut []);
        }
        return true;
    };
    let running = RUNNING.load(Ordering::Acquire);
    let position = if running { c.position() } else { None };
    // SAFETY: the device lock gives this core the only reference to the DMA buffer.
    let buffer = unsafe {
        core::slice::from_raw_parts_mut(c.pcm_phys as *mut Frame, PCM_BUF_BYTES / FRAME_BYTES)
    };
    if position.is_some() {
        SPARE.steps(now);
    }
    if !desktop {
        if position.is_some() && route.speakers {
            player.step(now, route, position, buffer);
            fence(Ordering::SeqCst);
        }
        return true;
    }
    if running && position.is_none() {
        player.on_output_lost();
        c.lose("the stream stopped");
        return true;
    }
    let action = player.step(now, route, position, buffer);
    fence(Ordering::SeqCst);
    match action {
        Action::Keep if running => c.retry.playing(now),
        Action::Keep => {}
        Action::Start => {
            if c.reset_and_start_stream(PCM_BUF_BYTES) {
                SPARE.starts(crate::cpu::now_nanos());
                RUNNING.store(true, Ordering::SeqCst);
                crate::smp::wake_sound_core();
            } else {
                player.on_output_lost();
                c.lose("the stream did not start");
            }
        }
        Action::Stop => {
            c.stop_stream();
        }
        Action::Lost => {
            player.on_output_lost();
            c.lose("the position stands still");
        }
    }
    true
}
