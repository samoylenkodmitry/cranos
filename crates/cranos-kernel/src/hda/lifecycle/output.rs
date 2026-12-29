use core::sync::atomic::Ordering;

use cranos_runtime::audio::retry::Attempt;

use crate::cpu;
use crate::kprintln;

use super::super::codec::HdaController;
use super::super::regs::{
    ASYNC_STOP_NS, DEVICE, DISCONNECTED, DISCONNECTS, LOST, REG_CORBCTL, REG_GCAP, REG_INTCTL,
    REG_RIRBCTL, RESTARTS, mmio_r16, mmio_w8, mmio_w32,
};
use super::super::stream;
use super::capture::poll_mic;
use super::status::{is_ready, is_usable, restarts};

pub(super) fn finish_restore(c: &mut HdaController) {
    DISCONNECTED.store(false, Ordering::Release);
    LOST.store(false, Ordering::Release);
    c.set_volume(crate::audio::amplifier_config());
}

/// Cleanly disconnects the active Intel HDA audio output mid-stream, quiescing DMA, verb rings,
/// and PCM memory without disturbing active streaming clients, holding the output in `lost`
/// state until [`restart_output`] re-initializes hardware.
pub fn disconnect_output() -> Result<(), &'static str> {
    if !is_ready() {
        return Err("no audio output device");
    }
    stream::with_player_and_device(|player, c| {
        player.on_output_lost();
        c.stop_mic_dma();
        let _ = c.stop_dma_and_zero(false);
        if mmio_r16(c.bar0, REG_GCAP) != 0xFFFF {
            mmio_w32(c.bar0, REG_INTCTL, 0);
            mmio_w8(c.bar0, REG_CORBCTL, 0);
            mmio_w8(c.bar0, REG_RIRBCTL, 0);
        }
        DISCONNECTED.store(true, Ordering::Release);
        if !LOST.swap(true, Ordering::AcqRel) {
            DISCONNECTS.fetch_add(1, Ordering::AcqRel);
        }
        kprintln!("[hda] Output disconnected");
    })
    .ok_or("no audio output device")
}

/// Re-initializes the Intel HDA controller, CORB/RIRB rings, codec widget verbs, and DMA stream
/// after a disconnect or fault so active streams resume cleanly with zero stale ring pointers.
pub fn restart_output() -> Result<(), &'static str> {
    if !is_ready() {
        return Err("no audio output device");
    }
    let amp_cfg = crate::audio::amplifier_config();
    stream::with_player_and_device(|player, c| {
        player.on_output_lost();
        c.stop_mic_dma();
        let _ = c.stop_dma_and_zero(false);
        let attempt = c.restore();
        let now = cpu::now_nanos();
        if attempt != Attempt::Restored {
            DISCONNECTED.store(false, Ordering::Release);
            LOST.store(true, Ordering::Release);
            c.retry.tried(now, attempt);
            return Err("audio output restart failed");
        }
        let (dma_ok, _) = c.verify_dma_silent();
        c.dma_verified = dma_ok;
        if !dma_ok {
            DISCONNECTED.store(false, Ordering::Release);
            LOST.store(true, Ordering::Release);
            c.retry.tried(now, Attempt::Failed);
            return Err("audio output DMA verification failed");
        }
        DISCONNECTED.store(false, Ordering::Release);
        c.retry.tried(now, Attempt::Restored);
        RESTARTS.fetch_add(1, Ordering::AcqRel);
        LOST.store(false, Ordering::Release);
        c.set_volume(amp_cfg);
        kprintln!("[hda] Output restarted (restarts={})", restarts());
        Ok(())
    })
    .ok_or("no audio output device")?
}

/// Programs real Intel HDA DAC output amplifier gain and mute bits across all configured DACs.
/// The restoration of a lost output applies the current volume.
pub fn set_hw_volume(config: cranos_runtime::audio::AudioConfig) {
    if is_usable()
        && let Some(c) = DEVICE.lock().as_mut()
    {
        c.set_volume(config);
    }
}

/// Stops local Intel HDA DMA playback without clearing CranVR headset audio state.
pub fn stop_speakers_only() {
    if let Some(c) = DEVICE.lock().as_mut().filter(|_| is_usable()) {
        let _ = c.stop_dma_and_zero(false);
    }
}

pub fn stop() {
    ASYNC_STOP_NS.store(0, Ordering::Release);
    if let Some(c) = DEVICE.lock().as_mut().filter(|_| is_usable()) {
        c.stop_dma_and_zero(true);
    } else {
        crate::vr_runtime::stop_host_pcm();
    }
}

fn stop_natural() {
    ASYNC_STOP_NS.store(0, Ordering::Release);
    if let Some(c) = DEVICE.lock().as_mut().filter(|_| is_usable()) {
        c.stop_dma_and_zero(false);
    }
}

/// Stops an expired clip, restores a lost output and feeds the stream. Called from the kernel
/// idle/present loops.
pub fn poll() {
    let now = cpu::now_nanos();
    if LOST.load(Ordering::Acquire)
        && !DISCONNECTED.load(Ordering::Acquire)
        && let Some(c) = DEVICE.lock().as_mut()
        && c.retry.is_due(now)
    {
        let attempt = c.restore();
        c.retry.tried(cpu::now_nanos(), attempt);
        if attempt == Attempt::Restored {
            RESTARTS.fetch_add(1, Ordering::AcqRel);
            finish_restore(c);
            kprintln!("[hda] Output restored");
        }
    }
    let stop_at = ASYNC_STOP_NS.load(Ordering::Acquire);
    if stop_at == 0 {
        stream::poll();
    } else if now >= stop_at {
        stop_natural();
        stream::poll();
    } else {
        stream::poll_headset_only();
    }
    poll_mic();
}
