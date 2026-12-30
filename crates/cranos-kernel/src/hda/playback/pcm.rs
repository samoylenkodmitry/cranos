use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::hda_xhci_hotpath::{convert_f32_stereo_to_s16le, scale_s16le_exact};

use crate::cpu;
use crate::sync::SpinMutex;

use super::super::lifecycle::is_usable;
use super::super::regs::{
    ASYNC_STOP_NS, DEVICE, OWNER, PCM_BUF_BYTES, SAMPLE_RATE, STACK_PCM_BYTES,
};
use super::super::stream;
use super::output::OutputError;

static HEADSET_SCALE_SCRATCH: SpinMutex<Vec<u8>> = SpinMutex::new(Vec::new());
#[allow(dead_code)]
static F32_PCM_SCRATCH: SpinMutex<Vec<u8>> = SpinMutex::new(Vec::new());

fn scale_s16le(src: &[u8], dst: &mut [u8], vol_pct: u8) {
    scale_s16le_exact(src, dst, vol_pct);
}

pub(super) fn clip(pcm: &[u8], owner: u64) -> Result<(), OutputError> {
    let cfg = crate::audio::config();
    let (to_speakers, to_headset) = cfg.sink_route(crate::vr_runtime::is_connected(), is_usable());
    let now = cpu::now_nanos();
    if to_speakers {
        let spk_vol = cfg.effective_speakers_volume_pct();
        let mut device = DEVICE.lock();
        let c = device
            .as_mut()
            .filter(|c| c.dma_verified)
            .ok_or(OutputError::Unavailable)?;
        if !c.stop_dma_only(false) {
            return Err(OutputError::Timeout);
        }
        // The device sees only its own DMA allocation. A zero tail keeps the
        // clip from looping immediately if the desktop misses its deadline.
        unsafe {
            let dst = core::slice::from_raw_parts_mut(c.pcm_phys as *mut u8, PCM_BUF_BYTES);
            let (sound, tail) = dst
                .split_at_mut_checked(pcm.len())
                .ok_or(OutputError::Invalid)?;
            scale_s16le(pcm, sound, spk_vol);
            tail.fill(0);
        }
        if !c.reset_and_start_stream(PCM_BUF_BYTES) {
            c.lose("the clip did not start");
            return Err(OutputError::Timeout);
        }
        let duration = (pcm.len() / 4) as u64 * 1_000_000_000 / SAMPLE_RATE as u64;
        OWNER.store(owner, Ordering::Release);
        ASYNC_STOP_NS.store(now + duration + 8_000_000, Ordering::Release);
    }
    if to_headset {
        let vr_vol = cfg.effective_headset_volume_pct();
        if vr_vol >= 100 {
            crate::vr_runtime::push_host_pcm_s16le(pcm, now);
        } else if vr_vol > 0 {
            if pcm.len() <= STACK_PCM_BYTES {
                let mut scaled = [0u8; STACK_PCM_BYTES];
                let dst = &mut scaled[..pcm.len()];
                scale_s16le(pcm, dst, vr_vol);
                crate::vr_runtime::push_host_pcm_s16le(dst, now);
            } else {
                let mut scaled = HEADSET_SCALE_SCRATCH.lock();
                if scaled.len() < pcm.len() {
                    scaled.resize(pcm.len(), 0);
                }
                let dst = &mut scaled[..pcm.len()];
                scale_s16le(pcm, dst, vr_vol);
                crate::vr_runtime::push_host_pcm_s16le(dst, now);
            }
        }
    }
    Ok(())
}

pub(super) fn audible() -> bool {
    crate::audio::effective_sinks() != (false, false)
}

/// Plays interleaved 48 kHz stereo `f32` PCM samples (`[-1.0, 1.0]`).
/// Used by `cranpose-audio`'s bare-metal output backend (`demo_host`).
#[allow(dead_code)]
pub fn play_pcm_f32_stereo(samples: &[f32]) -> bool {
    if samples.len() < 2 || !audible() {
        return false;
    }
    let count = samples.len().min(PCM_BUF_BYTES / 2) & !1usize;
    let byte_len = count * 2;
    let submit = |pcm: &[u8]| -> bool {
        if stream::RUNNING.load(Ordering::Acquire) {
            let max_len = cranos_runtime::audio::mixer::CAPACITY & !3usize;
            return stream::submit_chime(&pcm[..pcm.len().min(max_len)]);
        }
        clip(pcm, 0).is_ok()
    };
    if byte_len <= STACK_PCM_BYTES {
        let mut stack_pcm = [0u8; STACK_PCM_BYTES];
        let written = convert_f32_stereo_to_s16le(&samples[..count], &mut stack_pcm[..byte_len]);
        return submit(&stack_pcm[..written]);
    }
    let mut pcm = F32_PCM_SCRATCH.lock();
    if pcm.len() < byte_len {
        pcm.resize(byte_len, 0);
    }
    let written = convert_f32_stereo_to_s16le(&samples[..count], &mut pcm[..byte_len]);
    submit(&pcm[..written])
}
