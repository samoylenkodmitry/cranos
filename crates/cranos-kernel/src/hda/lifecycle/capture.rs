use core::sync::atomic::{Ordering, fence};

use cranos_runtime::hda_xhci_hotpath::{plan_hda_capture_chunk, upmix_mono_s16le_to_stereo};

use super::super::regs::{
    DEVICE, HDA_MIC_READY, LOST, MIC_BUF_BYTES, MIC_CHUNK_BYTES, MIC_RING, MIC_RUNNING, SD_CTL,
    SD_LPIB, mmio_r32,
};

/// Returns true when an analog Intel HDA input stream (ADC + connected input pin) is ready.
pub fn is_mic_ready() -> bool {
    HDA_MIC_READY.load(Ordering::Acquire) && !LOST.load(Ordering::Acquire)
}

/// Starts non-blocking 48 kHz 16-bit Intel HDA microphone DMA capture on input stream tag 2.
pub fn start_mic() -> bool {
    if !is_mic_ready() {
        return false;
    }
    if MIC_RUNNING.load(Ordering::Acquire) {
        return true;
    }
    MIC_RING.lock().clear();
    let mut device = DEVICE.lock();
    let Some(c) = device.as_mut() else {
        return false;
    };
    c.start_mic_dma()
}

/// Stops Intel HDA microphone DMA capture while preserving already-buffered samples for drain.
pub fn stop_mic() {
    if let Some(c) = DEVICE.lock().as_mut() {
        c.stop_mic_dma();
    } else {
        MIC_RUNNING.store(false, Ordering::Release);
    }
}

/// Advances the HDA microphone DMA read cursor, pushes decoded stereo frames into the bounded
/// ring buffer, and forwards S16LE audio to [`crate::audio::push_mic_pcm`] when `MicSource::Auto`
/// has no connected VR headset microphone.
pub fn poll_mic() {
    if !MIC_RUNNING.load(Ordering::Acquire) || !is_mic_ready() {
        return;
    }
    let forward_auto = crate::audio::config().mic_source == cranos_runtime::audio::MicSource::Auto
        && !crate::vr_runtime::is_connected();
    let mut raw = [0u8; MIC_CHUNK_BYTES];
    let mut stereo = [0u8; MIC_CHUNK_BYTES * 2];
    for _ in 0..(MIC_BUF_BYTES / MIC_CHUNK_BYTES) {
        let chunk = {
            let Some(mut device) = DEVICE.try_lock() else {
                break;
            };
            let Some(c) = device.as_mut() else {
                break;
            };
            let Some(sd) = c.sd_in_base else {
                c.stop_mic_dma();
                break;
            };
            if c.mic_pcm_phys == 0 {
                c.stop_mic_dma();
                break;
            }
            if (mmio_r32(sd, SD_CTL) & (1 << 1)) == 0 {
                c.stop_mic_dma();
                break;
            }
            let channels = c.mic_channels.max(1);
            let frame_bytes = usize::from(channels) * 2;
            let lpib = mmio_r32(sd, SD_LPIB) as usize;
            let rp = c.mic_read_pos;
            let raw_take =
                plan_hda_capture_chunk(lpib, rp, MIC_BUF_BYTES, frame_bytes, MIC_CHUNK_BYTES);
            if raw_take == 0 {
                break;
            }
            fence(Ordering::Acquire);
            let src_base = c.mic_pcm_phys as usize + rp;
            if (src_base & 3) == 0 && (raw_take & 3) == 0 {
                let (dst_dwords, _) = raw[..raw_take].as_chunks_mut::<4>();
                for (slot, dst_dw) in dst_dwords.iter_mut().enumerate() {
                    let word = unsafe { (src_base as *const u32).add(slot).read_volatile() };
                    *dst_dw = word.to_le_bytes();
                }
            } else {
                let (dst_words, _) = raw[..raw_take].as_chunks_mut::<2>();
                for (slot, dst_w) in dst_words.iter_mut().enumerate() {
                    let sample = unsafe { (src_base as *const u16).add(slot).read_volatile() };
                    *dst_w = sample.to_le_bytes();
                }
            }
            c.mic_read_pos = (rp + raw_take) % MIC_BUF_BYTES;
            (raw_take, channels)
        };
        let (raw_take, channels) = chunk;
        let stereo_bytes = if channels == 1 {
            let out_len = upmix_mono_s16le_to_stereo(&raw[..raw_take], &mut stereo);
            &stereo[..out_len]
        } else {
            &raw[..raw_take]
        };
        MIC_RING.lock().push_stereo_s16le(stereo_bytes);
        if forward_auto {
            crate::audio::push_mic_pcm(stereo_bytes);
        }
    }
}

/// Drains captured 48 kHz interleaved stereo `f32` samples (`[-1.0, 1.0)`) from the HDA mic ring.
pub fn drain_mic_f32(dst: &mut [f32]) -> usize {
    MIC_RING.lock().drain_f32(dst)
}
