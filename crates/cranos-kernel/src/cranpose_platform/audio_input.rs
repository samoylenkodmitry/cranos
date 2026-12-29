use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use cranos_runtime::audio::MicSource;
use cranos_runtime::kernel_naga_net_input_pal_hotpath::pcm_i16le_stereo_to_f32;
use cranpose_audio::backend::{AudioInputBackend, AudioSource, InputFormat, InputPreset, Recorder};
use cranpose_services::AudioError;

use crate::sync::SpinMutex;
use crate::{audio, hda, vr_runtime};

const MIC_SAMPLE_RATE: f32 = 48_000.0;
const MIC_CHANNELS: usize = 2;
const MIC_SCRATCH_SAMPLES: usize = 4096;
const MIC_SCRATCH_PCM_BYTES: usize = MIC_SCRATCH_SAMPLES * 2;

struct ActiveAudioInput {
    id: u64,
    recorder: Box<dyn Recorder>,
    running: Arc<AtomicBool>,
    uses_headset: bool,
    uses_hda: bool,
    pcm_scratch: Vec<u8>,
    f32_scratch: Vec<f32>,
}

static NEXT_INPUT_ID: AtomicU64 = AtomicU64::new(1);
static INPUT_ACTIVE: AtomicBool = AtomicBool::new(false);
static ACTIVE_INPUT: SpinMutex<Option<ActiveAudioInput>> = SpinMutex::new(None);

fn release_input_resources(uses_headset: bool, uses_hda: bool) {
    if uses_headset {
        audio::unregister_mic_consumer();
    }
    if uses_hda {
        hda::stop_mic();
    }
}

struct CranosAudioSource {
    id: u64,
    running: Arc<AtomicBool>,
}

impl AudioSource for CranosAudioSource {
    fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }
}

impl Drop for CranosAudioSource {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Release);
        let removed = {
            let mut guard = ACTIVE_INPUT.lock();
            if guard.as_ref().is_some_and(|s| s.id == self.id) {
                INPUT_ACTIVE.store(false, Ordering::Release);
                guard.take()
            } else {
                None
            }
        };
        if let Some(active) = removed {
            release_input_resources(active.uses_headset, active.uses_hda);
        }
    }
}

pub(super) struct CranosAudioInputBackend;

impl AudioInputBackend for CranosAudioInputBackend {
    fn open(
        &self,
        recorder: Box<dyn Recorder>,
        _preset: InputPreset,
    ) -> Result<Box<dyn AudioSource>, AudioError> {
        let cfg = audio::config();
        if !cfg.mic_enabled || cfg.mic_source == MicSource::Off {
            return Err(AudioError::NotAllowed);
        }
        let prev = {
            let mut guard = ACTIVE_INPUT.lock();
            INPUT_ACTIVE.store(false, Ordering::Release);
            guard.take()
        };
        if let Some(prev) = prev {
            prev.running.store(false, Ordering::Release);
            release_input_resources(prev.uses_headset, prev.uses_hda);
        }

        let headset_connected = vr_runtime::is_connected();
        let (uses_headset, uses_hda) = match cfg.mic_source {
            MicSource::Headset => {
                if !headset_connected {
                    return Err(AudioError::Unsupported);
                }
                audio::register_mic_consumer();
                (true, false)
            }
            MicSource::Auto if headset_connected => {
                audio::register_mic_consumer();
                (true, false)
            }
            MicSource::Auto => {
                if !hda::is_mic_ready() || !hda::start_mic() {
                    return Err(AudioError::Unsupported);
                }
                (false, true)
            }
            MicSource::Off => return Err(AudioError::NotAllowed),
        };

        let id = NEXT_INPUT_ID.fetch_add(1, Ordering::Relaxed).max(1);
        let running = Arc::new(AtomicBool::new(true));
        *ACTIVE_INPUT.lock() = Some(ActiveAudioInput {
            id,
            recorder,
            running: Arc::clone(&running),
            uses_headset,
            uses_hda,
            pcm_scratch: vec![0u8; MIC_SCRATCH_PCM_BYTES],
            f32_scratch: vec![0.0f32; MIC_SCRATCH_SAMPLES],
        });
        INPUT_ACTIVE.store(true, Ordering::Release);
        Ok(Box::new(CranosAudioSource { id, running }))
    }
}

/// Cooperatively pumps active microphone input (Intel HDA DMA or CranVR headset PCM) into
/// the registered `cranpose-audio` recorder callback between desktop frames.
pub fn poll_audio_input() {
    if !INPUT_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let Some(mut active) = ACTIVE_INPUT.lock().take() else {
        INPUT_ACTIVE.store(false, Ordering::Release);
        return;
    };
    if !active.running.load(Ordering::Acquire) || (active.uses_hda && !hda::is_mic_ready()) {
        active.running.store(false, Ordering::Release);
        INPUT_ACTIVE.store(false, Ordering::Release);
        release_input_resources(active.uses_headset, active.uses_hda);
        return;
    }

    let format = InputFormat {
        sample_rate: MIC_SAMPLE_RATE,
        channels: MIC_CHANNELS,
    };
    let n = if active.uses_headset {
        let bytes = audio::read_native_mic_pcm(&mut active.pcm_scratch);
        pcm_i16le_stereo_to_f32(&active.pcm_scratch[..bytes], &mut active.f32_scratch)
    } else {
        hda::poll_mic();
        hda::drain_mic_f32(&mut active.f32_scratch)
    };
    if n > 0 {
        active
            .recorder
            .record(&active.f32_scratch[..n], format, Some(Instant::now()));
    }

    let mut guard = ACTIVE_INPUT.lock();
    if guard.is_none() && active.running.load(Ordering::Acquire) {
        *guard = Some(active);
        INPUT_ACTIVE.store(true, Ordering::Release);
    } else {
        drop(guard);
        release_input_resources(active.uses_headset, active.uses_hda);
    }
}
