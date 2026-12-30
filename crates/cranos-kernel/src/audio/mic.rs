use cranos_runtime::audio::MicSource;

use crate::vr_runtime;

use super::routing::AUDIO;

/// Feeds 48 kHz S16LE microphone PCM (e.g. from CranVR Quest 3) into CranOS's unified capture ring.
pub fn push_mic_pcm(pcm: &[u8]) {
    let mut st = AUDIO.lock();
    if !st.cfg.mic_enabled || st.cfg.mic_source == MicSource::Off {
        return;
    }
    st.mic.push_pcm(pcm);
}

/// Reads buffered 48 kHz S16LE microphone PCM for the guest with this surface. A program that nobody
/// opened hears nothing.
pub fn read_mic_pcm(surface: u64, dst: &mut [u8]) -> usize {
    if crate::live_window::is_hidden(surface) {
        return 0;
    }
    let mut st = AUDIO.lock();
    if !st.cfg.mic_enabled || st.cfg.mic_source == MicSource::Off {
        return 0;
    }
    st.mic.read_pcm(dst)
}

/// Reads buffered 48 kHz S16LE microphone PCM for a native CranOS host application (such as
/// `cranpose-audio`'s input backend) without guest-window visibility gating.
pub fn read_native_mic_pcm(dst: &mut [u8]) -> usize {
    let mut st = AUDIO.lock();
    if !st.cfg.mic_enabled || st.cfg.mic_source == MicSource::Off {
        return 0;
    }
    st.mic.read_pcm(dst)
}

#[allow(dead_code)]
pub fn register_mic_consumer() {
    let want = {
        let mut st = AUDIO.lock();
        st.mic_consumers = st.mic_consumers.saturating_add(1);
        st.cfg.mic_enabled && st.cfg.mic_source != MicSource::Off
    };
    if want {
        vr_runtime::set_mic_wanted(true);
    }
}

#[allow(dead_code)]
pub fn unregister_mic_consumer() {
    let want = {
        let mut st = AUDIO.lock();
        st.mic_consumers = st.mic_consumers.saturating_sub(1);
        st.cfg.mic_enabled && st.cfg.mic_source != MicSource::Off && st.mic_consumers > 0
    };
    vr_runtime::set_mic_wanted(want);
}
