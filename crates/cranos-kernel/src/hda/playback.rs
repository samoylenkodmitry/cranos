use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::hda_xhci_hotpath::{convert_f32_stereo_to_s16le, scale_s16le_exact};
use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::{
    HdaSynthStep, HdaSynthVoice, hda_note_name_to_hz, hda_render_events_fast_into,
};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{
    HdaSynthVoiceKind, hda_classify_voice_token,
};

use crate::cpu;
use crate::fb;
use crate::input::{self, InputEvent, KeyCode};
use crate::ps2;
use crate::sync::SpinMutex;
use crate::xhci;

use super::lifecycle::{is_ready, is_usable, poll, stop};
use super::regs::{
    ASYNC_STOP_NS, DEVICE, NEXT_OUTPUT, OWNER, PCM_BUF_BYTES, SAMPLE_RATE, STACK_PCM_BYTES,
    WaveKind,
};
use super::stream;

static HEADSET_SCALE_SCRATCH: SpinMutex<Vec<u8>> = SpinMutex::new(Vec::new());
static F32_PCM_SCRATCH: SpinMutex<Vec<u8>> = SpinMutex::new(Vec::new());
static SYNTH_PCM_SCRATCH: SpinMutex<Vec<u8>> = SpinMutex::new(Vec::new());

// Render synthesized events directly into `pcm`, returning duration in milliseconds.
fn render_events_into(events: &[HdaSynthStep], volume: f64, pcm: &mut Vec<u8>) -> u64 {
    let max_frames = (PCM_BUF_BYTES / 4).saturating_sub(512);
    hda_render_events_fast_into(events, volume, SAMPLE_RATE, max_frames, pcm)
}

fn parse_voice(token: &str, wave: WaveKind) -> Option<HdaSynthVoice> {
    match hda_classify_voice_token(token) {
        HdaSynthVoiceKind::Rest => None,
        HdaSynthVoiceKind::Kick => Some(HdaSynthVoice::Kick),
        HdaSynthVoiceKind::Snare => Some(HdaSynthVoice::Snare),
        HdaSynthVoiceKind::HiHat => Some(HdaSynthVoice::HiHat),
        HdaSynthVoiceKind::Clap => Some(HdaSynthVoice::Clap),
        HdaSynthVoiceKind::Tom => Some(HdaSynthVoice::Tom),
        HdaSynthVoiceKind::Note => hda_note_name_to_hz(token)
            .filter(|&hz| hz > 20.0)
            .map(|hz| HdaSynthVoice::Tone(hz, wave.to_synth())),
    }
}

fn parse_step_event(pitch_spec: &str, ms: u32, wave: WaveKind) -> HdaSynthStep {
    let mut ev = HdaSynthStep::empty(ms.clamp(15, 2200));
    for part in pitch_spec.split('+') {
        if let Some(v) = parse_voice(part, wave) {
            ev.push(v);
        }
    }
    ev
}

pub enum OutputError {
    Busy,
    Unavailable,
    Invalid,
    Timeout,
}

pub struct Output(u64);

impl Output {
    pub fn new() -> Self {
        Self(NEXT_OUTPUT.fetch_add(1, Ordering::Relaxed))
    }

    pub fn stream(&self, pcm: &[u8]) -> Result<(), OutputError> {
        stream::submit(self.0, pcm)
    }

    pub fn release(&self) -> Result<(), OutputError> {
        stream::release(self.0);
        if self.0 != 0 && OWNER.load(Ordering::Acquire) == self.0 {
            stop();
            if OWNER.load(Ordering::Acquire) == self.0 {
                return Err(OutputError::Timeout);
            }
        }
        Ok(())
    }

    /// Interleaved signed 16-bit stereo at 48 kHz. Keep at least as much
    /// silence as sound to cover a delayed timer poll.
    pub fn play(&self, pcm: &[u8]) -> Result<(), OutputError> {
        const FRAME_BYTES: usize = 4;
        if !is_ready() || self.0 == 0 {
            return Err(OutputError::Unavailable);
        }
        if pcm.is_empty() || !pcm.len().is_multiple_of(FRAME_BYTES) || pcm.len() > PCM_BUF_BYTES / 2
        {
            return Err(OutputError::Invalid);
        }
        poll();
        if stream::RUNNING.load(Ordering::Acquire)
            || (ASYNC_STOP_NS.load(Ordering::Acquire) != 0
                && OWNER.load(Ordering::Acquire) != self.0)
        {
            return Err(OutputError::Busy);
        }
        clip(pcm, self.0)
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

fn scale_s16le(src: &[u8], dst: &mut [u8], vol_pct: u8) {
    scale_s16le_exact(src, dst, vol_pct);
}

fn clip(pcm: &[u8], owner: u64) -> Result<(), OutputError> {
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

fn audible() -> bool {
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

/// Fires a non-blocking hardware DMA sound effect (single tone).
pub fn play_sfx_async(freq_hz: f64, ms: u32, wave: WaveKind) -> bool {
    let mut ev = HdaSynthStep::empty(ms.clamp(15, 2200));
    if freq_hz > 20.0 {
        ev.push(HdaSynthVoice::Tone(freq_hz, wave.to_synth()));
    }
    play_event_async(ev)
}

/// Fires a non-blocking polyphonic chord + drum hit (e.g. `"K+H+C3+E3+G3"`).
pub fn play_chord_async(spec: &str, ms: u32, wave: WaveKind) -> bool {
    let ev = parse_step_event(spec, ms, wave);
    if ev.count == 0 {
        return false;
    }
    play_event_async(ev)
}

/// Fires a non-blocking synthesized drum hit (`kick`, `snare`, `hihat`, `clap`, `tom`).
pub fn play_drum_async(kind: &str) -> bool {
    play_chord_async(kind, 180, WaveKind::Sine)
}

fn play_event_async(ev: HdaSynthStep) -> bool {
    if !audible() {
        return false;
    }
    let mut pcm = SYNTH_PCM_SCRATCH.lock();
    let _ = render_events_into(&[ev], 0.70, &mut pcm);
    if stream::RUNNING.load(Ordering::Acquire) {
        let max_len = cranos_runtime::audio::mixer::CAPACITY & !3usize;
        return stream::submit_chime(&pcm[..pcm.len().min(max_len)]);
    }
    clip(&pcm, 0).is_ok()
}

fn play_events_blocking(events: &[HdaSynthStep]) -> Result<(usize, u64), &'static str> {
    if !is_ready() && !audible() {
        return Err("no Intel HDA audio device ready");
    }
    if events.is_empty() {
        return Ok((0, 0));
    }
    let mut played_steps = 0usize;
    let mut played_ms = 0u64;
    let mut idx = 0usize;

    while idx < events.len() {
        let mut chunk_ms = 0u32;
        let start = idx;
        while idx < events.len() {
            let d = events[idx].ms.clamp(15, 2200);
            if idx > start && chunk_ms + d > 2200 {
                break;
            }
            chunk_ms += d;
            idx += 1;
        }
        let slice = &events[start..idx];
        let dur_ms = {
            let mut pcm = SYNTH_PCM_SCRATCH.lock();
            let dur_ms = render_events_into(slice, 0.74, &mut pcm);
            clip(&pcm, 0).map_err(|_| "HDA start failed")?;
            dur_ms
        };
        let deadline = cpu::now_nanos() + (dur_ms + 18) * 1_000_000;
        let mut aborted = false;
        while cpu::now_nanos() < deadline && !aborted {
            ps2::poll();
            xhci::poll_transfers_only();
            input::poll_serial();
            while let Some(ev) = input::pop() {
                if matches!(
                    ev,
                    InputEvent::KeyDown {
                        key: KeyCode::Escape,
                        ..
                    }
                ) {
                    aborted = true;
                }
            }
            fb::pump_live_mid_inference();
            // The desktop loop cannot service the headset during a blocking tone.
            if crate::vr_runtime::is_connected() {
                crate::vr_host::poll();
            }
            cpu::busy_wait_us(2_000);
        }
        stop();
        played_steps += slice.len();
        played_ms += dur_ms;
        if aborted {
            break;
        }
    }
    Ok((played_steps, played_ms))
}

pub fn play_tone_blocking(freq_hz: f64, ms: u32, wave: WaveKind) -> Result<u64, &'static str> {
    let mut ev = HdaSynthStep::empty(ms.clamp(15, 2200));
    if freq_hz > 20.0 {
        ev.push(HdaSynthVoice::Tone(freq_hz, wave.to_synth()));
    }
    let (_, dur) = play_events_blocking(&[ev])?;
    Ok(dur)
}

/// Parses and plays polyphonic chords, drums, and melodies such as:
/// `"C4+E4+G4:220 F4+A4+C5:220 G4+B4+D5:220 C5+E5+G5:400"`
/// or `"saw: K+C3:140 H+G3:140 S+C4+E4:140 H+G3:140"`.
pub fn play_melody(spec: &str, default_wave: WaveKind) -> Result<(usize, u64), &'static str> {
    let mut wave = default_wave;
    let mut body = spec.trim();
    if let Some((prefix, rest)) = body.split_once(':') {
        let p = prefix.trim();
        if p.eq_ignore_ascii_case("sine")
            || p.eq_ignore_ascii_case("square")
            || p.eq_ignore_ascii_case("triangle")
            || p.eq_ignore_ascii_case("tri")
            || p.eq_ignore_ascii_case("saw")
            || p.eq_ignore_ascii_case("noise")
        {
            wave = WaveKind::parse(p);
            body = rest.trim();
        }
    }

    let mut events = [HdaSynthStep::empty(180); 128];
    let mut event_count = 0usize;
    for raw_tok in body.split(|c: char| c.is_ascii_whitespace() || c == ',' || c == ';') {
        let tok = raw_tok.trim();
        if tok.is_empty() {
            continue;
        }
        let (pitch_s, dur_ms) = if let Some((p, d)) = tok.split_once(':') {
            (p, d.trim().parse::<u32>().unwrap_or(180))
        } else {
            (tok, 180)
        };
        let is_rest = pitch_s.eq_ignore_ascii_case("R")
            || pitch_s.eq_ignore_ascii_case("REST")
            || pitch_s == "-";
        let ev = parse_step_event(pitch_s, dur_ms, wave);
        if ev.count > 0 || is_rest {
            events[event_count] = ev;
            event_count += 1;
            if event_count >= events.len() {
                break;
            }
        }
    }
    if event_count == 0 {
        return Err(
            "melody contained no valid notes/chords/drums (example: 'K+C3:150 H+E4:150 S+G4+C5:250')",
        );
    }
    play_events_blocking(&events[..event_count])
}
