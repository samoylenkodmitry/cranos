#![forbid(unsafe_code)]

use cranos_runtime::audio::{
    AudioConfig, FRAME_BYTES, MAX_FRAMES, OutputSink, PACKET_BYTES, PLAYBACK_BYTES, RATE,
    gaps::{Cause, Causes},
    mixer::{CAPACITY, Source},
    player::{Action, Frame, Player, Route, STALL_NS},
    retry::{Attempt, PROOF_NS, Retry},
    spare_core::Counts as AudioSpareCounts,
};
use cranos_runtime::gpu_audio_session_hotpath::{
    AudioStatusView, AudioStreamView, write_audio_status_json_into,
};
use cranos_runtime::kernel_audio_acpi_native_hotpath::{AudioOutputAction, parse_audio_http_patch};

const MS: u64 = 1_000_000;
const PERIOD_FRAMES: usize = PACKET_BYTES / FRAME_BYTES;
const DMA_FRAMES: usize = PLAYBACK_BYTES / FRAME_BYTES;
const SRC_A: Source = Source::Process(101);
const SRC_B: Source = Source::Process(102);

struct AudioHarness {
    player: Player,
    dma: Vec<Frame>,
    route: Route,
    now_ns: u64,
    dma_pos: Option<usize>,
    heard_speakers: Vec<Frame>,
    heard_headset: Vec<Frame>,
    phase_a: usize,
    phase_b: usize,
}

fn route_for(sink: OutputSink, headset: bool, speakers_work: bool) -> Route {
    let cfg = AudioConfig {
        volume_pct: 100,
        muted: false,
        output_sink: sink,
        ..AudioConfig::default_const()
    };
    Route::new(&cfg, headset, speakers_work)
}

fn make_square_pcm(phase: &mut usize, frames: usize, period: usize, amp: i16) -> Vec<u8> {
    let mut pcm = Vec::with_capacity(frames * FRAME_BYTES);
    let half = period / 2;
    for _ in 0..frames {
        let s = if *phase % period < half { amp } else { -amp };
        *phase += 1;
        pcm.extend_from_slice(&s.to_le_bytes());
        pcm.extend_from_slice(&s.to_le_bytes());
    }
    pcm
}

impl AudioHarness {
    fn new(route: Route) -> Self {
        Self {
            player: Player::new(),
            dma: vec![[0; 2]; DMA_FRAMES],
            route,
            now_ns: 1_000 * MS,
            dma_pos: None,
            heard_speakers: Vec::new(),
            heard_headset: Vec::new(),
            phase_a: 0,
            phase_b: 0,
        }
    }

    fn write_tone(&mut self, src: Source, period: usize, amp: i16) -> Option<usize> {
        let phase = if src == SRC_A {
            &mut self.phase_a
        } else {
            &mut self.phase_b
        };
        let pcm = make_square_pcm(phase, PERIOD_FRAMES, period, amp);
        self.player.mixer.write(self.now_ns, src, &pcm)
    }

    fn write_silence(&mut self, src: Source) -> Option<usize> {
        self.player
            .mixer
            .write(self.now_ns, src, &[0u8; PACKET_BYTES])
    }

    fn advance_clock(&mut self, ns: u64) {
        let to_frames = |t: u64| (t as u128 * RATE as u128 / 1_000_000_000) as usize;
        let consumed = to_frames(self.now_ns + ns) - to_frames(self.now_ns);
        self.now_ns += ns;
        if let Some(pos) = &mut self.dma_pos {
            for _ in 0..consumed {
                self.heard_speakers.push(self.dma[*pos]);
                *pos = (*pos + 1) % self.dma.len();
            }
        }
    }

    fn poll(&mut self) -> Action {
        let action = self
            .player
            .step(self.now_ns, self.route, self.dma_pos, &mut self.dma);
        assert_eq!(
            self.player.mixer.causes.total(),
            self.player.mixer.underruns
        );
        match action {
            Action::Keep => {}
            Action::Start => self.dma_pos = Some(0),
            Action::Stop | Action::Lost => {
                self.dma.fill([0; 2]);
                self.dma_pos = None;
            }
        }
        let mut pkt = [0u8; PACKET_BYTES];
        loop {
            let n = self.player.headset_packet(&mut pkt);
            if n == 0 {
                break;
            }
            for f in pkt[..n].as_chunks::<FRAME_BYTES>().0 {
                self.heard_headset.push([
                    i16::from_le_bytes([f[0], f[1]]),
                    i16::from_le_bytes([f[2], f[3]]),
                ]);
            }
        }
        action
    }
}

#[test]
fn sustained_multi_second_dual_stream_past_clip_and_dma_wrap_has_zero_underruns() {
    let mut h = AudioHarness::new(route_for(OutputSink::Speakers, false, true));
    assert!(h.player.open(SRC_A));
    assert!(h.player.open(SRC_B));
    assert_eq!(h.player.mixer.active_source_count(), 2);

    // Pre-fill initial 25 ms reserve for both streams (mirrors steady native producer cadence).
    for _ in 0..5 {
        assert_eq!(h.write_tone(SRC_A, 100, 4_000), Some(PACKET_BYTES));
        assert_eq!(h.write_tone(SRC_B, 50, 4_000), Some(PACKET_BYTES));
    }
    assert_eq!(h.poll(), Action::Start);

    // Stream 4.0 seconds (800 x 5 ms periods = 192,000 frames), far exceeding both
    // MAX_FRAMES (60,000 frames = 1.25 s) and PLAYBACK_BYTES (131,072 frames = 2.73 s wrap).
    for period in 0..800 {
        h.advance_clock(5 * MS);
        assert_eq!(h.write_tone(SRC_A, 100, 4_000), Some(PACKET_BYTES));
        assert_eq!(h.write_tone(SRC_B, 50, 4_000), Some(PACKET_BYTES));
        if period % 2 == 0 {
            assert_eq!(h.poll(), Action::Keep);
        }
    }
    assert_eq!(h.poll(), Action::Keep);

    assert!(h.player.mixer.frames_mixed > MAX_FRAMES as u64 * 3);
    assert!(h.player.mixer.frames_mixed > DMA_FRAMES as u64);
    assert_eq!(h.player.mixer.underruns, 0);
    assert_eq!(h.player.mixer.causes, Causes::default());
    assert_eq!(h.player.mixer.dropped_frames, 0);
    assert!(!h.player.post_exit_silent);
    assert_eq!(h.player.silence_frames_after_exit, 0);
    assert!(
        h.heard_speakers
            .iter()
            .any(|&[l, r]| l == 8_000 && r == 8_000)
    );
    assert!(
        h.heard_speakers
            .iter()
            .any(|&[l, r]| l == -8_000 && r == -8_000)
    );
}

#[test]
fn underrun_accounting_has_zero_false_positives_on_silence_and_exact_counts_on_stalls() {
    let mut h = AudioHarness::new(route_for(OutputSink::Speakers, false, true));
    assert!(h.player.open(SRC_A));
    assert!(h.player.open(SRC_B));

    for _ in 0..8 {
        assert_eq!(h.write_tone(SRC_A, 100, 3_000), Some(PACKET_BYTES));
        assert_eq!(h.write_tone(SRC_B, 50, 3_000), Some(PACKET_BYTES));
    }
    assert_eq!(h.poll(), Action::Start);

    // 1. Healthy run -> 0 underruns.
    for _ in 0..40 {
        h.advance_clock(5 * MS);
        assert_eq!(h.write_tone(SRC_A, 100, 3_000), Some(PACKET_BYTES));
        assert_eq!(h.write_tone(SRC_B, 50, 3_000), Some(PACKET_BYTES));
        assert_eq!(h.poll(), Action::Keep);
    }
    assert_eq!(h.player.mixer.underruns, 0);

    // 2. Extended normal silence on SRC_B (1.5 s of zeros, then idle) -> 0 false-positive underruns!
    for i in 0..340 {
        h.advance_clock(5 * MS);
        assert_eq!(h.write_tone(SRC_A, 100, 3_000), Some(PACKET_BYTES));
        if i < 300 {
            assert_eq!(h.write_silence(SRC_B), Some(PACKET_BYTES));
        }
        assert_eq!(h.poll(), Action::Keep);
    }
    assert_eq!(h.player.mixer.underruns, 0);
    assert_eq!(h.player.mixer.causes, Causes::default());

    // 3. Resume SRC_B and inject a producer stall on SRC_B -> exact 1 late_in_mix underrun.
    for _ in 0..10 {
        h.advance_clock(5 * MS);
        assert_eq!(h.write_tone(SRC_A, 100, 3_000), Some(PACKET_BYTES));
        assert_eq!(h.write_tone(SRC_B, 50, 3_000), Some(PACKET_BYTES));
        assert_eq!(h.poll(), Action::Keep);
    }
    assert_eq!(h.player.mixer.underruns, 0);
    // Stop feeding SRC_B while SRC_A continues.
    for _ in 0..30 {
        h.advance_clock(5 * MS);
        assert_eq!(h.write_tone(SRC_A, 100, 3_000), Some(PACKET_BYTES));
        assert_eq!(h.poll(), Action::Keep);
    }
    assert_eq!(h.player.mixer.causes.late_in_mix, 1);
    assert_eq!(h.player.mixer.underruns, 1);
    assert_eq!(h.player.mixer.active_sources()[0].underruns, 0);
    assert_eq!(h.player.mixer.active_sources()[1].underruns, 1);

    // 4. Close SRC_B and stall SRC_A alone -> exact 1 late_alone underrun.
    h.player.close(SRC_B);
    for _ in 0..25 {
        h.advance_clock(5 * MS);
        let _ = h.poll();
    }
    assert_eq!(h.player.mixer.causes.late_alone, 1);
    assert_eq!(h.player.mixer.underruns, 2);

    // 5. Refill SRC_A with samples ready in queue, then stall desktop poll for 80 ms -> 1 device_empty.
    for _ in 0..10 {
        assert_eq!(h.write_tone(SRC_A, 100, 3_000), Some(PACKET_BYTES));
    }
    let _ = h.poll();
    h.advance_clock(5 * MS);
    assert_eq!(h.poll(), Action::Keep);
    for _ in 0..6 {
        assert_eq!(h.write_tone(SRC_A, 100, 3_000), Some(PACKET_BYTES));
    }
    h.advance_clock(80 * MS);
    let _ = h.poll();
    assert_eq!(h.player.mixer.causes.device_empty, 1);
    assert_eq!(
        h.player.mixer.causes,
        Causes {
            late_alone: 1,
            late_in_mix: 1,
            device_empty: 1,
        }
    );
    assert_eq!(h.player.mixer.underruns, 3);
    let gap_causes: Vec<Option<Cause>> = h
        .player
        .mixer
        .gaps
        .iter()
        .map(|g| g.sources.iter().flatten().find_map(|s| s.cause))
        .collect();
    assert_eq!(
        gap_causes,
        vec![
            Some(Cause::LateInMix),
            Some(Cause::LateAlone),
            Some(Cause::DeviceEmpty),
        ]
    );
}

#[test]
fn mid_stream_output_disconnect_and_clean_restart_resumes_without_wedging_or_underruns() {
    let mut h = AudioHarness::new(route_for(OutputSink::Speakers, false, true));
    assert!(h.player.open(SRC_A));
    assert!(h.player.open(SRC_B));

    for _ in 0..8 {
        assert_eq!(h.write_tone(SRC_A, 100, 4_000), Some(PACKET_BYTES));
        assert_eq!(h.write_tone(SRC_B, 50, 4_000), Some(PACKET_BYTES));
    }
    assert_eq!(h.poll(), Action::Start);
    for _ in 0..60 {
        h.advance_clock(5 * MS);
        assert_eq!(h.write_tone(SRC_A, 100, 4_000), Some(PACKET_BYTES));
        assert_eq!(h.write_tone(SRC_B, 50, 4_000), Some(PACKET_BYTES));
        assert_eq!(h.poll(), Action::Keep);
    }
    assert_eq!(h.player.mixer.underruns, 0);

    // Simulate 5 back-to-back mid-stream output disconnects + clean restarts.
    let mut retry = Retry::new();
    for cycle in 0..5u64 {
        let underruns_before = h.player.mixer.underruns;

        // Disconnect mid-stream (mirrors hda::disconnect_output).
        h.player.on_output_lost();
        h.dma.fill([0; 2]);
        h.dma_pos = None;
        h.route = route_for(OutputSink::Speakers, false, false);
        assert!(retry.lose(h.now_ns));
        assert_eq!(h.player.peak, 0);
        assert_eq!(h.player.start_ahead, None);

        // Stream clients keep pushing for 600 ms while output is disconnected.
        let mut rejected = 0usize;
        for _ in 0..120 {
            h.advance_clock(5 * MS);
            if h.write_tone(SRC_A, 100, 4_000) == Some(0) {
                rejected += 1;
            }
            if h.write_tone(SRC_B, 50, 4_000) == Some(0) {
                rejected += 1;
            }
            assert_eq!(h.poll(), Action::Keep);
            assert_eq!(h.dma_pos, None);
            for s in h.player.mixer.active_sources() {
                assert!(s.queued_frames <= CAPACITY / FRAME_BYTES);
            }
        }
        assert_eq!(
            rejected, 0,
            "cycle {cycle}: client wedged during disconnect"
        );
        assert_eq!(
            h.player.mixer.underruns, underruns_before,
            "cycle {cycle}: false underrun while disconnected"
        );

        // Restart / reconnect output (mirrors hda::restart_output).
        h.player.on_output_lost();
        h.dma.fill([0; 2]);
        retry.tried(h.now_ns, Attempt::Restored);
        h.route = route_for(OutputSink::Speakers, false, true);

        let before_samples = h.heard_speakers.len();
        let mut started = false;
        for _ in 0..120 {
            h.advance_clock(5 * MS);
            assert_eq!(h.write_tone(SRC_A, 100, 4_000), Some(PACKET_BYTES));
            assert_eq!(h.write_tone(SRC_B, 50, 4_000), Some(PACKET_BYTES));
            let action = h.poll();
            if action == Action::Start {
                started = true;
            }
            if started {
                retry.playing(h.now_ns);
            }
        }
        assert!(started, "cycle {cycle}: output did not restart");
        let resumed = &h.heard_speakers[before_samples..];
        assert!(
            resumed
                .iter()
                .any(|&[l, r]| l.abs() >= 4_000 && r.abs() >= 4_000),
            "cycle {cycle}: resumed output stayed silent"
        );
        assert_eq!(
            h.player.mixer.underruns, underruns_before,
            "cycle {cycle}: startup underrun right after restart"
        );
        // Advance retry proof duration on final cycle so backoff resets cleanly.
        if cycle == 4 {
            let mut t = h.now_ns;
            for _ in 0..=(PROOF_NS / (50 * MS)) {
                t += 50 * MS;
                retry.playing(t);
            }
            assert!(retry.lose(t));
            assert!(retry.is_due(t));
        }
    }

    // Verify stalled-position watchdog triggers Action::Lost at STALL_NS.
    let stall_start = h.now_ns;
    let mut lost = false;
    for _ in 0..80 {
        h.now_ns += 5 * MS;
        if h.player.step(h.now_ns, h.route, h.dma_pos, &mut h.dma) == Action::Lost {
            lost = true;
            break;
        }
    }
    assert!(lost);
    assert!(h.now_ns - stall_start >= STALL_NS);
}

#[test]
fn deterministic_exact_silence_after_exit_and_crash_across_speakers_and_headset() {
    for sink in [OutputSink::Speakers, OutputSink::Both] {
        let headset = sink == OutputSink::Both;
        let mut h = AudioHarness::new(route_for(sink, headset, true));
        assert!(h.player.open(SRC_A));
        assert!(h.player.open(SRC_B));

        for _ in 0..8 {
            assert_eq!(h.write_tone(SRC_A, 100, 6_000), Some(PACKET_BYTES));
            assert_eq!(h.write_tone(SRC_B, 50, 6_000), Some(PACKET_BYTES));
        }
        assert_eq!(h.poll(), Action::Start);
        for _ in 0..40 {
            h.advance_clock(5 * MS);
            assert_eq!(h.write_tone(SRC_A, 100, 6_000), Some(PACKET_BYTES));
            assert_eq!(h.write_tone(SRC_B, 50, 6_000), Some(PACKET_BYTES));
            assert_eq!(h.poll(), Action::Keep);
        }
        assert!(!h.player.post_exit_silent);

        // Close SRC_B mid-stream: sibling SRC_A keeps playing with 0 exit flush and 0 underruns.
        h.player.close(SRC_B);
        assert_eq!(h.player.mixer.active_source_count(), 1);
        for _ in 0..10 {
            h.advance_clock(5 * MS);
            assert_eq!(h.write_tone(SRC_A, 100, 6_000), Some(PACKET_BYTES));
            assert_eq!(h.poll(), Action::Keep);
        }
        assert_eq!(h.player.exit_flushes, 0);
        assert_eq!(h.player.mixer.underruns, 0);

        // Crash / exit the last remaining process (SRC_A) mid-stream while DMA + headset have audio.
        h.player.close(SRC_A);
        assert_eq!(h.player.mixer.active_source_count(), 0);
        assert_eq!(h.player.peak, 0);
        // Headset queue must be empty immediately on close (zero stale tail!).
        let mut pkt = [0u8; PACKET_BYTES];
        assert_eq!(h.player.headset_packet(&mut pkt), 0);

        // Next poll flushes the entire 512 KiB DMA ring to exact [0, 0].
        assert_eq!(h.poll(), Action::Keep);
        assert_eq!(h.player.exit_flushes, 1);
        assert!(h.player.post_exit_silent);
        assert!(
            h.dma.iter().all(|&f| f == [0, 0]),
            "non-zero sample remained in DMA ring after exit"
        );

        let speaker_mark = h.heard_speakers.len();
        let headset_mark = h.heard_headset.len();
        let mut stopped = false;
        for _ in 0..60 {
            h.advance_clock(5 * MS);
            if h.poll() == Action::Stop {
                stopped = true;
                break;
            }
        }
        assert!(stopped, "DMA did not park/stop after exit");
        assert_eq!(h.dma_pos, None);
        assert!(h.player.silence_frames_after_exit >= 8_000);
        assert!(
            h.heard_speakers[speaker_mark..]
                .iter()
                .all(|&f| f == [0, 0]),
            "audible tail leaked to speakers after exit"
        );
        assert_eq!(
            h.heard_headset.len(),
            headset_mark,
            "audible tail leaked to headset after exit"
        );

        // Re-opening a fresh process resets silence_frames_after_exit and resumes clean audio.
        assert!(h.player.open(SRC_A));
        for _ in 0..8 {
            assert_eq!(h.write_tone(SRC_A, 40, 5_000), Some(PACKET_BYTES));
        }
        assert_eq!(h.poll(), Action::Start);
        assert!(!h.player.post_exit_silent);
        assert_eq!(h.player.silence_frames_after_exit, 0);
    }
}

#[test]
fn output_action_parsing_status_json_and_zero_alloc_steady_state() {
    let base = AudioConfig::default_const();

    let disc = parse_audio_http_patch(r#"{"output_action":"disconnect"}"#, base).unwrap();
    assert_eq!(disc.output_action, Some(AudioOutputAction::Disconnect));
    assert!(!disc.cfg_changed);

    let rest =
        parse_audio_http_patch(r#"{"output_action":"restart","volume_pct":90}"#, base).unwrap();
    assert_eq!(rest.output_action, Some(AudioOutputAction::Restart));
    assert!(rest.cfg_changed);
    assert_eq!(rest.cfg.volume_pct, 90);

    // 500+ adversarial probes against parse_audio_http_patch.
    let mut probes = 0usize;
    for bad in [
        r#"{"output_action":""}"#,
        r#"{"output_action":"reset"}"#,
        r#"{"output_action":"stop"}"#,
        r#"{"output_action":"DISCONNECT"}"#,
        r#"{"output_action":"restart_now"}"#,
        r#"{"output_action":"disconnect\u0000"}"#,
    ] {
        assert_eq!(
            parse_audio_http_patch(bad, base),
            Err("invalid output_action (disconnect, restart)")
        );
        probes += 1;
    }
    for bad_type in [
        r#"{"output_action":true}"#,
        r#"{"output_action":false}"#,
        r#"{"output_action":123}"#,
        r#"{"output_action":null}"#,
        r#"{"output_action":[]}"#,
        r#"{"output_action":{}}"#,
    ] {
        assert_eq!(
            parse_audio_http_patch(bad_type, base),
            Err("output_action must be string")
        );
        probes += 1;
    }
    for i in 0..512usize {
        let p = format!("{{\"output_action\":\"bad_{i}\"}}");
        assert_eq!(
            parse_audio_http_patch(&p, base),
            Err("invalid output_action (disconnect, restart)")
        );
        probes += 1;
    }
    assert!(probes >= 520);

    // Verify status JSON exposes every new telemetry field cleanly with zero steady-state allocs.
    let view = AudioStatusView {
        cfg: base,
        speakers_active: false,
        headset_active: false,
        hda_ready: true,
        hda_summary: "00:1b.0 8086:2668",
        headset_connected: false,
        mic_packets: 0,
        mic_buffered_bytes: 0,
        out_peak_pct: 0,
        mic_peak_pct: 0,
        underruns: 0,
        causes: Causes::default(),
        spare: AudioSpareCounts::default(),
        now_us: 12_345_678,
        dropped_frames: 0,
        start_ahead: Some(960),
        output: "idle",
        output_disconnects: 2,
        output_restarts: 2,
        active_sources: 0,
        frames_mixed: 192_000,
        silence_frames_after_exit: 9_600,
        exit_flushes: 1,
        post_exit_silent: true,
    };
    let mut json = String::with_capacity(2048);
    let mut h = AudioHarness::new(route_for(OutputSink::Speakers, false, true));
    assert!(h.player.open(SRC_A));
    let pcm = [1u8; PACKET_BYTES];
    for _ in 0..8 {
        assert_eq!(
            h.player.mixer.write(h.now_ns, SRC_A, &pcm),
            Some(PACKET_BYTES)
        );
    }
    assert_eq!(h.poll(), Action::Start);

    let cap_before = json.capacity();
    for _ in 0..5_000 {
        h.now_ns += 5 * MS;
        if let Some(pos) = &mut h.dma_pos {
            *pos = (*pos + PERIOD_FRAMES) % DMA_FRAMES;
        }
        let _ = h.player.mixer.write(h.now_ns, SRC_A, &pcm);
        let _ = h.player.step(h.now_ns, h.route, h.dma_pos, &mut h.dma);
        json.clear();
        write_audio_status_json_into(
            &mut json,
            &view,
            std::iter::empty(),
            |_| ("native", 0),
            std::iter::empty::<AudioStreamView<'_>>(),
        );
        let _ = parse_audio_http_patch(r#"{"output_action":"restart"}"#, base).unwrap();
    }
    assert_eq!(json.capacity(), cap_before);

    for needle in [
        "\"active_sources\":0",
        "\"exit_flushes\":1",
        "\"frames_mixed\":192000",
        "\"output_disconnects\":2",
        "\"output_restarts\":2",
        "\"post_exit_silent\":true",
        "\"silence_frames_after_exit\":9600",
    ] {
        assert!(json.contains(needle), "missing {needle} in {json}");
    }
}
