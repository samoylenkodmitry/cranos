use cranos_runtime::{audio::*, service::INVALID};
use sha2::{Digest, Sha256};

#[test]
fn audio_requires_an_exact_unambiguous_installation() {
    let row = format!("ONE.ELF {:x}", Sha256::digest(b"Music"));
    assert!(permitted(&row, "ONE.ELF", b"Music"));
    assert!(!permitted(&row, "TWO.ELF", b"Music"));
    assert!(!permitted(&row, "ONE.ELF", b"Upgrade"));
    for policy in [
        "".into(),
        format!("{row}\n{row}"),
        format!("{row} extra"),
        format!("{row}\nTWO.ELF short"),
        format!("{row}{}", " ".repeat(4096)),
    ] {
        assert!(!permitted(&policy, "ONE.ELF", b"Music"));
    }
}

#[test]
fn output_cannot_read_outside_the_submitted_stereo_frames() {
    let buffer = vec![42; FRAME_BYTES * MAX_FRAMES];
    assert_eq!(pcm(1, &buffer).unwrap(), &buffer[..4]);
    assert_eq!(pcm(MAX_FRAMES, &buffer).unwrap(), buffer);
    assert_eq!(pcm(MAX_FRAMES, &buffer[1..]), Err(INVALID));
    for count in [0, MAX_FRAMES + 1, usize::MAX] {
        assert_eq!(pcm(count, &buffer), Err(INVALID));
    }
}

#[test]
fn loopback_preserves_long_clips_clock_and_partial_tail() {
    let mut mirror = Loopback::new();
    for bytes in [MAX_FRAMES * FRAME_BYTES, PLAYBACK_BYTES] {
        let clip: Vec<u8> = (0..bytes).map(|i| (i % 251) as u8).collect();
        let mut received = Vec::new();
        mirror.start(&clip, 1);
        mirror.poll(0, |_, _| panic!("early playback"));
        for now in (1..3_000_000_000).step_by(8_333_333) {
            mirror.poll(now, |time, packet| {
                assert_eq!(
                    time,
                    1 + received.len() as u64 / PACKET_BYTES as u64 * 5_000_000
                );
                assert!(time <= now);
                received.extend_from_slice(packet);
            });
        }
        assert_eq!(received.len(), bytes);
        assert_eq!(received, clip);
        assert_eq!(mirror.skipped_frames, 0);
    }
}

#[test]
fn loopback_replaces_cancels_and_rejects_invalid_clips() {
    let mut mirror = Loopback::new();
    mirror.start(&[1; PACKET_BYTES * 2], 0);
    mirror.start(&[2; PACKET_BYTES * 2], 1);
    let mut count = 0;
    mirror.poll(1, |t, bytes| {
        assert_eq!(t, 1);
        assert_eq!(bytes, &[2; PACKET_BYTES]);
        count += 1;
    });
    assert_eq!(count, 1);
    mirror.stop();
    mirror.poll(5_000_001, |_, _| panic!("cancelled clip"));
    for invalid in [vec![1; 9], vec![2; PLAYBACK_BYTES + FRAME_BYTES]] {
        mirror.start(&invalid, 0);
        mirror.poll(1, |_, _| panic!("invalid clip"));
    }
}

#[test]
fn loopback_bounds_recovery_and_counts_late_samples_once() {
    let mut mirror = Loopback::new();
    mirror.start(&[1; PACKET_BYTES * 20], 0);
    let mut times = Vec::new();
    mirror.poll(50_000_000, |time, _| times.push(time));
    assert_eq!(times, [35_000_000, 40_000_000, 45_000_000, 50_000_000]);
    mirror.poll(50_000_000, |_, _| panic!("duplicate"));
    assert_eq!(mirror.skipped_frames, 7 * 240);
    mirror.poll(u64::MAX, |_, _| panic!("expired"));
    assert_eq!(mirror.skipped_frames, 16 * 240);
}

#[test]
fn output_sink_routing_and_scaled_mixer_obey_volume_and_mute() {
    assert_eq!(OutputSink::Auto.resolve(false, true), (true, false));
    assert_eq!(OutputSink::Auto.resolve(true, true), (false, true));
    assert_eq!(OutputSink::Auto.resolve(true, false), (false, true));
    assert_eq!(OutputSink::Both.resolve(true, true), (true, true));
    assert_eq!(OutputSink::Speakers.resolve(true, true), (true, false));
    assert_eq!(OutputSink::Headset.resolve(true, true), (false, true));

    let mut m = mixer::Mixer::new();
    let src = mixer::Source::Process(7);
    assert!(m.open(src));
    let mut pcm = Vec::new();
    for _ in 0..4 {
        pcm.extend_from_slice(&20_000i16.to_le_bytes());
        pcm.extend_from_slice(&(-10_000i16).to_le_bytes());
    }
    assert_eq!(m.write(0, src, &pcm), Some(16));

    let mut out = [[0i16; 2]; 2];
    m.admit(0, 0);
    let peak = m.render_scaled(&mut out, 50, false);
    assert_eq!(out[0], [10_000, -5_000]);
    assert_eq!(peak, 10_000);

    let peak_muted = m.render_scaled(&mut out, 80, true);
    assert_eq!(out[0], [0, 0]);
    assert_eq!(peak_muted, 0);
}

#[test]
fn system_config_round_trips_audio_settings() {
    use cranos_runtime::system_config::SystemConfig;
    let cfg = SystemConfig {
        audio: AudioConfig {
            volume_pct: 65,
            muted: true,
            output_sink: OutputSink::Both,
            mic_enabled: false,
            mic_source: MicSource::Headset,
            speakers_volume_pct: 85,
            speakers_muted: false,
            headset_volume_pct: 45,
            headset_muted: true,
        },
        ..SystemConfig::default()
    };
    let encoded = cfg.encode().expect("encode SystemConfig with audio");
    let decoded = SystemConfig::decode(&encoded).expect("decode SystemConfig with audio");
    assert_eq!(decoded.audio, cfg.audio);
}

#[test]
fn audio_config_per_sink_routing_gain_and_mixer_fanout() {
    let cfg = AudioConfig {
        volume_pct: 80,
        muted: false,
        output_sink: OutputSink::Both,
        speakers_volume_pct: 50,
        speakers_muted: false,
        headset_volume_pct: 25,
        headset_muted: false,
        ..AudioConfig::default()
    };
    assert_eq!(cfg.sink_route(true, true), (true, true));
    assert_eq!(cfg.effective_speakers_volume_pct(), 40);
    assert_eq!(cfg.effective_headset_volume_pct(), 20);

    let spk_muted = AudioConfig {
        speakers_muted: true,
        ..cfg
    };
    assert_eq!(spk_muted.sink_route(true, true), (false, true));
    assert_eq!(spk_muted.effective_speakers_volume_pct(), 0);
    assert_eq!(spk_muted.effective_headset_volume_pct(), 20);

    let vr_muted = AudioConfig {
        headset_muted: true,
        ..cfg
    };
    assert_eq!(vr_muted.sink_route(true, true), (true, false));
    assert_eq!(vr_muted.effective_speakers_volume_pct(), 40);
    assert_eq!(vr_muted.effective_headset_volume_pct(), 0);

    let mut m = mixer::Mixer::new();
    let src_guest = mixer::Source::Process(10);
    let src_vr = mixer::Source::Process(11);
    assert!(m.open(src_guest) && m.open(src_vr));
    let a: Vec<u8> = (0..4)
        .flat_map(|_| [10_000i16.to_le_bytes(), (-4_000i16).to_le_bytes()].concat())
        .collect();
    let b: Vec<u8> = (0..4)
        .flat_map(|_| [10_000i16.to_le_bytes(), (-6_000i16).to_le_bytes()].concat())
        .collect();
    assert_eq!(m.write(0, src_guest, &a), Some(16));
    assert_eq!(m.write(0, src_vr, &b), Some(16));
    m.admit(0, 0);

    let mut spk_out = [[0i16; 2]; 2];
    let mut vr_out = [[0i16; 2]; 2];
    let peak = m.render_routes(Some((&mut spk_out, 50)), Some((&mut vr_out, 25)));
    assert_eq!(spk_out, [[10_000, -5_000]; 2]);
    assert_eq!(vr_out, [[5_000, -2_500]; 2]);
    assert_eq!(peak, 10_000);
}

#[test]
fn pcm_normalizer_converts_rates_channels_and_sample_formats() {
    use pcm_format::{PcmNormalizer, PcmSpec, SampleFormat};

    assert!(PcmNormalizer::new(PcmSpec::new(0, 2, SampleFormat::S16Le)).is_none());
    assert!(PcmNormalizer::new(PcmSpec::new(48_000, 0, SampleFormat::S16Le)).is_none());
    assert!(PcmNormalizer::new(PcmSpec::new(48_000, 9, SampleFormat::S16Le)).is_none());

    // 44.1 kHz mono S16_LE continuous sine -> 48 kHz stereo S16_LE across two chunks.
    let mut norm = PcmNormalizer::new(PcmSpec::new(44_100, 1, SampleFormat::S16Le)).unwrap();
    let mut mono = Vec::new();
    for i in 0..882 {
        let phase = 2.0 * core::f64::consts::PI * 440.0 * i as f64 / 44_100.0;
        let s = (16_000.0 * phase.sin()) as i16;
        mono.extend_from_slice(&s.to_le_bytes());
    }
    let mut out1 = Vec::new();
    let mut out2 = Vec::new();
    assert!(norm.push(&mono[..441 * 2], &mut out1).is_some());
    assert!(norm.push(&mono[441 * 2..], &mut out2).is_some());
    assert!(norm.push(&[0], &mut out2).is_none());
    let total_frames = (out1.len() + out2.len()) / FRAME_BYTES;
    assert!((956..=962).contains(&total_frames), "frames={total_frames}");
    let combined = [out1, out2].concat();
    let stereo_frames: Vec<[i16; 2]> = combined
        .as_chunks::<4>()
        .0
        .iter()
        .map(|f| {
            [
                i16::from_le_bytes([f[0], f[1]]),
                i16::from_le_bytes([f[2], f[3]]),
            ]
        })
        .collect();
    assert!(stereo_frames.iter().all(|&[l, r]| l == r));
    assert!(stereo_frames.iter().any(|&[l, _]| l.abs() > 10_000));

    // 96 kHz F32_LE stereo -> 48 kHz S16_LE (2:1 downsample).
    let mut f32_norm = PcmNormalizer::new(PcmSpec::new(96_000, 2, SampleFormat::F32Le)).unwrap();
    let mut f32_in = Vec::new();
    for _ in 0..20 {
        f32_in.extend_from_slice(&0.5f32.to_le_bytes());
        f32_in.extend_from_slice(&(-0.25f32).to_le_bytes());
    }
    let mut f32_out = Vec::new();
    assert!(f32_norm.push(&f32_in, &mut f32_out).is_some());
    assert_eq!(f32_out.len(), 10 * FRAME_BYTES);
    let sample0 = i16::from_le_bytes([f32_out[0], f32_out[1]]);
    let sample1 = i16::from_le_bytes([f32_out[2], f32_out[3]]);
    assert!((sample0 - 16_383).abs() <= 2, "{sample0}");
    assert!((sample1 + 8_191).abs() <= 2, "{sample1}");

    // 48 kHz 5.1 (6ch) S32_LE folds surround cleanly into L/R without overflowing.
    let mut sur_norm = PcmNormalizer::new(PcmSpec::new(48_000, 6, SampleFormat::S32Le)).unwrap();
    let mut sur_in = Vec::new();
    for s in [
        i32::MAX / 2,
        -(i32::MAX / 2),
        i32::MAX / 4,
        0,
        i32::MAX / 4,
        -(i32::MAX / 4),
    ] {
        sur_in.extend_from_slice(&s.to_le_bytes());
    }
    let mut sur_out = Vec::new();
    assert!(sur_norm.push(&sur_in, &mut sur_out).is_some());
    assert_eq!(sur_out.len(), FRAME_BYTES);
    let l = i16::from_le_bytes([sur_out[0], sur_out[1]]);
    let r = i16::from_le_bytes([sur_out[2], sur_out[3]]);
    assert!(l > 15_000 && r < -10_000, "l={l} r={r}");
}
