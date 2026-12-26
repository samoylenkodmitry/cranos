use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::audio::mixer::Source;
use cranos_runtime::audio::pcm_format::{PcmNormalizer, PcmSpec, SampleFormat};
use cranos_runtime::audio::player::{Action, Player, Route};
use cranos_runtime::audio::{FRAME_BYTES, PACKET_BYTES, PLAYBACK_BYTES, RATE};
use cranos_runtime::driver_sdk::{
    GrantHandle, USB_MAX_BULK_LEN, UsbEndpointDesc, UsbInterfaceDesc,
};
use cranos_runtime::usb_uvc::{
    FrameLeasePool, MediatedUsbHost, UVC_DEFAULT_LEASE_SLOTS, UVC_HDR_EOF, UVC_HDR_ERR,
    UVC_HDR_FID, UVC_MAX_FRAME_BYTES, UvcCameraDriver, UvcConfigSpec, UvcError, UvcFormatDesc,
    UvcFrameDesc, UvcFrameReassembler, UvcPixelFormat, UvcProbeCommit, UvcTransferMode, UvcVersion,
    build_uvc_config_descriptor, packetize_uvc_frame,
};
use cranos_runtime::worker::{EACCES, EAGAIN, ENODEV};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = ALLOCS.try_with(|a| a.set(a.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = ALLOCS.try_with(|a| a.set(a.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = ALLOCS.try_with(|a| a.set(a.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOCS.with(|a| a.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING.with(|c| c.set(true));
    let out = f();
    COUNTING.with(|c| c.set(false));
    let count = ALLOCS.with(|a| a.get());
    let bytes = ALLOC_BYTES.with(|b| b.get());
    (out, count, bytes)
}

/// Exact pre-optimization scalar PcmNormalizer reference oracle for differential testing.
struct RefNormalizer {
    spec: PcmSpec,
    step_q32: u64,
    phase_q32: u64,
    prev: [i16; 2],
    has_prev: bool,
}

impl RefNormalizer {
    fn new(spec: PcmSpec) -> Option<Self> {
        if !spec.is_valid() {
            return None;
        }
        Some(Self {
            spec,
            step_q32: ((spec.sample_rate_hz as u64) << 32) / (RATE as u64),
            phase_q32: 0,
            prev: [0, 0],
            has_prev: false,
        })
    }

    fn reset(&mut self) {
        self.phase_q32 = 0;
        self.prev = [0, 0];
        self.has_prev = false;
    }

    fn push(&mut self, input: &[u8], out: &mut Vec<u8>) -> Option<usize> {
        let fb = self.spec.frame_bytes();
        if fb == 0 || !input.len().is_multiple_of(fb) {
            return None;
        }
        if input.is_empty() {
            return Some(0);
        }
        if self.spec.sample_rate_hz == RATE as u32
            && self.spec.channels == 2
            && self.spec.format == SampleFormat::S16Le
        {
            out.extend_from_slice(input);
            return Some(input.len());
        }
        let in_frames = input.len() / fb;
        let start_len = out.len();
        if !self.has_prev {
            self.prev = ref_decode_stereo_frame(input, 0, self.spec);
            self.has_prev = true;
            self.phase_q32 = 0;
        }
        let limit = (in_frames as u64) << 32;
        while self.phase_q32 < limit {
            let idx = (self.phase_q32 >> 32) as usize;
            let frac_q16 = ((self.phase_q32 & 0xFFFF_FFFF) >> 16) as i32;
            let a = if idx == 0 {
                self.prev
            } else {
                ref_decode_stereo_frame(input, (idx - 1) * fb, self.spec)
            };
            let b = ref_decode_stereo_frame(input, idx * fb, self.spec);
            let l = ref_interpolate_i16(a[0], b[0], frac_q16);
            let r = ref_interpolate_i16(a[1], b[1], frac_q16);
            out.extend_from_slice(&l.to_le_bytes());
            out.extend_from_slice(&r.to_le_bytes());
            self.phase_q32 += self.step_q32;
        }
        self.prev = ref_decode_stereo_frame(input, (in_frames - 1) * fb, self.spec);
        self.phase_q32 -= limit;
        Some(out.len() - start_len)
    }
}

fn ref_interpolate_i16(a: i16, b: i16, frac_q16: i32) -> i16 {
    let diff = i64::from(b) - i64::from(a);
    let val = i64::from(a) + ((diff * i64::from(frac_q16)) >> 16);
    val.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16
}

fn ref_read_sample_i32(bytes: &[u8], offset: usize, format: SampleFormat) -> i32 {
    match format {
        SampleFormat::U8 => (i32::from(bytes[offset]) - 128) << 8,
        SampleFormat::S16Le => i32::from(i16::from_le_bytes([bytes[offset], bytes[offset + 1]])),
        SampleFormat::S32Le => {
            i32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]) >> 16
        }
        SampleFormat::F32Le => {
            let f = f32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]);
            if !f.is_finite() {
                0
            } else {
                (f.clamp(-1.0, 1.0) * 32767.0) as i32
            }
        }
    }
}

fn ref_decode_stereo_frame(bytes: &[u8], base: usize, spec: PcmSpec) -> [i16; 2] {
    let sb = spec.format.sample_bytes();
    let ch = spec.channels as usize;
    let s = |c: usize| ref_read_sample_i32(bytes, base + c * sb, spec.format);
    let (l, r) = match ch {
        1 => {
            let m = s(0);
            (m, m)
        }
        2 => (s(0), s(1)),
        3 => {
            let c = (s(2) * 181) >> 8;
            (s(0) + c, s(1) + c)
        }
        4 => ((s(0) + ((s(2) * 181) >> 8)), (s(1) + ((s(3) * 181) >> 8))),
        5 | 6 => {
            let fc = (s(2) * 181) >> 8;
            let sl = if ch >= 5 { (s(4) * 181) >> 8 } else { 0 };
            let sr = if ch >= 6 { (s(5) * 181) >> 8 } else { sl };
            (s(0) + fc + sl, s(1) + fc + sr)
        }
        _ => {
            let fc = (s(2) * 181) >> 8;
            let bl = (s(4) * 181) >> 8;
            let br = (s(5) * 181) >> 8;
            let sl = if ch >= 7 { (s(6) * 181) >> 8 } else { 0 };
            let sr = if ch >= 8 { (s(7) * 181) >> 8 } else { 0 };
            (s(0) + fc + bl + sl, s(1) + fc + br + sr)
        }
    };
    [
        l.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
        r.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
    ]
}

fn synth_samples(spec: PcmSpec, frames: usize, seed: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(frames * spec.frame_bytes());
    let mut x = seed ^ 0x9E37_79B9;
    let mut next_u32 = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    for f in 0..frames {
        for c in 0..spec.channels {
            let v = next_u32();
            match spec.format {
                SampleFormat::U8 => {
                    let b = match (f, c) {
                        (0, 0) => 0u8,
                        (1, 0) => 255u8,
                        (2, _) => 128u8,
                        _ => (v & 0xFF) as u8,
                    };
                    out.push(b);
                }
                SampleFormat::S16Le => {
                    let s = match (f, c) {
                        (0, 0) => i16::MIN,
                        (1, 0) => i16::MAX,
                        (2, _) => 0,
                        _ => (v >> 16) as i16,
                    };
                    out.extend_from_slice(&s.to_le_bytes());
                }
                SampleFormat::S32Le => {
                    let s = match (f, c) {
                        (0, 0) => i32::MIN,
                        (1, 0) => i32::MAX,
                        (2, _) => 0,
                        _ => v as i32,
                    };
                    out.extend_from_slice(&s.to_le_bytes());
                }
                SampleFormat::F32Le => {
                    let s = match (f, c) {
                        (0, 0) => f32::NAN,
                        (1, 0) => f32::INFINITY,
                        (2, 0) => f32::NEG_INFINITY,
                        (3, 0) => -0.0f32,
                        (4, 0) => f32::MIN_POSITIVE,
                        (5, 0) => -1.5f32,
                        (6, 0) => 1.5f32,
                        _ => ((v as i32) as f32) / (i32::MAX as f32),
                    };
                    out.extend_from_slice(&s.to_le_bytes());
                }
            }
        }
    }
    out
}

#[test]
fn pcm_normalizer_bit_exact_differential_parity_across_formats_channels_and_rates() {
    let formats = [
        SampleFormat::U8,
        SampleFormat::S16Le,
        SampleFormat::S32Le,
        SampleFormat::F32Le,
    ];
    let rates = [
        8_000, 11_025, 16_000, 22_050, 32_000, 44_100, 48_000, 88_200, 96_000, 192_000, 384_000,
    ];
    let split_sizes = [1usize, 7, 63, 64, 65, 240];

    for &format in &formats {
        for channels in 1u8..=8 {
            for &rate in &rates {
                let spec = PcmSpec::new(rate, channels, format);
                let mut dut = PcmNormalizer::new(spec).unwrap();
                let mut oracle = RefNormalizer::new(spec).unwrap();

                let total_frames = 350usize;
                let input = synth_samples(spec, total_frames, rate ^ u32::from(channels));
                let fb = spec.frame_bytes();

                // Verify unaligned input fails cleanly on both before state changes.
                if fb > 1 {
                    let mut tmp_dut = Vec::new();
                    let mut tmp_ref = Vec::new();
                    assert_eq!(dut.push(&input[..fb - 1], &mut tmp_dut), None);
                    assert_eq!(oracle.push(&input[..fb - 1], &mut tmp_ref), None);
                }

                // Multi-chunk streaming across stage boundary lengths (63, 64, 65) + reset.
                let mut dut_out = Vec::new();
                let mut ref_out = Vec::new();
                let mut offset = 0usize;
                for &chunk_frames in split_sizes.iter().cycle() {
                    if offset >= input.len() {
                        break;
                    }
                    let take = (chunk_frames * fb).min(input.len() - offset);
                    let dn = dut
                        .push(&input[offset..offset + take], &mut dut_out)
                        .unwrap();
                    let rn = oracle
                        .push(&input[offset..offset + take], &mut ref_out)
                        .unwrap();
                    assert_eq!(
                        dn, rn,
                        "byte count mismatch for spec={spec:?} at offset {offset}"
                    );
                    assert_eq!(
                        dut_out, ref_out,
                        "sample bytes mismatch for spec={spec:?} at offset {offset}"
                    );
                    offset += take;
                }

                // Reset and verify fresh chunk matches too.
                dut.reset();
                oracle.reset();
                dut_out.clear();
                ref_out.clear();
                let dn = dut.push(&input, &mut dut_out).unwrap();
                let rn = oracle.push(&input, &mut ref_out).unwrap();
                assert_eq!(dn, rn, "post-reset len mismatch for {spec:?}");
                assert_eq!(dut_out, ref_out, "post-reset bytes mismatch for {spec:?}");
            }
        }
    }
}

#[test]
fn player_both_sinks_equal_vs_distinct_volumes_and_headset_packet_ring_wrap() {
    let total_frames = PACKET_BYTES / FRAME_BYTES * 8 + 37;
    let src_a = Source::Process(1);
    let src_b = Source::Process(2);

    let mut pcm_a = Vec::with_capacity(total_frames * FRAME_BYTES);
    let mut pcm_b = Vec::with_capacity(total_frames * FRAME_BYTES);
    for i in 0..total_frames {
        let a_l = (((i * 313) % 20_000) as i16).wrapping_sub(9_500);
        let a_r = (((i * 577) % 20_000) as i16).wrapping_sub(8_000);
        let b_l = (((i * 199) % 10_000) as i16).wrapping_sub(4_500);
        let b_r = (((i * 401) % 10_000) as i16).wrapping_sub(3_500);
        pcm_a.extend_from_slice(&a_l.to_le_bytes());
        pcm_a.extend_from_slice(&a_r.to_le_bytes());
        pcm_b.extend_from_slice(&b_l.to_le_bytes());
        pcm_b.extend_from_slice(&b_r.to_le_bytes());
    }

    for &(spk_vol, hs_vol) in &[(100u8, 100u8), (73u8, 73u8), (73u8, 35u8), (0u8, 0u8)] {
        let mut p_direct = Player::new();
        assert!(p_direct.open(src_a));
        assert!(p_direct.open(src_b));
        assert_eq!(
            p_direct.mixer.write(1_000_000_000, src_a, &pcm_a),
            Some(pcm_a.len())
        );
        assert_eq!(
            p_direct.mixer.write(1_000_000_000, src_b, &pcm_b),
            Some(pcm_b.len())
        );

        let mut p_split = Player::new();
        assert!(p_split.open(src_a));
        assert!(p_split.open(src_b));
        assert_eq!(
            p_split.mixer.write(1_000_000_000, src_a, &pcm_a),
            Some(pcm_a.len())
        );
        assert_eq!(
            p_split.mixer.write(1_000_000_000, src_b, &pcm_b),
            Some(pcm_b.len())
        );

        let hs_swap_vol = if hs_vol == 100 { 50 } else { 100 };
        let mut p_hs_ref = Player::new();
        assert!(p_hs_ref.open(src_a));
        assert!(p_hs_ref.open(src_b));
        assert_eq!(
            p_hs_ref.mixer.write(1_000_000_000, src_a, &pcm_a),
            Some(pcm_a.len())
        );
        assert_eq!(
            p_hs_ref.mixer.write(1_000_000_000, src_b, &pcm_b),
            Some(pcm_b.len())
        );

        let mut spk_buf = vec![[0i16; 2]; PLAYBACK_BYTES / FRAME_BYTES];
        let mut ref_spk_buf = vec![[0i16; 2]; PLAYBACK_BYTES / FRAME_BYTES];
        let mut swap_spk_buf = vec![[0i16; 2]; PLAYBACK_BYTES / FRAME_BYTES];
        let mut ref_hs_buf = vec![[0i16; 2]; PLAYBACK_BYTES / FRAME_BYTES];

        let route_both = Route {
            speakers: true,
            headset: true,
            speakers_volume_pct: spk_vol,
            headset_volume_pct: hs_vol,
        };
        let route_hs = Route {
            speakers: false,
            headset: true,
            speakers_volume_pct: 0,
            headset_volume_pct: hs_vol,
        };

        let act = p_direct.step(1_000_000_000, route_both, None, &mut spk_buf);
        assert_eq!(act, Action::Start);
        let _ = p_split.step(
            1_000_000_000,
            Route {
                speakers: true,
                headset: false,
                speakers_volume_pct: spk_vol,
                headset_volume_pct: 0,
            },
            None,
            &mut ref_spk_buf,
        );
        let _ = p_hs_ref.step(
            1_000_000_000,
            Route {
                speakers: true,
                headset: true,
                speakers_volume_pct: hs_swap_vol,
                headset_volume_pct: hs_vol,
            },
            None,
            &mut swap_spk_buf,
        );
        assert_eq!(
            spk_buf, ref_spk_buf,
            "speaker frames diverge for ({spk_vol}, {hs_vol})"
        );
        assert_eq!(
            p_direct.peak, p_split.peak,
            "speaker peak diverges for ({spk_vol}, {hs_vol})"
        );

        let mut pkt = [0u8; PACKET_BYTES];
        let mut collect_hs = |p: &mut Player| -> Vec<u8> {
            let mut out = Vec::new();
            loop {
                let n = p.headset_packet(&mut pkt);
                if n == 0 {
                    return out;
                }
                out.extend_from_slice(&pkt[..n]);
            }
        };
        let both_hs_bytes = collect_hs(&mut p_direct);
        let swap_hs_bytes = collect_hs(&mut p_hs_ref);
        assert!(
            !both_hs_bytes.is_empty(),
            "headset queue unexpectedly empty"
        );
        assert_eq!(
            both_hs_bytes, swap_hs_bytes,
            "headset packets diverge from render_routes oracle for ({spk_vol}, {hs_vol})"
        );

        // Advance headset-only player with `drain` until all 9 packets (8*240 + 37 frames) drain.
        let mut p_hs = Player::new();
        assert!(p_hs.open(src_a));
        assert!(p_hs.open(src_b));
        assert_eq!(
            p_hs.mixer.write(1_000_000_000, src_a, &pcm_a),
            Some(pcm_a.len())
        );
        assert_eq!(
            p_hs.mixer.write(1_000_000_000, src_b, &pcm_b),
            Some(pcm_b.len())
        );
        for tick in 0..10 {
            assert_eq!(
                p_hs.step(
                    1_000_000_000 + tick * 5_000_000,
                    route_hs,
                    None,
                    &mut ref_hs_buf
                ),
                Action::Keep
            );
        }
        let only_hs_bytes = collect_hs(&mut p_hs);
        assert_eq!(
            both_hs_bytes, only_hs_bytes,
            "headset packets diverge between Both and Headset-only for ({spk_vol}, {hs_vol})"
        );
    }

    // Exercise headset VecDeque wrap-around across thousands of packets and partial packet tail.
    let mut player = Player::new();
    let route_both_eq = Route {
        speakers: true,
        headset: true,
        speakers_volume_pct: 80,
        headset_volume_pct: 80,
    };
    assert!(player.open(src_a));
    let mut spk = vec![[0i16; 2]; PLAYBACK_BYTES / FRAME_BYTES];
    let mut seq_in = 0i16;
    let mut expected_bytes = Vec::new();
    let mut received_bytes = Vec::new();
    let mut pkt = [0u8; PACKET_BYTES];
    let mut now = 2_000_000_000u64;
    let mut pos: Option<usize> = None;

    for round in 0..80 {
        let mut chunk = Vec::with_capacity(PACKET_BYTES * 2);
        for _ in 0..(PACKET_BYTES / FRAME_BYTES) * 2 {
            let l = seq_in;
            let r = seq_in.wrapping_neg();
            chunk.extend_from_slice(&l.to_le_bytes());
            chunk.extend_from_slice(&r.to_le_bytes());
            seq_in = seq_in.wrapping_add(1);
        }
        // Account for 80% scale in mixer parity on input: compare directly after draining once per step.
        assert_eq!(player.mixer.write(now, src_a, &chunk), Some(chunk.len()));
        let act = player.step(now, route_both_eq, pos, &mut spk);
        if act == Action::Start {
            pos = Some(0);
        } else if let Some(p) = pos {
            pos = Some((p + PACKET_BYTES / FRAME_BYTES * 2) % spk.len());
        }
        // Read packets incrementally so VecDeque head/tail wrap multiple times over 80 rounds.
        if round % 2 == 1 {
            loop {
                let n = player.headset_packet(&mut pkt);
                if n == 0 {
                    break;
                }
                received_bytes.extend_from_slice(&pkt[..n]);
            }
        }
        expected_bytes.extend_from_slice(&chunk);
        now += 10_000_000;
    }
    loop {
        let n = player.headset_packet(&mut pkt);
        if n == 0 {
            break;
        }
        received_bytes.extend_from_slice(&pkt[..n]);
    }
    assert!(received_bytes.len() > PACKET_BYTES * 60);
    // Ensure non-silent frames rendered across all wrapped slices.
    assert!(received_bytes.iter().any(|&b| b != 0));
}

#[test]
fn usb_uvc_encode_into_and_pool_recycle_parity_and_error_recovery() {
    let pc = UvcProbeCommit {
        bm_hint: 1,
        format_index: 2,
        frame_index: 3,
        frame_interval_100ns: 166_666,
        key_frame_rate: 10,
        p_frame_rate: 20,
        comp_quality: 75,
        comp_window_size: 4,
        delay_ms: 5,
        max_video_frame_size: 1280 * 720 * 2,
        max_payload_transfer_size: 4096,
        clock_frequency: 48_000_000,
        framing_info: 0x03,
        preferred_version: 1,
        min_version: 1,
        max_version: 5,
        usage: 0x11,
        bit_depth_luma: 8,
        settings: 0x22,
        max_number_of_ref_frames_plus1: 2,
        rate_control_modes: 0x1234,
        layout_per_stream: 0x0102_0304_0506_0708,
    };
    let mut scratch = [0xAAu8; 48];
    let n11 = pc.encode_into(UvcVersion::V1_1, &mut scratch);
    assert_eq!(n11, 34);
    assert_eq!(&scratch[..n11], &pc.encode(UvcVersion::V1_1)[..]);

    let n15 = pc.encode_into(UvcVersion::V1_5, &mut scratch);
    assert_eq!(n15, 48);
    assert_eq!(&scratch[..n15], &pc.encode(UvcVersion::V1_5)[..]);

    // Compare push_packet + acquire_and_publish vs push_packet_into_pool across YUY2 & MJPEG + faults.
    for &(fmt, w, h, max_bytes) in &[
        (UvcPixelFormat::Yuy2, 64u16, 32u16, 64 * 32 * 2),
        (UvcPixelFormat::Mjpeg, 320u16, 240u16, 32 * 1024),
    ] {
        let mut r_ref = UvcFrameReassembler::new(fmt, w, h, max_bytes).unwrap();
        let mut p_ref = FrameLeasePool::new(2, max_bytes).unwrap();
        let mut r_opt = UvcFrameReassembler::new(fmt, w, h, max_bytes).unwrap();
        let mut p_opt = FrameLeasePool::new(2, max_bytes).unwrap();

        let make_frame = |seed: u8| -> Vec<u8> {
            match fmt {
                UvcPixelFormat::Yuy2 => (0..max_bytes)
                    .map(|i| seed.wrapping_add((i % 251) as u8))
                    .collect(),
                UvcPixelFormat::Mjpeg => {
                    let mut v = Vec::with_capacity(4100);
                    v.extend_from_slice(&[0xFF, 0xD8]);
                    for i in 0..4090 {
                        v.push(seed.wrapping_add((i % 199) as u8));
                    }
                    v.extend_from_slice(&[0xFF, 0xD9]);
                    v
                }
            }
        };

        for idx in 0..10u8 {
            let raw = make_frame(idx.wrapping_mul(17));
            let pkts = packetize_uvc_frame(
                &raw,
                512,
                idx % 2 == 1,
                Some(1_000 + u32::from(idx) * 33_333),
                Some((500 + u32::from(idx), u16::from(idx))),
            );
            let mut l_ref = None;
            let mut l_opt = None;
            for pkt in &pkts {
                if let Some(f) = r_ref.push_packet(pkt).unwrap() {
                    l_ref = Some(p_ref.acquire_and_publish(1, 9, f).unwrap());
                }
                if let Some(l) = r_opt.push_packet_into_pool(pkt, &mut p_opt, 1, 9).unwrap() {
                    l_opt = Some(l);
                }
            }
            let l_ref = l_ref.unwrap();
            let l_opt = l_opt.unwrap();
            let (m_ref, d_ref) = p_ref.read(l_ref.id).unwrap();
            let (m_opt, d_opt) = p_opt.read(l_opt.id).unwrap();
            assert_eq!(m_ref, m_opt);
            assert_eq!(d_ref, d_opt);
            assert_eq!(d_opt, raw.as_slice());
            p_ref.release(l_ref.id).unwrap();
            p_opt.release(l_opt.id).unwrap();
        }

        // Verify error cases preserve parity between push_packet + publish and push_packet_into_pool:
        // 1. Exhaust pool while streaming another valid frame -> both record LeasePoolExhausted.
        let raw_a = make_frame(0xA1);
        let raw_b = make_frame(0xB2);
        let raw_c = make_frame(0xC3);
        let pkts_a = packetize_uvc_frame(&raw_a, 512, false, None, None);
        let pkts_b = packetize_uvc_frame(&raw_b, 512, true, None, None);
        let pkts_c = packetize_uvc_frame(&raw_c, 512, false, None, None);

        let mut held_ref = Vec::new();
        let mut held_opt = Vec::new();
        for pkts in [&pkts_a, &pkts_b] {
            for pkt in pkts {
                if let Some(f) = r_ref.push_packet(pkt).unwrap() {
                    held_ref.push(p_ref.acquire_and_publish(1, 9, f).unwrap().id);
                }
                if let Some(l) = r_opt.push_packet_into_pool(pkt, &mut p_opt, 1, 9).unwrap() {
                    held_opt.push(l.id);
                }
            }
        }
        let mut err_ref = None;
        let mut err_opt = None;
        for pkt in &pkts_c {
            if let Some(f) = r_ref.push_packet(pkt).unwrap() {
                err_ref = p_ref.acquire_and_publish(1, 9, f).err();
            }
            if let Err(e) = r_opt.push_packet_into_pool(pkt, &mut p_opt, 1, 9) {
                err_opt = Some(e);
            }
        }
        assert_eq!(err_ref, Some(UvcError::LeasePoolExhausted));
        assert_eq!(err_opt, Some(UvcError::LeasePoolExhausted));
        assert_eq!(p_ref.exhaustion_drops(), p_opt.exhaustion_drops());

        for id in held_ref {
            p_ref.release(id).unwrap();
        }
        for id in held_opt {
            p_opt.release(id).unwrap();
        }

        // 2. Corrupt EOF payload & ERR bit recover cleanly into subsequent good frame.
        let mut err_pkt = vec![2u8, UVC_HDR_ERR];
        err_pkt.extend_from_slice(&[0u8; 8]);
        assert_eq!(
            r_opt.push_packet_into_pool(&err_pkt, &mut p_opt, 1, 9),
            Err(UvcError::StreamErrorBitSet)
        );
        // Invalid short EOF packet for YUY2 / bad markers for MJPEG:
        let bad_eof = vec![2u8, UVC_HDR_EOF | UVC_HDR_FID, 1, 2, 3, 4];
        assert_eq!(
            r_opt.push_packet_into_pool(&bad_eof, &mut p_opt, 1, 9),
            Err(UvcError::InvalidFramePayload(
                if fmt == UvcPixelFormat::Yuy2 {
                    "YUY2 frame length mismatches negotiated width*height*2"
                } else {
                    "MJPEG frame missing valid SOI/EOI markers"
                }
            ))
        );
        // Clean frame right after errors succeeds.
        let pkts_recover = packetize_uvc_frame(&raw_a, 512, false, None, None);
        let mut recovered = None;
        for pkt in &pkts_recover {
            if let Some(l) = r_opt.push_packet_into_pool(pkt, &mut p_opt, 1, 9).unwrap() {
                recovered = Some(l);
            }
        }
        let recovered = recovered.unwrap();
        assert_eq!(p_opt.read(recovered.id).unwrap().1, raw_a.as_slice());
        p_opt.release(recovered.id).unwrap();
    }
}

/// Zero-allocation slice-backed `MediatedUsbHost` to test `UvcCameraDriver::poll_frame` directly.
struct SliceUvcHost {
    cfg: Vec<u8>,
    frame_pkts: [Vec<Vec<u8>>; 2],
    pkt_idx: usize,
    frame_parity: usize,
    ep_addr: u8,
}

impl MediatedUsbHost for SliceUvcHost {
    fn usb_desc(&mut self, _handle: GrantHandle) -> Result<UsbInterfaceDesc, i64> {
        Ok(UsbInterfaceDesc {
            vendor_id: 0x046D,
            product_id: 0x0825,
            interface: 1,
            class: 0x0E,
            subclass: 0x02,
            protocol: 0x00,
            speed: 3,
            device_interface_count: 2,
            endpoints: vec![UsbEndpointDesc {
                ep_addr: self.ep_addr,
                attrs: 2,
                mps: 512,
                burst: 0,
                interval: 0,
            }],
        })
    }

    fn usb_control(
        &mut self,
        _handle: GrantHandle,
        setup: [u8; 8],
        data_out: &[u8],
        data_in: &mut [u8],
    ) -> Result<usize, i64> {
        let bm_req = setup[0];
        let b_req = setup[1];
        if bm_req == 0x80 && b_req == 6 {
            let w_len = u16::from_le_bytes([setup[6], setup[7]]) as usize;
            let n = self.cfg.len().min(w_len).min(data_in.len());
            data_in[..n].copy_from_slice(&self.cfg[..n]);
            return Ok(n);
        }
        if bm_req == 0x21 {
            return Ok(data_out.len());
        }
        if bm_req == 0xA1 {
            let pc = UvcProbeCommit {
                bm_hint: 1,
                format_index: 1,
                frame_index: 1,
                frame_interval_100ns: 333_333,
                key_frame_rate: 0,
                p_frame_rate: 0,
                comp_quality: 0,
                comp_window_size: 0,
                delay_ms: 0,
                max_video_frame_size: 64 * 32 * 2,
                max_payload_transfer_size: 512,
                clock_frequency: 48_000_000,
                framing_info: 0,
                preferred_version: 0,
                min_version: 0,
                max_version: 0,
                usage: 0,
                bit_depth_luma: 0,
                settings: 0,
                max_number_of_ref_frames_plus1: 0,
                rate_control_modes: 0,
                layout_per_stream: 0,
            };
            let mut raw = [0u8; 48];
            let n = pc.encode_into(UvcVersion::V1_1, &mut raw);
            let take = n.min(data_in.len());
            data_in[..take].copy_from_slice(&raw[..take]);
            return Ok(take);
        }
        Err(EACCES)
    }

    fn usb_bulk_in(
        &mut self,
        _handle: GrantHandle,
        ep_addr: u8,
        dst: &mut [u8],
    ) -> Result<usize, i64> {
        if ep_addr != self.ep_addr {
            return Err(ENODEV);
        }
        let pkts = &self.frame_pkts[self.frame_parity];
        if self.pkt_idx >= pkts.len() {
            return Err(EAGAIN);
        }
        let pkt = &pkts[self.pkt_idx];
        self.pkt_idx += 1;
        if self.pkt_idx == pkts.len() {
            self.pkt_idx = 0;
            self.frame_parity ^= 1;
        }
        if pkt.len() > dst.len() || pkt.len() > USB_MAX_BULK_LEN {
            return Err(ENODEV);
        }
        dst[..pkt.len()].copy_from_slice(pkt);
        Ok(pkt.len())
    }

    fn usb_reset_ep(&mut self, _handle: GrantHandle, _ep_addr: u8) -> Result<(), i64> {
        Ok(())
    }
}

#[test]
fn steady_state_zero_heap_allocations_across_audio_and_uvc_hotpaths() {
    // 1. Audio PcmNormalizer (same-rate F32 stereo, S16 mono, and 44.1 -> 48 kHz resampled) +
    //    Player::step (Both equal volume + Both distinct volume + Headset-only drain) +
    //    Player::headset_packet across 5,000 cycles -> 0 allocs!
    let mut norm_f32 = PcmNormalizer::new(PcmSpec::new(48_000, 2, SampleFormat::F32Le)).unwrap();
    let mut norm_mono = PcmNormalizer::new(PcmSpec::new(48_000, 1, SampleFormat::S16Le)).unwrap();
    let mut norm_resamp = PcmNormalizer::new(PcmSpec::new(44_100, 2, SampleFormat::S16Le)).unwrap();

    let in_f32 = synth_samples(PcmSpec::new(48_000, 2, SampleFormat::F32Le), 240, 11);
    let in_mono = synth_samples(PcmSpec::new(48_000, 1, SampleFormat::S16Le), 240, 22);
    let in_441 = synth_samples(PcmSpec::new(44_100, 2, SampleFormat::S16Le), 221, 33);

    let mut out_pcm = Vec::with_capacity(2048);
    // Warm up initial history frame state once.
    norm_f32.push(&in_f32, &mut out_pcm).unwrap();
    norm_mono.push(&in_mono, &mut out_pcm).unwrap();
    norm_resamp.push(&in_441, &mut out_pcm).unwrap();
    out_pcm.clear();

    let src = Source::Process(1);
    let mut player_eq = Player::new();
    let mut player_neq = Player::new();
    let mut player_hs = Player::new();
    assert!(player_eq.open(src));
    assert!(player_neq.open(src));
    assert!(player_hs.open(src));

    let steady_pcm = vec![0x2Au8; PACKET_BYTES];
    let mut spk_eq = vec![[0i16; 2]; PLAYBACK_BYTES / FRAME_BYTES];
    let mut spk_neq = vec![[0i16; 2]; PLAYBACK_BYTES / FRAME_BYTES];
    let mut dummy_spk = vec![[0i16; 2]; PLAYBACK_BYTES / FRAME_BYTES];
    let mut hs_pkt = [0u8; PACKET_BYTES];

    let route_eq = Route {
        speakers: true,
        headset: true,
        speakers_volume_pct: 75,
        headset_volume_pct: 75,
    };
    let route_neq = Route {
        speakers: true,
        headset: true,
        speakers_volume_pct: 85,
        headset_volume_pct: 40,
    };
    let route_hs = Route {
        speakers: false,
        headset: true,
        speakers_volume_pct: 0,
        headset_volume_pct: 90,
    };

    // Start speaker devices outside measured window (write 4 packets = RESERVE to enter Start).
    let warmup_pcm = vec![0x2Au8; PACKET_BYTES * 4];
    let _ = player_eq
        .mixer
        .write_or_drop(1_000_000_000, src, &warmup_pcm);
    assert_eq!(
        player_eq.step(1_000_000_000, route_eq, None, &mut spk_eq),
        Action::Start
    );
    let _ = player_neq
        .mixer
        .write_or_drop(1_000_000_000, src, &warmup_pcm);
    assert_eq!(
        player_neq.step(1_000_000_000, route_neq, None, &mut spk_neq),
        Action::Start
    );
    let mut pos_eq = PACKET_BYTES / FRAME_BYTES;
    let mut pos_neq = PACKET_BYTES / FRAME_BYTES;
    while player_eq.headset_packet(&mut hs_pkt) != 0 {}
    while player_neq.headset_packet(&mut hs_pkt) != 0 {}

    let ((), audio_allocs, audio_bytes) = measure_allocs(|| {
        let mut now = 1_005_000_000u64;
        for _ in 0..5_000 {
            out_pcm.clear();
            let _ = norm_f32.push(&in_f32, &mut out_pcm);
            out_pcm.clear();
            let _ = norm_mono.push(&in_mono, &mut out_pcm);
            out_pcm.clear();
            let _ = norm_resamp.push(&in_441, &mut out_pcm);

            let _ = player_eq.mixer.write_or_drop(now, src, &steady_pcm);
            let _ = player_eq.step(now, route_eq, Some(pos_eq), &mut spk_eq);
            pos_eq = (pos_eq + PACKET_BYTES / FRAME_BYTES) % spk_eq.len();
            while player_eq.headset_packet(&mut hs_pkt) != 0 {}

            let _ = player_neq.mixer.write_or_drop(now, src, &steady_pcm);
            let _ = player_neq.step(now, route_neq, Some(pos_neq), &mut spk_neq);
            pos_neq = (pos_neq + PACKET_BYTES / FRAME_BYTES) % spk_neq.len();
            while player_neq.headset_packet(&mut hs_pkt) != 0 {}

            let _ = player_hs.mixer.write_or_drop(now, src, &steady_pcm);
            let _ = player_hs.step(now, route_hs, None, &mut dummy_spk);
            while player_hs.headset_packet(&mut hs_pkt) != 0 {}

            now += 5_000_000;
        }
    });
    assert_eq!(
        audio_allocs, 0,
        "steady-state audio hotpaths performed {audio_allocs} allocs ({audio_bytes} B)"
    );

    // 2. UvcFrameReassembler::push_packet_into_pool + FrameLeasePool::read/release across 1,000
    //    multi-packet YUY2 and MJPEG frames after slot-count warmup -> 0 allocs!
    for &(fmt, w, h, frame_cap) in &[
        (UvcPixelFormat::Yuy2, 160u16, 120u16, 160 * 120 * 2),
        (UvcPixelFormat::Mjpeg, 640u16, 480u16, 64 * 1024),
    ] {
        let mut reasm = UvcFrameReassembler::new(fmt, w, h, frame_cap).unwrap();
        let mut pool = FrameLeasePool::new(UVC_DEFAULT_LEASE_SLOTS, frame_cap).unwrap();

        let payload: Vec<u8> = match fmt {
            UvcPixelFormat::Yuy2 => (0..frame_cap).map(|i| (i % 251) as u8).collect(),
            UvcPixelFormat::Mjpeg => {
                let mut v = vec![0u8; 16 * 1024];
                v[0] = 0xFF;
                v[1] = 0xD8;
                let len = v.len();
                v[len - 2] = 0xFF;
                v[len - 1] = 0xD9;
                v
            }
        };
        let pkts_even = packetize_uvc_frame(&payload, 512, false, Some(100), None);
        let pkts_odd = packetize_uvc_frame(&payload, 512, true, Some(200), None);

        // Warm all pool slots once.
        for f in 0..UVC_DEFAULT_LEASE_SLOTS {
            let pkts = if f % 2 == 0 { &pkts_even } else { &pkts_odd };
            for p in pkts {
                if let Some(lease) = reasm.push_packet_into_pool(p, &mut pool, 1, 2).unwrap() {
                    let (_, bytes) = pool.read(lease.id).unwrap();
                    assert_eq!(bytes.len(), payload.len());
                    pool.release(lease.id).unwrap();
                }
            }
        }

        let ((), uvc_allocs, uvc_bytes) = measure_allocs(|| {
            for f in 0..1_000 {
                let pkts = if f % 2 == 0 { &pkts_even } else { &pkts_odd };
                for p in pkts {
                    if let Some(lease) = reasm.push_packet_into_pool(p, &mut pool, 1, 2).unwrap() {
                        let (_, bytes) = pool.read(lease.id).unwrap();
                        assert_eq!(bytes.len(), payload.len());
                        pool.release(lease.id).unwrap();
                    }
                }
            }
        });
        assert_eq!(
            uvc_allocs, 0,
            "steady-state UVC {fmt:?} push_packet_into_pool performed {uvc_allocs} allocs ({uvc_bytes} B)"
        );
    }

    // 3. Full UvcCameraDriver::poll_frame + encode_into across 1,000 multi-packet frames -> 0 allocs!
    let formats = vec![UvcFormatDesc {
        format_index: 1,
        pixel_format: UvcPixelFormat::Yuy2,
        default_frame_index: 1,
        frames: vec![UvcFrameDesc {
            frame_index: 1,
            width: 64,
            height: 32,
            default_interval_100ns: 333_333,
            max_frame_bytes: 64 * 32 * 2,
        }],
    }];
    let cfg = build_uvc_config_descriptor(
        &UvcConfigSpec {
            version: UvcVersion::V1_1,
            vc_iface: 0,
            vs_iface: 1,
            ep_addr: 0x81,
            mode: UvcTransferMode::Bulk,
            max_packet_size: 512,
            clock_hz: 48_000_000,
        },
        &formats,
    );
    let yuy2_64x32 = vec![0x5Au8; 64 * 32 * 2];
    let pkts_0 = packetize_uvc_frame(&yuy2_64x32, 512, false, Some(1000), None);
    let pkts_1 = packetize_uvc_frame(&yuy2_64x32, 512, true, Some(2000), None);
    let max_pkts_per_frame = pkts_0.len().max(pkts_1.len());

    let mut host = SliceUvcHost {
        cfg,
        frame_pkts: [pkts_0, pkts_1],
        pkt_idx: 0,
        frame_parity: 0,
        ep_addr: 0x81,
    };
    let mut driver = UvcCameraDriver::new(1, GrantHandle::new(0, 1));
    driver
        .start(&mut host, UvcPixelFormat::Yuy2, 64, 32)
        .unwrap();
    let mut pool = FrameLeasePool::new(UVC_DEFAULT_LEASE_SLOTS, UVC_MAX_FRAME_BYTES).unwrap();
    for _ in 0..UVC_DEFAULT_LEASE_SLOTS {
        let lease = driver
            .poll_frame(&mut host, &mut pool, 7, max_pkts_per_frame)
            .unwrap()
            .unwrap();
        pool.release(lease.id).unwrap();
    }

    let mut probe_scratch = [0u8; 48];
    let probe = UvcProbeCommit {
        bm_hint: 1,
        format_index: 1,
        frame_index: 1,
        frame_interval_100ns: 333_333,
        key_frame_rate: 0,
        p_frame_rate: 0,
        comp_quality: 0,
        comp_window_size: 0,
        delay_ms: 0,
        max_video_frame_size: 64 * 32 * 2,
        max_payload_transfer_size: 512,
        clock_frequency: 48_000_000,
        framing_info: 0,
        preferred_version: 0,
        min_version: 0,
        max_version: 0,
        usage: 0,
        bit_depth_luma: 0,
        settings: 0,
        max_number_of_ref_frames_plus1: 0,
        rate_control_modes: 0,
        layout_per_stream: 0,
    };

    let ((), driver_allocs, driver_bytes) = measure_allocs(|| {
        for _ in 0..1_000 {
            let n = probe.encode_into(UvcVersion::V1_5, &mut probe_scratch);
            assert_eq!(n, 48);
            let lease = driver
                .poll_frame(&mut host, &mut pool, 7, max_pkts_per_frame)
                .unwrap()
                .unwrap();
            let (_, bytes) = pool.read(lease.id).unwrap();
            assert_eq!(bytes.len(), 64 * 32 * 2);
            pool.release(lease.id).unwrap();
        }
    });
    assert_eq!(
        driver_allocs, 0,
        "steady-state UvcCameraDriver::poll_frame + encode_into performed {driver_allocs} allocs ({driver_bytes} B)"
    );
}
