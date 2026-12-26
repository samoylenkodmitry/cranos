use core::cell::Cell;
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};

use cranos_runtime::audio::FRAME_BYTES;
use cranos_runtime::audio::mic::{MIC_CAPACITY_BYTES, MicBuffer};
use cranos_runtime::audio::mixer::{CAPACITY, CHUNK_FRAMES, Mixer, Source};

struct CountingAllocator;

thread_local! {
    static COUNT_HOT_ALLOCS: Cell<bool> = const { Cell::new(false) };
}

static HOT_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_HOT_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            HOT_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNT_HOT_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            HOT_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_HOT_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            HOT_REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

const REF_BLOCK: usize = 64;
const REF_QUIET: usize = 48_000;

fn ref_factor(pct: u8, muted: bool) -> i16 {
    if muted {
        0
    } else {
        (i32::from(pct.min(100)) * (1 << 14) / 100) as i16
    }
}

struct RefQueue {
    samples: VecDeque<u8>,
    started: bool,
    quiet: usize,
    gain_pct: u8,
    muted: bool,
}

impl RefQueue {
    fn new(gain_pct: u8, muted: bool) -> Self {
        Self {
            samples: VecDeque::with_capacity(CAPACITY),
            started: false,
            quiet: 0,
            gain_pct,
            muted,
        }
    }

    fn admit(&mut self) {
        if !self.started {
            let (front, back) = self.samples.as_slices();
            let quiet = |b: &[u8]| b.iter().take_while(|&&x| x == 0).count();
            let mut zeros = quiet(front);
            if zeros == front.len() {
                zeros += quiet(back);
            }
            self.samples.drain(..zeros / FRAME_BYTES * FRAME_BYTES);
            if !self.samples.is_empty() {
                self.started = true;
            }
        }
    }

    fn add_to(&mut self, sums: &mut [[i32; 2]]) {
        let count = (self.samples.len() / FRAME_BYTES).min(sums.len());
        self.started = count == sums.len();
        let mut bytes = [0u8; REF_BLOCK * FRAME_BYTES];
        let slice = &mut bytes[..count * FRAME_BYTES];
        for b in slice.iter_mut() {
            *b = self.samples.pop_front().unwrap_or(0);
        }
        let all_zero = slice.iter().all(|&b| b == 0);
        self.quiet = if all_zero { self.quiet + count } else { 0 };
        self.started &= self.quiet < REF_QUIET;
        let gain = ref_factor(self.gain_pct, self.muted);
        let (pairs, _) = slice.as_chunks::<2>();
        for (sum, &sample) in sums.as_flattened_mut().iter_mut().zip(pairs) {
            let s = i16::from_le_bytes(sample);
            *sum += (i32::from(s) * i32::from(gain)) >> 14;
        }
    }
}

fn ref_scale_mix_into(dst: &mut [[i16; 2]], sums: &[[i32; 2]], vol_pct: u8, peak: &mut u16) {
    let master = i32::from(vol_pct.min(100));
    for (frame, sum) in dst.iter_mut().zip(sums) {
        *frame = sum.map(|x| {
            let x = if master == 100 { x } else { x * master / 100 };
            let clamped = x.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            *peak = (*peak).max(clamped.unsigned_abs());
            clamped
        });
    }
}

fn ref_render_routes(
    queues: &mut [RefQueue],
    speakers: Option<(&mut [[i16; 2]], u8)>,
    headset: Option<(&mut [[i16; 2]], u8)>,
) -> u16 {
    let mut spk = speakers;
    let mut vr = headset;
    let spk_len = spk.as_ref().map_or(0, |(b, _)| b.len());
    let vr_len = vr.as_ref().map_or(0, |(b, _)| b.len());
    let n_frames = spk_len.max(vr_len);
    let mut peak = 0u16;
    let mut offset = 0;
    while offset < n_frames {
        let chunk = (n_frames - offset).min(REF_BLOCK);
        let mut sums = [[0i32; 2]; REF_BLOCK];
        let sums = &mut sums[..chunk];
        for q in queues.iter_mut().filter(|q| q.started) {
            q.add_to(sums);
        }
        if let Some((buf, vol)) = spk.as_mut()
            && offset < buf.len()
        {
            let end = (offset + chunk).min(buf.len());
            ref_scale_mix_into(
                &mut buf[offset..end],
                &sums[..end - offset],
                *vol,
                &mut peak,
            );
        }
        if let Some((buf, vol)) = vr.as_mut()
            && offset < buf.len()
        {
            let end = (offset + chunk).min(buf.len());
            ref_scale_mix_into(
                &mut buf[offset..end],
                &sums[..end - offset],
                *vol,
                &mut peak,
            );
        }
        offset += chunk;
    }
    peak
}

#[test]
fn exhaustive_all_i16_samples_across_all_volumes_are_bit_exact() {
    // Prepare one continuous PCM chunk buffer holding all 65,536 i16 sample values across frames.
    const FRAMES_PER_CHUNK: usize = CHUNK_FRAMES;
    const TOTAL_SAMPLES: usize = 65_536;
    const TOTAL_FRAMES: usize = TOTAL_SAMPLES / 2;
    let mut chunks = Vec::new();
    let mut buf = Vec::with_capacity(FRAMES_PER_CHUNK * FRAME_BYTES);
    for pair in 0..TOTAL_FRAMES {
        let l = (i16::MIN as i32 + (pair as i32) * 2) as i16;
        let r = (i16::MIN as i32 + (pair as i32) * 2 + 1) as i16;
        buf.extend_from_slice(&l.to_le_bytes());
        buf.extend_from_slice(&r.to_le_bytes());
        if buf.len() == FRAMES_PER_CHUNK * FRAME_BYTES || pair + 1 == TOTAL_FRAMES {
            chunks.push(core::mem::take(&mut buf));
        }
    }

    let mut mixer = Mixer::new();
    let src = Source::Process(1);
    assert!(mixer.open(src));

    // Render 2,400-frame chunks for every single vol_pct in 0..=100, sweeping all 65,536 i16 values.
    let mut actual = vec![[0i16; 2]; CHUNK_FRAMES];
    for vol in 0u8..=100 {
        let mut ref_peak = 0u16;
        let mut actual_peak = 0u16;
        for chunk in &chunks {
            let frames = chunk.len() / FRAME_BYTES;
            assert_eq!(mixer.write(0, src, chunk), Some(chunk.len()));
            mixer.admit(0, 0);
            let p = mixer.render_scaled(&mut actual[..frames], vol, false);
            actual_peak = actual_peak.max(p);

            let master = i32::from(vol);
            let (frames_4b, _) = chunk.as_chunks::<FRAME_BYTES>();
            for (idx, &pair) in frames_4b.iter().enumerate() {
                let l = i32::from(i16::from_le_bytes([pair[0], pair[1]]));
                let r = i32::from(i16::from_le_bytes([pair[2], pair[3]]));
                let exp_l = if vol == 100 { l } else { (l * master) / 100 } as i16;
                let exp_r = if vol == 100 { r } else { (r * master) / 100 } as i16;
                ref_peak = ref_peak.max(exp_l.unsigned_abs()).max(exp_r.unsigned_abs());
                assert_eq!(actual[idx], [exp_l, exp_r], "vol={vol} idx={idx}");
            }
        }
        assert_eq!(actual_peak, ref_peak, "peak mismatch at vol={vol}");
    }
}

#[test]
fn multi_source_saturation_and_ring_wrap_dual_sink_match_reference_bit_for_bit() {
    let mut mixer = Mixer::new();
    let mut refs = Vec::new();
    let specs = [
        (1u64, 100u8, false),
        (2, 100, false),
        (3, 87, false),
        (4, 33, false),
        (5, 0, false),
        (6, 95, true),
        (7, 100, false), // silent stream that transitions to quiet leave
        (8, 1, false),
    ];
    for &(id, gain, muted) in &specs {
        let s = Source::Process(id);
        assert!(mixer.open(s));
        assert!(mixer.set_source_gain(s, gain, muted));
        refs.push(RefQueue::new(gain, muted));
    }

    let make_pcm = |seed: u64, frames: usize, all_zero: bool| -> Vec<u8> {
        if all_zero {
            return vec![0; frames * FRAME_BYTES];
        }
        let mut s = seed | 1;
        let mut out = Vec::with_capacity(frames * FRAME_BYTES);
        for _ in 0..frames {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let l = s as i16; // Full range including +/-32768 saturation sums across 8 sources
            let r = (s >> 16) as i16;
            out.extend_from_slice(&l.to_le_bytes());
            out.extend_from_slice(&r.to_le_bytes());
        }
        out
    };

    // Exercise 60 rounds (exceeding CAPACITY * 2) to repeatedly cross VecDeque ring boundaries
    // and trigger QUIET auto-leave on source 7, testing asymmetric speakers/headset lengths & all volume regimes.
    let sink_vols = [
        (100u8, 73u8),
        (0, 100),
        (100, 0),
        (41, 99),
        (0, 0),
        (17, 100),
    ];
    for round in 0..60usize {
        let n_frames = 1280 + (round % 5) * 19; // Odd frame counts across BLOCK=64 boundaries
        for (idx, &(id, _, _)) in specs.iter().enumerate() {
            let zero = idx == 6 || (idx == 0 && round % 4 == 2);
            let write_frames = if idx == 7 && round % 9 == 4 {
                n_frames / 2
            } else {
                n_frames
            };
            let pcm = make_pcm(1000 + round as u64 * 17 + id, write_frames, zero);
            let wrote = mixer.write(round as u64 * 20_000_000, Source::Process(id), &pcm);
            if wrote == Some(pcm.len()) {
                refs[idx].samples.extend(&pcm);
            }
        }
        mixer.admit(round as u64 * 20_000_000, 0);
        for r in &mut refs {
            r.admit();
        }

        let (spk_vol, vr_vol) = sink_vols[round % sink_vols.len()];
        let vr_frames = if round % 3 == 0 {
            n_frames - 37
        } else {
            n_frames
        };
        let mut spk_actual = vec![[0i16; 2]; n_frames];
        let mut vr_actual = vec![[0i16; 2]; vr_frames];
        let mut spk_ref = vec![[0i16; 2]; n_frames];
        let mut vr_ref = vec![[0i16; 2]; vr_frames];

        let p_act = mixer.render_routes(
            Some((&mut spk_actual, spk_vol)),
            Some((&mut vr_actual, vr_vol)),
        );
        let p_ref = ref_render_routes(
            &mut refs,
            Some((&mut spk_ref, spk_vol)),
            Some((&mut vr_ref, vr_vol)),
        );
        assert_eq!(p_act, p_ref, "peak mismatch on round {round}");
        assert_eq!(spk_actual, spk_ref, "speakers mismatch on round {round}");
        assert_eq!(vr_actual, vr_ref, "headset mismatch on round {round}");
    }
}

#[test]
fn zero_heap_allocations_in_steady_state_mixing_and_mic() {
    let mut mixer = Mixer::new();
    for id in 1..=8u64 {
        assert!(mixer.open(Source::Process(id)));
    }
    assert!(mixer.set_source_gain(Source::Process(2), 55, false));
    assert!(mixer.set_source_gain(Source::Process(3), 100, true));

    let packet = [0x2Au8; 240 * FRAME_BYTES];
    let silent_packet = [0u8; 240 * FRAME_BYTES];
    let mut spk = [[0i16; 2]; 240];
    let mut vr = [[0i16; 2]; 240];
    let mut mic = MicBuffer::new();
    let mut mic_out = [0u8; 240 * FRAME_BYTES];

    // Warm up pre-reserved buffers before arming the allocation counter.
    for id in 1..=8u64 {
        let p = if id == 4 { &silent_packet } else { &packet };
        assert_eq!(
            mixer.write_or_drop(0, Source::Process(id), p),
            Some(p.len())
        );
    }
    mixer.admit(0, 0);
    let _ = mixer.render_routes(Some((&mut spk, 73)), Some((&mut vr, 100)));
    mic.push_pcm(&packet);
    assert_eq!(mic.read_pcm(&mut mic_out), packet.len());

    // Ensure TLS gate slot is materialized before counting.
    COUNT_HOT_ALLOCS.with(|c| c.set(false));
    HOT_ALLOC_CALLS.store(0, Ordering::SeqCst);
    HOT_REALLOC_CALLS.store(0, Ordering::SeqCst);
    COUNT_HOT_ALLOCS.with(|c| c.set(true));

    for tick in 1..=10_000u64 {
        let now = tick * 5_000_000;
        for id in 1..=8u64 {
            let p = if id == 4 { &silent_packet } else { &packet };
            let _ = mixer.write_or_drop(now, Source::Process(id), p);
        }
        mixer.admit(now, 0);
        let vol = ((tick % 101) as u8).max(1);
        let _ = mixer.render_routes(Some((&mut spk, vol)), Some((&mut vr, 100)));
        mic.push_pcm(&packet);
        let _ = mic.read_pcm(&mut mic_out);
    }

    COUNT_HOT_ALLOCS.with(|c| c.set(false));
    assert_eq!(
        HOT_ALLOC_CALLS.load(Ordering::SeqCst),
        0,
        "unexpected hot-path heap allocs"
    );
    assert_eq!(
        HOT_REALLOC_CALLS.load(Ordering::SeqCst),
        0,
        "unexpected hot-path reallocs"
    );
}

#[test]
fn mic_buffer_ring_wrap_odd_read_and_overflow_behave_identically() {
    let mut mic = MicBuffer::new();
    let chunk: Vec<u8> = (0..(MIC_CAPACITY_BYTES - 1024) / 2)
        .flat_map(|i| (((i * 97) % 30_000) as i16 - 15_000).to_le_bytes())
        .collect();
    mic.push_pcm(&chunk);

    // Odd-sized read destination rounds down cleanly to whole 16-bit samples.
    let mut odd_dst = vec![0u8; 4097];
    assert_eq!(mic.read_pcm(&mut odd_dst), 4096);
    assert_eq!(&odd_dst[..4096], &chunk[..4096]);

    // Push across wraparound seam of the internal VecDeque.
    let tail_pcm: Vec<u8> = (0..2048)
        .flat_map(|i| (-25_000i16 + (i as i16) * 10).to_le_bytes())
        .collect();
    mic.push_pcm(&tail_pcm);
    assert_eq!(mic.peak, 25_000);

    let mut expected = Vec::new();
    expected.extend_from_slice(&chunk[4096..]);
    expected.extend_from_slice(&tail_pcm);
    let expected_tail = if expected.len() > MIC_CAPACITY_BYTES {
        &expected[expected.len() - MIC_CAPACITY_BYTES..]
    } else {
        &expected[..]
    };

    let mut full_out = vec![0u8; MIC_CAPACITY_BYTES];
    let read = mic.read_pcm(&mut full_out);
    assert_eq!(read, expected_tail.len());
    assert_eq!(&full_out[..read], expected_tail);
    assert_eq!(mic.buffered_bytes(), 0);
}
