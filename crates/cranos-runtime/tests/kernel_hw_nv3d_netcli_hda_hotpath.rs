use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::expert_cache::{CacheSlotEntry, MAX_CACHE_EXPERTS, MAX_CACHE_LAYERS};
use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::{
    HdaSynthStep, HdaSynthVoice, HdaSynthWave, InlineCopyVec, InlineSlotPool, IommuPciFuncJsonView,
    TURING_INIT_3D_CONTEXT_WORDS, TcpClientRxDecision, TuringGraphicsPipelineDesc,
    TuringViewportDesc, append_iommu_pci_func_json_into, append_pci_bdf_json_into,
    ax200_build_scan_probe_req_into, ax200_lookup_cmd_ver_sorted, ax200_lookup_notif_ver_sorted,
    ax200_mpdu_needs_normalization, ax200_pack_cmd_ver, ax200_sort_dedup_cmd_versions,
    collect_nvidia_slot_bdfs, collect_nvidia_slot_bdfs_by, compact_and_append_tx_buf,
    encode_turing_clear_depth_stencil_into, encode_turing_graphics_pipeline_into,
    encode_turing_viewport_words, filter_madt_ap_ids, hda_note_name_to_hz,
    hda_render_events_fast_into, pack_f32_le_into, pack_u16_le_into, plan_tcp_client_rx_data,
    select_expert_clock_victim, tcp_client_ack_advances,
};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::hda_soft_clip_s16le;
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::InlineBdfSet;

// Pure thread-local allocation counter (zero global atomics; race-free under --test-threads=8).
struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOCS.with(|on| {
            if on.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOCS.with(|on| {
            if on.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_ALLOCS.with(|on| {
            if on.get() {
                REALLOC_COUNT.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|on| on.set(true));
    let out = f();
    TRACK_ALLOCS.with(|on| on.set(false));
    let stats = (
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    );
    (out, stats)
}

fn assert_canary_alive() {
    let (_, (allocs, _, bytes)) = measure_allocs(|| {
        let v = black_box(vec![42u8; 64]);
        black_box(v.len())
    });
    assert!(
        allocs >= 1 && bytes >= 64,
        "CountingAlloc must observe real heap allocations: ({allocs}, {bytes})"
    );
}

// ============================================================================
// Reference Legacy Implementations for Bit-Exact Parity & Paired ABAB Benchmarks
// ============================================================================

#[inline]
fn legacy_nvm_hdr(subc: u32, mthd: u32, count: u32) -> u32 {
    (2u32 << 28) | (count << 16) | (subc << 13) | (mthd >> 2)
}

fn legacy_emit_init_3d_context(pb: &mut Vec<u32>) {
    pb.extend_from_slice(&[
        legacy_nvm_hdr(0, 0x030C, 1),
        0,
        legacy_nvm_hdr(0, 0x1558, 1),
        1,
        legacy_nvm_hdr(0, 0x037C, 1),
        1,
        legacy_nvm_hdr(0, 0x0F90, 1),
        1,
        legacy_nvm_hdr(0, 0x0FAC, 1),
        1,
        legacy_nvm_hdr(0, 0x1138, 1),
        1,
        legacy_nvm_hdr(0, 0x1234, 1),
        0,
        legacy_nvm_hdr(0, 0x1450, 2),
        (64 << 16) | 8,
        (0x1000 << 16) | 0x80,
        legacy_nvm_hdr(0, 0x1A00, 1),
        0x1111,
        legacy_nvm_hdr(0, 0x19CC, 1),
        0,
        legacy_nvm_hdr(0, 0x19E0, 1),
        0,
        legacy_nvm_hdr(0, 0x1538, 1),
        0,
        legacy_nvm_hdr(0, 0x12EC, 1),
        0,
        legacy_nvm_hdr(0, 0x1380, 1),
        0,
        legacy_nvm_hdr(0, 0x19BC, 1),
        0,
        legacy_nvm_hdr(0, 0x19C4, 1),
        0,
        legacy_nvm_hdr(0, 0x13AC, 1),
        0,
        legacy_nvm_hdr(0, 0x0DF8, 2),
        0,
        0,
        legacy_nvm_hdr(0, 0x192C, 1),
        1,
        legacy_nvm_hdr(0, 0x0D7C, 1),
        1,
        legacy_nvm_hdr(0, 0x193C, 1),
        (1 << 3) | (1 << 4) | (2 << 16),
        legacy_nvm_hdr(0, 0x164C, 1),
        1 << 12,
        legacy_nvm_hdr(0, 0x0DAC, 2),
        0x1B02,
        0x1B02,
        legacy_nvm_hdr(0, 0x1918, 1),
        0,
        legacy_nvm_hdr(0, 0x15CC, 1),
        0,
        legacy_nvm_hdr(0, 0x15E4, 1),
        1,
        legacy_nvm_hdr(0, 0x165C, 1),
        0,
        legacy_nvm_hdr(0, 0x1534, 1),
        0,
        legacy_nvm_hdr(0, 0x0FBC, 4),
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        legacy_nvm_hdr(0, 0x0360, 2),
        0x2016_4010,
        0x20,
        legacy_nvm_hdr(0, 0x0210, 1),
        0,
        legacy_nvm_hdr(0, 0x0F1C, 1),
        0,
        legacy_nvm_hdr(0, 0x196C, 1),
        0,
    ]);
    for stage in [2u32, 3, 4] {
        pb.extend_from_slice(&[legacy_nvm_hdr(0, 0x2000 + stage * 64, 1), stage << 4]);
    }
    for group in 0..5u32 {
        let mthd = 0x2410 + group * 32;
        for slot in 0..16u32 {
            pb.extend_from_slice(&[legacy_nvm_hdr(0, mthd, 1), slot << 4]);
        }
    }
}

fn legacy_select_clock_victim(
    slots: &mut [CacheSlotEntry],
    n_slots: usize,
    clock_hand: usize,
    cur_step: u32,
    freqs: &[[u16; MAX_CACHE_EXPERTS]; MAX_CACHE_LAYERS],
    mut poll_copy_sem: impl FnMut(u32) -> bool,
) -> (Option<usize>, u16, usize) {
    let probe = n_slots.min(16);
    let mut best_si: Option<usize> = None;
    let mut best_f = u16::MAX;
    let mut hand = clock_hand % n_slots;
    for _ in 0..probe {
        let ent = &mut slots[hand];
        if ent.ready_sem != 0 && poll_copy_sem(ent.ready_sem) {
            ent.ready_sem = 0;
        }
        if ent.ready_sem == 0 && ent.last_step != cur_step {
            let vf = if ent.layer == u8::MAX {
                0
            } else {
                freqs[ent.layer as usize][ent.eid as usize]
            };
            if vf < best_f {
                best_f = vf;
                best_si = Some(hand);
                if vf == 0 {
                    hand = (hand + 1) % n_slots;
                    break;
                }
            }
        }
        hand = (hand + 1) % n_slots;
    }
    (best_si, best_f, hand)
}

fn legacy_note_name_to_hz(token: &str) -> Option<f64> {
    let t = token.trim();
    if t.is_empty() {
        return None;
    }
    if t.eq_ignore_ascii_case("R") || t.eq_ignore_ascii_case("REST") || t == "-" {
        return Some(0.0);
    }
    if t.as_bytes()[0].is_ascii_digit() {
        return t.parse::<f64>().ok().map(|f| f.clamp(0.0, 12000.0));
    }
    let bytes = t.as_bytes();
    let base_semi: i32 = match bytes[0].to_ascii_uppercase() {
        b'C' => 0,
        b'D' => 2,
        b'E' => 4,
        b'F' => 5,
        b'G' => 7,
        b'A' => 9,
        b'B' => 11,
        _ => return None,
    };
    let mut i = 1usize;
    let mut acc = 0i32;
    if i < bytes.len() && (bytes[i] == b'#' || bytes[i] == b's' || bytes[i] == b'S') {
        acc = 1;
        i += 1;
    } else if i < bytes.len() && (bytes[i] == b'b' || bytes[i] == b'B') {
        acc = -1;
        i += 1;
    }
    let octave: i32 = if i < bytes.len() {
        t[i..].parse::<i32>().ok()?.clamp(1, 8)
    } else {
        4
    };
    let midi = (octave + 1) * 12 + base_semi + acc;
    Some(440.0 * libm::pow(2.0, ((midi - 69) as f64) / 12.0))
}

fn legacy_synth_wave(wave: HdaSynthWave, phase: f64, rng: &mut u32) -> f64 {
    match wave {
        HdaSynthWave::Sine => libm::sin(phase * core::f64::consts::TAU),
        HdaSynthWave::Square => {
            if phase < 0.5 {
                0.75
            } else {
                -0.75
            }
        }
        HdaSynthWave::Triangle => {
            if phase < 0.25 {
                4.0 * phase
            } else if phase < 0.75 {
                2.0 - 4.0 * phase
            } else {
                4.0 * phase - 4.0
            }
        }
        HdaSynthWave::Saw => 2.0 * phase - 1.0,
        HdaSynthWave::Noise => {
            *rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            ((*rng >> 16) as i16 as f64) / 32768.0
        }
    }
}

fn legacy_render_events_into(
    events: &[HdaSynthStep],
    volume: f64,
    sample_rate: usize,
    max_frames: usize,
    pcm: &mut Vec<u8>,
) -> u64 {
    let mut total_frames = 0usize;
    for ev in events {
        let dur_ms = ev.ms.clamp(12, 2400);
        let n =
            ((sample_rate * dur_ms as usize) / 1000).min(max_frames.saturating_sub(total_frames));
        if n == 0 {
            break;
        }
        total_frames += n;
    }
    let tail_frames = sample_rate * 12 / 1000;
    let total_bytes = (total_frames + tail_frames) * 4;
    pcm.clear();
    pcm.resize(total_bytes, 0);
    let mut frame_idx = 0usize;
    let mut total_ms = 0u64;
    let mut rng = 0x1234_5678u32;
    let master_amp = volume.clamp(0.05, 0.9) * 19500.0;
    let inv_sr = 1.0 / (sample_rate as f64);

    for ev in events {
        let dur_ms = ev.ms.clamp(12, 2400);
        let n_frames =
            ((sample_rate * dur_ms as usize) / 1000).min(max_frames.saturating_sub(frame_idx));
        if n_frames == 0 {
            break;
        }
        total_ms += dur_ms as u64;
        let fade_in = (sample_rate * 4 / 1000).min(n_frames / 4).max(1);
        let fade_out = (sample_rate * 8 / 1000).min(n_frames / 3).max(1);
        let mix_gain = if ev.count <= 1 {
            1.0
        } else {
            1.0 / libm::sqrt(ev.count as f64)
        };
        let mut phases = [0.0f64; 6];
        let mut prev_noise = [0.0f64; 6];
        let (out_frames, _) = pcm[frame_idx * 4..(frame_idx + n_frames) * 4].as_chunks_mut::<4>();

        for (i, dst_frame) in out_frames.iter_mut().enumerate() {
            let t = (i as f64) * inv_sr;
            let mut sum = 0.0f64;
            for v_idx in 0..ev.count {
                let Some(voice) = ev.voices[v_idx] else {
                    continue;
                };
                match voice {
                    HdaSynthVoice::Tone(freq, wave) => {
                        if freq > 20.0 {
                            let env = if i < fade_in {
                                (i as f64) / (fade_in as f64)
                            } else if i + fade_out > n_frames {
                                ((n_frames - i) as f64) / (fade_out as f64)
                            } else {
                                1.0
                            };
                            sum += legacy_synth_wave(wave, phases[v_idx], &mut rng) * env;
                            phases[v_idx] += freq * inv_sr;
                            if phases[v_idx] >= 1.0 {
                                phases[v_idx] -= 1.0;
                            }
                        }
                    }
                    HdaSynthVoice::Kick => {
                        let f = 42.0 + 135.0 * libm::exp(-t * 28.0);
                        let env = libm::exp(-t * 11.5);
                        sum += libm::sin(phases[v_idx] * core::f64::consts::TAU) * env * 1.25;
                        phases[v_idx] += f * inv_sr;
                        if phases[v_idx] >= 1.0 {
                            phases[v_idx] -= 1.0;
                        }
                    }
                    HdaSynthVoice::Snare => {
                        let body = libm::sin(phases[v_idx] * core::f64::consts::TAU)
                            * libm::exp(-t * 22.0);
                        phases[v_idx] += 195.0 * inv_sr;
                        if phases[v_idx] >= 1.0 {
                            phases[v_idx] -= 1.0;
                        }
                        let n = legacy_synth_wave(HdaSynthWave::Noise, 0.0, &mut rng);
                        let hp = n - prev_noise[v_idx] * 0.65;
                        prev_noise[v_idx] = n;
                        sum += body * 0.55 + hp * 0.85 * libm::exp(-t * 17.0);
                    }
                    HdaSynthVoice::HiHat => {
                        let n = legacy_synth_wave(HdaSynthWave::Noise, 0.0, &mut rng);
                        let hp = n - prev_noise[v_idx];
                        prev_noise[v_idx] = n;
                        sum += hp * 0.55 * libm::exp(-t * 62.0);
                    }
                    HdaSynthVoice::Clap => {
                        let n = legacy_synth_wave(HdaSynthWave::Noise, 0.0, &mut rng);
                        let hp = n - prev_noise[v_idx] * 0.5;
                        prev_noise[v_idx] = n;
                        let burst = if t < 0.026 {
                            let b = (t * 115.0) - libm::floor(t * 115.0);
                            if b < 0.55 { 1.0 } else { 0.2 }
                        } else {
                            libm::exp(-(t - 0.026) * 24.0)
                        };
                        sum += hp * 0.85 * burst;
                    }
                    HdaSynthVoice::Tom => {
                        let f = 68.0 + 66.0 * libm::exp(-t * 16.0);
                        let env = libm::exp(-t * 10.5);
                        sum += libm::sin(phases[v_idx] * core::f64::consts::TAU) * env;
                        phases[v_idx] += f * inv_sr;
                        if phases[v_idx] >= 1.0 {
                            phases[v_idx] -= 1.0;
                        }
                    }
                }
            }
            let s = hda_soft_clip_s16le(sum * mix_gain, master_amp);
            let [a, b] = s.to_le_bytes();
            *dst_frame = [a, b, a, b];
        }
        frame_idx += n_frames;
    }
    total_ms
}

fn legacy_fill_probe_req(
    mac: [u8; 6],
    ds_param_ie: bool,
) -> (Vec<u8>, u16, u16, u16, u16, u16, u16) {
    let mut buf = vec![0u8; 256];
    buf[0] = 0x40;
    buf[1] = 0x00;
    buf[4..10].fill(0xFF);
    buf[10..16].copy_from_slice(&mac);
    buf[16..22].fill(0xFF);
    let mut off = 24usize;
    buf[off] = 0;
    buf[off + 1] = 0;
    off += 2;
    let mac_hdr_len = off as u16;

    let b0_start = off;
    let rates_2g: &[u8] = &[0x82, 0x84, 0x8B, 0x96, 0x0C, 0x12, 0x18, 0x24];
    buf[off] = 1;
    buf[off + 1] = rates_2g.len() as u8;
    buf[off + 2..off + 2 + rates_2g.len()].copy_from_slice(rates_2g);
    off += 2 + rates_2g.len();
    let xrates_2g: &[u8] = &[0x30, 0x48, 0x60, 0x6C];
    buf[off] = 50;
    buf[off + 1] = xrates_2g.len() as u8;
    buf[off + 2..off + 2 + xrates_2g.len()].copy_from_slice(xrates_2g);
    off += 2 + xrates_2g.len();
    if ds_param_ie {
        buf[off] = 3;
        buf[off + 1] = 1;
        buf[off + 2] = 0;
        off += 3;
    }
    let b0_len = (off - b0_start) as u16;

    let b1_start = off;
    let rates_5g: &[u8] = &[0x8C, 0x12, 0x98, 0x24, 0xB0, 0x48, 0x60, 0x6C];
    buf[off] = 1;
    buf[off + 1] = rates_5g.len() as u8;
    buf[off + 2..off + 2 + rates_5g.len()].copy_from_slice(rates_5g);
    off += 2 + rates_5g.len();
    let b1_len = (off - b1_start) as u16;
    (
        buf,
        mac_hdr_len,
        b0_start as u16,
        b0_len,
        b1_start as u16,
        b1_len,
        off as u16,
    )
}

fn make_drum_and_chord_steps() -> [HdaSynthStep; 4] {
    let mut s0 = HdaSynthStep::empty(180);
    s0.push(HdaSynthVoice::Kick);
    s0.push(HdaSynthVoice::Tone(261.625565, HdaSynthWave::Saw));
    s0.push(HdaSynthVoice::Tone(329.627557, HdaSynthWave::Sine));
    let mut s1 = HdaSynthStep::empty(180);
    s1.push(HdaSynthVoice::Snare);
    s1.push(HdaSynthVoice::HiHat);
    let mut s2 = HdaSynthStep::empty(180);
    s2.push(HdaSynthVoice::Clap);
    s2.push(HdaSynthVoice::Tone(391.995436, HdaSynthWave::Triangle));
    let mut s3 = HdaSynthStep::empty(180);
    s3.push(HdaSynthVoice::Tom);
    s3.push(HdaSynthVoice::Tone(523.251131, HdaSynthWave::Square));
    [s0, s1, s2, s3]
}

// ============================================================================
// 1. Bit-Exact Parity & Non-Clearing Prefix Preservation Tests
// ============================================================================

#[test]
fn bit_exact_parity_and_non_clearing_json_prefix_preservation() {
    // A. Turing 0xC597 3D init pushbuffer (all 239 words exact match).
    let mut legacy_pb = Vec::new();
    legacy_emit_init_3d_context(&mut legacy_pb);
    assert_eq!(legacy_pb.as_slice(), &TURING_INIT_3D_CONTEXT_WORDS);

    // Viewport, pipeline state, depth/stencil clear, LE slice packing.
    let vp = encode_turing_viewport_words(TuringViewportDesc {
        x: 12.0,
        y: 24.0,
        width: 1920.0,
        height: 1080.0,
        min_depth: 0.0,
        max_depth: 1.0,
    });
    assert_eq!(vp[1], 960.0f32.to_bits());
    assert_eq!(vp[2], (-540.0f32).to_bits());
    assert_eq!(vp[9], 12 | (1920 << 16));
    assert_eq!(vp[10], 24 | (1080 << 16));

    let mut pipe_words = [0u32; 28];
    let n_no_blend = encode_turing_graphics_pipeline_into(
        TuringGraphicsPipelineDesc {
            width: 1280,
            height: 720,
            alpha_blend: false,
            depth_test: true,
            depth_write: false,
            msaa_mode: 0,
        },
        &mut pipe_words,
    );
    assert_eq!(n_no_blend, 23);
    let n_blend = encode_turing_graphics_pipeline_into(
        TuringGraphicsPipelineDesc {
            width: 1280,
            height: 720,
            alpha_blend: true,
            depth_test: false,
            depth_write: true,
            msaa_mode: 2,
        },
        &mut pipe_words,
    );
    assert_eq!(n_blend, 26);

    let mut ds_words = [0u32; 8];
    assert_eq!(
        encode_turing_clear_depth_stencil_into(None, None, &mut ds_words),
        2
    );
    assert_eq!(
        encode_turing_clear_depth_stencil_into(Some(1.0), None, &mut ds_words),
        6
    );
    assert_eq!(ds_words[5], 1);
    assert_eq!(
        encode_turing_clear_depth_stencil_into(None, Some(0xAB), &mut ds_words),
        6
    );
    assert_eq!(ds_words[5], 2);
    assert_eq!(
        encode_turing_clear_depth_stencil_into(Some(0.5), Some(0x7F), &mut ds_words),
        8
    );
    assert_eq!(ds_words[7], 3);

    let fsrc = [-1.0f32, 0.75, 42.5, 0.0];
    let mut fdst = [0u8; 16];
    assert_eq!(pack_f32_le_into(&fsrc, &mut fdst), 16);
    for (i, &f) in fsrc.iter().enumerate() {
        assert_eq!(&fdst[i * 4..i * 4 + 4], &f.to_le_bytes());
    }
    let usrc = [0u16, 1, 2, 2, 1, 3];
    let mut udst = [0u8; 12];
    assert_eq!(pack_u16_le_into(&usrc, &mut udst), 12);
    for (i, &u) in usrc.iter().enumerate() {
        assert_eq!(&udst[i * 2..i * 2 + 2], &u.to_le_bytes());
    }

    // B. Qwen4 expert cache clock victim parity.
    let mut freqs = [[0u16; MAX_CACHE_EXPERTS]; MAX_CACHE_LAYERS];
    for (l, row) in freqs.iter_mut().enumerate() {
        for (e, cell) in row.iter_mut().enumerate() {
            *cell = ((l * 13 + e * 7) % 31) as u16;
        }
    }
    let base_slots: Vec<CacheSlotEntry> = (0..64)
        .map(|i| CacheSlotEntry {
            layer: if i == 55 {
                u8::MAX
            } else {
                (i % MAX_CACHE_LAYERS) as u8
            },
            eid: (i * 3 % MAX_CACHE_EXPERTS) as u16,
            ready_sem: if i % 5 == 0 { (i + 1) as u32 } else { 0 },
            last_step: if i % 7 == 0 { 100 } else { 99 },
        })
        .collect();
    for hand in [0usize, 13, 47, 50, 63, 129] {
        let mut s_ref = base_slots.clone();
        let mut s_opt = base_slots.clone();
        let (r_si, r_f, r_h) =
            legacy_select_clock_victim(&mut s_ref, 64, hand, 100, &freqs, |sem| sem % 2 == 0);
        let opt = select_expert_clock_victim(&mut s_opt, 64, hand, 100, &freqs, |sem| sem % 2 == 0);
        assert_eq!(opt.victim_slot, r_si);
        assert_eq!(opt.victim_freq, r_f);
        assert_eq!(opt.next_hand, r_h);
        assert_eq!(s_opt.len(), s_ref.len());
        for (a, b) in s_opt.iter().zip(s_ref.iter()) {
            assert_eq!(a.ready_sem, b.ready_sem);
        }
    }

    // C. Outbound TCP client sequence/overlap/TX queue & InlineSlotPool.
    assert!(tcp_client_ack_advances(100, 50, 100));
    assert!(tcp_client_ack_advances(5, u32::MAX - 10, 20));
    assert!(!tcp_client_ack_advances(101, 50, 100));
    assert_eq!(
        plan_tcp_client_rx_data(1000, 1000, 100, 0, 512),
        TcpClientRxDecision::Accept { skip_prefix: 0 }
    );
    assert_eq!(
        plan_tcp_client_rx_data(980, 1000, 100, 0, 512),
        TcpClientRxDecision::Accept { skip_prefix: 20 }
    );
    assert_eq!(
        plan_tcp_client_rx_data(900, 1000, 100, 0, 512),
        TcpClientRxDecision::AckDuplicateOnly
    );
    assert_eq!(
        plan_tcp_client_rx_data(1050, 1000, 100, 0, 512),
        TcpClientRxDecision::InsertOoo
    );
    assert_eq!(
        plan_tcp_client_rx_data(1000, 1000, 600, 0, 512),
        TcpClientRxDecision::Drop
    );

    let mut tx_buf = vec![0u8; 32];
    let mut tx_pos = 20usize;
    assert_eq!(
        compact_and_append_tx_buf(&mut tx_buf, &mut tx_pos, &[1, 2, 3, 4], 64, 16),
        Some(4)
    );
    assert_eq!(tx_pos, 0);
    assert_eq!(tx_buf.len(), 16);

    // D. SMP MADT AP ID filter parity (xAPIC and x2APIC).
    let madt = [0u32, 2, 4, 254, 255, 256, u32::MAX, 6, 8];
    assert_eq!(
        filter_madt_ap_ids::<64>(&madt, 0, false).as_slice(),
        &[2, 4, 254, 6, 8]
    );
    assert_eq!(
        filter_madt_ap_ids::<64>(&madt, 0, true).as_slice(),
        &[2, 4, 254, 255, 256, 6, 8]
    );
    assert_eq!(
        filter_madt_ap_ids::<4>(&madt, 0, true).as_slice(),
        &[2, 4, 254]
    );

    // E. HDA note-to-Hz parity across all 8 octaves and accidentals.
    for letter in ['C', 'D', 'E', 'F', 'G', 'A', 'B'] {
        for acc in ["", "#", "b", "s"] {
            for oct in 1..=8 {
                let tok = format!("{letter}{acc}{oct}");
                let base = legacy_note_name_to_hz(&tok).unwrap();
                let opt = hda_note_name_to_hz(&tok).unwrap();
                assert!(
                    (base - opt).abs() < 1e-10,
                    "note {tok}: base={base} opt={opt}"
                );
            }
        }
    }
    assert_eq!(hda_note_name_to_hz("REST"), Some(0.0));
    assert_eq!(hda_note_name_to_hz("440"), Some(440.0));

    // F. HDA fast geometric-decay synth parity across all 6 voices.
    let steps = make_drum_and_chord_steps();
    let mut pcm_ref = Vec::new();
    let mut pcm_opt = Vec::new();
    let ms_ref = legacy_render_events_into(&steps, 0.74, 48_000, 128 * 1024, &mut pcm_ref);
    let ms_opt = hda_render_events_fast_into(&steps, 0.74, 48_000, 128 * 1024, &mut pcm_opt);
    assert_eq!(ms_opt, ms_ref);
    assert_eq!(pcm_opt.len(), pcm_ref.len());
    let mut max_diff = 0i32;
    for (a, b) in pcm_ref
        .as_chunks::<2>()
        .0
        .iter()
        .zip(pcm_opt.as_chunks::<2>().0.iter())
    {
        let sa = i16::from_le_bytes(*a) as i32;
        let sb = i16::from_le_bytes(*b) as i32;
        max_diff = max_diff.max((sa - sb).abs());
    }
    assert!(
        max_diff <= 1,
        "synth sample drift exceeded 1 LSB: max_diff={max_diff}"
    );

    // G. AX200 sorted command-version table (preserving first duplicate!) + Probe Request parity.
    let raw_vers = [
        (0x05u8, 0x0Au8, 3u8, 4u8),
        (0x01, 0x20, 2, 1),
        (0x05, 0x0A, 9, 9), // duplicate: must keep first (3, 4)!
        (0x01, 0x10, 5, 6),
    ];
    let mut packed: Vec<u32> = raw_vers
        .iter()
        .map(|&(g, c, cv, nv)| ax200_pack_cmd_ver(g, c, cv, nv))
        .collect();
    ax200_sort_dedup_cmd_versions(&mut packed);
    assert_eq!(packed.len(), 3);
    assert_eq!(ax200_lookup_cmd_ver_sorted(&packed, 0x05, 0x0A, 0xFF), 3);
    assert_eq!(ax200_lookup_notif_ver_sorted(&packed, 0x05, 0x0A, 0xFF), 4);
    assert_eq!(ax200_lookup_cmd_ver_sorted(&packed, 0x01, 0x10, 0xFF), 5);
    assert_eq!(
        ax200_lookup_notif_ver_sorted(&packed, 0x99, 0x99, 0xFF),
        0xFF
    );
    assert!(!ax200_mpdu_needs_normalization(None, false, false));
    assert!(ax200_mpdu_needs_normalization(Some(24), false, false));
    assert!(ax200_mpdu_needs_normalization(None, true, false));
    assert!(ax200_mpdu_needs_normalization(None, false, true));

    let mac = [0xAA, 0xBB, 0xCC, 0x11, 0x22, 0x33];
    for ds_ie in [false, true] {
        let (exp_buf, exp_mh, exp_b0o, exp_b0l, exp_b1o, exp_b1l, exp_co) =
            legacy_fill_probe_req(mac, ds_ie);
        let mut opt_buf = [0u8; 256];
        let segs = ax200_build_scan_probe_req_into(mac, ds_ie, &mut opt_buf).unwrap();
        assert_eq!(segs.mac_header_len, exp_mh);
        assert_eq!(segs.band_2g_off, exp_b0o);
        assert_eq!(segs.band_2g_len, exp_b0l);
        assert_eq!(segs.band_5g_off, exp_b1o);
        assert_eq!(segs.band_5g_len, exp_b1l);
        assert_eq!(segs.common_off, exp_co);
        assert_eq!(&opt_buf[..exp_co as usize], &exp_buf[..exp_co as usize]);
    }

    // H. IOMMU single-pass NVIDIA slot collector + STRICT NON-CLEARING JSON prefix preservation.
    let devs = [
        (0u8, 0u8, 0u8, 0x1022u16),
        (1, 0, 0, 0x10DE),
        (1, 0, 1, 0x10DE),
        (1, 0, 2, 0x1234), // sibling function on NVIDIA slot must also be protected
        (2, 0, 0, 0x8086),
    ];
    let mut bdfs: InlineBdfSet<64> = InlineBdfSet::new();
    collect_nvidia_slot_bdfs(&devs, 0x10DE, &mut bdfs);
    assert_eq!(bdfs.as_slice(), &[(1, 0, 0), (1, 0, 1), (1, 0, 2)]);

    let mut no_nv: InlineBdfSet<64> = InlineBdfSet::new();
    collect_nvidia_slot_bdfs_by(&devs[..1], 0x10DE, |&d| d, &mut no_nv);
    assert!(no_nv.as_slice().is_empty());

    // Prefix preservation proof (CRITICAL API RULE: append_*_into must NEVER clear `out`!).
    let mut json = String::from("{\"prefix\":1,\"primary\":");
    append_pci_bdf_json_into(0x01, 0x0A, 3, &mut json);
    json.push_str(",\"func\":");
    append_iommu_pci_func_json_into(
        IommuPciFuncJsonView {
            bus: 0x01,
            dev: 0x00,
            func: 0,
            vendor: 0x10DE,
            device: 0x1E91,
            flr_supported: true,
        },
        &mut json,
    );
    json.push('}');
    assert_eq!(
        json,
        "{\"prefix\":1,\"primary\":\"01:0a.3\",\"func\":{\"bdf\":\"01:00.0\",\"vendor\":\"0x10de\",\"device\":\"0x1e91\",\"flr\":true}}"
    );
}

// ============================================================================
// 2. Adversarial Fail-Closed Probes (>= 700 probes, 0 panics)
// ============================================================================

#[test]
fn adversarial_700_plus_fail_closed_probes_zero_panics() {
    let mut probes = 0usize;

    // A. InlineCopyVec & InlineSlotPool overflow / OOB probes (200 probes).
    let mut cv: InlineCopyVec<u32, 8> = InlineCopyVec::new_with(0);
    let mut pool: InlineSlotPool<String, 4> = InlineSlotPool::new();
    for i in 0..200u32 {
        let _ = cv.push(i);
        if i % 11 == 0 {
            cv.clear();
        }
        let _ = pool.push(String::new());
        let _ = pool.swap_remove((i as usize) % 9);
        probes += 1;
    }

    // B. Turing 3D viewport / clear / slice packing edge values (150 probes).
    let extreme_floats = [
        0.0f32,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e9,
    ];
    let mut ds = [0u32; 8];
    let mut small_bytes = [0u8; 3];
    for i in 0..150usize {
        let f = extreme_floats[i % extreme_floats.len()];
        let _ = encode_turing_viewport_words(TuringViewportDesc {
            x: f,
            y: -f,
            width: f,
            height: f,
            min_depth: f,
            max_depth: f,
        });
        let _ = encode_turing_clear_depth_stencil_into(
            (i % 2 == 0).then_some(f),
            (i % 3 == 0).then_some(u32::MAX.wrapping_sub(i as u32)),
            &mut ds,
        );
        assert_eq!(pack_f32_le_into(&[f, f], &mut small_bytes), 0);
        assert_eq!(pack_u16_le_into(&[1, 2], &mut small_bytes), 2);
        probes += 1;
    }

    // C. Expert cache clock victim boundary / OOB layer / empty table probes (100 probes).
    let freqs = [[1u16; MAX_CACHE_EXPERTS]; MAX_CACHE_LAYERS];
    let mut empty_slots: [CacheSlotEntry; 0] = [];
    let mut oob_slots = [CacheSlotEntry {
        layer: 200,
        eid: 999,
        ready_sem: 1,
        last_step: 5,
    }; 4];
    for i in 0..100usize {
        let res0 =
            select_expert_clock_victim(&mut empty_slots, i, usize::MAX - i, 5, &freqs, |_| true);
        assert_eq!(res0.victim_slot, None);
        let _ = select_expert_clock_victim(
            &mut oob_slots,
            4,
            usize::MAX - i,
            (i % 7) as u32,
            &freqs,
            |s| s > 0,
        );
        probes += 1;
    }

    // D. TCP client sequence wraparound + queue boundary probes (150 probes).
    let mut tx_buf = Vec::new();
    let mut tx_pos = 0usize;
    for i in 0..150u32 {
        let rseq = u32::MAX.wrapping_sub(i.wrapping_mul(17));
        let pseq = rseq.wrapping_add(0x8000_0000u32.wrapping_sub(i));
        let _ = plan_tcp_client_rx_data(
            rseq,
            pseq,
            (i as usize) * 3,
            usize::MAX - (i as usize),
            1024,
        );
        let _ = tcp_client_ack_advances(rseq, pseq, rseq.wrapping_add(i));
        let _ = compact_and_append_tx_buf(&mut tx_buf, &mut tx_pos, &[0u8; 8], 16, 4);
        tx_pos = tx_buf.len();
        probes += 1;
    }

    // E. HDA note parser, synth zero-guard, AX200 truncated probe buffers (150 probes).
    let bad_notes = [
        "",
        " ",
        "H4",
        "C999999999999",
        "C-5",
        "🔥",
        "NaN",
        "-10",
        "R",
        "A#",
    ];
    let mut pcm = Vec::new();
    let mut tiny_buf = [0u8; 64];
    for i in 0..150usize {
        let _ = hda_note_name_to_hz(bad_notes[i % bad_notes.len()]);
        let _ = hda_render_events_fast_into(&[], f64::NAN, i % 2, 0, &mut pcm);
        let len = i % tiny_buf.len();
        let _ = ax200_build_scan_probe_req_into([0x11; 6], i % 2 == 0, &mut tiny_buf[..len]);
        let _ = ax200_lookup_cmd_ver_sorted(&[], (i & 0xFF) as u8, ((i >> 3) & 0xFF) as u8, 0xFF);
        probes += 1;
    }

    assert!(probes >= 700, "expected >= 700 probes, got {probes}");
}

// ============================================================================
// 3. Steady-State Zero-Allocation Canary (>= 12,000 ops, (0, 0, 0) allocs)
// ============================================================================

#[test]
fn steady_state_zero_alloc_canary_12k_ops() {
    assert_canary_alive();

    // Pre-allocate all reusable buffers before entering steady state.
    let mut pb = Vec::with_capacity(512);
    let mut slots = [CacheSlotEntry {
        layer: 3,
        eid: 12,
        ready_sem: 0,
        last_step: 1,
    }; 32];
    let freqs = [[4u16; MAX_CACHE_EXPERTS]; MAX_CACHE_LAYERS];
    let mut dns_pool: InlineSlotPool<(u64, u16), 16> = InlineSlotPool::new();
    let mut tx_buf = Vec::with_capacity(1024);
    let mut tx_pos = 0usize;
    let madt = [0u32, 2, 4, 6, 8, 10, 12, 14];
    let mut pcm = Vec::with_capacity(64 * 1024);
    let single_step = [HdaSynthStep {
        voices: [Some(HdaSynthVoice::Kick), None, None, None, None, None],
        count: 1,
        ms: 12,
    }];
    let mut cmd_vers: Vec<u32> = (0..128u32)
        .map(|i| ax200_pack_cmd_ver((i / 32) as u8, (i % 32) as u8, 2, 3))
        .collect();
    ax200_sort_dedup_cmd_versions(&mut cmd_vers);
    let mut probe_buf = [0u8; 128];
    let pci_devs = [
        (0u8, 0u8, 0u8, 0x1022u16),
        (1, 0, 0, 0x10DE),
        (1, 0, 1, 0x10DE),
    ];
    let mut bdf_set: InlineBdfSet<64> = InlineBdfSet::new();
    let mut json_buf = String::with_capacity(256);

    let (ops, allocs) = measure_allocs(|| {
        let mut ops = 0usize;
        let mut pipe_words = [0u32; 28];
        let mut ds_words = [0u32; 8];
        for i in 0..1500usize {
            pb.clear();
            pb.extend_from_slice(&TURING_INIT_3D_CONTEXT_WORDS);
            let n = encode_turing_graphics_pipeline_into(
                TuringGraphicsPipelineDesc {
                    width: 1920,
                    height: 1080,
                    alpha_blend: (i & 1) == 0,
                    depth_test: true,
                    depth_write: true,
                    msaa_mode: 0,
                },
                &mut pipe_words,
            );
            pb.extend_from_slice(&pipe_words[..n]);
            let dn = encode_turing_clear_depth_stencil_into(Some(1.0), Some(0), &mut ds_words);
            pb.extend_from_slice(&ds_words[..dn]);
            black_box(pb.len());
            ops += 1;

            let v = select_expert_clock_victim(&mut slots, 32, i & 31, 99, &freqs, |_| true);
            black_box(v.next_hand);
            ops += 1;

            let _ = dns_pool.push((i as u64, 53000 + (i & 0xFF) as u16));
            if let Some(pos) = dns_pool.position(|x| x.0 == i as u64) {
                black_box(dns_pool.swap_remove(pos));
            }
            ops += 1;

            black_box(plan_tcp_client_rx_data(1000, 1000, 1400, 0, 512 * 1024));
            let _ = compact_and_append_tx_buf(&mut tx_buf, &mut tx_pos, &[7u8; 32], 1024, 256);
            tx_pos = tx_buf.len();
            if tx_pos >= 512 {
                tx_buf.clear();
                tx_pos = 0;
            }
            ops += 1;

            let aps = filter_madt_ap_ids::<64>(&madt, 0, true);
            black_box(aps.len());
            ops += 1;

            black_box(hda_note_name_to_hz("F#5"));
            if i < 50 {
                black_box(hda_render_events_fast_into(
                    &single_step,
                    0.7,
                    48_000,
                    4096,
                    &mut pcm,
                ));
            }
            ops += 1;

            black_box(ax200_lookup_cmd_ver_sorted(
                &cmd_vers,
                2,
                (i & 31) as u8,
                0xFF,
            ));
            black_box(ax200_build_scan_probe_req_into(
                [0x22; 6],
                true,
                &mut probe_buf,
            ));
            ops += 1;

            bdf_set = InlineBdfSet::new();
            collect_nvidia_slot_bdfs(&pci_devs, 0x10DE, &mut bdf_set);
            json_buf.clear();
            json_buf.push_str("{\"g\":");
            append_iommu_pci_func_json_into(
                IommuPciFuncJsonView {
                    bus: 1,
                    dev: 0,
                    func: 0,
                    vendor: 0x10DE,
                    device: 0x1E91,
                    flr_supported: true,
                },
                &mut json_buf,
            );
            json_buf.push('}');
            black_box(json_buf.len());
            ops += 1;
        }
        ops
    });

    assert_eq!(ops, 12_000);
    assert_eq!(
        allocs,
        (0, 0, 0),
        "steady-state hot path must do (0, 0, 0) allocs over 12k ops, got {allocs:?}"
    );
}

// ============================================================================
// 4. Paired --release ABAB Microbenchmarks
// ============================================================================

fn run_abab(
    name: &str,
    iters: usize,
    mut base_fn: impl FnMut() -> usize,
    mut opt_fn: impl FnMut() -> usize,
) -> (f64, f64, f64) {
    for _ in 0..2 {
        black_box(base_fn());
        black_box(opt_fn());
    }
    let mut base_ns = Vec::with_capacity(6);
    let mut opt_ns = Vec::with_capacity(6);
    for round in 0..6 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..iters {
                black_box(base_fn());
            }
            base_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);
            let t1 = Instant::now();
            for _ in 0..iters {
                black_box(opt_fn());
            }
            opt_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
        } else {
            let t1 = Instant::now();
            for _ in 0..iters {
                black_box(opt_fn());
            }
            opt_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
            let t0 = Instant::now();
            for _ in 0..iters {
                black_box(base_fn());
            }
            base_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);
        }
    }
    base_ns.sort_by(f64::total_cmp);
    opt_ns.sort_by(f64::total_cmp);
    let b = (base_ns[2] + base_ns[3]) * 0.5;
    let o = (opt_ns[2] + opt_ns[3]) * 0.5;
    let sp = b / o.max(0.001);
    println!(
        "[abab] {name}: base={:.2} us -> opt={:.2} us | speedup={:.2}x",
        b / 1000.0,
        o / 1000.0,
        sp
    );
    (b, o, sp)
}

#[test]
fn paired_abab_release_benchmarks() {
    // 1. nvgpu_3d emit_init_3d_context (84 extend_from_slice vs 1 precomputed const copy).
    let mut pb_a = Vec::with_capacity(512);
    let mut pb_b = Vec::with_capacity(512);
    let _ = run_abab(
        "nvgpu_3d_init_context_239w",
        4_000,
        || {
            pb_a.clear();
            legacy_emit_init_3d_context(&mut pb_a);
            pb_a.len()
        },
        || {
            pb_b.clear();
            pb_b.extend_from_slice(&TURING_INIT_3D_CONTEXT_WORDS);
            pb_b.len()
        },
    );

    // 2. Qwen4 expert cache clock victim scan (modulo vs division-free wrap across 63 slots).
    let mut freqs = [[0u16; MAX_CACHE_EXPERTS]; MAX_CACHE_LAYERS];
    for (l, row) in freqs.iter_mut().enumerate() {
        for (e, cell) in row.iter_mut().enumerate() {
            *cell = ((l * 5 + e * 3) % 17 + 1) as u16;
        }
    }
    let mut slots_a = [CacheSlotEntry {
        layer: 4,
        eid: 17,
        ready_sem: 0,
        last_step: 1,
    }; 63];
    let mut slots_b = slots_a;
    let mut hand_a = 55usize;
    let mut hand_b = 55usize;
    let _ = run_abab(
        "qwen4_clock_victim_63slots",
        5_000,
        || {
            let (si, _, nh) =
                legacy_select_clock_victim(&mut slots_a, black_box(63), hand_a, 2, &freqs, |_| {
                    false
                });
            hand_a = nh;
            si.unwrap_or(0)
        },
        || {
            let v =
                select_expert_clock_victim(&mut slots_b, black_box(63), hand_b, 2, &freqs, |_| {
                    false
                });
            hand_b = v.next_hand;
            v.victim_slot.unwrap_or(0)
        },
    );

    // 3. net/client DNS slot pool lifecycle (heap Vec churn vs zero-alloc InlineSlotPool).
    let _ = run_abab(
        "net_client_dns_slot_pool",
        4_000,
        || {
            let mut v: Vec<(u64, u16, [u8; 4])> = Vec::new();
            for i in 0..8u64 {
                v.push((i, 50000 + i as u16, [1, 1, 1, 1]));
            }
            let pos = v.iter().position(|s| s.0 == 5).unwrap();
            v.swap_remove(pos).0 as usize
        },
        || {
            let mut p: InlineSlotPool<(u64, u16, [u8; 4]), 16> = InlineSlotPool::new();
            for i in 0..8u64 {
                let _ = p.push((i, 50000 + i as u16, [1, 1, 1, 1]));
            }
            let pos = p.position(|s| s.0 == 5).unwrap();
            p.swap_remove(pos).unwrap().0 as usize
        },
    );

    // 4. SMP MADT AP ID filter (heap Vec::collect vs stack InlineCopyVec).
    let madt: Vec<u32> = (0..64u32).map(|i| i * 2).collect();
    let _ = run_abab(
        "smp_filter_madt_64",
        5_000,
        || {
            let v: Vec<u32> = madt
                .iter()
                .copied()
                .filter(|&id| id != 0 && id < u32::MAX)
                .take(63)
                .collect();
            v.len()
        },
        || filter_madt_ap_ids::<64>(&madt, 0, true).len(),
    );

    // 5. HDA synth drums+chords 48 kHz render (per-sample libm::exp vs geometric recurrence).
    let steps = make_drum_and_chord_steps();
    let mut pcm_a = Vec::with_capacity(256 * 1024);
    let mut pcm_b = Vec::with_capacity(256 * 1024);
    let _ = run_abab(
        "hda_synth_4step_48khz",
        15,
        || legacy_render_events_into(&steps, 0.74, 48_000, 128 * 1024, &mut pcm_a) as usize,
        || hda_render_events_fast_into(&steps, 0.74, 48_000, 128 * 1024, &mut pcm_b) as usize,
    );

    // 6. HDA note name to Hz (libm::pow vs SEMITONE_RATIOS + IEEE-754 exponent).
    let notes = [
        "C3", "D#3", "E3", "F#3", "G3", "Ab3", "B3", "C4", "Db4", "E4", "F#4", "G4", "A4", "Bb4",
        "C5", "E5",
    ];
    let _ = run_abab(
        "hda_note_to_hz_16",
        4_000,
        || {
            let mut acc = 0.0f64;
            for &n in &notes {
                acc += legacy_note_name_to_hz(black_box(n)).unwrap_or(0.0);
            }
            acc as usize
        },
        || {
            let mut acc = 0.0f64;
            for &n in &notes {
                acc += hda_note_name_to_hz(black_box(n)).unwrap_or(0.0);
            }
            acc as usize
        },
    );

    // 7. AX200 firmware command version lookup (128-entry linear scan vs O(log N) binary search).
    let linear_tbl: Vec<(u8, u8, u8, u8)> = (0..128u8)
        .map(|i| {
            (
                i / 32,
                (i.wrapping_mul(37)) & 0x7F,
                (i % 5) + 1,
                (i % 7) + 1,
            )
        })
        .collect();
    let mut sorted_tbl: Vec<u32> = linear_tbl
        .iter()
        .map(|&(g, c, cv, nv)| ax200_pack_cmd_ver(g, c, cv, nv))
        .collect();
    ax200_sort_dedup_cmd_versions(&mut sorted_tbl);
    let queries: [(u8, u8); 16] = [
        (3, linear_tbl[120].1),
        (2, linear_tbl[90].1),
        (1, linear_tbl[55].1),
        (3, 0xFF),
        (0, linear_tbl[12].1),
        (3, linear_tbl[127].1),
        (2, linear_tbl[77].1),
        (1, 0xFE),
        (3, linear_tbl[111].1),
        (2, linear_tbl[88].1),
        (0, linear_tbl[31].1),
        (3, linear_tbl[105].1),
        (2, 0xFD),
        (1, linear_tbl[44].1),
        (3, linear_tbl[99].1),
        (0, 0xFC),
    ];
    let _ = run_abab(
        "ax200_cmd_ver_lookup_128x16",
        4_000,
        || {
            let mut sum = 0usize;
            for &(g, c) in &queries {
                let mut v = 0xFFu8;
                for &(eg, ec, ecv, _) in &linear_tbl {
                    if eg == g && ec == c {
                        v = ecv;
                        break;
                    }
                }
                sum += v as usize;
            }
            sum
        },
        || {
            let mut sum = 0usize;
            for &(g, c) in &queries {
                sum += ax200_lookup_cmd_ver_sorted(&sorted_tbl, g, c, 0xFF) as usize;
            }
            sum
        },
    );
}
