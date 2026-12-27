#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_window::{decode, decode_into, decode_parts, decode_parts_batch_into, encode};
use cranpose_ui::{Key, KeyEvent, KeyEventType, Modifiers};

thread_local! {
    static TRACK_ENABLED: Cell<bool> = const { Cell::new(false) };
    static TRACK_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static TRACK_BYTES: Cell<usize> = const { Cell::new(0) };
}

fn touch_tls() {
    let _ = TRACK_ENABLED.try_with(Cell::get);
    let _ = TRACK_ALLOCS.try_with(Cell::get);
    let _ = TRACK_BYTES.try_with(Cell::get);
}

struct CountingAlloc;

#[allow(unsafe_code)]
mod alloc_impl {
    use super::*;

    #[global_allocator]
    static ALLOC: CountingAlloc = CountingAlloc;

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc(layout) };
            let _ = TRACK_ENABLED.try_with(|en| {
                if en.get() {
                    en.set(false);
                    let _ = TRACK_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
                    let _ = TRACK_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
                    en.set(true);
                }
            });
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let out = unsafe { System.realloc(ptr, layout, new_size) };
            let _ = TRACK_ENABLED.try_with(|en| {
                if en.get() {
                    en.set(false);
                    let _ = TRACK_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
                    let _ = TRACK_BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
                    en.set(true);
                }
            });
            out
        }
    }
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    touch_tls();
    TRACK_ALLOCS.with(|c| c.set(0));
    TRACK_BYTES.with(|b| b.set(0));
    TRACK_ENABLED.with(|e| e.set(true));
    let result = f();
    TRACK_ENABLED.with(|e| e.set(false));
    let allocs = TRACK_ALLOCS.with(Cell::get);
    let bytes = TRACK_BYTES.with(Cell::get);
    (result, allocs, bytes)
}

#[inline]
fn mix_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        let w = u64::from_le_bytes(chunk);
        h = (h ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(5);
    }
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= u64::from(b) << (i * 8);
        }
        h = (h ^ tail ^ ((rem.len() as u64) << 56))
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(5);
    }
    h ^ (bytes.len() as u64)
}

#[inline]
fn mix_u64(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(5)
}

#[test]
fn decode_into_and_batch_match_decode_bit_exact() {
    let samples = [
        KeyEvent::key_down_with_modifiers(Key::A, "a", Modifiers::NONE),
        KeyEvent::key_down_with_modifiers(Key::Z, "Z", Modifiers::SHIFT),
        KeyEvent::key_down_with_modifiers(
            Key::C,
            "",
            Modifiers {
                ctrl: true,
                ..Modifiers::NONE
            },
        ),
        KeyEvent::key_up(Key::Enter),
        KeyEvent::key_down(Key::Unknown, "Ж"),
        KeyEvent::key_down(Key::Unknown, "📓"),
        KeyEvent::key_down(Key::DirectionUp, ""),
        KeyEvent::key_down(Key::PageDown, ""),
    ];

    let mut text_buf = String::with_capacity(8);
    let mut wire_pairs = Vec::new();
    for ev in &samples {
        let (scalar, packed) = encode(ev).expect("valid sample");
        wire_pairs.push((scalar, packed));
        let owned = decode(scalar, packed).expect("decode owned");
        assert_eq!(&owned, ev);

        let (key, mods, kind) = decode_into(scalar, packed, &mut text_buf).expect("decode_into");
        assert_eq!(key, owned.key());
        assert_eq!(mods, owned.modifiers());
        assert_eq!(kind == KeyEventType::KeyDown, owned.is_key_down());
        assert_eq!(text_buf.as_str(), owned.text());
    }

    // Batch decode with interleaved invalid wire words.
    wire_pairs.push((0xD800, 1));
    wire_pairs.push((65, 4 << 8));
    let mut batch_out = Vec::with_capacity(16);
    let rejected = decode_parts_batch_into(&wire_pairs, &mut batch_out);
    assert_eq!(rejected, 2);
    assert_eq!(batch_out.len(), samples.len());
}

#[test]
fn adversarial_wire_probes_512() {
    let mut text_buf = String::with_capacity(8);
    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    let mut next_u32 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng as u32
    };

    for i in 0..512usize {
        let (scalar, packed) = match i % 6 {
            0 => (0xD800 + (i as u32 % 0x800), 1),
            1 => (0x11_0000 + (i as u32), 1),
            2 => (u32::from(b'A'), (4 << 8)),
            3 => (0, ((i as u32) << 8) | 1),
            4 => (u32::from(b'x'), (4 << 8) | (1 << 16) | 1),
            _ => (next_u32(), next_u32()),
        };
        let p = decode_parts(scalar, packed);
        let d = decode(scalar, packed);
        let di = decode_into(scalar, packed, &mut text_buf);
        assert_eq!(p.is_some(), d.is_some());
        assert_eq!(p.is_some(), di.is_some());
        if let Some(ev) = d {
            assert_eq!(text_buf.as_str(), ev.text());
            assert_eq!(encode(&ev), Some((scalar, packed)));
        }
    }
}

#[test]
fn steady_state_zero_alloc_canary_12000_cycles() {
    let events = [
        KeyEvent::key_down_with_modifiers(Key::A, "a", Modifiers::NONE),
        KeyEvent::key_down_with_modifiers(Key::B, "B", Modifiers::SHIFT),
        KeyEvent::key_down(Key::Unknown, "Ж"),
        KeyEvent::key_down(Key::Unknown, "📓"),
        KeyEvent::key_up(Key::Enter),
    ];
    let mut text_buf = String::with_capacity(16);
    let mut batch_wire = [(0u32, 0u32); 5];
    for (dst, ev) in batch_wire.iter_mut().zip(&events) {
        *dst = encode(ev).unwrap();
    }
    let mut batch_out = Vec::with_capacity(8);

    // Warm up once.
    let _ = decode_into(batch_wire[3].0, batch_wire[3].1, &mut text_buf);
    let _ = decode_parts_batch_into(&batch_wire, &mut batch_out);

    let (checksum, allocs, bytes) = measure_allocs(|| {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for i in 0..12_000usize {
            let ev = &events[i % events.len()];
            let (s, p) = encode(ev).unwrap();
            let (k, m, t) = decode_into(s, p, &mut text_buf).unwrap();
            h = mix_bytes(h, text_buf.as_bytes());
            h = mix_u64(
                h,
                u64::from(s)
                    ^ (u64::from(p) << 16)
                    ^ u64::from(m.shift)
                    ^ u64::from(t == KeyEventType::KeyDown)
                    ^ u64::from(k == Key::A),
            );
            let rej = decode_parts_batch_into(&batch_wire, &mut batch_out);
            h = mix_u64(h, (rej as u64) ^ (batch_out.len() as u64));
        }
        h
    });

    assert_ne!(checksum, 0);
    assert_eq!((allocs, bytes), (0, 0));
}

#[test]
fn paired_abab_release_benchmarks() {
    const ITERS: usize = 20_000;

    let wire: [(u32, u32); 4] = [
        encode(&KeyEvent::key_down_with_modifiers(
            Key::A,
            "a",
            Modifiers::NONE,
        ))
        .unwrap(),
        encode(&KeyEvent::key_down_with_modifiers(
            Key::Z,
            "Z",
            Modifiers::SHIFT,
        ))
        .unwrap(),
        encode(&KeyEvent::key_down(Key::Unknown, "Ж")).unwrap(),
        encode(&KeyEvent::key_down(Key::Unknown, "📓")).unwrap(),
    ];

    let mut text_buf = String::with_capacity(16);
    let run_base = || {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for i in 0..ITERS {
            let (s, p) = black_box(wire[i & 3]);
            let ev = decode(s, p).unwrap();
            h = mix_bytes(h, ev.text().as_bytes());
            h = mix_u64(
                h,
                u64::from(ev.is_key_down()) ^ u64::from(ev.modifiers().shift),
            );
        }
        h
    };
    let mut run_fast = || {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for i in 0..ITERS {
            let (s, p) = black_box(wire[i & 3]);
            let (_k, m, t) = decode_into(s, p, &mut text_buf).unwrap();
            h = mix_bytes(h, text_buf.as_bytes());
            h = mix_u64(
                h,
                u64::from(t == KeyEventType::KeyDown) ^ u64::from(m.shift),
            );
        }
        h
    };

    let _ = black_box(run_base());
    let _ = black_box(run_fast());

    let t0 = Instant::now();
    let (hb1, base_allocs, base_bytes) = measure_allocs(run_base);
    let tb1 = t0.elapsed().as_nanos();

    let t1 = Instant::now();
    let (hf1, fast_allocs, fast_bytes) = measure_allocs(&mut run_fast);
    let tf1 = t1.elapsed().as_nanos();

    let t2 = Instant::now();
    let hb2 = black_box(run_base());
    let tb2 = t2.elapsed().as_nanos();

    let t3 = Instant::now();
    let hf2 = black_box(run_fast());
    let tf2 = t3.elapsed().as_nanos();

    assert_eq!(hb1, hf1);
    assert_eq!(hb2, hf2);
    assert_eq!((fast_allocs, fast_bytes), (0, 0));

    let base_med = tb1.min(tb2).max(1);
    let fast_med = tf1.min(tf2).max(1);
    let speedup = base_med as f64 / fast_med as f64;
    println!(
        "ABAB [cranos_window_decode_into_vs_owned]: base={:.2} ms ({base_allocs} allocs / {base_bytes} B) | fast={:.2} ms ({fast_allocs} allocs / {fast_bytes} B) | speedup={speedup:.2}x | hash={hf1:#018x}",
        base_med as f64 / 1e6,
        fast_med as f64 / 1e6,
    );
}
