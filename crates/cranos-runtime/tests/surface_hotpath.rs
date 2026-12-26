use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::surface::{WHEEL, convert_xrgb, matches_xrgb, poll_deadline};

fn reference_convert_xrgb(bytes: &mut [u8]) {
    for px in bytes.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
        px[3] = 255;
    }
}

fn reference_matches_xrgb(src: &[u8], rgba: &[u8]) -> bool {
    !src.is_empty()
        && src.len().is_multiple_of(4)
        && src.len() == rgba.len()
        && src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rgba.as_chunks::<4>().0.iter())
            .all(|(s, d)| *d == [s[2], s[1], s[0], 255])
}

fn pattern_bytes(len: usize, seed: u32) -> Vec<u8> {
    let mut out = vec![0u8; len];
    for (i, b) in out.iter_mut().enumerate() {
        let v = (i as u32)
            .wrapping_mul(2_654_435_761)
            .wrapping_add(seed.wrapping_mul(374_761_393));
        *b = (v >> 16) as u8;
    }
    out
}

#[test]
fn empty_polls_stop_suspending_the_guest_only_for_startup_or_recent_input() {
    let mut until = 0;
    assert_eq!(poll_deadline(&mut until, 5, 0, 0), 5);
    assert_eq!(poll_deadline(&mut until, 6, 1, 0), 16_000_006);
    let wheel = (WHEEL as u64) << 48 | 5 << 24 | 1;
    assert_eq!(poll_deadline(&mut until, 7, 1, wheel), 7);
    assert_eq!(poll_deadline(&mut until, 250_000_006, 1, 0), 250_000_006);
    assert_eq!(poll_deadline(&mut until, 250_000_007, 1, 0), 266_000_007);
}

#[test]
fn convert_and_matches_xrgb_bit_exact_for_all_lengths_0_to_260_and_full_frames() {
    // Exhaustively check every byte length 0..=260 (every remainder mod 32, mod 8, and mod 4).
    for len in 0usize..=260 {
        let src = pattern_bytes(len, len as u32 + 17);
        let mut got = src.clone();
        let mut expected = src.clone();
        convert_xrgb(&mut got);
        reference_convert_xrgb(&mut expected);
        assert_eq!(got, expected, "convert_xrgb mismatch at len={len}");
        assert_eq!(
            matches_xrgb(&src, &got),
            reference_matches_xrgb(&src, &got),
            "matches_xrgb positive mismatch at len={len}"
        );

        // Verify trailing unaligned bytes (if any) were untouched.
        let aligned = len & !3;
        assert_eq!(&got[aligned..], &src[aligned..]);

        // For every valid multiple-of-4 length > 0, flip EVERY SINGLE BYTE position and confirm
        // matches_xrgb detects every single mismatch (including alpha != 255).
        if len > 0 && len.is_multiple_of(4) {
            assert!(matches_xrgb(&src, &got));
            for flip_pos in 0..len {
                let mut mutated = got.clone();
                mutated[flip_pos] ^= 0x01;
                assert!(
                    !matches_xrgb(&src, &mutated),
                    "matches_xrgb missed 1-bit flip at byte {flip_pos} (len={len})"
                );
            }
            // Mismatched lengths must return false.
            assert!(!matches_xrgb(&src, &got[..len - 4]));
        }
    }

    // Full 1280x720 and 1920x1080 frame parity + single-pixel tail mismatch detection.
    for &(w, h) in &[(1280usize, 720usize), (1920usize, 1080usize)] {
        let len = w * h * 4;
        let src = pattern_bytes(len, (w ^ h) as u32);
        let mut got = src.clone();
        let mut expected = src.clone();
        convert_xrgb(&mut got);
        reference_convert_xrgb(&mut expected);
        assert_eq!(got, expected, "full frame {w}x{h} convert_xrgb mismatch");
        assert!(matches_xrgb(&src, &got));

        // Flip alpha byte on the very last pixel of a 1080p frame!
        got[len - 1] = 254;
        assert!(!matches_xrgb(&src, &got));
        got[len - 1] = 255;
        // Flip red byte in the middle of the frame!
        got[len / 2] ^= 0x80;
        assert!(!matches_xrgb(&src, &got));
    }
}

#[test]
#[ignore = "manual paired ABAB --release performance measurement for surface.rs"]
fn bench_surface_xrgb_abab() {
    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn baseline_convert_u64(bytes: &mut [u8]) {
        let mut chunks = bytes.chunks_exact_mut(8);
        for chunk in &mut chunks {
            let w = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let swapped = ((w & 0x00FF_0000_00FF_0000) >> 16)
                | ((w & 0x0000_00FF_0000_00FF) << 16)
                | (w & 0x0000_FF00_0000_FF00)
                | 0xFF00_0000_FF00_0000;
            chunk.copy_from_slice(&swapped.to_le_bytes());
        }
        for pixel in chunks.into_remainder().chunks_exact_mut(4) {
            pixel.swap(0, 2);
            pixel[3] = 255;
        }
    }

    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn baseline_matches(src: &[u8], rgba: &[u8]) -> bool {
        !src.is_empty()
            && src.len().is_multiple_of(4)
            && src.len() == rgba.len()
            && src
                .chunks_exact(4)
                .zip(rgba.chunks_exact(4))
                .all(|(s, d)| d == [s[2], s[1], s[0], 255])
    }

    let frame_bytes = 1920 * 1080 * 4;
    let src = pattern_bytes(frame_bytes, 99);
    let mut rgba_expected = src.clone();
    reference_convert_xrgb(&mut rgba_expected);

    let mut buf_a = src.clone();
    let mut buf_b = src.clone();

    fn measure_pair<FA, FB>(label: &str, bytes_per_iter: usize, iters: usize, mut a: FA, mut b: FB)
    where
        FA: FnMut(),
        FB: FnMut(),
    {
        let mut a_us = [0u128; 2];
        let mut b_us = [0u128; 2];
        for pair in 0..2 {
            let t0 = Instant::now();
            for _ in 0..iters {
                a();
            }
            a_us[pair] = t0.elapsed().as_micros();

            let t1 = Instant::now();
            for _ in 0..iters {
                b();
            }
            b_us[pair] = t1.elapsed().as_micros();
        }
        let a_avg = (a_us[0] + a_us[1]) as f64 / (2.0 * iters as f64);
        let b_avg = (b_us[0] + b_us[1]) as f64 / (2.0 * iters as f64);
        let a_gbs = (bytes_per_iter as f64) / (a_avg * 1000.0);
        let b_gbs = (bytes_per_iter as f64) / (b_avg * 1000.0);
        println!(
            "{label}: baseline={a_avg:.1} us ({a_gbs:.2} GB/s) -> opt={b_avg:.1} us ({b_gbs:.2} GB/s) => {:.2}x",
            a_avg / b_avg.max(0.001)
        );
    }

    measure_pair(
        "1920x1080 convert_xrgb",
        frame_bytes,
        40,
        || {
            baseline_convert_u64(black_box(&mut buf_a));
        },
        || {
            convert_xrgb(black_box(&mut buf_b));
        },
    );
    assert_eq!(buf_a, buf_b);

    measure_pair(
        "1920x1080 matches_xrgb",
        frame_bytes,
        40,
        || {
            assert!(baseline_matches(black_box(&src), black_box(&rgba_expected)));
        },
        || {
            assert!(matches_xrgb(black_box(&src), black_box(&rgba_expected)));
        },
    );
}
