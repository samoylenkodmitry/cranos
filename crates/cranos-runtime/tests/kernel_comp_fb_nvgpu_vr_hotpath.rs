use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::{self, Display};
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::{
    encode_tic_2d_words, encode_topdown_bmp_into, encode_tsc_words, encode_turing_tex_pools_words,
    encode_ui_aurora_params, encode_ui_composite_rect_params, encode_ui_frost_h_params,
    encode_ui_frost_v_masked_params, encode_ui_glass_h_params, encode_ui_glass_v_tint_params,
    format_capture_limit_err, format_display_err, format_path_colon_display_err,
    format_prefixed_display_err, format_vr_game_missing_err, format_vr_launch_err,
    format_vr_launch_ok, format_vr_stop_err, join_slash_into, join_strs_into, p99_u64,
    words_to_le_bytes_32, write_ntfs_steam_cand_into, write_ui_attach_msg_into,
    write_ui_avx2_fallback_into, write_ui_corner_xor_err_into, write_ui_frost_scratch_err_into,
    write_ui_glass_scratch_err_into, write_ui_gop_range_err_into,
    write_ui_readback_mismatch_err_into, write_vr_capture_filename_into, write_vr_game_dir_into,
};
use cranos_runtime::time_zone::DateTime;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let active = TRACKING.try_with(Cell::get).unwrap_or(false);
        if active && !ptr.is_null() {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
            let _ = ALLOC_BYTES.try_with(|c| c.set(c.get().saturating_add(layout.size())));
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let active = TRACKING.try_with(Cell::get).unwrap_or(false);
        if active && !out.is_null() {
            let _ = REALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
            let _ = ALLOC_BYTES.try_with(|c| c.set(c.get().saturating_add(new_size)));
        }
        out
    }
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize, usize) {
    // Pre-touch thread-locals so lazy TLS init cannot happen inside the tracked window.
    let _ = TRACKING.try_with(|c| c.set(false));
    let _ = ALLOC_COUNT.try_with(|c| c.set(0));
    let _ = REALLOC_COUNT.try_with(|c| c.set(0));
    let _ = ALLOC_BYTES.try_with(|c| c.set(0));
    let _ = TRACKING.try_with(|c| c.set(true));
    let res = f();
    let _ = TRACKING.try_with(|c| c.set(false));
    let a = ALLOC_COUNT.try_with(Cell::get).unwrap_or(0);
    let r = REALLOC_COUNT.try_with(Cell::get).unwrap_or(0);
    let b = ALLOC_BYTES.try_with(Cell::get).unwrap_or(0);
    (res, a, r, b)
}

fn p99_ref(samples: &[u64]) -> u64 {
    if samples.is_empty() {
        return 0;
    }
    let mut v = samples.to_vec();
    v.sort_unstable();
    let idx = ((v.len() * 99) / 100).min(v.len() - 1);
    v[idx]
}

fn encode_topdown_bmp_ref(width: u32, height: u32, pixels: &[u8], is_bgra: bool) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let row_stride = (w * 3 + 3) & !3;
    let img_bytes = row_stride * h;
    let file_size = 54 + img_bytes;
    let mut bmp = vec![0u8; file_size];
    bmp[0..2].copy_from_slice(b"BM");
    bmp[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
    bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
    bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
    bmp[18..22].copy_from_slice(&(width as i32).to_le_bytes());
    bmp[22..26].copy_from_slice(&(-(height as i32)).to_le_bytes());
    bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
    bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
    bmp[34..38].copy_from_slice(&(img_bytes as u32).to_le_bytes());
    let src_row = w * 4;
    for y in 0..h {
        let s = y * src_row;
        if s >= pixels.len() {
            break;
        }
        let avail_px = ((pixels.len() - s) / 4).min(w);
        let d = 54 + y * row_stride;
        let (src_px, _) = pixels[s..s + avail_px * 4].as_chunks::<4>();
        let (dst_px, _) = bmp[d..d + avail_px * 3].as_chunks_mut::<3>();
        if is_bgra {
            for (sp, dp) in src_px.iter().zip(dst_px.iter_mut()) {
                dp[0] = sp[0];
                dp[1] = sp[1];
                dp[2] = sp[2];
            }
        } else {
            for (sp, dp) in src_px.iter().zip(dst_px.iter_mut()) {
                dp[0] = sp[2];
                dp[1] = sp[1];
                dp[2] = sp[0];
            }
        }
    }
    bmp
}

fn tic_set_bits_ref(words: &mut [u32; 8], hi: u32, lo: u32, val: u32) {
    let wi = (lo / 32) as usize;
    let shift = lo % 32;
    let width = hi - lo + 1;
    let mask = if width >= 32 {
        u32::MAX
    } else {
        (1u32 << width) - 1
    };
    words[wi] = (words[wi] & !(mask << shift)) | ((val & mask) << shift);
}

#[allow(clippy::too_many_arguments)]
fn encode_tic_2d_ref(
    fmt: u32,
    dtype: u32,
    swizzle: [u32; 4],
    gpu_va: u64,
    width: u32,
    height: u32,
    pitch_or_gob: u32,
    block_linear: bool,
) -> [u32; 8] {
    let mut w = [0u32; 8];
    tic_set_bits_ref(&mut w, 6, 0, fmt);
    tic_set_bits_ref(&mut w, 9, 7, dtype);
    tic_set_bits_ref(&mut w, 12, 10, dtype);
    tic_set_bits_ref(&mut w, 15, 13, dtype);
    tic_set_bits_ref(&mut w, 18, 16, dtype);
    tic_set_bits_ref(&mut w, 21, 19, swizzle[0]);
    tic_set_bits_ref(&mut w, 24, 22, swizzle[1]);
    tic_set_bits_ref(&mut w, 27, 25, swizzle[2]);
    tic_set_bits_ref(&mut w, 30, 28, swizzle[3]);
    if block_linear {
        tic_set_bits_ref(&mut w, 63, 41, ((gpu_va as u32) >> 9) & 0x007F_FFFF);
        tic_set_bits_ref(&mut w, 80, 64, ((gpu_va >> 32) as u32) & 0x0001_FFFF);
        tic_set_bits_ref(&mut w, 87, 85, 3);
        tic_set_bits_ref(&mut w, 98, 96, 0);
        tic_set_bits_ref(&mut w, 101, 99, pitch_or_gob.min(5));
        tic_set_bits_ref(&mut w, 104, 102, 0);
    } else {
        tic_set_bits_ref(&mut w, 63, 37, ((gpu_va as u32) >> 5) & 0x07FF_FFFF);
        tic_set_bits_ref(&mut w, 80, 64, ((gpu_va >> 32) as u32) & 0x0001_FFFF);
        tic_set_bits_ref(&mut w, 87, 85, 2);
        tic_set_bits_ref(&mut w, 111, 96, (pitch_or_gob >> 5) & 0xFFFF);
    }
    tic_set_bits_ref(&mut w, 112, 112, 1);
    tic_set_bits_ref(&mut w, 113, 113, 1);
    tic_set_bits_ref(&mut w, 114, 114, 1);
    tic_set_bits_ref(&mut w, 144, 128, width.saturating_sub(1) & 0x1_FFFF);
    tic_set_bits_ref(&mut w, 154, 151, if block_linear { 1 } else { 7 });
    tic_set_bits_ref(&mut w, 156, 155, 1);
    tic_set_bits_ref(&mut w, 159, 157, 7);
    tic_set_bits_ref(&mut w, 175, 160, height.saturating_sub(1) & 0xFFFF);
    tic_set_bits_ref(&mut w, 191, 191, 1);
    tic_set_bits_ref(&mut w, 216, 215, 2);
    tic_set_bits_ref(&mut w, 218, 217, 1);
    w
}

fn words_to_le_bytes_ref(words: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, w) in words.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn encode_turing_tex_pools_ref(
    tic_va: u64,
    tic_max_index: u32,
    tsc_va: u64,
    tsc_max_index: u32,
) -> Vec<u32> {
    let nvm = |subc: u32, mthd: u32, cnt: u32| (2 << 29) | (cnt << 16) | (subc << 13) | (mthd >> 2);
    let mut pb = Vec::new();
    for subc in [1u32, 0] {
        pb.extend_from_slice(&[
            nvm(subc, 0x1574, 3),
            (tic_va >> 32) as u32,
            tic_va as u32,
            tic_max_index & 0x3F_FFFF,
            nvm(subc, 0x155C, 3),
            (tsc_va >> 32) as u32,
            tsc_va as u32,
            tsc_max_index & 0xF_FFFF,
            nvm(subc, 0x1338, 1),
            0,
            nvm(subc, 0x1334, 1),
            0,
            nvm(subc, 0x1330, 1),
            0,
        ]);
    }
    pb
}

#[derive(Debug)]
struct SampleErr(&'static str, u32);

impl Display for SampleErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:#{}", self.0, self.1)
    }
}

#[test]
fn parity_compositor_bmp_and_gpu_descriptors() {
    // 1. p99_u64 parity across lengths 0..=160 and skewed patterns.
    assert_eq!(p99_u64(&[]), 0);
    assert_eq!(p99_u64(&[42]), 42);
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for len in 1..=160usize {
        let mut samples = Vec::with_capacity(len);
        for i in 0..len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407 ^ i as u64);
            samples.push((state >> 24) % 97_000);
        }
        assert_eq!(
            p99_u64(&samples),
            p99_ref(&samples),
            "p99 mismatch at len={len}"
        );
    }

    // 2. Top-down 24-bit BGR BMP parity across odd widths, truncation, and poisoned reuse.
    let mut reused = vec![0xAAu8; 4096];
    for &(w, h, bgra, cut) in &[
        (0u32, 0u32, true, 0usize),
        (0, 5, false, 0),
        (5, 0, true, 0),
        (1, 1, true, 4),
        (1, 3, false, 12),
        (2, 2, true, 16),
        (3, 5, false, 60),
        (4, 4, true, 64),
        (7, 5, true, 140),
        (15, 3, false, 180),
        (17, 11, true, 748),
        (64, 16, true, 4096),
        (19, 9, false, 201), // truncated mid-row and mid-frame
        (12, 8, true, 0),    // completely empty pixel slice
    ] {
        let mut pixels = vec![0u8; (w.max(1) as usize) * (h.max(1) as usize) * 4];
        for (i, b) in pixels.iter_mut().enumerate() {
            *b = ((i * 73 + 19) & 0xFF) as u8;
        }
        pixels.truncate(cut);
        let expected = encode_topdown_bmp_ref(w, h, &pixels, bgra);
        assert!(encode_topdown_bmp_into(w, h, &pixels, bgra, &mut reused));
        assert_eq!(
            reused, expected,
            "BMP mismatch w={w} h={h} bgra={bgra} cut={cut}"
        );
    }

    // 3. Turing 3D TIC/TSC descriptors & pool words.
    for (idx, &va) in [0u64, 0x20, 0x200, 0x1_0000_0400, 0xFFFF_FFFF_FFFF_FFE0]
        .iter()
        .enumerate()
    {
        let sw = if idx % 2 == 0 {
            [2, 3, 4, 5]
        } else {
            [4, 3, 2, 5]
        };
        for block_linear in [false, true] {
            let p_or_gob = if block_linear {
                idx as u32
            } else {
                (idx as u32 + 1) * 256
            };
            let got_words = encode_tic_2d_words(
                8 + idx as u32,
                2,
                sw,
                va,
                64 + idx as u32 * 3,
                32 + idx as u32 * 5,
                p_or_gob,
                block_linear,
            );
            let exp_words = encode_tic_2d_ref(
                8 + idx as u32,
                2,
                sw,
                va,
                64 + idx as u32 * 3,
                32 + idx as u32 * 5,
                p_or_gob,
                block_linear,
            );
            assert_eq!(got_words, exp_words);
            assert_eq!(
                words_to_le_bytes_32(&got_words),
                words_to_le_bytes_ref(&exp_words)
            );
        }
        let tsc = encode_tsc_words(
            idx as u32 % 3,
            (idx as u32 + 1) % 3,
            2,
            1 + (idx as u32 % 2),
            2,
            idx % 2 == 0,
        );
        let mut exp_tsc = [0u32; 8];
        exp_tsc[0] = (idx as u32 % 3)
            | (((idx as u32 + 1) % 3) << 3)
            | (2 << 6)
            | (1 << 13)
            | (1 << 14)
            | (1 << 17);
        exp_tsc[1] = (1 + (idx as u32 % 2))
            | (2 << 4)
            | ((if idx % 2 == 0 { 3 } else { 2 }) << 6)
            | (2 << 8);
        assert_eq!(tsc, exp_tsc);
        let pools = encode_turing_tex_pools_words(va, 17, va ^ 0x1200, 31);
        assert_eq!(
            pools.as_slice(),
            encode_turing_tex_pools_ref(va, 17, va ^ 0x1200, 31).as_slice()
        );
    }

    // 4. All 6 CUDA sm_75 UI parameter blocks vs explicit offset slicing.
    let comp = encode_ui_composite_rect_params(
        0x1122_3344_5566_7788,
        1920,
        0x8877_6655_4433_2211,
        640,
        11,
        22,
        33,
        44,
        55,
        66,
        0xAB07,
    );
    let mut comp_ref = [0u8; 56];
    comp_ref[0..8].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    comp_ref[8..12].copy_from_slice(&1920u32.to_le_bytes());
    comp_ref[16..24].copy_from_slice(&0x8877_6655_4433_2211u64.to_le_bytes());
    comp_ref[24..28].copy_from_slice(&640u32.to_le_bytes());
    comp_ref[28..32].copy_from_slice(&11u32.to_le_bytes());
    comp_ref[32..36].copy_from_slice(&22u32.to_le_bytes());
    comp_ref[36..40].copy_from_slice(&33u32.to_le_bytes());
    comp_ref[40..44].copy_from_slice(&44u32.to_le_bytes());
    comp_ref[44..48].copy_from_slice(&55u32.to_le_bytes());
    comp_ref[48..52].copy_from_slice(&66u32.to_le_bytes());
    comp_ref[52..56].copy_from_slice(&0xAB07u32.to_le_bytes());
    assert_eq!(comp, comp_ref);

    let fh = encode_ui_frost_h_params(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
    let mut fh_ref = [0u8; 56];
    fh_ref[0..8].copy_from_slice(&1u64.to_le_bytes());
    fh_ref[8..12].copy_from_slice(&2u32.to_le_bytes());
    fh_ref[16..24].copy_from_slice(&3u64.to_le_bytes());
    fh_ref[24..28].copy_from_slice(&4u32.to_le_bytes());
    fh_ref[28..32].copy_from_slice(&5u32.to_le_bytes());
    fh_ref[32..36].copy_from_slice(&6u32.to_le_bytes());
    fh_ref[36..40].copy_from_slice(&7u32.to_le_bytes());
    fh_ref[40..44].copy_from_slice(&8u32.to_le_bytes());
    fh_ref[44..48].copy_from_slice(&9u32.to_le_bytes());
    fh_ref[48..52].copy_from_slice(&10u32.to_le_bytes());
    fh_ref[52..56].copy_from_slice(&11u32.to_le_bytes());
    assert_eq!(fh, fh_ref);

    let fv =
        encode_ui_frost_v_masked_params(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17);
    let mut fv_ref = [0u8; 88];
    fv_ref[0..8].copy_from_slice(&1u64.to_le_bytes());
    fv_ref[8..12].copy_from_slice(&2u32.to_le_bytes());
    fv_ref[16..24].copy_from_slice(&3u64.to_le_bytes());
    fv_ref[24..28].copy_from_slice(&4u32.to_le_bytes());
    fv_ref[32..40].copy_from_slice(&5u64.to_le_bytes());
    for (idx, val) in (6u32..=17u32).enumerate() {
        fv_ref[40 + idx * 4..44 + idx * 4].copy_from_slice(&val.to_le_bytes());
    }
    assert_eq!(fv, fv_ref);

    let aur = encode_ui_aurora_params(0x4000, 1920, 1080, 1920, 42, true);
    let mut aur_ref = [0u8; 28];
    aur_ref[0..8].copy_from_slice(&0x4000u64.to_le_bytes());
    aur_ref[8..12].copy_from_slice(&1920u32.to_le_bytes());
    aur_ref[12..16].copy_from_slice(&1080u32.to_le_bytes());
    aur_ref[16..20].copy_from_slice(&1920u32.to_le_bytes());
    aur_ref[20..24].copy_from_slice(&42u32.to_le_bytes());
    aur_ref[24..28].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(aur, aur_ref);

    let gh = encode_ui_glass_h_params(100, 200, 10, 20, 300, 400, 1920, 2048, 8);
    let mut gh_ref = [0u8; 44];
    gh_ref[0..8].copy_from_slice(&100u64.to_le_bytes());
    gh_ref[8..16].copy_from_slice(&200u64.to_le_bytes());
    gh_ref[16..20].copy_from_slice(&10u32.to_le_bytes());
    gh_ref[20..24].copy_from_slice(&20u32.to_le_bytes());
    gh_ref[24..28].copy_from_slice(&300u32.to_le_bytes());
    gh_ref[28..32].copy_from_slice(&400u32.to_le_bytes());
    gh_ref[32..36].copy_from_slice(&1920u32.to_le_bytes());
    gh_ref[36..40].copy_from_slice(&2048u32.to_le_bytes());
    gh_ref[40..44].copy_from_slice(&8u32.to_le_bytes());
    assert_eq!(gh, gh_ref);

    let gv = encode_ui_glass_v_tint_params(200, 100, 10, 20, 300, 400, 2048, 8, 0x1234_5678, 0x99);
    let mut gv_ref = [0u8; 48];
    gv_ref[0..8].copy_from_slice(&200u64.to_le_bytes());
    gv_ref[8..16].copy_from_slice(&100u64.to_le_bytes());
    gv_ref[16..20].copy_from_slice(&10u32.to_le_bytes());
    gv_ref[20..24].copy_from_slice(&20u32.to_le_bytes());
    gv_ref[24..28].copy_from_slice(&300u32.to_le_bytes());
    gv_ref[28..32].copy_from_slice(&400u32.to_le_bytes());
    gv_ref[32..36].copy_from_slice(&2048u32.to_le_bytes());
    gv_ref[36..40].copy_from_slice(&8u32.to_le_bytes());
    gv_ref[40..44].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    gv_ref[44..48].copy_from_slice(&0x99u32.to_le_bytes());
    assert_eq!(gv, gv_ref);
}

#[test]
fn parity_ui_shader_vr_string_formatters() {
    let mut buf = String::with_capacity(128);

    for &(off, bytes, ceil) in &[(0u64, 0u64, 0u64), (0x40_0000, 8_294_400, 0x200_0000)] {
        write_ui_gop_range_err_into(&mut buf, off, bytes, ceil);
        assert_eq!(
            buf,
            format!("GOP off {off:#x}+{bytes}B exceeds fixed UI layout ceiling {ceil:#x}")
        );
    }

    for &(sx, sy, bar1_px, gpu_px) in &[
        (0u32, 0u32, 0u32, 0u32),
        (960, 540, 0x005A_A53C, 0xFFFF_FFFF),
    ] {
        write_ui_readback_mismatch_err_into(&mut buf, sx, sy, bar1_px, gpu_px);
        assert_eq!(
            buf,
            format!("readback mismatch at ({sx},{sy}): bar1={bar1_px:#010x} gpu={gpu_px:#010x}")
        );
        write_ui_corner_xor_err_into(&mut buf, bar1_px, gpu_px);
        assert_eq!(
            buf,
            format!("corner XOR proof failed: expected={bar1_px:#010x} got={gpu_px:#010x}")
        );
    }

    write_ui_attach_msg_into(&mut buf, 1920, 1080, 0, 16 << 20, 128 << 20);
    assert_eq!(
        buf,
        format!(
            "RTX 2070 DMA {}x{} @vram+{:#x} scratch={}MiB ui_pool={}MiB (verified)",
            1920,
            1080,
            0,
            (16u64 << 20) >> 20,
            (128u64 << 20) >> 20,
        )
    );
    write_ui_avx2_fallback_into(&mut buf, "busy");
    assert_eq!(buf, "avx2-fallback(busy)");
    write_ui_frost_scratch_err_into(&mut buf, 64 << 20, 16 << 20);
    assert_eq!(
        buf,
        format!(
            "frost H-pass scratch {} KiB exceeds gop_scratch {} KiB",
            (64u64 << 20) >> 10,
            (16u64 << 20) >> 10
        )
    );
    write_ui_glass_scratch_err_into(&mut buf, 800, 600, 32 << 20, 16 << 20);
    assert_eq!(
        buf,
        format!(
            "glass blur rect {}x{} ({} KiB) exceeds GOP scratch ({} KiB)",
            800,
            600,
            (32u64 << 20) >> 10,
            (16u64 << 20) >> 10
        )
    );

    let err = SampleErr("bad_bank", 7);
    assert_eq!(format_display_err(&err), format!("{err}"));
    assert_eq!(
        format_prefixed_display_err("shader pack store unavailable: ", &err),
        format!("shader pack store unavailable: {err}")
    );
    assert_eq!(
        format_path_colon_display_err("/esp/CRANSHD0.DAT", &err),
        format!("/esp/CRANSHD0.DAT: {err}")
    );
    let warnings = vec![String::from("bank0 crc"), String::from("bank1 missing")];
    join_strs_into(&mut buf, &warnings, "; ");
    assert_eq!(buf, warnings.join("; "));
    join_strs_into(&mut buf, &[], "; ");
    assert_eq!(buf, "");

    join_slash_into(&mut buf, "/data/Pictures", "Screenshots");
    assert_eq!(buf, "/data/Pictures/Screenshots");
    write_ntfs_steam_cand_into(&mut buf, 2, "Program Files (x86)/Steam");
    assert_eq!(buf, "/ntfs2/Program Files (x86)/Steam");
    write_vr_game_dir_into(&mut buf, "/ntfs0/steamwin", "Beat Saber");
    assert_eq!(buf, "/ntfs0/steamwin/steamapps/common/Beat Saber");
    assert_eq!(
        format_vr_game_missing_err("620980"),
        "VR game '620980' not found in Steam libraries"
    );
    assert_eq!(
        format_vr_launch_err("Beat Saber", "error: busy"),
        "Failed to launch VR container for Beat Saber: error: busy"
    );
    assert_eq!(
        format_vr_launch_ok("Beat Saber", "620980"),
        "Launching Beat Saber (AppID 620980) in CranVR"
    );
    assert_eq!(
        format_vr_stop_err("Failed to stop VR container (", &err),
        format!("Failed to stop VR container ({err:?})")
    );
    assert_eq!(
        format_capture_limit_err(64),
        "Headset capture exceeds 64 MiB limit."
    );

    for &(seq, ms, dt) in &[
        (
            0u32,
            123u64,
            Some(DateTime {
                year: 2026,
                month: 12,
                day: 26,
                weekday: 6,
                hour: 9,
                minute: 5,
                second: 3,
            }),
        ),
        (
            1234,
            99_999_999_942_u64,
            Some(DateTime {
                year: 2019,
                month: 1,
                day: 2,
                weekday: 3,
                hour: 4,
                minute: 5,
                second: 6,
            }),
        ),
        (42, 7, None),
    ] {
        write_vr_capture_filename_into(&mut buf, "cranos", "png", seq, dt, ms);
        let expected = if let Some(at) = dt.filter(|at| at.year >= 2020) {
            format!(
                "cranos-{:04}-{:02}-{:02}-{:02}{:02}{:02}-{seq:03}.png",
                at.year, at.month, at.day, at.hour, at.minute, at.second
            )
        } else {
            format!("cranos-t{ms:09}-{seq:03}.png")
        };
        assert_eq!(buf, expected);
    }
}

#[test]
fn fail_closed_adversarial_probes() {
    let mut probe_count = 0usize;
    let mut bmp = Vec::with_capacity(4096);
    let mut str_buf = String::with_capacity(512);
    let dummy_px = [0x11u8; 256];

    // BMP overflow & pathological aspect probes (250 probes).
    assert!(!encode_topdown_bmp_into(
        1,
        u32::MAX,
        &dummy_px,
        true,
        &mut bmp
    ));
    assert!(bmp.is_empty());
    assert!(!encode_topdown_bmp_into(
        i32::MAX as u32 + 1,
        1,
        &dummy_px,
        false,
        &mut bmp
    ));
    assert!(bmp.is_empty());
    for i in 0..250u32 {
        let (w, h) = match i % 5 {
            0 => (u32::MAX, 1 + (i % 7)),
            1 => (0x4000_0001, 4),
            2 => (1 + (i % 19), u32::MAX),
            3 => (0, i),
            _ => (i % 23, (i * 3) % 13),
        };
        let cut = ((i as usize) * 17) % (dummy_px.len() + 1);
        let _ = encode_topdown_bmp_into(w, h, &dummy_px[..cut], i % 2 == 0, &mut bmp);
        probe_count += 1;
    }

    // p99_u64 adversarial slices including empty, extremes, constant, reverse (150 probes).
    let mut ring = [0u64; 140];
    for i in 0..150usize {
        let n = i % ring.len();
        for (k, slot) in ring[..n].iter_mut().enumerate() {
            *slot = match (i + k) % 4 {
                0 => 0,
                1 => u64::MAX,
                2 => u64::MAX.saturating_sub(k as u64),
                _ => (i as u64).wrapping_mul(131) ^ (k as u64),
            };
        }
        let got = p99_u64(&ring[..n]);
        assert_eq!(got, p99_ref(&ring[..n]));
        probe_count += 1;
    }

    // Filename & path formatter edge inputs (320 probes: negative/huge years, max seq/ms, empty strings).
    for i in 0..320usize {
        let dt = match i % 4 {
            0 => None,
            1 => Some(DateTime {
                year: -5 + (i as i32 % 12),
                month: (i % 13) as u8,
                day: (i % 32) as u8,
                weekday: (i % 7) as u8,
                hour: (i % 25) as u8,
                minute: (i % 61) as u8,
                second: (i % 61) as u8,
            }),
            2 => Some(DateTime {
                year: 2020 + (i as i32 % 8500),
                month: 12,
                day: 31,
                weekday: 6,
                hour: 23,
                minute: 59,
                second: 59,
            }),
            _ => Some(DateTime {
                year: 1999,
                month: 1,
                day: 1,
                weekday: 0,
                hour: 0,
                minute: 0,
                second: 0,
            }),
        };
        let seq = if i % 10 == 0 { u32::MAX } else { i as u32 * 37 };
        let ms = if i % 11 == 0 {
            u64::MAX
        } else {
            (i as u64) * 1_000_003
        };
        write_vr_capture_filename_into(&mut str_buf, "p", "mp4", seq, dt, ms);
        assert!(str_buf.starts_with("p-"));
        assert!(str_buf.ends_with(".mp4"));
        write_ui_readback_mismatch_err_into(&mut str_buf, i as u32, u32::MAX, 0, u32::MAX);
        assert!(str_buf.contains("0xffffffff"));
        join_slash_into(&mut str_buf, "", "");
        assert_eq!(str_buf, "/");
        probe_count += 1;
    }

    assert!(probe_count >= 700);
}

#[test]
fn steady_state_zero_alloc_canary() {
    let mut ring = [0u64; 128];
    for (i, slot) in ring.iter_mut().enumerate() {
        *slot = ((i * 7919) % 10_000) as u64;
    }
    let pixels = vec![0x5Au8; 64 * 64 * 4];
    let mut bmp_out = vec![0u8; 54 + (64 * 3) * 64];
    let mut s_out = String::with_capacity(512);
    let warn_items = [
        String::from("warn_a"),
        String::from("warn_b"),
        String::from("warn_c"),
    ];
    let dt = Some(DateTime {
        year: 2026,
        month: 12,
        day: 26,
        weekday: 6,
        hour: 23,
        minute: 45,
        second: 12,
    });

    let (checksum, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..2000u64 {
            acc = acc.wrapping_add(p99_u64(&ring));
            let ok = encode_topdown_bmp_into(64, 64, &pixels, (i & 1) == 0, &mut bmp_out);
            acc = acc.wrapping_add(
                bmp_out[54 + ((i as usize * 31) % (bmp_out.len() - 54))] as u64 + ok as u64,
            );

            let tic =
                encode_tic_2d_words(8, 2, [2, 3, 4, 5], 0x1000_0000 + i * 32, 64, 64, 256, false);
            let tsc = encode_tsc_words(2, 2, 2, 1, 1, false);
            let tb = words_to_le_bytes_32(&tic);
            let pools = encode_turing_tex_pools_words(0x2000 + i * 256, 1, 0x4000, 1);
            acc = acc.wrapping_add(tb[0] as u64 + tsc[0] as u64 + pools[0] as u64);

            let cp = encode_ui_composite_rect_params(
                0x1000, 1920, 0x2000, 1920, 0, 0, 0, 0, 64, 64, 255,
            );
            let fh = encode_ui_frost_h_params(0x1000, 1920, 0x3000, 64, 0, 0, 64, 64, 0, 1920, 4);
            let fv = encode_ui_frost_v_masked_params(
                0x3000, 64, 0x2000, 64, 0x1000, 1920, 0, 0, 0, 0, 64, 64, 0, 0, 1080, 4, 255,
            );
            let aur = encode_ui_aurora_params(0x1000, 1920, 1080, 1920, i as u32, true);
            let gh = encode_ui_glass_h_params(0x1000, 0x3000, 0, 0, 64, 64, 1920, 1920, 4);
            let gv =
                encode_ui_glass_v_tint_params(0x3000, 0x1000, 0, 0, 64, 64, 1920, 4, 0x112233, 200);
            acc = acc.wrapping_add((cp[0] ^ fh[0] ^ fv[0] ^ aur[0] ^ gh[0] ^ gv[0]) as u64);

            write_ui_attach_msg_into(&mut s_out, 1920, 1080, 0x10000, 16 << 20, 128 << 20);
            acc = acc.wrapping_add(s_out.len() as u64);
            write_ui_frost_scratch_err_into(&mut s_out, 64 << 20, 16 << 20);
            acc = acc.wrapping_add(s_out.len() as u64);

            join_strs_into(&mut s_out, &warn_items, "; ");
            acc = acc.wrapping_add(s_out.len() as u64);
            join_slash_into(&mut s_out, "/data/Pictures/Screenshots", "frame.png");
            acc = acc.wrapping_add(s_out.len() as u64);
            write_ntfs_steam_cand_into(&mut s_out, 1, "SteamLibrary");
            acc = acc.wrapping_add(s_out.len() as u64);
            write_vr_game_dir_into(&mut s_out, "/ntfs1/SteamLibrary", "Beat Saber");
            acc = acc.wrapping_add(s_out.len() as u64);
            write_vr_capture_filename_into(&mut s_out, "cranos", "png", i as u32, dt, i);
            acc = acc.wrapping_add(s_out.len() as u64);
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!((allocs, reallocs, bytes), (0, 0, 0));
}

fn abab_bench(
    name: &str,
    rounds: usize,
    mut opt_fn: impl FnMut() -> u64,
    mut ref_fn: impl FnMut() -> u64,
) {
    let mut opt_ns = Vec::with_capacity(rounds);
    let mut ref_ns = Vec::with_capacity(rounds);
    let mut sum_opt = 0u64;
    let mut sum_ref = 0u64;
    for r in 0..rounds {
        if r % 2 == 0 {
            let t0 = Instant::now();
            sum_opt = sum_opt.wrapping_add(black_box(opt_fn()));
            opt_ns.push(t0.elapsed().as_nanos() as u64);

            let t1 = Instant::now();
            sum_ref = sum_ref.wrapping_add(black_box(ref_fn()));
            ref_ns.push(t1.elapsed().as_nanos() as u64);
        } else {
            let t1 = Instant::now();
            sum_ref = sum_ref.wrapping_add(black_box(ref_fn()));
            ref_ns.push(t1.elapsed().as_nanos() as u64);

            let t0 = Instant::now();
            sum_opt = sum_opt.wrapping_add(black_box(opt_fn()));
            opt_ns.push(t0.elapsed().as_nanos() as u64);
        }
    }
    assert_eq!(sum_opt, sum_ref, "ABAB checksum mismatch in {name}");
    assert_ne!(sum_opt, 0, "ABAB zero checksum in {name}");
    opt_ns.sort_unstable();
    ref_ns.sort_unstable();
    let med_opt = opt_ns[opt_ns.len() / 2].max(1);
    let med_ref = ref_ns[ref_ns.len() / 2].max(1);
    let speedup = (med_ref as f64) / (med_opt as f64);
    println!(
        "[bench] {name:<32} ref_med={med_ref:>9} ns  opt_med={med_opt:>9} ns  speedup={speedup:.2}x"
    );
}

#[test]
#[ignore = "paired --release benchmark"]
fn abab_release_benchmarks() {
    let mut ring = [0u64; 128];
    for (i, slot) in ring.iter_mut().enumerate() {
        *slot = ((i * 2654435761) % 50_000) as u64;
    }
    abab_bench(
        "compositor_p99_u64_128",
        10,
        || {
            let mut acc = 0u64;
            for _ in 0..400 {
                acc = acc.wrapping_add(p99_u64(black_box(&ring)));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..400 {
                acc = acc.wrapping_add(p99_ref(black_box(&ring)));
            }
            acc
        },
    );

    let px_1080p = vec![0x7Cu8; 1920 * 1080 * 4];
    let mut bmp_reuse = vec![0u8; 54 + 1920 * 3 * 1080];
    abab_bench(
        "fb_encode_topdown_bmp_1080p",
        10,
        || {
            encode_topdown_bmp_into(1920, 1080, black_box(&px_1080p), true, &mut bmp_reuse);
            u64::from(bmp_reuse[54]) + u64::from(bmp_reuse[bmp_reuse.len() - 1])
        },
        || {
            let bmp = encode_topdown_bmp_ref(1920, 1080, black_box(&px_1080p), true);
            u64::from(bmp[54]) + u64::from(bmp[bmp.len() - 1])
        },
    );

    abab_bench(
        "nvgpu_3d_tex_pools_stack",
        10,
        || {
            let mut acc = 0u64;
            for i in 0..1000u64 {
                let words = encode_turing_tex_pools_words(
                    black_box(0x1_0000_0000 + i * 256),
                    17,
                    black_box(0x2_0000_0000 + i * 256),
                    31,
                );
                acc = acc.wrapping_add(u64::from(words[2]) + u64::from(words[6]));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..1000u64 {
                let words = encode_turing_tex_pools_ref(
                    black_box(0x1_0000_0000 + i * 256),
                    17,
                    black_box(0x2_0000_0000 + i * 256),
                    31,
                );
                acc = acc.wrapping_add(u64::from(words[2]) + u64::from(words[6]));
            }
            acc
        },
    );

    let mut ui_buf = String::with_capacity(128);
    abab_bench(
        "nvgpu_ui_attach_msg_into",
        10,
        || {
            let mut acc = 0u64;
            for i in 0..1000u64 {
                write_ui_attach_msg_into(
                    &mut ui_buf,
                    1920,
                    1080,
                    0x40_0000 + i,
                    16 << 20,
                    128 << 20,
                );
                acc = acc.wrapping_add(
                    ui_buf.len() as u64 + u64::from(ui_buf.as_bytes()[ui_buf.len() - 1]),
                );
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..1000u64 {
                let s = format!(
                    "RTX 2070 DMA {}x{} @vram+{:#x} scratch={}MiB ui_pool={}MiB (verified)",
                    1920,
                    1080,
                    0x40_0000 + i,
                    (16u64 << 20) >> 20,
                    (128u64 << 20) >> 20
                );
                acc = acc.wrapping_add(s.len() as u64 + u64::from(s.as_bytes()[s.len() - 1]));
            }
            acc
        },
    );

    let dt = DateTime {
        year: 2026,
        month: 12,
        day: 26,
        weekday: 6,
        hour: 23,
        minute: 45,
        second: 12,
    };
    let mut cap_buf = String::with_capacity(64);
    abab_bench(
        "vr_captures_filename_into",
        10,
        || {
            let mut acc = 0u64;
            for i in 0..1000u32 {
                write_vr_capture_filename_into(&mut cap_buf, "cranos", "png", i, Some(dt), 0);
                acc = acc.wrapping_add(
                    cap_buf.len() as u64 + u64::from(cap_buf.as_bytes()[cap_buf.len() - 5]),
                );
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..1000u32 {
                let s = format!(
                    "cranos-{:04}-{:02}-{:02}-{:02}{:02}{:02}-{:03}.png",
                    dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, i
                );
                acc = acc.wrapping_add(s.len() as u64 + u64::from(s.as_bytes()[s.len() - 5]));
            }
            acc
        },
    );

    let mut path_buf = String::with_capacity(96);
    abab_bench(
        "vr_games_ntfs_steam_cand_into",
        10,
        || {
            let mut acc = 0u64;
            for i in 0..1000usize {
                write_ntfs_steam_cand_into(&mut path_buf, i % 4, "Program Files (x86)/Steam");
                acc = acc.wrapping_add(path_buf.len() as u64 + u64::from(path_buf.as_bytes()[5]));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..1000usize {
                let vol = i % 4;
                let s = format!("/ntfs{vol}/Program Files (x86)/Steam");
                acc = acc.wrapping_add(s.len() as u64 + u64::from(s.as_bytes()[5]));
            }
            acc
        },
    );
}
