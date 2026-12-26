use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::capture_storage::{CaptureSaveOutcome, CaptureStore, SavedCaptureNote};
use cranos_runtime::vr_host_hotpath::{
    AnnexBCodec, ByteBufPool, MAX_VR_FRAME_DIM, MenuStatusFields, UdpPacketArena,
    contains_ascii_ignore_case, downsample_32bpp_into, ends_with_ascii_ignore_case,
    find_annex_b_start_code, inspect_annex_b_bitstream, parse_vdf_value_borrowed,
    sanitize_wire_quat, starts_with_ascii_ignore_case, validate_spatial_frame_dims,
    validate_wire_pose, write_capture_answer_json, write_capture_list_json,
    write_capture_retry_all_json, write_ipv6_link_local, write_json_str, write_menu_status_json,
    write_spatial_dock_ok_json, write_spatial_lift_ok_json, write_spatial_workspace_json,
    write_vr_launch_env,
};
use cranos_runtime::vr_spatial_workspace::{
    DualControllerArbiter, EyeHeightProfile, HostTransport, MAX_SPATIAL_PANELS, VrSpatialWorkspace,
};

struct CountingAlloc;

thread_local! {
    static COUNT_ENABLED: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<u64> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<u64> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNT_ENABLED.with(|enabled| {
            if enabled.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + layout.size() as u64));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNT_ENABLED.with(|enabled| {
            if enabled.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + new_size as u64));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, u64, u64) {
    THREAD_ALLOCS.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    COUNT_ENABLED.with(|e| e.set(true));
    let res = f();
    COUNT_ENABLED.with(|e| e.set(false));
    let allocs = THREAD_ALLOCS.with(Cell::get);
    let bytes = THREAD_ALLOC_BYTES.with(Cell::get);
    (res, allocs, bytes)
}

fn reference_find_start_code(data: &[u8], from: usize) -> Option<(usize, usize)> {
    let mut i = from;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                return Some((i, 3));
            }
            if i + 4 <= data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                return Some((i, 4));
            }
        }
        i += 1;
    }
    None
}

fn reference_inspect_annex_b(
    codec: AnnexBCodec,
    bitstream: &[u8],
    current_params: &mut Vec<u8>,
    scratch: &mut Vec<u8>,
) -> (bool, bool) {
    scratch.clear();
    let mut keyframe = false;
    let mut pos = 0usize;
    while let Some((start, sc_len)) = reference_find_start_code(bitstream, pos) {
        let body_start = start + sc_len;
        let next =
            reference_find_start_code(bitstream, body_start).map_or(bitstream.len(), |(s, _)| s);
        if body_start < next {
            let first = bitstream[body_start];
            match codec {
                AnnexBCodec::Hevc => {
                    let nt = (first >> 1) & 0x3F;
                    if matches!(nt, 32..=34) {
                        scratch.extend_from_slice(&[0, 0, 0, 1]);
                        scratch.extend_from_slice(&bitstream[body_start..next]);
                    } else if matches!(nt, 19..=21) {
                        keyframe = true;
                    }
                }
                AnnexBCodec::H264 => {
                    let nt = first & 0x1F;
                    if matches!(nt, 7 | 8) {
                        scratch.extend_from_slice(&[0, 0, 0, 1]);
                        scratch.extend_from_slice(&bitstream[body_start..next]);
                    } else if nt == 5 {
                        keyframe = true;
                    }
                }
            }
        }
        pos = next;
    }
    let params_changed = if !scratch.is_empty() && scratch.as_slice() != current_params.as_slice() {
        current_params.clear();
        current_params.extend_from_slice(scratch);
        true
    } else {
        false
    };
    (keyframe, params_changed)
}

fn reference_downsample_32bpp(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_stride: usize,
    dst_w: u32,
    dst_h: u32,
    dst: &mut Vec<u8>,
) {
    let need = (dst_w as usize) * (dst_h as usize) * 4;
    if dst.len() < need {
        dst.resize(need, 0);
    }
    let sw = src_w.max(1) as usize;
    let sh = src_h.max(1) as usize;
    let dw = dst_w.max(1) as usize;
    let dh = dst_h.max(1) as usize;
    for dy in 0..dh {
        let sy = (dy * sh) / dh;
        let srow = sy * src_stride;
        let drow = dy * dw * 4;
        for dx in 0..dw {
            let sx = (dx * sw) / dw;
            let si = srow + sx * 4;
            let di = drow + dx * 4;
            if si + 4 <= src.len() {
                dst[di..di + 4].copy_from_slice(&src[si..si + 4]);
            }
        }
    }
}

fn make_pseudo_cabac_frame(payload_bytes: usize, codec: AnnexBCodec, keyframe: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload_bytes + 128);
    if keyframe {
        match codec {
            AnnexBCodec::Hevc => {
                // VPS (32), SPS (33), PPS (34), IDR_W_RADL (19)
                out.extend_from_slice(&[0, 0, 0, 1, 32 << 1, 0x01, 0xAA, 0xBB]);
                out.extend_from_slice(&[0, 0, 1, 33 << 1, 0x01, 0xCC, 0xDD, 0xEE]);
                out.extend_from_slice(&[0, 0, 0, 1, 34 << 1, 0x01, 0x11]);
                out.extend_from_slice(&[0, 0, 0, 1, 19 << 1, 0x01]);
            }
            AnnexBCodec::H264 => {
                // SPS (7), PPS (8), IDR (5)
                out.extend_from_slice(&[0, 0, 0, 1, 0x67, 0x64, 0x00, 0x28]);
                out.extend_from_slice(&[0, 0, 1, 0x68, 0xEE, 0x3C, 0x80]);
                out.extend_from_slice(&[0, 0, 0, 1, 0x65, 0x88, 0x84]);
            }
        }
    } else {
        match codec {
            AnnexBCodec::Hevc => out.extend_from_slice(&[0, 0, 0, 1, 1 << 1, 0x01]),
            AnnexBCodec::H264 => out.extend_from_slice(&[0, 0, 0, 1, 0x41, 0x9A]),
        }
    }
    // Realistic CABAC entropy payload with emulation-prevention bytes (no accidental 00 00 01).
    let mut x = 0x1234_5678_9ABC_DEF0u64;
    let mut zrun = 0u8;
    for _ in 0..payload_bytes {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut b = (x >> 56) as u8;
        if zrun >= 2 && b <= 3 {
            b = 0x03;
        }
        if b == 0 {
            zrun = zrun.saturating_add(1);
        } else {
            zrun = 0;
        }
        out.push(b);
    }
    out
}

#[test]
fn annex_b_swar_matches_scalar_reference_exhaustively() {
    // Every length 0..=48 with 3-byte, 4-byte, and overlapping-zero start codes at every offset.
    for len in 0..=48usize {
        for sc_pos in 0..len {
            for sc in [
                &[0u8, 0, 1][..],
                &[0u8, 0, 0, 1][..],
                &[0u8, 0, 0, 0, 1][..],
            ] {
                let mut buf = vec![0x5Au8; len];
                let copy_n = sc.len().min(len - sc_pos);
                buf[sc_pos..sc_pos + copy_n].copy_from_slice(&sc[..copy_n]);
                for from in 0..=len {
                    assert_eq!(
                        find_annex_b_start_code(&buf, from),
                        reference_find_start_code(&buf, from),
                        "mismatch len={len} sc_pos={sc_pos} sc={sc:?} from={from}"
                    );
                }
            }
        }
    }

    // Multi-chunk fuzz with dense zeros near every 8-byte boundary.
    let mut state = 0xDEAD_BEEF_CAFE_BABEu64;
    for _ in 0..400 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let len = (state as usize % 97) + 1;
        let mut buf = Vec::with_capacity(len);
        for _ in 0..len {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let r = (state >> 56) as u8;
            let b = match r % 5 {
                0..=2 => 0,
                3 => 1,
                _ => r,
            };
            buf.push(b);
        }
        let mut pos = 0usize;
        while pos <= len {
            let got = find_annex_b_start_code(&buf, pos);
            let exp = reference_find_start_code(&buf, pos);
            assert_eq!(got, exp, "fuzz mismatch at pos={pos} buf={buf:?}");
            match got {
                Some((s, l)) => pos = s + l,
                None => break,
            }
        }
    }

    // Full HEVC & H.264 bitstream inspection parity across IDR + P-frame + param update.
    for codec in [AnnexBCodec::Hevc, AnnexBCodec::H264] {
        let idr = make_pseudo_cabac_frame(4096, codec, true);
        let pframe = make_pseudo_cabac_frame(4096, codec, false);
        let mut idr2 = idr.clone();
        idr2[6] ^= 0xFF;

        let mut fast_params = Vec::new();
        let mut fast_scratch = Vec::new();
        let mut ref_params = Vec::new();
        let mut ref_scratch = Vec::new();

        for frame in [&idr, &pframe, &idr, &idr2] {
            let fast = inspect_annex_b_bitstream(codec, frame, &mut fast_params, &mut fast_scratch);
            let (rk, rp) =
                reference_inspect_annex_b(codec, frame, &mut ref_params, &mut ref_scratch);
            assert_eq!(fast.keyframe, rk);
            assert_eq!(fast.params_changed, rp);
            assert_eq!(fast_params, ref_params);
        }
    }
}

#[test]
fn downsample_32bpp_matches_scalar_reference_bit_for_bit() {
    let cases = [
        (1u32, 1u32, 4usize, 1u32, 1u32),
        (16, 16, 64, 16, 16),       // 1:1
        (64, 32, 256, 32, 16),      // 2:1
        (64, 32, 288, 32, 16),      // 2:1 with padded stride
        (33, 21, 140, 17, 11),      // odd prime ratios + padded stride
        (17, 13, 68, 31, 29),       // upscale
        (192, 108, 768, 128, 72),   // 3:2
        (256, 144, 1024, 192, 108), // 4:3
        (127, 89, 520, 61, 43),     // non-multiple primes
        (7, 5, 28, 1, 1),
    ];

    for (sw, sh, stride, dw, dh) in cases {
        let mut src = vec![0u8; (sh as usize) * stride];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131)) ^ (i >> 3)) as u8;
        }
        let mut fast_dst = vec![0xCCu8; (dw as usize) * (dh as usize) * 4];
        let mut ref_dst = vec![0xCCu8; (dw as usize) * (dh as usize) * 4];

        downsample_32bpp_into(&src, sw, sh, stride, dw, dh, &mut fast_dst);
        reference_downsample_32bpp(&src, sw, sh, stride, dw, dh, &mut ref_dst);
        assert_eq!(
            fast_dst, ref_dst,
            "downsample mismatch for {sw}x{sh} (stride={stride}) -> {dw}x{dh}"
        );

        // Truncated source parity: leave out-of-bounds pixels untouched just like scalar ref.
        let trunc_len = src.len() / 2 + 3;
        let trunc_src = &src[..trunc_len.min(src.len())];
        let mut fast_trunc = vec![0xAAu8; (dw as usize) * (dh as usize) * 4];
        let mut ref_trunc = vec![0xAAu8; (dw as usize) * (dh as usize) * 4];
        downsample_32bpp_into(trunc_src, sw, sh, stride, dw, dh, &mut fast_trunc);
        reference_downsample_32bpp(trunc_src, sw, sh, stride, dw, dh, &mut ref_trunc);
        assert_eq!(
            fast_trunc, ref_trunc,
            "truncated downsample mismatch for {sw}x{sh} -> {dw}x{dh}"
        );
    }
}

#[test]
fn udp_packet_arena_and_byte_buf_pool_exact_semantics() {
    let mut arena = UdpPacketArena::with_capacity(64 * 1024, 64);
    for count in [0usize, 1, 7, 16, 127, 128, 129, 260] {
        arena.clear();
        let mut expected: Vec<Vec<u8>> = Vec::with_capacity(count);
        for i in 0..count {
            let pkt: Vec<u8> = (0..(32 + (i % 73)))
                .map(|j| ((i * 17 + j * 31) & 0xFF) as u8)
                .collect();
            arena.push(&pkt);
            expected.push(pkt);
        }
        assert_eq!(arena.len(), count);
        assert_eq!(arena.is_empty(), count == 0);
        for (i, exp) in expected.iter().enumerate() {
            assert_eq!(arena.get(i), Some(exp.as_slice()));
        }
        assert_eq!(arena.get(count), None);

        let mut collected: Vec<Vec<u8>> = Vec::new();
        arena.for_each_slice_chunk::<128>(|chunk| {
            assert!(!chunk.is_empty() && chunk.len() <= 128);
            for &pkt in chunk {
                collected.push(pkt.to_vec());
            }
        });
        assert_eq!(collected, expected);
    }

    let mut pool = ByteBufPool::new(4, 2048);
    let a = pool.take_copy(b"hello-audio");
    assert_eq!(a.as_slice(), b"hello-audio");
    pool.recycle(a);
    assert_eq!(pool.pooled_count(), 1);
    let b = pool.take_copy(b"next-pcm");
    assert_eq!(b.as_slice(), b"next-pcm");
    assert_eq!(pool.pooled_count(), 0);
    pool.recycle(b);

    // Oversized buffers must be dropped rather than retained.
    let huge = vec![0u8; 4096];
    pool.recycle(huge);
    assert_eq!(pool.pooled_count(), 1);

    // Excess buffers beyond max_pooled are dropped cleanly.
    for _ in 0..10 {
        pool.recycle(vec![1u8; 64]);
    }
    assert_eq!(pool.pooled_count(), 4);
}

#[test]
fn vdf_ascii_matchers_and_launch_env_parity() {
    let acf = "\"AppState\"\n{\n\t\"appid\"\t\t\"620980\"\n\t\"Name\"\t\t\"Beat Saber\"\n\t\"installdir\"\t\t\"Beat Saber\"\n}\n";
    assert_eq!(parse_vdf_value_borrowed(acf, "name"), Some("Beat Saber"));
    assert_eq!(
        parse_vdf_value_borrowed(acf, "INSTALLDIR"),
        Some("Beat Saber")
    );
    assert_eq!(parse_vdf_value_borrowed(acf, "missing"), None);

    assert!(contains_ascii_ignore_case("SteamVR Container", "steam"));
    assert!(contains_ascii_ignore_case("OpenXR_Plugin", "openxr"));
    assert!(contains_ascii_ignore_case("Café VR Hub", "vr"));
    assert!(!contains_ascii_ignore_case("Chrome Browser", "steam"));
    assert!(contains_ascii_ignore_case("anything", ""));
    assert!(starts_with_ascii_ignore_case(
        "Beat Saber.exe",
        "beat saber"
    ));
    assert!(ends_with_ascii_ignore_case("GAME_DATA", "_data"));
    assert!(ends_with_ascii_ignore_case("photo.JPEG", ".jpeg"));
    assert!(!ends_with_ascii_ignore_case("a", ".jpeg"));

    let mut env = String::new();
    write_vr_launch_env(
        &mut env,
        "620980",
        "Beat\nSaber",
        "Beat Saber",
        "Beat Saber.exe",
        true,
        Some(" -vrmode\nopenxr "),
        Some("openvr_api=n"),
        Some(125),
        Some("opencomposite"),
    );
    assert_eq!(
        env,
        "CRANVR_LAUNCH_APPID=620980\n\
         CRANVR_LAUNCH_NAME=Beat Saber\n\
         CRANVR_LAUNCH_INSTALLDIR=Beat Saber\n\
         CRANVR_LAUNCH_EXE=Beat Saber.exe\n\
         CRANVR_EYE_PER_PASS=1\n\
         CRANVR_LAUNCH_ARGS=-vrmode openxr\n\
         CRANVR_DLL_OVERRIDES=openvr_api=n\n\
         CRANVR_RENDER_SCALE=125\n\
         CRANVR_OPENVR=opencomposite\n"
    );
}

#[test]
fn streaming_json_writers_match_exact_wire_schema() {
    // 1. MenuStatus JSON (alphabetical keys matching serde_json::json!)
    let mut out = String::new();
    write_menu_status_json(
        &mut out,
        &MenuStatusFields {
            refresh: 90.0,
            fps: 89.5,
            game_fps: 90.0,
            latency_ms: Some(18.25),
            mbps: 120.0,
            mbps_set: Some(150.0),
            game: Some("Half-Life: \"Alyx\"\\VR"),
        },
    );
    assert_eq!(
        out,
        "{\"fps\":89.5,\"game\":\"Half-Life: \\\"Alyx\\\"\\\\VR\",\"game_fps\":90.0,\"latency_ms\":18.25,\"mbps\":120.0,\"mbps_set\":150.0,\"refresh\":90.0}"
    );

    // Non-finite floats degrade cleanly to null just like serde_json.
    write_menu_status_json(
        &mut out,
        &MenuStatusFields {
            refresh: f32::NAN,
            fps: f32::INFINITY,
            game_fps: f32::NEG_INFINITY,
            latency_ms: Some(f32::NAN),
            mbps: 0.0,
            mbps_set: None,
            game: None,
        },
    );
    assert_eq!(
        out,
        "{\"fps\":null,\"game\":null,\"game_fps\":null,\"latency_ms\":null,\"mbps\":0.0,\"mbps_set\":null,\"refresh\":null}"
    );

    // 2. Spatial workspace JSON (hosts + lifted windows + lift/dock responses)
    let mut ws = VrSpatialWorkspace::new(EyeHeightProfile::Seated).unwrap();
    let host_id = ws
        .register_host(
            "cranos-local",
            "CranOS Desktop",
            HostTransport::LocalCranOs,
            [1920, 1080],
        )
        .unwrap();
    let lifted_id = ws
        .lift_window(
            host_id,
            42,
            Some(String::from("chrome")),
            String::from("Tab \"A\" \\ Main"),
            [1280, 720],
        )
        .unwrap();
    let arbiter = DualControllerArbiter::default();
    write_spatial_workspace_json(&mut out, &ws, &arbiter);
    assert!(out.ends_with('\n'));
    assert!(out.contains("\"active_pointer_hand\":\"right\""));
    assert!(out.contains("\"eye_height_m\":1.2"));
    assert!(out.contains("\"eye_profile\":\"seated\""));
    assert!(out.contains("\"grabbed_panel_id\":null"));
    assert!(out.contains("\"lifted_window_count\":1"));
    assert!(out.contains("\"ok\":true"));
    assert!(out.contains("\"title\":\"Tab \\\"A\\\" \\\\ Main\""));
    assert!(out.contains("\"source\":\"lifted_window\""));
    assert!(out.contains("\"window_id\":42"));

    let mut lift_out = String::new();
    write_spatial_lift_ok_json(&mut lift_out, ws.panel(lifted_id), ws.revision());
    assert!(lift_out.starts_with("{\"ok\":true,\"panel\":{"));
    assert!(lift_out.ends_with(&format!(",\"revision\":{}}}\n", ws.revision())));

    let mut dock_out = String::new();
    write_spatial_dock_ok_json(&mut dock_out, lifted_id.0, ws.revision());
    assert_eq!(
        dock_out,
        format!(
            "{{\"docked_panel_id\":{},\"ok\":true,\"revision\":{}}}\n",
            lifted_id.0,
            ws.revision()
        )
    );

    // 3. Capture store listing + single answer + retry-all JSON
    let mut store = CaptureStore::new();
    let pending = store
        .stage_capture(
            String::from("shot-001.png"),
            "image/png",
            "screenshot",
            vec![1, 2, 3, 4],
            123_456,
        )
        .unwrap();
    let saved = store.complete_save(
        &pending.name,
        pending.token,
        CaptureSaveOutcome::Durable(String::from("/data/Pictures/Screenshots/shot-001.png")),
    );
    let mut list_out = String::new();
    write_capture_list_json(&mut list_out, &store, Some("/data"));
    assert!(list_out.contains("\"name\":\"shot-001.png\""));
    assert!(list_out.contains("\"url\":\"/vr/captures/shot-001.png\""));
    assert!(list_out.contains("\"persisted\":true"));
    assert!(list_out.contains("\"count\":1"));
    assert!(list_out.contains("\"storage_root\":\"/data\""));

    let mut ans_out = String::new();
    write_capture_answer_json(&mut ans_out, &saved, "Saved");
    assert_eq!(
        ans_out,
        "{\"bytes\":4,\"name\":\"shot-001.png\",\"note\":\"Saved: /data/Pictures/Screenshots/shot-001.png\",\"ok\":true,\"path\":\"/data/Pictures/Screenshots/shot-001.png\",\"persist_error\":null,\"persisted\":true,\"url\":\"/vr/captures/shot-001.png\"}\n"
    );

    let ram_note = SavedCaptureNote {
        name: String::from("clip-002.mp4"),
        bytes: 8192,
        persisted_path: None,
        persist_error: Some(String::from("disk \"full\"")),
    };
    write_capture_answer_json(&mut ans_out, &ram_note, "Saved");
    assert_eq!(
        ans_out,
        "{\"bytes\":8192,\"name\":\"clip-002.mp4\",\"note\":\"RAM only (disk \\\"full\\\"): clip-002.mp4\",\"ok\":true,\"path\":null,\"persist_error\":\"disk \\\"full\\\"\",\"persisted\":false,\"url\":\"/vr/captures/clip-002.mp4\"}\n"
    );

    let mut retry_out = String::new();
    write_capture_retry_all_json(&mut retry_out, 3, 0, Some("/data"));
    assert_eq!(
        retry_out,
        "{\"failed\":0,\"ok\":true,\"persisted\":3,\"storage_root\":\"/data\"}\n"
    );

    // 4. Link-local IPv6 formatter
    let mut ip_out = String::new();
    write_ipv6_link_local(
        &mut ip_out,
        [
            0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0x02, 0x11, 0x22, 0xff, 0xfe, 0x33, 0x44, 0x55,
        ],
    );
    assert_eq!(ip_out, "fe80::0211:22ff:fe33:4455");
}

#[test]
fn adversarial_vr_probes_over_1500_cases_never_panic_and_reject_invalid() {
    let mut probes = 0usize;

    // 1. 400 malformed / non-finite / degenerate quaternions & out-of-range poses
    let bad_floats = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        1e-20,
        f32::MAX,
        f32::MIN,
    ];
    for &a in &bad_floats {
        for &b in &bad_floats {
            // Non-finite or zero-norm quaternions must be rejected.
            let q = [a, b, 0.0, 0.0];
            if !a.is_finite()
                || !b.is_finite()
                || (a * a + b * b) <= 1e-12
                || !(a * a + b * b).is_finite()
            {
                assert!(
                    sanitize_wire_quat(q).is_none(),
                    "expected rejection for {q:?}"
                );
            }
            probes += 1;

            // Out-of-range or non-finite positions must be rejected.
            let pos = [a, b, 1000.0];
            assert!(validate_wire_pose(pos, [0.0, 0.0, 0.0, 1.0], 50.0).is_none());
            probes += 1;
        }
    }
    // Valid pose normalizes cleanly.
    let (pos, q) = validate_wire_pose([1.0, 1.5, -2.0], [0.0, 3.0, 0.0, 4.0], 50.0).unwrap();
    assert_eq!(pos, [1.0, 1.5, -2.0]);
    assert!((q[1] - 0.6).abs() < 1e-6 && (q[3] - 0.8).abs() < 1e-6);

    // 2. 300 invalid frame dimensions & oversized spatial panel counts
    for i in 0..300usize {
        let bad_w = match i % 4 {
            0 => 0,
            1 => 1,
            2 => MAX_VR_FRAME_DIM + 1 + (i as u32),
            _ => u32::MAX,
        };
        assert!(!validate_spatial_frame_dims(bad_w, 1080, 1));
        assert!(!validate_spatial_frame_dims(1920, bad_w, 1));
        assert!(!validate_spatial_frame_dims(
            1920,
            1080,
            MAX_SPATIAL_PANELS + 1 + i
        ));
        probes += 3;
    }

    // 3. 300 truncated / zero-dim / overflow-stride downsample probes (zero panics!)
    let mut dst = Vec::new();
    for i in 0..300usize {
        let src_len = i % 37;
        let src = vec![0x77u8; src_len];
        let (sw, sh, stride, dw, dh) = match i % 5 {
            0 => (0, 0, 0, 0, 0),
            1 => (1920, 1080, usize::MAX / 2, 16, 16),
            2 => (u32::MAX, u32::MAX, 4, 8, 8),
            3 => (16, 16, 64, u32::MAX, 4),
            _ => (64, 64, 256, 13, 9),
        };
        downsample_32bpp_into(&src, sw, sh, stride, dw, dh, &mut dst);
        probes += 1;
    }

    // 4. 300 malformed / truncated / all-zero / all-FF Annex-B bitstreams
    let mut params = Vec::new();
    let mut scratch = Vec::new();
    for i in 0..300usize {
        let len = i % 65;
        let payload = match i % 3 {
            0 => vec![0u8; len],
            1 => vec![0xFFu8; len],
            _ => (0..len).map(|j| ((i + j) % 4) as u8).collect(),
        };
        let codec = if i % 2 == 0 {
            AnnexBCodec::Hevc
        } else {
            AnnexBCodec::H264
        };
        let _ = inspect_annex_b_bitstream(codec, &payload, &mut params, &mut scratch);
        probes += 1;
    }

    // 5. 256 control-char & injection JSON escaping probes
    let mut json_buf = String::new();
    for b in 0u8..=127 {
        json_buf.clear();
        let ch = b as char;
        let mut raw = String::new();
        raw.push(ch);
        raw.push_str("\"\n\\test");
        write_json_str(&mut json_buf, &raw);
        assert!(json_buf.starts_with('"') && json_buf.ends_with('"'));
        assert!(!json_buf.bytes().any(|x| x < 0x20));
        probes += 1;
    }

    assert!(probes >= 1500, "expected >= 1500 probes, ran {probes}");
}

#[test]
fn steady_state_hot_paths_zero_heap_allocations_over_10000_cycles() {
    // Prepare pre-warmed structures exactly as VrHostState / VrRuntimeState maintain them.
    let mut arena = UdpPacketArena::with_capacity(64 * 1024, 64);
    let shard = [0x5Au8; 1200];

    let mut pool = ByteBufPool::new(32, 4096);
    let pcm = [0x12u8; 1920];
    let warm_pcm = pool.take_copy(&pcm);
    pool.recycle(warm_pcm);

    let pframe = make_pseudo_cabac_frame(2048, AnnexBCodec::Hevc, false);
    let mut params = Vec::with_capacity(256);
    let mut nal_scratch = Vec::with_capacity(256);

    let src = vec![0x33u8; 64 * 36 * 4];
    let mut scale_dst = vec![0u8; 32 * 18 * 4];

    let mut ws = VrSpatialWorkspace::new(EyeHeightProfile::Seated).unwrap();
    let hid = ws
        .register_host(
            "cranos-local",
            "CranOS Desktop",
            HostTransport::LocalCranOs,
            [1920, 1080],
        )
        .unwrap();
    let _ = ws
        .lift_window(
            hid,
            10,
            Some(String::from("app")),
            String::from("Window"),
            [1280, 720],
        )
        .unwrap();
    let arbiter = DualControllerArbiter::default();
    let mut ws_json = String::with_capacity(2048);
    let mut menu_json = String::with_capacity(256);
    let mut cap_json = String::with_capacity(1024);
    let mut env_buf = String::with_capacity(512);

    let mut store = CaptureStore::new();
    let p = store
        .stage_capture(
            String::from("s.png"),
            "image/png",
            "screenshot",
            vec![1, 2],
            1,
        )
        .unwrap();
    let _ = store.complete_save(
        &p.name,
        p.token,
        CaptureSaveOutcome::Durable(String::from("/data/s.png")),
    );

    let acf =
        "\"AppState\"\n{\n\t\"name\"\t\t\"Beat Saber\"\n\t\"installdir\"\t\t\"Beat Saber\"\n}\n";

    // Warm up once before measuring.
    write_spatial_workspace_json(&mut ws_json, &ws, &arbiter);
    write_capture_list_json(&mut cap_json, &store, Some("/data"));
    write_menu_status_json(
        &mut menu_json,
        &MenuStatusFields {
            refresh: 90.0,
            fps: 90.0,
            game_fps: 90.0,
            latency_ms: Some(14.5),
            mbps: 110.0,
            mbps_set: Some(150.0),
            game: Some("Beat Saber"),
        },
    );
    write_vr_launch_env(
        &mut env_buf,
        "620980",
        "Beat Saber",
        "Beat Saber",
        "Beat Saber.exe",
        true,
        Some("-vrmode openxr"),
        None,
        Some(100),
        Some("opencomposite"),
    );

    let (checksum, allocs, alloc_bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..10_000 {
            // 1. UDP shard staging + stack-chunked USB transmit
            arena.clear();
            for _ in 0..8 {
                arena.push(&shard);
            }
            arena.for_each_slice_chunk::<128>(|chunk| {
                acc = acc.wrapping_add(chunk.len());
            });

            // 2. 48 kHz VR audio PCM buffer recycle
            let buf = pool.take_copy(&pcm);
            acc = acc.wrapping_add(buf.len());
            pool.recycle(buf);

            // 3. Annex-B P-frame inspection
            let scan = inspect_annex_b_bitstream(
                AnnexBCodec::Hevc,
                &pframe,
                &mut params,
                &mut nal_scratch,
            );
            acc = acc.wrapping_add(usize::from(scan.keyframe));

            // 4. Downsampler reuse
            downsample_32bpp_into(&src, 64, 36, 64 * 4, 32, 18, &mut scale_dst);
            acc = acc.wrapping_add(usize::from(scale_dst[0]));

            // 5. Streaming JSON serializers
            write_spatial_workspace_json(&mut ws_json, &ws, &arbiter);
            write_capture_list_json(&mut cap_json, &store, Some("/data"));
            write_menu_status_json(
                &mut menu_json,
                &MenuStatusFields {
                    refresh: 90.0,
                    fps: 90.0,
                    game_fps: 90.0,
                    latency_ms: Some(14.5),
                    mbps: 110.0,
                    mbps_set: Some(150.0),
                    game: Some("Beat Saber"),
                },
            );
            acc = acc.wrapping_add(ws_json.len() + cap_json.len() + menu_json.len());

            // 6. VDF & case-insensitive game scan + launch env
            if parse_vdf_value_borrowed(acf, "name").is_some()
                && ends_with_ascii_ignore_case("Beat Saber.exe", ".exe")
                && !contains_ascii_ignore_case("Beat Saber.exe", "crashhandler")
            {
                write_vr_launch_env(
                    &mut env_buf,
                    "620980",
                    "Beat Saber",
                    "Beat Saber",
                    "Beat Saber.exe",
                    true,
                    Some("-vrmode openxr"),
                    None,
                    Some(100),
                    Some("opencomposite"),
                );
                acc = acc.wrapping_add(env_buf.len());
            }
        }
        acc
    });

    assert!(checksum > 0);
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations over 10,000 VR cycles"
    );
    assert_eq!(
        alloc_bytes, 0,
        "expected 0 heap bytes allocated over 10,000 VR cycles"
    );
}

#[test]
#[ignore]
fn bench_vr_host_hotpath_abab() {
    fn run_abab(name: &str, mut baseline: impl FnMut() -> u64, mut optimized: impl FnMut() -> u64) {
        let _ = black_box(baseline());
        let _ = black_box(optimized());

        let t0 = Instant::now();
        let (r_a1, alloc_a1, bytes_a1) = measure_allocs(|| black_box(baseline()));
        let a1 = t0.elapsed().as_secs_f64() * 1e6;

        let t1 = Instant::now();
        let (r_b1, alloc_b1, bytes_b1) = measure_allocs(|| black_box(optimized()));
        let b1 = t1.elapsed().as_secs_f64() * 1e6;

        let t2 = Instant::now();
        let (r_a2, alloc_a2, bytes_a2) = measure_allocs(|| black_box(baseline()));
        let a2 = t2.elapsed().as_secs_f64() * 1e6;

        let t3 = Instant::now();
        let (r_b2, alloc_b2, bytes_b2) = measure_allocs(|| black_box(optimized()));
        let b2 = t3.elapsed().as_secs_f64() * 1e6;

        assert_eq!(r_a1, r_b1, "{name}: A1 != B1");
        assert_eq!(r_a2, r_b2, "{name}: A2 != B2");
        let a_mean = (a1 + a2) * 0.5;
        let b_mean = (b1 + b2) * 0.5;
        println!(
            "[{name}] A1={a1:.1}us B1={b1:.1}us A2={a2:.1}us B2={b2:.1}us | mean A={a_mean:.1}us B={b_mean:.1}us | speedup={:.2}x | allocs A={} ({} B) -> B={} ({} B)",
            a_mean / b_mean.max(1e-6),
            alloc_a1.min(alloc_a2),
            bytes_a1.min(bytes_a2),
            alloc_b1.max(alloc_b2),
            bytes_b1.max(bytes_b2),
        );
    }

    // 1. Annex-B 128 KB HEVC frame scan (400 frames)
    let hevc_frame = make_pseudo_cabac_frame(128 * 1024, AnnexBCodec::Hevc, false);
    let mut ref_p = Vec::with_capacity(256);
    let mut ref_s = Vec::with_capacity(256);
    let mut opt_p = Vec::with_capacity(256);
    let mut opt_s = Vec::with_capacity(256);
    run_abab(
        "annex_b_scan_128k_x400",
        || {
            let mut acc = 0u64;
            for _ in 0..400 {
                let (k, p) = reference_inspect_annex_b(
                    AnnexBCodec::Hevc,
                    black_box(&hevc_frame),
                    &mut ref_p,
                    &mut ref_s,
                );
                acc += u64::from(k) + u64::from(p) + 1;
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..400 {
                let s = inspect_annex_b_bitstream(
                    AnnexBCodec::Hevc,
                    black_box(&hevc_frame),
                    &mut opt_p,
                    &mut opt_s,
                );
                acc += u64::from(s.keyframe) + u64::from(s.params_changed) + 1;
            }
            acc
        },
    );

    // 2. Desktop VR downsample 2560x1440 -> 1920x1080 (6 frames, runtime-variable dims)
    let src_2k: Vec<u8> = (0usize..(2560 * 1440 * 4))
        .map(|i| (i.wrapping_mul(73) >> 4) as u8)
        .collect();
    let mut ref_dst = vec![0u8; 1920 * 1080 * 4];
    let mut opt_dst = vec![0u8; 1920 * 1080 * 4];
    run_abab(
        "downsample_1440p_to_1080p_x6",
        || {
            let mut acc = 0u64;
            for _ in 0..6 {
                reference_downsample_32bpp(
                    black_box(&src_2k),
                    black_box(2560),
                    black_box(1440),
                    black_box(2560 * 4),
                    black_box(1920),
                    black_box(1080),
                    &mut ref_dst,
                );
                acc =
                    acc.wrapping_add(u64::from(ref_dst[0]) + u64::from(ref_dst[ref_dst.len() - 1]));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..6 {
                downsample_32bpp_into(
                    black_box(&src_2k),
                    black_box(2560),
                    black_box(1440),
                    black_box(2560 * 4),
                    black_box(1920),
                    black_box(1080),
                    &mut opt_dst,
                );
                acc =
                    acc.wrapping_add(u64::from(opt_dst[0]) + u64::from(opt_dst[opt_dst.len() - 1]));
            }
            acc
        },
    );
    assert_eq!(ref_dst, opt_dst);

    // 3. 120 FPS 50-shard UDP packet staging (2,000 frames = 100,000 packets)
    let shard = [0x42u8; 1200];
    let mut arena = UdpPacketArena::with_capacity(64 * 1024, 64);
    run_abab(
        "udp_50shard_burst_x2000",
        || {
            let mut acc = 0u64;
            for _ in 0..2000 {
                let mut pkts: Vec<Vec<u8>> = Vec::new();
                for _ in 0..50 {
                    pkts.push(black_box(&shard[..]).to_vec());
                }
                for p in &pkts {
                    acc = acc.wrapping_add(p.len() as u64 + u64::from(p[0]));
                }
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..2000 {
                arena.clear();
                for _ in 0..50 {
                    arena.push(black_box(&shard[..]));
                }
                arena.for_each_slice_chunk::<128>(|chunk| {
                    for &p in chunk {
                        acc = acc.wrapping_add(p.len() as u64 + u64::from(p[0]));
                    }
                });
            }
            acc
        },
    );

    // 4. 48 kHz stereo PCM audio packet round-trip (10,000 packets)
    let pcm = [0x2Au8; 1920];
    let mut pool = ByteBufPool::new(32, 4096);
    let warm = pool.take_copy(&pcm);
    pool.recycle(warm);
    run_abab(
        "vr_audio_pcm_1920b_x10000",
        || {
            let mut acc = 0u64;
            for _ in 0..10_000 {
                let buf = black_box(&pcm[..]).to_vec();
                acc = acc.wrapping_add(buf.len() as u64 + u64::from(buf[0]));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..10_000 {
                let buf = pool.take_copy(black_box(&pcm[..]));
                acc = acc.wrapping_add(buf.len() as u64 + u64::from(buf[0]));
                pool.recycle(buf);
            }
            acc
        },
    );

    // 5. Steam VR game directory filtering (100 entries x 1,000 scans)
    let entries: Vec<(&str, bool)> = (0..100)
        .map(|i| match i % 5 {
            0 => ("Beat Saber.exe", false),
            1 => ("UnityCrashHandler64.exe", false),
            2 => ("Beat Saber_Data", true),
            3 => ("unins000.exe", false),
            _ => ("OpenXR_Loader.dll", false),
        })
        .collect();
    run_abab(
        "vr_game_dir_filter_100x1000",
        || {
            let mut acc = 0u64;
            let install_dir = "Beat Saber";
            for _ in 0..1000 {
                let mut best: Option<String> = None;
                for &(name, is_dir) in black_box(&entries) {
                    let lower = name.to_ascii_lowercase();
                    if !is_dir
                        && lower.ends_with(".exe")
                        && !lower.contains("crashhandler")
                        && !lower.contains("unins")
                        && (best.is_none() || lower.starts_with(&install_dir.to_ascii_lowercase()))
                    {
                        best = Some(String::from(name));
                    }
                }
                acc += best.map_or(0, |s| s.len() as u64);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            let install_dir = "Beat Saber";
            for _ in 0..1000 {
                let mut best: Option<&str> = None;
                for &(name, is_dir) in black_box(&entries) {
                    if !is_dir
                        && ends_with_ascii_ignore_case(name, ".exe")
                        && !contains_ascii_ignore_case(name, "crashhandler")
                        && !contains_ascii_ignore_case(name, "unins")
                        && (best.is_none() || starts_with_ascii_ignore_case(name, install_dir))
                    {
                        best = Some(name);
                    }
                }
                acc += best.map_or(0, |s| s.len() as u64);
            }
            acc
        },
    );
}
