#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::borrow::Cow;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_60hz_pass3_compose_vr_livewin_hotpath::{
    MAX_VR_MENU_JSON_DEPTH, ParsedVrMenuRequest, VrBenchProfileScoreView, VrMenuJsonSyntaxErr,
    append_vr_benchmark_report_json_into, append_vr_menu_request_json_into,
    assign_vec_u8_reusing_capacity, format_compose_cell_key_stack, parse_vr_menu_request_json,
    write_vr_benchmark_report_json_into, write_vr_menu_request_json_into,
};
use cranos_runtime::openai_sse::push_json_escape_strict;

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACKING.with(|on| {
            if on.get() {
                ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACKING.with(|on| {
            if on.get() {
                REALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACKING.with(|on| on.set(true));
    let out = f();
    TRACKING.with(|on| on.set(false));
    (
        out,
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    )
}

fn verify_allocator_canary() {
    let (len, allocs, _, bytes) = measure_allocs(|| {
        let bx = black_box(Box::new([0xA5u8; 64]));
        black_box(&bx);
        let len = bx.len();
        drop(black_box(bx));
        len
    });
    assert_eq!(len, 64);
    assert!(
        allocs >= 1 && bytes >= 64,
        "allocator canary failed: allocs={allocs} bytes={bytes}"
    );
}

#[test]
fn vr_menu_request_parse_and_serialize_parity() {
    assert_eq!(
        parse_vr_menu_request_json(r#"{"type":"console","action":"set","id":"fps","value":"120"}"#),
        Ok(Some(ParsedVrMenuRequest::Set {
            id: Cow::Borrowed("fps"),
            subject: None,
            value: Cow::Borrowed("120"),
        }))
    );
    assert_eq!(
        parse_vr_menu_request_json(
            r#"{"action":"run","id":"game.play","subject":"C:\\Games\\Beat Saber.exe"}"#
        ),
        Ok(Some(ParsedVrMenuRequest::Run {
            id: Cow::Borrowed("game.play"),
            subject: Some(Cow::Owned(String::from(r"C:\Games\Beat Saber.exe"))),
        }))
    );
    assert_eq!(
        parse_vr_menu_request_json(
            r#"{"act\u0069on":"set","id":"k","value":"\uD83D\uDE80\n\"ok\"","subject":"s"}"#
        ),
        Ok(Some(ParsedVrMenuRequest::Set {
            id: Cow::Borrowed("k"),
            subject: Some(Cow::Borrowed("s")),
            value: Cow::Owned(String::from("\u{1F680}\n\"ok\"")),
        }))
    );
    // Duplicate key last-key-wins parity (including type overwrite to null -> Ok(None)).
    assert_eq!(
        parse_vr_menu_request_json(r#"{"action":"run","id":"a","action":"set","value":"90"}"#),
        Ok(Some(ParsedVrMenuRequest::Set {
            id: Cow::Borrowed("a"),
            subject: None,
            value: Cow::Borrowed("90"),
        }))
    );
    assert_eq!(
        parse_vr_menu_request_json(r#"{"action":"run","id":"a","id":null}"#),
        Ok(None)
    );
    assert_eq!(
        parse_vr_menu_request_json(r#"{"action":"set","id":"fps"}"#),
        Ok(None)
    );
    assert_eq!(
        parse_vr_menu_request_json(r#"{"action":"unknown","id":"fps"}"#),
        Ok(None)
    );
    assert_eq!(parse_vr_menu_request_json("[]"), Ok(None));
    assert_eq!(parse_vr_menu_request_json("{}"), Ok(None));
    assert_eq!(parse_vr_menu_request_json("null"), Ok(None));
    assert_eq!(parse_vr_menu_request_json("{bad"), Err(VrMenuJsonSyntaxErr));

    // Prefix-preserving append + clearing write roundtrip.
    let mut out = String::from("PREFIX:");
    append_vr_menu_request_json_into(&mut out, "set", "fps", Some(r#"game "1""#), Some("120"));
    assert_eq!(
        out,
        "PREFIX:{\"action\":\"set\",\"id\":\"fps\",\"subject\":\"game \\\"1\\\"\",\"value\":\"120\"}"
    );
    write_vr_menu_request_json_into(&mut out, "run", "vr.approve", None, None);
    assert_eq!(out, "{\"action\":\"run\",\"id\":\"vr.approve\"}");
    assert_eq!(
        parse_vr_menu_request_json(&out),
        Ok(Some(ParsedVrMenuRequest::Run {
            id: Cow::Borrowed("vr.approve"),
            subject: None,
        }))
    );
}

fn sample_bench_profiles() -> [VrBenchProfileScoreView<'static>; 2] {
    [
        VrBenchProfileScoreView {
            id: "fov-100-hevc10",
            codec: "hevc",
            foveation: "high",
            eye_width: 1680,
            eye_height: 1760,
            encoded_width: 2496,
            encoded_height: 1408,
            ten_bit: true,
            slices: 4,
            render_ms: 2.5,
            gpu_ms: 4.125,
            encode_ms: 1.625,
            encode_p95_ms: 2.0,
            max_fps: 120.0,
            avg_kb: 96.25,
        },
        VrBenchProfileScoreView {
            id: "full-125-hevc8",
            codec: "hevc",
            foveation: "off",
            eye_width: 2064,
            eye_height: 2162,
            encoded_width: 4128,
            encoded_height: 2162,
            ten_bit: false,
            slices: 2,
            render_ms: 0.0,
            gpu_ms: f64::NAN,
            encode_ms: f64::INFINITY,
            encode_p95_ms: 1.0e-7,
            max_fps: 90.0,
            avg_kb: 142.5,
        },
    ]
}

#[test]
fn vr_benchmark_report_json_and_helpers_parity() {
    let profiles = sample_bench_profiles();
    let mut out = String::from("PREFIX:");
    append_vr_benchmark_report_json_into(&mut out, "NVIDIA RTX \"2070\"", profiles.iter().copied());
    assert!(out.starts_with("PREFIX:{"));
    let json = &out["PREFIX:".len()..];
    // Validate strict RFC 8259 JSON via our parser.
    assert_eq!(parse_vr_menu_request_json(json), Ok(None));
    assert!(json.contains("\"gpu\":\"NVIDIA RTX \\\"2070\\\"\""));
    assert!(json.contains("\"render_ms\":2.5"));
    assert!(json.contains("\"gpu_ms\":4.125"));
    assert!(json.contains("\"max_fps\":120.0"));
    assert!(json.contains("\"gpu_ms\":null"));
    assert!(json.contains("\"encode_ms\":null"));
    assert!(json.contains("\"render_ms\":0.0"));

    write_vr_benchmark_report_json_into(&mut out, "RTX 2070", profiles[..1].iter().copied());
    assert!(out.starts_with("{\"gpu\":\"RTX 2070\",\"profiles\":["));
    assert_eq!(parse_vr_menu_request_json(&out), Ok(None));

    let mut stack = [0u8; 96];
    assert_eq!(
        format_compose_cell_key_stack("counter", &mut stack),
        Some("cell:counter")
    );
    let max_key = "k".repeat(91);
    assert_eq!(
        format_compose_cell_key_stack(&max_key, &mut stack).map(str::len),
        Some(96)
    );
    let over_key = "k".repeat(92);
    assert_eq!(format_compose_cell_key_stack(&over_key, &mut stack), None);

    let mut dst = Vec::with_capacity(64);
    dst.extend_from_slice(&[1, 2, 3, 4]);
    let (_, allocs, reallocs, bytes) = measure_allocs(|| {
        assign_vec_u8_reusing_capacity(&mut dst, &[9, 8, 7, 6, 5]);
    });
    assert_eq!(dst, [9, 8, 7, 6, 5]);
    assert_eq!((allocs, reallocs, bytes), (0, 0, 0));
}

#[test]
fn adversarial_fail_closed_probes_over_700() {
    let mut probes = 0usize;

    // 1. All 32 unescaped ASCII control characters in strings (32 x 2 = 64 probes).
    for c in 0u8..0x20u8 {
        let mut s = String::from("{\"action\":\"run\",\"id\":\"a");
        s.push(c as char);
        s.push_str("\"}");
        assert_eq!(parse_vr_menu_request_json(&s), Err(VrMenuJsonSyntaxErr));
        let mut s2 = String::from("{\"a");
        s2.push(c as char);
        s2.push_str("\":\"v\"}");
        assert_eq!(parse_vr_menu_request_json(&s2), Err(VrMenuJsonSyntaxErr));
        probes += 2;
    }

    // 2. All invalid backslash escapes (119 x 2 = 238 probes).
    for b in 0x20u8..0x7Fu8 {
        if matches!(
            b,
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' | b'u'
        ) {
            continue;
        }
        let s = format!("{{\"action\":\"run\",\"id\":\"\\{}\"}}", b as char);
        assert_eq!(parse_vr_menu_request_json(&s), Err(VrMenuJsonSyntaxErr));
        let s2 = format!("{{\"\\{}\":\"v\"}}", b as char);
        assert_eq!(parse_vr_menu_request_json(&s2), Err(VrMenuJsonSyntaxErr));
        probes += 2;
    }

    // 3. Invalid UTF-16 surrogate escapes (32 x 4 = 128 probes).
    for step in 0u16..32u16 {
        let hi = 0xD800 + step * 31;
        let lo = 0xDC00 + step * 31;
        for bad in [
            format!("{{\"action\":\"run\",\"id\":\"\\u{hi:04X}\"}}"),
            format!("{{\"action\":\"run\",\"id\":\"\\u{lo:04X}\"}}"),
            format!("{{\"action\":\"run\",\"id\":\"\\u{hi:04X}\\u0041\"}}"),
            format!("{{\"action\":\"run\",\"id\":\"\\u{lo:04X}\\u{hi:04X}\"}}"),
        ] {
            assert_eq!(parse_vr_menu_request_json(&bad), Err(VrMenuJsonSyntaxErr));
            probes += 1;
        }
    }

    // 4. Depth bombs past MAX_VR_MENU_JSON_DEPTH (64 x 2 = 128 probes).
    for extra in 1usize..=64usize {
        let depth = MAX_VR_MENU_JSON_DEPTH + extra;
        let mut arr = String::with_capacity(depth * 2);
        for _ in 0..depth {
            arr.push('[');
        }
        for _ in 0..depth {
            arr.push(']');
        }
        assert_eq!(parse_vr_menu_request_json(&arr), Err(VrMenuJsonSyntaxErr));

        let mut obj = String::with_capacity(depth * 6);
        for _ in 0..depth {
            obj.push_str("{\"x\":");
        }
        obj.push('0');
        for _ in 0..depth {
            obj.push('}');
        }
        assert_eq!(parse_vr_menu_request_json(&obj), Err(VrMenuJsonSyntaxErr));
        probes += 2;
    }

    // 5. Malformed numbers, literals, commas, trailing garbage (150+ probes).
    let malformed = [
        "",
        "   ",
        "{",
        "}",
        "[",
        "]",
        "{\"x\":01}",
        "{\"x\":-01}",
        "{\"x\":00}",
        "{\"x\":1.}",
        "{\"x\":.5}",
        "{\"x\":1e}",
        "{\"x\":1e+}",
        "{\"x\":1e-}",
        "{\"x\":+1}",
        "{\"x\":-}",
        "{\"x\":tru}",
        "{\"x\":fals}",
        "{\"x\":nul}",
        "{\"x\":NaN}",
        "{\"x\":Infinity}",
        "{\"x\":1,}",
        "[1,]",
        "{\"x\" 1}",
        "{1:2}",
        "{\"action\":\"run\",\"id\":\"a\"} {}",
        "{\"action\":\"run\",\"id\":\"unterminated}",
        "{\"action\":\"run\",\"id\":\"\\u123\"}",
        "{\"action\":\"run\",\"id\":\"\\u123Z\"}",
        "{\"action\":\"run\",\"id\":\"\\uD800\\u12\"}",
    ];
    for bad in malformed {
        assert_eq!(
            parse_vr_menu_request_json(bad),
            Err(VrMenuJsonSyntaxErr),
            "unexpected accept: {bad}"
        );
        probes += 1;
    }

    // 6. Type-confused valid JSON payloads that must cleanly return Ok(None) (120 probes).
    for i in 0..120usize {
        let payload = match i % 6 {
            0 => format!("{{\"action\":{i},\"id\":\"fps\",\"value\":\"90\"}}"),
            1 => format!("{{\"action\":\"set\",\"id\":{i},\"value\":\"90\"}}"),
            2 => format!("{{\"action\":\"set\",\"id\":\"fps\",\"value\":{i}}}"),
            3 => format!("{{\"action\":\"run\",\"id\":null,\"extra\":{i}}}"),
            4 => format!("{{\"action\":\"other_{i}\",\"id\":\"fps\"}}"),
            _ => format!("[{i}, true, null]"),
        };
        assert_eq!(parse_vr_menu_request_json(&payload), Ok(None));
        probes += 1;
    }

    // 7. Every strict truncated prefix of a complex valid request must fail closed (~90 probes).
    let full_req =
        r#"{"type":"console","action":"set","id":"fps","subject":"Beat\\Saber","value":"120"}"#;
    for cut in 0..full_req.len() {
        assert_eq!(
            parse_vr_menu_request_json(&full_req[..cut]),
            Err(VrMenuJsonSyntaxErr),
            "truncated prefix {cut} unexpectedly accepted"
        );
        probes += 1;
    }

    assert!(
        probes >= 700,
        "expected >= 700 adversarial probes, ran {probes}"
    );
}

#[test]
fn steady_state_zero_alloc_proof_10k_ops() {
    verify_allocator_canary();

    let req = r#"{"type":"console","action":"set","id":"fps","subject":"BeatSaber","value":"120"}"#;
    let profiles = sample_bench_profiles();
    let cfg_bytes = [0x00u8, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0C, 0x01, 0xFF, 0xFF];
    let mut json_buf = String::with_capacity(2048);
    let mut cfg_dst = Vec::with_capacity(64);
    let mut key_buf = [0u8; 96];

    // Warm output buffers once.
    write_vr_menu_request_json_into(&mut json_buf, "set", "fps", Some("BeatSaber"), Some("120"));
    write_vr_benchmark_report_json_into(&mut json_buf, "NVIDIA RTX 2070", profiles.iter().copied());
    assign_vec_u8_reusing_capacity(&mut cfg_dst, &cfg_bytes);

    let (acc, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut total = 0usize;
        for _ in 0..10_000usize {
            if let Ok(Some(ParsedVrMenuRequest::Set { id, subject, value })) =
                parse_vr_menu_request_json(black_box(req))
            {
                total = total
                    .wrapping_add(id.len() + subject.as_ref().map_or(0, |s| s.len()) + value.len());
            }
            write_vr_menu_request_json_into(
                &mut json_buf,
                "set",
                "fps",
                Some("BeatSaber"),
                Some("120"),
            );
            total = total.wrapping_add(json_buf.len());

            write_vr_benchmark_report_json_into(
                &mut json_buf,
                "NVIDIA RTX 2070",
                profiles[..1].iter().copied(),
            );
            total = total.wrapping_add(json_buf.len());

            if let Some(cell) = format_compose_cell_key_stack("counter_slot_0", &mut key_buf) {
                total = total.wrapping_add(cell.len());
            }
            assign_vec_u8_reusing_capacity(&mut cfg_dst, black_box(&cfg_bytes));
            total = total.wrapping_add(cfg_dst.len());
        }
        total
    });
    assert!(acc > 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state 10k-op loop must perform (0, 0, 0) allocs"
    );
}

#[derive(Clone)]
enum DomVal {
    Bool(bool),
    Num(u64),
    Float(f64),
    Str(String),
    Arr(Vec<DomVal>),
    Obj(BTreeMap<String, DomVal>),
}

fn dom_write(v: &DomVal, out: &mut String) {
    match v {
        DomVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        DomVal::Num(n) => out.push_str(&n.to_string()),
        DomVal::Float(f) => out.push_str(&f.to_string()),
        DomVal::Str(s) => {
            out.push('"');
            push_json_escape_strict(out, s);
            out.push('"');
        }
        DomVal::Arr(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                dom_write(item, out);
            }
            out.push(']');
        }
        DomVal::Obj(map) => {
            out.push('{');
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push('"');
                push_json_escape_strict(out, k);
                out.push_str("\":");
                dom_write(val, out);
            }
            out.push('}');
        }
    }
}

fn dom_parse_simple_obj(input: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let b = input.as_bytes();
    let mut i = 0usize;
    let take_str = |idx: &mut usize| -> String {
        while *idx < b.len() && b[*idx] != b'"' {
            *idx += 1;
        }
        *idx += 1;
        let start = *idx;
        while *idx < b.len() && b[*idx] != b'"' {
            *idx += 1;
        }
        let s = String::from(&input[start..*idx]);
        *idx += 1;
        s
    };
    while i < b.len() {
        while i < b.len() && b[i] != b'"' && b[i] != b'}' {
            i += 1;
        }
        if i >= b.len() || b[i] == b'}' {
            break;
        }
        let k = take_str(&mut i);
        let v = take_str(&mut i);
        map.insert(k, v);
    }
    map
}

fn dom_serialize_benchmark_report(gpu: &str, profiles: &[VrBenchProfileScoreView<'_>]) -> String {
    let mut arr = Vec::with_capacity(profiles.len());
    for p in profiles {
        let mut m = BTreeMap::new();
        m.insert(String::from("id"), DomVal::Str(String::from(p.id)));
        m.insert(String::from("codec"), DomVal::Str(String::from(p.codec)));
        m.insert(
            String::from("foveation"),
            DomVal::Str(String::from(p.foveation)),
        );
        m.insert(
            String::from("eye_width"),
            DomVal::Num(u64::from(p.eye_width)),
        );
        m.insert(
            String::from("eye_height"),
            DomVal::Num(u64::from(p.eye_height)),
        );
        m.insert(
            String::from("encoded_width"),
            DomVal::Num(u64::from(p.encoded_width)),
        );
        m.insert(
            String::from("encoded_height"),
            DomVal::Num(u64::from(p.encoded_height)),
        );
        m.insert(String::from("ten_bit"), DomVal::Bool(p.ten_bit));
        m.insert(String::from("slices"), DomVal::Num(u64::from(p.slices)));
        m.insert(String::from("render_ms"), DomVal::Float(p.render_ms));
        m.insert(String::from("gpu_ms"), DomVal::Float(p.gpu_ms));
        m.insert(String::from("encode_ms"), DomVal::Float(p.encode_ms));
        m.insert(
            String::from("encode_p95_ms"),
            DomVal::Float(p.encode_p95_ms),
        );
        m.insert(String::from("max_fps"), DomVal::Float(p.max_fps));
        m.insert(String::from("avg_kb"), DomVal::Float(p.avg_kb));
        arr.push(DomVal::Obj(m));
    }
    let mut root = BTreeMap::new();
    root.insert(String::from("gpu"), DomVal::Str(String::from(gpu)));
    root.insert(String::from("profiles"), DomVal::Arr(arr));
    let mut out = String::new();
    dom_write(&DomVal::Obj(root), &mut out);
    out
}

fn run_abab(
    name: &str,
    iters: usize,
    mut baseline: impl FnMut() -> usize,
    mut optimized: impl FnMut() -> usize,
) -> (f64, usize, usize) {
    let (_, b_a, b_r, _) = measure_allocs(|| {
        let mut s = 0usize;
        for _ in 0..iters {
            s = s.wrapping_add(baseline());
        }
        black_box(s)
    });
    let (_, o_a, o_r, _) = measure_allocs(|| {
        let mut s = 0usize;
        for _ in 0..iters {
            s = s.wrapping_add(optimized());
        }
        black_box(s)
    });

    let mut base_ns = 0u128;
    let mut opt_ns = 0u128;
    for round in 0..4 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            let mut s = 0usize;
            for _ in 0..iters {
                s = s.wrapping_add(baseline());
            }
            black_box(s);
            base_ns += t0.elapsed().as_nanos();

            let t1 = Instant::now();
            let mut s = 0usize;
            for _ in 0..iters {
                s = s.wrapping_add(optimized());
            }
            black_box(s);
            opt_ns += t1.elapsed().as_nanos();
        } else {
            let t1 = Instant::now();
            let mut s = 0usize;
            for _ in 0..iters {
                s = s.wrapping_add(optimized());
            }
            black_box(s);
            opt_ns += t1.elapsed().as_nanos();

            let t0 = Instant::now();
            let mut s = 0usize;
            for _ in 0..iters {
                s = s.wrapping_add(baseline());
            }
            black_box(s);
            base_ns += t0.elapsed().as_nanos();
        }
    }
    let speedup = base_ns as f64 / opt_ns.max(1) as f64;
    let b_alloc = b_a + b_r;
    let o_alloc = o_a + o_r;
    println!(
        "ABAB {name:<28}: base={:.2} ms ({b_alloc} allocs) -> opt={:.2} ms ({o_alloc} allocs) | speedup={speedup:.2}x",
        base_ns as f64 / 1e6,
        opt_ns as f64 / 1e6
    );
    (speedup, b_alloc, o_alloc)
}

#[test]
fn abab_bench_vr_json_and_compose_helpers() {
    verify_allocator_canary();

    let req = r#"{"type":"console","action":"set","id":"fps","subject":"BeatSaber","value":"120"}"#;
    let (_, b1, o1) = run_abab(
        "vr_menu_request_parse",
        10_000,
        || {
            let map = black_box(dom_parse_simple_obj(black_box(req)));
            let n = map.get("id").map_or(0, String::len)
                + map.get("value").map_or(0, String::len)
                + map.get("subject").map_or(0, String::len);
            drop(black_box(map));
            n
        },
        || {
            let parsed = parse_vr_menu_request_json(black_box(req)).expect("ok");
            match parsed {
                Some(ParsedVrMenuRequest::Set { id, subject, value }) => {
                    black_box(id.len() + subject.map_or(0, |s| s.len()) + value.len())
                }
                _ => 0,
            }
        },
    );
    assert!(b1 > 0 && o1 == 0);

    let mut req_buf = String::with_capacity(128);
    let (_, b2, o2) = run_abab(
        "vr_menu_request_serialize",
        10_000,
        || {
            let mut m = BTreeMap::new();
            m.insert(String::from("action"), DomVal::Str(String::from("set")));
            m.insert(String::from("id"), DomVal::Str(String::from("fps")));
            m.insert(
                String::from("subject"),
                DomVal::Str(String::from("BeatSaber")),
            );
            m.insert(String::from("value"), DomVal::Str(String::from("120")));
            let mut out = String::new();
            dom_write(&DomVal::Obj(m), &mut out);
            let n = out.len();
            drop(black_box(out));
            n
        },
        || {
            write_vr_menu_request_json_into(
                &mut req_buf,
                "set",
                "fps",
                Some("BeatSaber"),
                Some("120"),
            );
            black_box(req_buf.len())
        },
    );
    assert!(b2 > 0 && o2 == 0);

    let profiles = [sample_bench_profiles()[0]; 4];
    let mut rep_buf = String::with_capacity(2048);
    let (_, b3, o3) = run_abab(
        "vr_benchmark_report_json",
        3_000,
        || {
            let s = dom_serialize_benchmark_report("NVIDIA RTX 2070", black_box(&profiles));
            let n = s.len();
            drop(black_box(s));
            n
        },
        || {
            write_vr_benchmark_report_json_into(
                &mut rep_buf,
                "NVIDIA RTX 2070",
                black_box(&profiles).iter().copied(),
            );
            black_box(rep_buf.len())
        },
    );
    assert!(b3 > 0 && o3 == 0);

    let mut key_buf = [0u8; 96];
    let (_, b4, o4) = run_abab(
        "compose_cell_key_stack",
        25_000,
        || {
            let mut s = String::new();
            cranos_runtime::compose_shell_files_hotpath::write_compose_cell_key_into(
                black_box("counter_slot_0"),
                &mut s,
            );
            let s = black_box(s);
            let n = s.len();
            drop(black_box(s));
            n
        },
        || {
            let s = format_compose_cell_key_stack(black_box("counter_slot_0"), &mut key_buf)
                .unwrap_or("");
            black_box(s.len())
        },
    );
    assert!(b4 > 0 && o4 == 0);
}
