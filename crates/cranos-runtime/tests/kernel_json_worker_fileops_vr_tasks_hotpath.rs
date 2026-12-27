#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::file_ops::Place;
use cranos_runtime::kernel_json_worker_fileops_vr_tasks_hotpath::{
    DEFAULT_WORKER_TIME_BUDGET_NS, JsonError, MAX_JSON_DEPTH, StackTaskName, VrHandControlsView,
    VrMenuButtonView, VrMenuControlsView, VrMenuHeadsetView, VrMenuJsonWriter, VrMenuOptView,
    VrMenuPressView, WorkerSourceSpec, append_file_ops_access_json_into,
    append_file_ops_ok_json_into, append_file_ops_started_json_into,
    append_file_ops_status_done_json_into, append_file_ops_status_failed_json_into,
    append_file_ops_status_runs_json_into, append_file_ops_status_waits_json_into,
    parse_string_map_json_into, parse_toolchain_selection_json, scan_file_ops_api_json,
    scan_worker_start_json, validate_toolchain_selection_json, visit_string_map_json,
    write_file_ops_access_json_into, write_file_ops_ok_json_into, write_file_ops_started_json_into,
    write_file_ops_status_done_json_into, write_file_ops_status_failed_json_into,
    write_file_ops_status_runs_json_into, write_file_ops_status_waits_json_into,
};
use cranos_runtime::openai_sse::push_json_escape_strict;
use cranos_runtime::worker::DEFAULT_MEMORY_LIMIT;

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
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
    let allocs = ALLOC_COUNT.with(Cell::get);
    let reallocs = REALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, allocs, reallocs, bytes)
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

const VALID_SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const VALID_COMMIT: &str = "abcdef0123456789abcdef0123456789abcdef01";

fn sample_controls() -> VrMenuControlsView {
    let left = VrHandControlsView {
        trigger: "left_click",
        grip: "panel_menu",
        primary: "right_click",
        secondary: "panels",
        stick_click: "middle_click",
        stick_vertical: "scroll",
        stick_horizontal: "scroll",
        menu: "menu",
    };
    let right = VrHandControlsView {
        trigger: "left_click",
        grip: "panel_menu",
        primary: "right_click",
        secondary: "menu",
        stick_click: "middle_click",
        stick_vertical: "scroll",
        stick_horizontal: "scroll",
        menu: "nothing",
    };
    VrMenuControlsView {
        left,
        right,
        models_in_game: "while_pointing",
        menu_hand: "auto",
    }
}

fn sample_headset() -> VrMenuHeadsetView<'static> {
    VrMenuHeadsetView {
        room: Some("studio"),
        volume: Some(150),
        interface: Some("3d"),
        theme: Some("cyan"),
        super_resolution: None,
    }
}

fn write_sample_vr_menu(out: &mut String, notice: Option<&str>, pages_count: usize) {
    let controls = sample_controls();
    let headset = sample_headset();
    let mut w = VrMenuJsonWriter::begin(out, &controls, &headset, notice);
    let opts = [
        VrMenuOptView {
            value: "90",
            label: "90 Hz",
        },
        VrMenuOptView {
            value: "120",
            label: "120 Hz",
        },
    ];
    let buttons = [
        VrMenuButtonView {
            label: "Play",
            press: VrMenuPressView::Run {
                id: "game.play",
                subject: Some(r"C:\Games\Beat Saber\Beat Saber.exe"),
            },
            style: "primary",
            running: "Starting...",
            busy: true,
        },
        VrMenuButtonView {
            label: "Options",
            press: VrMenuPressView::Open {
                page: "game:BeatSaber",
            },
            style: "normal",
            running: "",
            busy: false,
        },
        VrMenuButtonView {
            label: "Deny",
            press: VrMenuPressView::Run {
                id: "vr.deny",
                subject: None,
            },
            style: "danger",
            running: "",
            busy: false,
        },
    ];
    for p in 0..pages_count {
        w.begin_page(
            if p == 0 { "play" } else { "stream" },
            if p == 0 { "Play" } else { "Stream" },
            if p == 0 { "Play" } else { "Stream" },
            p < 2,
        );
        w.push_heading("Headset \"Status\"");
        w.push_text("Connected via USB 3\n2.4 Gbps", "good");
        w.push_text("Low battery", "warn");
        w.push_choice(
            "fps",
            None,
            "Refresh rate",
            opts.iter().copied(),
            "120",
            "Restart required",
            true,
            Some("arc"),
        );
        w.push_choice(
            "mode",
            Some("game1"),
            "Mode",
            opts.iter().copied(),
            "90",
            "",
            false,
            None,
        );
        w.push_toggle("ten_bit", None, "10-bit color", true, "Main10 HEVC", true);
        w.push_toggle("predict", Some("game1"), "Predict poses", false, "", false);
        w.push_field("args", Some("game1"), "Arguments", "-vrmode oculus", "CLI");
        w.push_field("empty_field", None, "Empty", "", "");
        w.push_buttons("Beat Saber", "Ready", buttons.iter().copied(), "SteamVR");
        w.push_buttons("", "", buttons[..1].iter().copied(), "");
        w.end_page();
    }
    w.finish();
}

#[test]
fn string_map_parser_parity_and_atomic_rollback() {
    let mut map = BTreeMap::new();
    map.insert(String::from("stale"), String::from("old"));

    let json = br#" {
        "theme": "dark",
        "esc\nkey": "line1\n\"quoted\"\\slash\/\b\f\r\t\u0041\uD83D\uDE80",
        "dup": "first",
        "dup": "second",
        "empty": ""
    } "#;
    parse_string_map_json_into(json, &mut map).expect("valid string map");
    assert_eq!(map.len(), 4);
    assert_eq!(map.get("theme").map(String::as_str), Some("dark"));
    assert_eq!(
        map.get("esc\nkey").map(String::as_str),
        Some("line1\n\"quoted\"\\slash/\x08\x0C\r\tA\u{1F680}")
    );
    assert_eq!(map.get("dup").map(String::as_str), Some("second"));
    assert_eq!(map.get("empty").map(String::as_str), Some(""));

    let err = parse_string_map_json_into(br#"{"ok":"1","bad":42}"#, &mut map);
    assert_eq!(err, Err(JsonError::ExpectedString));
    assert!(map.is_empty(), "failed parse must clear map atomically");

    assert_eq!(
        parse_string_map_json_into(b"[]", &mut map),
        Err(JsonError::ExpectedObject)
    );
    assert_eq!(
        parse_string_map_json_into(&[0xFF, 0xFE], &mut map),
        Err(JsonError::InvalidUtf8)
    );
    assert_eq!(
        parse_string_map_json_into(br#"{"a":"b"} trailing"#, &mut map),
        Err(JsonError::TrailingData)
    );

    let mut visited = Vec::new();
    visit_string_map_json(br#"{"k1":"v1","k2":"v2"}"#, |k, v| {
        visited.push((k.into_owned(), v.into_owned()));
    })
    .expect("visit map");
    assert_eq!(
        visited,
        vec![
            (String::from("k1"), String::from("v1")),
            (String::from("k2"), String::from("v2")),
        ]
    );
}

#[test]
fn toolchain_selection_and_worker_start_parity() {
    let tc_json = format!(
        r#"{{"ignored":[1,true,null,{{"k":"v"}}],"sha256":"bad","sha256":"{VALID_SHA}","commit":"{VALID_COMMIT}","files":["bin/rustc","lib/libcore.rlib"]}}"#
    );
    let parsed_tc = parse_toolchain_selection_json(&tc_json).expect("valid selection");
    assert_eq!(parsed_tc.commit, VALID_COMMIT);
    assert_eq!(parsed_tc.files, vec!["bin/rustc", "lib/libcore.rlib"]);

    assert_eq!(
        parse_toolchain_selection_json("null"),
        Err("missing manifest SHA-256")
    );
    assert_eq!(
        parse_toolchain_selection_json(&format!(
            r#"{{"sha256":"{VALID_SHA}","commit":"short","files":["a"]}}"#
        )),
        Err("invalid rustc commit")
    );
    assert_eq!(
        parse_toolchain_selection_json(&format!(
            r#"{{"sha256":"{VALID_SHA}","commit":"{VALID_COMMIT}","files":[]}}"#
        )),
        Err("invalid toolchain selection")
    );
    assert_eq!(
        parse_toolchain_selection_json(&format!(
            r#"{{"sha256":"{VALID_SHA}","commit":"{VALID_COMMIT}","files":["a",123]}}"#
        )),
        Err("invalid toolchain path")
    );

    let req_json = format!(
        r#"{{
            "toolchain": {tc_json},
            "elf": "bin/rustc",
            "args": ["--version", 123, "--edition=2024"],
            "env": [["RUSTC", "bin/rustc"], ["BAD"], [1, 2], ["KEY", "VAL", "EXTRA"]],
            "input_bytes": 99999999,
            "seed_self": true,
            "memory_limit": 512,
            "time_budget_ms": 10,
            "inline_files": [["src/main.rs", "fn main() {{}}\n", "ignored"]]
        }}"#
    );
    let spans = scan_worker_start_json(&req_json).expect("valid worker req");
    assert!(spans.is_object);
    assert!(spans.toolchain_raw.is_some());
    assert_eq!(spans.input_bytes, 16 * 1024 * 1024);
    assert!(spans.seed_self);
    assert_eq!(spans.memory_limit, 1 << 20);
    assert_eq!(spans.time_budget_ns, 50 * 1_000_000);
    assert_eq!(
        spans.resolve_source(true),
        Ok(WorkerSourceSpec::Tool("bin/rustc"))
    );
    assert_eq!(
        spans.resolve_source(false),
        Err("invalid worker ELF filename")
    );

    let mut args = Vec::new();
    spans.decode_args_into(&mut args);
    assert_eq!(args, vec!["--version", "--edition=2024"]);

    let mut env = Vec::new();
    spans.decode_env_into(&mut env);
    assert_eq!(
        env,
        vec![
            (String::from("RUSTC"), String::from("bin/rustc")),
            (String::from("KEY"), String::from("VAL")),
        ]
    );

    let mut inline_files = Vec::new();
    spans
        .decode_inline_files_into(&mut inline_files)
        .expect("valid inline files");
    assert_eq!(
        inline_files,
        vec![(String::from("src/main.rs"), b"fn main() {}\n".to_vec())]
    );

    let default_spans = scan_worker_start_json("{}").expect("empty obj");
    assert_eq!(default_spans.memory_limit, DEFAULT_MEMORY_LIMIT);
    assert_eq!(default_spans.time_budget_ns, DEFAULT_WORKER_TIME_BUDGET_NS);
    assert_eq!(
        default_spans.resolve_source(false),
        Ok(WorkerSourceSpec::Esp(std::borrow::Cow::Borrowed(
            "WORKER.ELF"
        )))
    );

    let art = scan_worker_start_json(r#"{"build_id":7,"artifact":"app.elf"}"#).expect("artifact");
    assert_eq!(
        art.resolve_source(false),
        Ok(WorkerSourceSpec::Artifact {
            build_id: 7,
            artifact: std::borrow::Cow::Borrowed("app.elf"),
        })
    );

    let mixed = scan_worker_start_json(r#"{"build_id":7,"artifact":"app.elf","elf":"WORKER.ELF"}"#)
        .expect("mixed");
    assert_eq!(
        mixed.resolve_source(false),
        Err("worker request mixes elf and build artifact")
    );

    let zero_id = scan_worker_start_json(r#"{"build_id":0,"artifact":"a"}"#).expect("zero id");
    assert_eq!(
        zero_id.resolve_source(false),
        Err("expected positive worker build_id")
    );

    let non_obj = scan_worker_start_json("[]").expect("valid non-obj json");
    assert!(!non_obj.is_object);
    assert_eq!(
        non_obj.resolve_source(false),
        Err("expected worker request object")
    );

    let dup_overwrite = scan_worker_start_json(r#"{"elf":"WORKER.ELF","elf":null}"#).expect("dup");
    assert_eq!(
        dup_overwrite.resolve_source(false),
        Err("invalid worker ELF filename")
    );

    let bad_inline =
        scan_worker_start_json(r#"{"inline_files":[["../escape","x"]]}"#).expect("bad inline");
    assert_eq!(
        bad_inline.decode_inline_files_into(&mut inline_files),
        Err("invalid inline_files workspace path")
    );
}

#[test]
fn file_ops_api_scan_and_json_streamers_prefix_preserving() {
    let req = r#"{"op":"rename","id":42,"paths":["vol0:/a",123,"vol0:/b"],"path":"/ntfs0/c","name":"new\"name","confirm":true,"to":"vol0:/dst","clash":"keep"}"#;
    let spans = scan_file_ops_api_json(req).expect("valid file_ops req");
    assert_eq!(spans.op_cow().as_ref(), "rename");
    assert_eq!(spans.id(), Some(42));
    assert!(spans.confirm());
    assert_eq!(spans.name_owned().as_deref(), Some("new\"name"));
    assert_eq!(spans.to_owned().as_deref(), Some("vol0:/dst"));
    assert_eq!(spans.clash_owned().as_deref(), Some("keep"));

    let mut collected = Vec::new();
    spans.collect_paths_into(&mut collected);
    assert_eq!(collected, vec!["vol0:/a", "vol0:/b", "/ntfs0/c"]);

    let mut early = Vec::new();
    assert!(spans.for_each_path(|p| {
        early.push(p.into_owned());
        false
    }));
    assert_eq!(early, vec!["vol0:/a"]);

    let dup = scan_file_ops_api_json(
        r#"{"op":"stop","op":null,"confirm":true,"confirm":1,"id":5,"id":-1}"#,
    )
    .expect("dup");
    assert_eq!(dup.op_cow().as_ref(), "");
    assert!(!dup.confirm());
    assert_eq!(dup.id(), None);

    let mut buf = String::from("PREFIX:");
    append_file_ops_ok_json_into(&mut buf);
    assert_eq!(buf, "PREFIX:{\"ok\":true}");
    write_file_ops_ok_json_into(&mut buf);
    assert_eq!(buf, "{\"ok\":true}");

    buf = String::from("P:");
    append_file_ops_started_json_into(&mut buf, 99);
    assert_eq!(buf, "P:{\"ok\":true,\"id\":99}");
    write_file_ops_started_json_into(&mut buf, 99);
    assert_eq!(buf, "{\"ok\":true,\"id\":99}");

    buf = String::from("P:");
    append_file_ops_access_json_into(&mut buf, false, Some("read-\"only\""), true);
    assert_eq!(
        buf,
        "P:{\"ok\":true,\"writable\":false,\"reason\":\"read-\\\"only\\\"\",\"checked\":true}"
    );
    write_file_ops_access_json_into(&mut buf, true, None, false);
    assert_eq!(
        buf,
        "{\"ok\":true,\"writable\":true,\"reason\":null,\"checked\":false}"
    );

    buf = String::from("P:");
    append_file_ops_status_waits_json_into(&mut buf, 7);
    assert_eq!(buf, "P:{\"ok\":true,\"id\":7,\"state\":\"waits\"}");
    write_file_ops_status_waits_json_into(&mut buf, 7);
    assert_eq!(buf, "{\"ok\":true,\"id\":7,\"state\":\"waits\"}");

    buf = String::from("P:");
    append_file_ops_status_failed_json_into(&mut buf, 8, "disk\nfull");
    assert_eq!(
        buf,
        "P:{\"ok\":true,\"id\":8,\"state\":\"failed\",\"message\":\"disk\\nfull\"}"
    );
    write_file_ops_status_failed_json_into(&mut buf, 8, "disk\nfull");
    assert_eq!(
        buf,
        "{\"ok\":true,\"id\":8,\"state\":\"failed\",\"message\":\"disk\\nfull\"}"
    );

    buf = String::from("P:");
    append_file_ops_status_runs_json_into(&mut buf, 9, 3, "a\\b.txt", 1024, 4096);
    assert_eq!(
        buf,
        "P:{\"ok\":true,\"id\":9,\"state\":\"runs\",\"done\":3,\"item\":\"a\\\\b.txt\",\"bytes\":1024,\"all_bytes\":4096}"
    );
    write_file_ops_status_runs_json_into(&mut buf, 9, 3, "a\\b.txt", 1024, 4096);
    assert_eq!(
        buf,
        "{\"ok\":true,\"id\":9,\"state\":\"runs\",\"done\":3,\"item\":\"a\\\\b.txt\",\"bytes\":1024,\"all_bytes\":4096}"
    );

    let places = vec![
        Place::parse("vol0:/docs/readme.md").expect("vol0"),
        Place::parse("/ntfs0/Profiles/me").expect("ntfs0"),
    ];
    let asks = vec![String::from("clash.txt")];
    buf = String::from("P:");
    append_file_ops_status_done_json_into(&mut buf, 10, "Need decision", &places, &asks);
    assert_eq!(
        buf,
        "P:{\"ok\":true,\"id\":10,\"state\":\"asks\",\"message\":\"Need decision\",\"places\":[\"vol0:/docs/readme.md\",\"/ntfs0/Profiles/me\"],\"asks\":[\"clash.txt\"]}"
    );
    write_file_ops_status_done_json_into(&mut buf, 10, "Copied", &places, &[]);
    assert_eq!(
        buf,
        "{\"ok\":true,\"id\":10,\"state\":\"done\",\"message\":\"Copied\",\"places\":[\"vol0:/docs/readme.md\",\"/ntfs0/Profiles/me\"],\"asks\":[]}"
    );
}

#[test]
fn vr_menu_writer_schema_and_prefix_preservation() {
    let mut out = String::from("PREFIX:");
    write_sample_vr_menu(&mut out, Some("Pair code \"1234\""), 2);
    assert!(out.starts_with("PREFIX:{"));
    let json = &out["PREFIX:".len()..];
    assert!(
        scan_worker_start_json(json).is_ok(),
        "must be valid RFC 8259 JSON"
    );
    assert!(json.contains("\"notice\":\"Pair code \\\"1234\\\"\""));
    assert!(json.contains("\"super_resolution\":null"));
    assert!(json.contains("\"volume\":150"));
    assert!(json.contains("\"shape\":\"arc\""));
    assert!(json.contains("\"restarts\":true"));
    assert!(json.contains("\"busy\":true"));
    assert!(json.contains("\"running\":\"Starting...\""));
    assert!(json.contains("{\"kind\":\"field\",\"id\":\"empty_field\",\"label\":\"Empty\"}"));
    assert!(!json.contains("\"shape\":\"keys\""));

    let mut no_notice = String::new();
    write_sample_vr_menu(&mut no_notice, Some(""), 1);
    assert!(scan_worker_start_json(&no_notice).is_ok());
    assert!(!no_notice.contains("\"notice\""));
}

#[test]
fn stack_task_name_inline_and_spill() {
    let short = StackTaskName::from_str_inline("cpu-monitor");
    assert_eq!(short.as_str(), "cpu-monitor");

    let exact_64 = "a".repeat(64);
    let (_, allocs, _, bytes) = measure_allocs(|| {
        let name = StackTaskName::from_str_inline(&exact_64);
        assert_eq!(name.as_str(), exact_64);
    });
    assert_eq!((allocs, bytes), (0, 0), "64B task name must not allocate");

    let long_65 = "b".repeat(65);
    let spilled = StackTaskName::from_str_inline(&long_65);
    assert_eq!(spilled.as_str(), long_65);
}

#[test]
fn adversarial_fail_closed_probes_over_700() {
    let mut probes = 0usize;
    let mut map = BTreeMap::new();

    // 1. All ASCII control characters unescaped inside JSON strings (32 probes x 3 parsers = 96).
    for c in 0u8..0x20u8 {
        let mut raw = Vec::from(br#"{"op":""#.as_slice());
        raw.push(c);
        raw.extend_from_slice(br#""}"#);
        let text = core::str::from_utf8(&raw).expect("ascii control is utf8");
        assert!(parse_string_map_json_into(&raw, &mut map).is_err());
        assert!(scan_worker_start_json(text).is_err());
        assert!(scan_file_ops_api_json(text).is_err());
        probes += 3;
    }

    // 2. Every invalid single-char backslash escape (128 - 9 valid = 119 x 2 = 238 probes).
    for b in 0x20u8..0x7Fu8 {
        if matches!(
            b,
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' | b'u'
        ) {
            continue;
        }
        let s = format!("{{\"k\":\"\\{}\"}}", b as char);
        assert_eq!(
            parse_string_map_json_into(s.as_bytes(), &mut map),
            Err(JsonError::InvalidEscape)
        );
        assert!(scan_worker_start_json(&s).is_err());
        probes += 2;
    }

    // 3. Surrogate pair violations (64 probes x 2 = 128).
    for step in 0u16..32u16 {
        let hi = 0xD800 + step * 31;
        let lo = 0xDC00 + step * 31;
        let lone_hi = format!("{{\"k\":\"\\u{hi:04X}\"}}");
        let lone_lo = format!("{{\"k\":\"\\u{lo:04X}\"}}");
        let bad_pair = format!("{{\"k\":\"\\u{hi:04X}\\u0041\"}}");
        let swapped = format!("{{\"k\":\"\\u{lo:04X}\\u{hi:04X}\"}}");
        for bad in [&lone_hi, &lone_lo, &bad_pair, &swapped] {
            assert_eq!(
                parse_string_map_json_into(bad.as_bytes(), &mut map),
                Err(JsonError::InvalidSurrogate)
            );
            assert!(scan_file_ops_api_json(bad).is_err());
            probes += 2;
        }
    }

    // 4. Depth bombs past MAX_JSON_DEPTH (64 probes).
    for extra in 1usize..=32usize {
        let depth = MAX_JSON_DEPTH + extra;
        let mut nested_arr = String::with_capacity(depth * 2);
        for _ in 0..depth {
            nested_arr.push('[');
        }
        for _ in 0..depth {
            nested_arr.push(']');
        }
        assert!(scan_worker_start_json(&nested_arr).is_err());

        let mut nested_obj = String::with_capacity(depth * 7);
        for _ in 0..depth {
            nested_obj.push_str("{\"a\":");
        }
        nested_obj.push('0');
        for _ in 0..depth {
            nested_obj.push('}');
        }
        assert!(scan_file_ops_api_json(&nested_obj).is_err());
        probes += 2;
    }

    // 5. Malformed numbers, truncated payloads, trailing tokens (60+ probes).
    let malformed = [
        "",
        " ",
        "{",
        "}",
        "[",
        "]",
        "{\"a\":01}",
        "{\"a\":-01}",
        "{\"a\":00}",
        "{\"a\":1.}",
        "{\"a\":.5}",
        "{\"a\":1e}",
        "{\"a\":1e+}",
        "{\"a\":1e-}",
        "{\"a\":+1}",
        "{\"a\":-}",
        "{\"a\":tru}",
        "{\"a\":fals}",
        "{\"a\":nul}",
        "{\"a\":NaN}",
        "{\"a\":Infinity}",
        "{\"a\":1,}",
        "[1,]",
        "{\"a\" 1}",
        "{1:2}",
        "{\"a\":1} {}",
        "{\"a\":\"unterminated}",
        "{\"a\":\"\\u123\"}",
        "{\"a\":\"\\u123G\"}",
        "{\"a\":\"\\uD800\\u12\"}",
    ];
    for bad in malformed {
        assert!(scan_worker_start_json(bad).is_err(), "accepted: {bad}");
        assert!(scan_file_ops_api_json(bad).is_err(), "accepted: {bad}");
        assert!(parse_string_map_json_into(bad.as_bytes(), &mut map).is_err());
        probes += 3;
    }

    // 6. Invalid UTF-8 byte sequences (64 probes).
    for b in 0x80u8..0xC0u8 {
        let raw = [b'{', b'"', b'k', b'"', b':', b'"', b, b'"', b'}'];
        assert_eq!(
            parse_string_map_json_into(&raw, &mut map),
            Err(JsonError::InvalidUtf8)
        );
        probes += 1;
    }

    // 7. Oversized toolchain files array (1025 items) & bad inline paths (32 probes).
    let mut big_files =
        format!("{{\"sha256\":\"{VALID_SHA}\",\"commit\":\"{VALID_COMMIT}\",\"files\":[");
    for i in 0..1025 {
        if i > 0 {
            big_files.push(',');
        }
        big_files.push_str("\"f\"");
    }
    big_files.push_str("]}");
    assert_eq!(
        parse_toolchain_selection_json(&big_files),
        Err("invalid toolchain selection")
    );
    probes += 1;

    let bad_paths = [
        "",
        "/abs",
        "../up",
        "a/../b",
        "a//b",
        "a/./b",
        "a/",
        "..",
        ".",
        "foo\nbar",
        "foo\x00bar",
    ];
    let mut inline_out = Vec::new();
    for p in bad_paths {
        let mut req = String::from("{\"inline_files\":[[");
        req.push('"');
        push_json_escape_strict(&mut req, p);
        req.push_str("\",\"data\"]]}");
        let spans = scan_worker_start_json(&req).expect("valid json");
        assert!(spans.decode_inline_files_into(&mut inline_out).is_err());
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

    let pref_json = br#"{"theme":"dark","accent":"teal","zoom":"100","font":"mono"}"#;
    let tc_json = format!(
        r#"{{"sha256":"{VALID_SHA}","commit":"{VALID_COMMIT}","files":["bin/rustc","bin/ld","lib/libcore.rlib"]}}"#
    );
    let worker_json = format!(
        r#"{{"toolchain":{tc_json},"elf":"bin/rustc","input_bytes":4096,"seed_self":false,"memory_limit":268435456,"time_budget_ms":15000}}"#
    );
    let file_req =
        r#"{"op":"access","paths":["vol0:/home/a","vol0:/home/b"],"path":"/ntfs0/work"}"#;
    let places = vec![
        Place::parse("vol0:/docs/report.txt").expect("vol0"),
        Place::parse("/ntfs0/Profiles/demo").expect("ntfs0"),
    ];
    let asks = vec![String::from("dup.txt")];
    let mut json_buf = String::with_capacity(8192);

    // Warm buffers once.
    write_file_ops_status_done_json_into(&mut json_buf, 1, "ok", &places, &asks);
    json_buf.clear();
    write_sample_vr_menu(&mut json_buf, Some("Ready"), 2);

    let (checksum, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000usize {
            visit_string_map_json(black_box(pref_json), |k, v| {
                acc = acc.wrapping_add(k.len() + v.len());
            })
            .expect("pref");

            let (_, commit, cnt) = validate_toolchain_selection_json(black_box(&tc_json), |p| {
                acc = acc.wrapping_add(p.len());
            })
            .expect("tc");
            acc = acc.wrapping_add(commit.len() + cnt);

            let wspans = scan_worker_start_json(black_box(&worker_json)).expect("worker");
            let src = wspans.resolve_source(true).expect("src");
            if let WorkerSourceSpec::Tool(t) = src {
                acc = acc.wrapping_add(t.len());
            }

            let fspans = scan_file_ops_api_json(black_box(file_req)).expect("file_ops");
            fspans.for_each_path(|p| {
                acc = acc.wrapping_add(p.len());
                true
            });

            write_file_ops_status_done_json_into(
                &mut json_buf,
                i as u64,
                "Copied 2 items",
                &places,
                &asks,
            );
            acc = acc.wrapping_add(json_buf.len());

            write_file_ops_status_runs_json_into(
                &mut json_buf,
                i as u64,
                3,
                "video.mp4",
                1024,
                8192,
            );
            acc = acc.wrapping_add(json_buf.len());

            json_buf.clear();
            write_sample_vr_menu(&mut json_buf, Some("Connected"), 2);
            acc = acc.wrapping_add(json_buf.len());

            let name = StackTaskName::from_str_inline("gpu-temp-monitor");
            acc = acc.wrapping_add(name.as_str().len());
        }
        acc
    });
    assert!(checksum > 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state 10k hot-path loop must perform (0, 0, 0) allocs"
    );
}

#[derive(Clone)]
enum DomVal {
    Null,
    Bool(bool),
    Num(u64),
    Str(String),
    Arr(Vec<DomVal>),
    Obj(BTreeMap<String, DomVal>),
}

fn dom_write_json(v: &DomVal, out: &mut String) {
    match v {
        DomVal::Null => out.push_str("null"),
        DomVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        DomVal::Num(n) => {
            let mut tmp = *n;
            let mut digits = [0u8; 20];
            let mut i = 20;
            loop {
                i -= 1;
                digits[i] = b'0' + (tmp % 10) as u8;
                tmp /= 10;
                if tmp == 0 {
                    break;
                }
            }
            if let Ok(s) = core::str::from_utf8(&digits[i..]) {
                out.push_str(s);
            }
        }
        DomVal::Str(s) => {
            out.push('"');
            push_json_escape_strict(out, s);
            out.push('"');
        }
        DomVal::Arr(arr) => {
            out.push('[');
            for (idx, item) in arr.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                dom_write_json(item, out);
            }
            out.push(']');
        }
        DomVal::Obj(map) => {
            out.push('{');
            for (idx, (k, val)) in map.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push('"');
                push_json_escape_strict(out, k);
                out.push_str("\":");
                dom_write_json(val, out);
            }
            out.push('}');
        }
    }
}

fn dom_build_file_ops_done(id: u64, message: &str, places: &[Place], asks: &[String]) -> String {
    let mut map = BTreeMap::new();
    map.insert(String::from("ok"), DomVal::Bool(true));
    map.insert(String::from("id"), DomVal::Num(id));
    map.insert(
        String::from("state"),
        DomVal::Str(String::from(if asks.is_empty() { "done" } else { "asks" })),
    );
    map.insert(String::from("message"), DomVal::Str(String::from(message)));
    map.insert(
        String::from("places"),
        DomVal::Arr(places.iter().map(|p| DomVal::Str(p.shown())).collect()),
    );
    map.insert(
        String::from("asks"),
        DomVal::Arr(asks.iter().map(|a| DomVal::Str(a.clone())).collect()),
    );
    let mut out = String::new();
    dom_write_json(&DomVal::Obj(map), &mut out);
    out
}

fn dom_build_vr_menu(notice: Option<&str>, pages_count: usize) -> String {
    let controls = sample_controls();
    let headset = sample_headset();
    let hand_dom = |h: VrHandControlsView| {
        let mut m = BTreeMap::new();
        m.insert(
            String::from("trigger"),
            DomVal::Str(String::from(h.trigger)),
        );
        m.insert(String::from("grip"), DomVal::Str(String::from(h.grip)));
        m.insert(
            String::from("primary"),
            DomVal::Str(String::from(h.primary)),
        );
        m.insert(
            String::from("secondary"),
            DomVal::Str(String::from(h.secondary)),
        );
        m.insert(
            String::from("stick_click"),
            DomVal::Str(String::from(h.stick_click)),
        );
        m.insert(
            String::from("stick_vertical"),
            DomVal::Str(String::from(h.stick_vertical)),
        );
        m.insert(
            String::from("stick_horizontal"),
            DomVal::Str(String::from(h.stick_horizontal)),
        );
        m.insert(String::from("menu"), DomVal::Str(String::from(h.menu)));
        DomVal::Obj(m)
    };
    let mut ctrl = BTreeMap::new();
    ctrl.insert(String::from("left"), hand_dom(controls.left));
    ctrl.insert(String::from("right"), hand_dom(controls.right));
    ctrl.insert(
        String::from("models_in_game"),
        DomVal::Str(String::from(controls.models_in_game)),
    );
    ctrl.insert(
        String::from("menu_hand"),
        DomVal::Str(String::from(controls.menu_hand)),
    );
    let mut hs = BTreeMap::new();
    hs.insert(
        String::from("room"),
        headset
            .room
            .map_or(DomVal::Null, |s| DomVal::Str(String::from(s))),
    );
    hs.insert(
        String::from("volume"),
        headset
            .volume
            .map_or(DomVal::Null, |v| DomVal::Num(u64::from(v))),
    );
    hs.insert(
        String::from("interface"),
        headset
            .interface
            .map_or(DomVal::Null, |s| DomVal::Str(String::from(s))),
    );
    hs.insert(
        String::from("theme"),
        headset
            .theme
            .map_or(DomVal::Null, |s| DomVal::Str(String::from(s))),
    );
    hs.insert(
        String::from("super_resolution"),
        headset
            .super_resolution
            .map_or(DomVal::Null, |s| DomVal::Str(String::from(s))),
    );

    let mut pages = Vec::with_capacity(pages_count);
    for p in 0..pages_count {
        let mut items = Vec::with_capacity(11);
        let mut h = BTreeMap::new();
        h.insert(String::from("kind"), DomVal::Str(String::from("heading")));
        h.insert(
            String::from("text"),
            DomVal::Str(String::from("Headset \"Status\"")),
        );
        items.push(DomVal::Obj(h));

        let mut t1 = BTreeMap::new();
        t1.insert(String::from("kind"), DomVal::Str(String::from("text")));
        t1.insert(
            String::from("text"),
            DomVal::Str(String::from("Connected via USB 3\n2.4 Gbps")),
        );
        t1.insert(String::from("tone"), DomVal::Str(String::from("good")));
        items.push(DomVal::Obj(t1));

        let mut c = BTreeMap::new();
        c.insert(String::from("kind"), DomVal::Str(String::from("choice")));
        c.insert(String::from("id"), DomVal::Str(String::from("fps")));
        c.insert(
            String::from("label"),
            DomVal::Str(String::from("Refresh rate")),
        );
        let mut o1 = BTreeMap::new();
        o1.insert(String::from("value"), DomVal::Str(String::from("90")));
        o1.insert(String::from("label"), DomVal::Str(String::from("90 Hz")));
        let mut o2 = BTreeMap::new();
        o2.insert(String::from("value"), DomVal::Str(String::from("120")));
        o2.insert(String::from("label"), DomVal::Str(String::from("120 Hz")));
        c.insert(
            String::from("options"),
            DomVal::Arr(vec![DomVal::Obj(o1), DomVal::Obj(o2)]),
        );
        c.insert(String::from("value"), DomVal::Str(String::from("120")));
        c.insert(
            String::from("hint"),
            DomVal::Str(String::from("Restart required")),
        );
        c.insert(String::from("restarts"), DomVal::Bool(true));
        c.insert(String::from("shape"), DomVal::Str(String::from("arc")));
        items.push(DomVal::Obj(c));

        let mut tog = BTreeMap::new();
        tog.insert(String::from("kind"), DomVal::Str(String::from("toggle")));
        tog.insert(String::from("id"), DomVal::Str(String::from("ten_bit")));
        tog.insert(
            String::from("label"),
            DomVal::Str(String::from("10-bit color")),
        );
        tog.insert(String::from("on"), DomVal::Bool(true));
        tog.insert(
            String::from("hint"),
            DomVal::Str(String::from("Main10 HEVC")),
        );
        tog.insert(String::from("restarts"), DomVal::Bool(true));
        items.push(DomVal::Obj(tog));

        let mut page = BTreeMap::new();
        page.insert(
            String::from("id"),
            DomVal::Str(String::from(if p == 0 { "play" } else { "stream" })),
        );
        page.insert(
            String::from("title"),
            DomVal::Str(String::from(if p == 0 { "Play" } else { "Stream" })),
        );
        page.insert(
            String::from("short"),
            DomVal::Str(String::from(if p == 0 { "Play" } else { "Stream" })),
        );
        page.insert(String::from("listed"), DomVal::Bool(p < 2));
        page.insert(String::from("items"), DomVal::Arr(items));
        pages.push(DomVal::Obj(page));
    }

    let mut root = BTreeMap::new();
    root.insert(String::from("controls"), DomVal::Obj(ctrl));
    root.insert(String::from("headset"), DomVal::Obj(hs));
    if let Some(n) = notice
        && !n.is_empty()
    {
        root.insert(String::from("notice"), DomVal::Str(String::from(n)));
    }
    root.insert(String::from("pages"), DomVal::Arr(pages));
    let mut out = String::new();
    dom_write_json(&DomVal::Obj(root), &mut out);
    out
}

fn run_abab(
    name: &str,
    iters: usize,
    mut baseline: impl FnMut() -> usize,
    mut optimized: impl FnMut() -> usize,
) -> (f64, usize, usize) {
    let (_, base_allocs, base_reallocs, _) = measure_allocs(|| {
        let mut s = 0usize;
        for _ in 0..iters {
            s = s.wrapping_add(baseline());
        }
        black_box(s)
    });
    let (_, opt_allocs, opt_reallocs, _) = measure_allocs(|| {
        let mut s = 0usize;
        for _ in 0..iters {
            s = s.wrapping_add(optimized());
        }
        black_box(s)
    });

    let mut base_ns = 0u128;
    let mut opt_ns = 0u128;
    for round in 0..4 {
        let first_base = round % 2 == 0;
        if first_base {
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
    let b_alloc = base_allocs + base_reallocs;
    let o_alloc = opt_allocs + opt_reallocs;
    println!(
        "ABAB {name:<26}: base={:.2} ms ({b_alloc} allocs) -> opt={:.2} ms ({o_alloc} allocs) | speedup={speedup:.2}x",
        base_ns as f64 / 1e6,
        opt_ns as f64 / 1e6
    );
    (speedup, b_alloc, o_alloc)
}

fn write_bench_vr_menu(out: &mut String, notice: Option<&str>, pages_count: usize) {
    let controls = sample_controls();
    let headset = sample_headset();
    let mut w = VrMenuJsonWriter::begin(out, &controls, &headset, notice);
    let opts = [
        VrMenuOptView {
            value: "90",
            label: "90 Hz",
        },
        VrMenuOptView {
            value: "120",
            label: "120 Hz",
        },
    ];
    for p in 0..pages_count {
        w.begin_page(
            if p == 0 { "play" } else { "stream" },
            if p == 0 { "Play" } else { "Stream" },
            if p == 0 { "Play" } else { "Stream" },
            p < 2,
        );
        w.push_heading("Headset \"Status\"");
        w.push_text("Connected via USB 3\n2.4 Gbps", "good");
        w.push_choice(
            "fps",
            None,
            "Refresh rate",
            opts.iter().copied(),
            "120",
            "Restart required",
            true,
            Some("arc"),
        );
        w.push_toggle("ten_bit", None, "10-bit color", true, "Main10 HEVC", true);
        w.end_page();
    }
    w.finish();
}

fn dom_parse_worker_json(input: &str) -> DomVal {
    fn skip_ws(b: &[u8], i: &mut usize) {
        while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\n' | b'\r') {
            *i += 1;
        }
    }
    fn parse_str(s: &str, b: &[u8], i: &mut usize) -> String {
        *i += 1;
        let start = *i;
        while *i < b.len() && b[*i] != b'"' {
            *i += 1;
        }
        let out = String::from(&s[start..*i]);
        *i += 1;
        out
    }
    fn parse_val(s: &str, b: &[u8], i: &mut usize) -> DomVal {
        skip_ws(b, i);
        match b[*i] {
            b'"' => DomVal::Str(parse_str(s, b, i)),
            b'{' => {
                *i += 1;
                let mut m = BTreeMap::new();
                loop {
                    skip_ws(b, i);
                    if b[*i] == b'}' {
                        *i += 1;
                        return DomVal::Obj(m);
                    }
                    let k = parse_str(s, b, i);
                    skip_ws(b, i);
                    *i += 1;
                    let v = parse_val(s, b, i);
                    m.insert(k, v);
                    skip_ws(b, i);
                    if b[*i] == b',' {
                        *i += 1;
                    }
                }
            }
            b'[' => {
                *i += 1;
                let mut a = Vec::new();
                loop {
                    skip_ws(b, i);
                    if b[*i] == b']' {
                        *i += 1;
                        return DomVal::Arr(a);
                    }
                    a.push(parse_val(s, b, i));
                    skip_ws(b, i);
                    if b[*i] == b',' {
                        *i += 1;
                    }
                }
            }
            b't' => {
                *i += 4;
                DomVal::Bool(true)
            }
            b'f' => {
                *i += 5;
                DomVal::Bool(false)
            }
            b'n' => {
                *i += 4;
                DomVal::Null
            }
            _ => {
                let start = *i;
                while *i < b.len() && b[*i].is_ascii_digit() {
                    *i += 1;
                }
                DomVal::Num(s[start..*i].parse::<u64>().unwrap_or(0))
            }
        }
    }
    let mut pos = 0;
    parse_val(input, input.as_bytes(), &mut pos)
}

#[test]
fn abab_bench_zero_dom_json_and_task_helpers() {
    verify_allocator_canary();

    let places = vec![
        Place::parse("vol0:/home/user/project/file1.rs").expect("p1"),
        Place::parse("vol0:/home/user/project/file2.rs").expect("p2"),
        Place::parse("/ntfs0/Profiles/demo/Documents/notes.txt").expect("p3"),
    ];
    let asks = vec![String::from("file1.rs"), String::from("notes.txt")];
    let mut reused = String::with_capacity(4096);

    let (_, b1, o1) = run_abab(
        "file_ops_status_done",
        5_000,
        || {
            let s =
                dom_build_file_ops_done(42, "Copied 3 files", black_box(&places), black_box(&asks));
            black_box(s.len())
        },
        || {
            write_file_ops_status_done_json_into(
                &mut reused,
                42,
                "Copied 3 files",
                black_box(&places),
                black_box(&asks),
            );
            black_box(reused.len())
        },
    );
    assert!(b1 > 0 && o1 == 0);

    let mut menu_reused = String::with_capacity(16_384);
    let (_, b2, o2) = run_abab(
        "vr_menu_json_stream",
        1_500,
        || {
            let s = dom_build_vr_menu(black_box(Some("Connected")), 4);
            black_box(s.len())
        },
        || {
            menu_reused.clear();
            write_bench_vr_menu(&mut menu_reused, black_box(Some("Connected")), 4);
            black_box(menu_reused.len())
        },
    );
    assert!(b2 > 0 && o2 == 0);

    let worker_json = format!(
        r#"{{"toolchain":{{"sha256":"{VALID_SHA}","commit":"{VALID_COMMIT}","files":["bin/rustc","bin/ld","lib/libcore.rlib"]}},"elf":"bin/rustc","input_bytes":8192,"memory_limit":134217728,"time_budget_ms":30000}}"#
    );
    let (_, b3, o3) = run_abab(
        "worker_start_scan",
        5_000,
        || {
            let dom = dom_parse_worker_json(black_box(&worker_json));
            let mut acc = 0usize;
            if let DomVal::Obj(map) = &dom {
                if let Some(DomVal::Str(elf)) = map.get("elf") {
                    acc += elf.len();
                }
                if let Some(DomVal::Obj(tc)) = map.get("toolchain") {
                    if let Some(DomVal::Str(sha)) = tc.get("sha256") {
                        acc += cranos_runtime::toolchain::digest(sha).map_or(0, |d| d[0] as usize);
                    }
                    if let Some(DomVal::Arr(files)) = tc.get("files") {
                        for f in files {
                            if let DomVal::Str(s) = f {
                                acc += s.len();
                            }
                        }
                        acc += files.len();
                    }
                }
            }
            black_box(acc)
        },
        || {
            let spans = scan_worker_start_json(black_box(&worker_json)).expect("scan");
            let mut count = 0usize;
            if let Some(tc_raw) = spans.toolchain_raw {
                let (pin, _, n) = validate_toolchain_selection_json(tc_raw, |f| {
                    count += f.len();
                })
                .expect("tc");
                count += pin[0] as usize + n;
            }
            let src = spans.resolve_source(true).expect("src");
            if let WorkerSourceSpec::Tool(t) = src {
                count += t.len();
            }
            black_box(count)
        },
    );
    assert!(b3 > 0 && o3 == 0);

    let (_, b4, o4) = run_abab(
        "task_name_stack_inline",
        25_000,
        || {
            let s = black_box(String::from(black_box("cpu-temperature-monitor")));
            let n = s.as_str().len();
            drop(black_box(s));
            n
        },
        || {
            let s = black_box(StackTaskName::from_str_inline(black_box(
                "cpu-temperature-monitor",
            )));
            black_box(s.as_str().len())
        },
    );
    assert!(b4 > 0 && o4 == 0);
}
