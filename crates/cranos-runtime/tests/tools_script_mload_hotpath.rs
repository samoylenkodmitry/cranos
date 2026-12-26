use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::dev_loop::{AutonomyPolicy, hex_encode_32};
use cranos_runtime::openai_sse::push_json_escape_loose;
use cranos_runtime::tool_json_hotpath::{
    contains_ascii_case_insensitive, write_autonomy_policy_json_into, write_i64_dec_into,
    write_opt_hex32_json_into,
};
use cranos_runtime::tools_script_mload_hotpath::{
    DevBuildStatusView, DevTestStatusView, EspRescueAction, NetDiagAction, NvmeSmartAction,
    WifiToolAction, append_cranscript_print_line_into, parse_esp_rescue_action,
    parse_net_diag_action, parse_nvme_smart_action, parse_optional_json_str_field_into,
    parse_wifi_tool_action, resolve_model_selector_index, write_calc_result_into,
    write_cranscript_audio_played_into, write_cranscript_hex_into,
    write_dev_build_running_json_into, write_dev_build_status_json_into,
    write_dev_build_submit_json_into, write_dev_cancel_idle_json_into, write_dev_error_json_into,
    write_dev_policy_ok_json_into, write_dev_subject_u64_into, write_dev_test_running_json_into,
    write_dev_test_status_json_into, write_dev_test_unknown_json_into, write_dir_entry_line_into,
    write_gguf_activation_failed_into, write_gpu_start_failed_toast_into,
    write_hardware_inspect_detail_into, write_hex_dump_rows_into, write_model_loaded_json_into,
    write_model_not_found_json_into, write_omitted_footer_into, write_pci_device_line_into,
    write_ram_entry_line_into, write_script_outcome_body_into, write_script_outcome_display_into,
    write_source_patch_detail_into, write_source_search_detail_into, write_usb_device_line_into,
    write_usb_endpoints_line_into, write_usb_interfaces_line_into,
};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING.with(|c| {
            if c.get() {
                ALLOCS.with(|a| a.set(a.get() + 1));
                BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING.with(|c| {
            if c.get() {
                REALLOCS.with(|r| r.set(r.get() + 1));
                BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOCS.with(|a| a.set(0));
    REALLOCS.with(|r| r.set(0));
    BYTES.with(|b| b.set(0));
    COUNTING.with(|c| c.set(true));
    let res = f();
    COUNTING.with(|c| c.set(false));
    let a = ALLOCS.with(Cell::get);
    let r = REALLOCS.with(Cell::get);
    let b = BYTES.with(Cell::get);
    (res, a, r, b)
}

fn legacy_json_escape_loose(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_json_escape_loose(&mut out, s);
    out
}

fn legacy_hex_dump_rows(bytes: &[u8], start_offset: usize) -> String {
    let mut out = String::new();
    for (row, chunk) in bytes.chunks(16).enumerate() {
        out.push_str(&format!("{:04x}: ", start_offset + row * 16));
        for b in chunk {
            out.push_str(&format!("{b:02x} "));
        }
        out.push('\n');
    }
    out
}

fn legacy_calc_result(v: f64) -> String {
    let rounded = v.round();
    if (v - rounded).abs() < 1e-9 && rounded.abs() < 1e15 {
        let iv = rounded as i64;
        if (0..=0xFFFF_FFFF).contains(&iv) && iv >= 16 {
            format!("{} (0x{:X})", iv, iv as u64)
        } else {
            format!("{}", iv)
        }
    } else {
        format!("{:.6}", v)
            .trim_end_matches('0')
            .trim_end_matches('.')
            .into()
    }
}

fn legacy_test_status_json(v: &DevTestStatusView<'_>) -> String {
    let receipt_json = v
        .receipt_id
        .map_or_else(|| String::from("null"), |x| format!("{x}"));
    let receipt_err_json = v.receipt_error.map_or_else(
        || String::from("null"),
        |e| format!("\"{}\"", legacy_json_escape_loose(e)),
    );
    let fault_json = v
        .fault_vector
        .map_or_else(|| String::from("null"), |x| format!("{x}"));
    let err_json = v.error.map_or_else(
        || String::from("null"),
        |e| format!("\"{}\"", legacy_json_escape_loose(e)),
    );
    format!(
        "{{\"ok\":{},\"id\":{},\"kind\":\"{}\",\"running\":false,\"exit_code\":{},\"fault_vector\":{},\"artifact_sha256\":\"{}\",\"receipt_id\":{},\"receipt_persisted\":{},\"receipt_error\":{},\"stdout\":\"{}\",\"stderr\":\"{}\",\"error\":{},\"allocated_bytes\":{}}}\n",
        v.ok,
        v.test_id,
        v.kind,
        v.exit_code,
        fault_json,
        hex_encode_32(v.artifact_sha256),
        receipt_json,
        v.receipt_id.is_some(),
        receipt_err_json,
        legacy_json_escape_loose(v.stdout),
        legacy_json_escape_loose(v.stderr),
        err_json,
        v.allocated_bytes
    )
}

fn legacy_build_status_json(v: &DevBuildStatusView<'_>) -> String {
    let art_name = v.artifact_name.map_or_else(
        || String::from("null"),
        |n| format!("\"{}\"", legacy_json_escape_loose(n)),
    );
    let err_json = v.error.map_or_else(
        || String::from("null"),
        |e| format!("\"{}\"", legacy_json_escape_loose(e)),
    );
    let rec_json = v
        .receipt_id
        .map_or_else(|| String::from("null"), |x| format!("{x}"));
    let rec_err_json = v.receipt_error.map_or_else(
        || String::from("null"),
        |e| format!("\"{}\"", legacy_json_escape_loose(e)),
    );
    let mut art_sha = String::new();
    write_opt_hex32_json_into(&mut art_sha, v.artifact_sha256);
    format!(
        "{{\"ok\":{},\"op\":\"build.status\",\"build_id\":{},\"snapshot_id\":{},\"source_sha256\":\"{}\",\"backend\":\"{}\",\"running\":false,\"artifact_name\":{},\"artifact_sha256\":{},\"receipt_id\":{},\"receipt_persisted\":{},\"receipt_error\":{},\"metrics\":\"{}\",\"log\":\"{}\",\"error\":{},\"allocated_bytes\":{}}}\n",
        v.ok,
        v.build_id,
        v.snapshot_id,
        hex_encode_32(v.source_sha256),
        v.backend,
        art_name,
        art_sha,
        rec_json,
        v.receipt_id.is_some(),
        rec_err_json,
        legacy_json_escape_loose(v.metrics),
        legacy_json_escape_loose(v.log),
        err_json,
        v.allocated_bytes
    )
}

struct MockModel {
    title: String,
    filename: String,
    path: String,
}

fn legacy_resolve_model(models: &[MockModel], selector: &str) -> Option<usize> {
    let trimmed = selector.trim();
    if let Ok(idx) = trimmed.parse::<usize>()
        && idx < models.len()
    {
        return Some(idx);
    }
    models.iter().enumerate().find_map(|(idx, m)| {
        if contains_ascii_case_insensitive(&m.title, trimmed)
            || contains_ascii_case_insensitive(&m.filename, trimmed)
            || contains_ascii_case_insensitive(&m.path, trimmed)
        {
            Some(idx)
        } else {
            None
        }
    })
}

#[test]
fn tools_hotpath_byte_exact_parity() {
    // 1. Strict optional JSON string field parser.
    let mut out = String::new();
    let mut kscratch = String::new();
    assert_eq!(
        parse_optional_json_str_field_into(
            r#"{"action":"build","backend":"native_process","extra":[1,{"k":true},null]}"#,
            "backend",
            &mut out,
            &mut kscratch
        ),
        Ok(true)
    );
    assert_eq!(out, "native_process");

    // Duplicate key: last value wins (matches serde_json::Map).
    assert_eq!(
        parse_optional_json_str_field_into(
            r#"{"backend":123,"back\u0065nd":"linux_\uD83D\uDE80_guest"}"#,
            "backend",
            &mut out,
            &mut kscratch
        ),
        Ok(true)
    );
    assert_eq!(out, "linux_🚀_guest");

    assert_eq!(
        parse_optional_json_str_field_into(r#"{"other":true}"#, "backend", &mut out, &mut kscratch),
        Ok(false)
    );
    assert_eq!(
        parse_optional_json_str_field_into(r#"{"backend":42}"#, "backend", &mut out, &mut kscratch),
        Err("field must be a string")
    );
    assert_eq!(
        parse_optional_json_str_field_into(r#"[1,2,3]"#, "backend", &mut out, &mut kscratch),
        Err("expected JSON object")
    );
    assert_eq!(
        parse_optional_json_str_field_into(
            r#"{"backend":"ok"} trailing"#,
            "backend",
            &mut out,
            &mut kscratch
        ),
        Err("invalid JSON payload")
    );

    // 2. ACPI hex dump rows.
    let sample_bytes: Vec<u8> = (0..53u8).map(|i| i.wrapping_mul(37)).collect();
    for offset in [0usize, 16, 0x1230, 0x1_0000] {
        out.clear();
        write_hex_dump_rows_into(&mut out, &sample_bytes, offset);
        assert_eq!(out, legacy_hex_dump_rows(&sample_bytes, offset));
    }

    // 3. Directory, RAM, PCI, USB lines.
    out.clear();
    write_dir_entry_line_into(&mut out, "EFI", true, 0, true);
    write_dir_entry_line_into(&mut out, "small.txt", false, 512, true);
    write_dir_entry_line_into(&mut out, "model.gguf", false, 3 * 1024 * 1024, true);
    write_dir_entry_line_into(&mut out, "esp_big.bin", false, 3 * 1024 * 1024, false);
    write_ram_entry_line_into(&mut out, "/ram/demo.cs", 128);
    write_omitted_footer_into(&mut out, 17);
    assert_eq!(
        out,
        "  [DIR]  EFI/\n  [FILE] small.txt (512 B)\n  [FILE] model.gguf (3 MiB)\n  [FILE] esp_big.bin (3145728 B)\n  [RAM]  /ram/demo.cs (128 B)\n  ... (17 more omitted)\n"
    );

    out.clear();
    write_pci_device_line_into(
        &mut out,
        0x01,
        0x00,
        0,
        0x10de,
        0x1f02,
        Some("RTX 2070"),
        "VGA controller",
        0xfb00_0000,
    );
    write_pci_device_line_into(&mut out, 0x00, 0x14, 3, 0x8086, 0x2723, None, "Wi-Fi", 0);
    assert_eq!(
        out,
        format!(
            "  {:02x}:{:02x}.{} {:04x}:{:04x} (RTX 2070) [VGA controller] BAR0={:#x}\n  {:02x}:{:02x}.{} {:04x}:{:04x} [Wi-Fi] BAR0={:#x}\n",
            0x01, 0x00, 0, 0x10de, 0x1f02, 0xfb00_0000u64, 0x00, 0x14, 3, 0x8086, 0x2723, 0u64
        )
    );

    out.clear();
    write_usb_device_line_into(
        &mut out,
        0x03,
        0x00,
        4,
        "3.1",
        4,
        0x0310,
        0x2833,
        0x0186,
        Some("Quest 3"),
        None,
        0xef,
        0x02,
        0x01,
    );
    write_usb_interfaces_line_into(
        &mut out,
        &[(0, 0x03, 0x01, 0x01), (1, 0xff, 0x42, 0x01)],
        |c, s, dst| {
            if c == 0x03 && s == 0x01 {
                dst.push_str("HID Boot");
                true
            } else {
                false
            }
        },
        &mut kscratch,
    );
    write_usb_endpoints_line_into(&mut out, &[(0x01, 0x02, 1024, 0), (0x81, 0x03, 64, 4)]);
    assert_eq!(
        out,
        "  xhci 03:00.4 port=3.1 SS-5G usb=3.10 2833:0186 (Quest 3) dev=[ef.02.01]\n    interfaces: if0=03.01.01 HID Boot, if1=ff.42.01\n    endpoints: 0x01(OUT/bulk mps=1024 iv=0), 0x81(IN/intr mps=64 iv=4)\n"
    );

    // 4. Calc & script outcomes + action parsers.
    for val in [
        0.0,
        -7.0,
        15.0,
        16.0,
        255.0,
        4_294_967_295.0,
        4_294_967_296.0,
        core::f64::consts::PI,
        -0.125,
    ] {
        write_calc_result_into(&mut out, val);
        assert_eq!(out, legacy_calc_result(val), "val={val}");
    }

    write_script_outcome_body_into(&mut out, "hello", "42", 19, 320, true);
    assert_eq!(
        out,
        "hello\nreturn=42 | steps=19 | time=320us | drew_framebuffer=true"
    );
    write_script_outcome_display_into(&mut out, "run_script", "42", 19, 320, true);
    assert_eq!(
        out,
        "[tool run_script -> ret=42 (19 steps, 320us, drew canvas)]"
    );

    assert_eq!(
        parse_esp_rescue_action(" Boot "),
        Some(EspRescueAction::BootEntries)
    );
    assert_eq!(parse_esp_rescue_action("LS"), Some(EspRescueAction::List));
    assert_eq!(parse_esp_rescue_action("cat"), Some(EspRescueAction::Read));
    assert_eq!(
        parse_esp_rescue_action("REPAIR"),
        Some(EspRescueAction::Write)
    );
    assert_eq!(parse_esp_rescue_action("nope"), None);

    assert_eq!(
        parse_wifi_tool_action("STATUS"),
        Some(WifiToolAction::Status)
    );
    assert_eq!(parse_wifi_tool_action(" scan "), Some(WifiToolAction::Scan));
    assert_eq!(
        parse_wifi_tool_action("connect"),
        Some(WifiToolAction::Connect)
    );
    assert_eq!(
        parse_wifi_tool_action("disconnect"),
        Some(WifiToolAction::Disconnect)
    );
    assert_eq!(
        parse_wifi_tool_action("forget"),
        Some(WifiToolAction::Forget)
    );
    assert_eq!(parse_wifi_tool_action("bad"), None);

    assert_eq!(parse_nvme_smart_action("ERRLOG"), NvmeSmartAction::ErrorLog);
    assert_eq!(
        parse_nvme_smart_action("short_test"),
        NvmeSmartAction::SelfTestShort
    );
    assert_eq!(
        parse_nvme_smart_action("extended_test"),
        NvmeSmartAction::SelfTestExt
    );
    assert_eq!(
        parse_nvme_smart_action("test_log"),
        NvmeSmartAction::SelfTestLog
    );
    assert_eq!(parse_nvme_smart_action("smart"), NvmeSmartAction::Smart);

    assert_eq!(parse_net_diag_action("STATUS"), Some(NetDiagAction::Info));
    assert_eq!(parse_net_diag_action("renew"), Some(NetDiagAction::Dhcp));
    assert_eq!(parse_net_diag_action("LAN"), Some(NetDiagAction::ArpScan));
    assert_eq!(
        parse_net_diag_action("ports"),
        Some(NetDiagAction::PortScan)
    );
    assert_eq!(parse_net_diag_action("capture"), Some(NetDiagAction::Sniff));
    assert_eq!(parse_net_diag_action("pcap"), Some(NetDiagAction::Pcap));
    assert_eq!(parse_net_diag_action("wake"), Some(NetDiagAction::Wol));
    assert_eq!(
        parse_net_diag_action("rogue_dhcp"),
        Some(NetDiagAction::DhcpAudit)
    );
    assert_eq!(
        parse_net_diag_action("http_get"),
        Some(NetDiagAction::HttpGet)
    );
    assert_eq!(parse_net_diag_action("invalid"), None);
}

#[test]
fn dev_loop_cranscript_and_model_loader_parity() {
    let sha_a = [0xABu8; 32];
    let sha_b = [0x12u8; 32];
    let mut out = String::new();

    // 1. Dev-loop test status JSON parity (both Some and None optional fields).
    let test_view = DevTestStatusView {
        ok: false,
        test_id: 17,
        kind: "worker",
        exit_code: -11,
        fault_vector: Some(14),
        artifact_sha256: &sha_a,
        receipt_id: Some(99),
        receipt_error: Some("disk \"busy\"\nretry"),
        stdout: "line 1\nline 2",
        stderr: "fault at 0x0",
        error: Some("page fault"),
        allocated_bytes: 65536,
    };
    write_dev_test_status_json_into(&mut out, &test_view);
    assert_eq!(out, legacy_test_status_json(&test_view));

    let test_view_none = DevTestStatusView {
        ok: true,
        test_id: 18,
        kind: "kernel_guest",
        exit_code: 0,
        fault_vector: None,
        artifact_sha256: &sha_b,
        receipt_id: None,
        receipt_error: None,
        stdout: "PASS",
        stderr: "",
        error: None,
        allocated_bytes: 0,
    };
    write_dev_test_status_json_into(&mut out, &test_view_none);
    assert_eq!(out, legacy_test_status_json(&test_view_none));

    write_dev_test_running_json_into(&mut out, 7, 4096);
    assert_eq!(
        out,
        "{\"ok\":true,\"id\":7,\"running\":true,\"allocated_bytes\":4096}\n"
    );
    write_dev_test_unknown_json_into(&mut out, 7);
    assert_eq!(
        out,
        "{\"ok\":false,\"id\":7,\"error\":\"unknown test id\"}\n"
    );

    // 2. Dev-loop build status/submit/policy/cancel/detail parity.
    let build_view = DevBuildStatusView {
        ok: true,
        build_id: 5,
        snapshot_id: 3,
        source_sha256: &sha_a,
        backend: "native_process",
        artifact_name: Some("hello.elf"),
        artifact_sha256: Some(&sha_b),
        receipt_id: Some(42),
        receipt_error: None,
        metrics: "compile=120ms link=14ms",
        log: "ok\nlinked \"hello.elf\"",
        error: None,
        allocated_bytes: 16384,
    };
    write_dev_build_status_json_into(&mut out, &build_view);
    assert_eq!(out, legacy_build_status_json(&build_view));

    write_dev_build_submit_json_into(&mut out, 5, 3, &sha_a, "native_process");
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"op\":\"build.submit\",\"build_id\":5,\"snapshot_id\":3,\"source_sha256\":\"{}\",\"backend\":\"native_process\",\"running\":true}}\n",
            hex_encode_32(&sha_a)
        )
    );
    write_dev_build_running_json_into(&mut out, 5, 3, None, "native_process", 8192);
    assert_eq!(
        out,
        "{\"ok\":true,\"op\":\"build.status\",\"build_id\":5,\"snapshot_id\":3,\"source_sha256\":\"\",\"backend\":\"native_process\",\"running\":true,\"allocated_bytes\":8192}\n"
    );

    let policy = AutonomyPolicy::default();
    let mut pol_only = String::new();
    write_autonomy_policy_json_into(&mut pol_only, policy);
    write_dev_policy_ok_json_into(&mut out, policy);
    assert_eq!(out, format!("{{\"ok\":true,\"policy\":{pol_only}}}\n"));

    write_dev_cancel_idle_json_into(&mut out, "build", 2048);
    assert_eq!(
        out,
        "{\"ok\":true,\"kind\":\"build\",\"cancelled\":false,\"allocated_bytes\":2048}\n"
    );
    write_dev_error_json_into(&mut out, "bad \"json\"\nline");
    assert_eq!(
        out,
        "{\"ok\":false,\"error\":\"bad \\\"json\\\"\\nline\"}\n"
    );
    write_dev_subject_u64_into(&mut out, "build:", 99);
    assert_eq!(out, "build:99");
    write_hardware_inspect_detail_into(&mut out, 14, 3, 1, true, "stable");
    assert_eq!(out, "pci=14 usb=3 generic_usb=1 iommu_iso=true slot=stable");
    write_source_search_detail_into(&mut out, "vram", 4, 2);
    assert_eq!(out, "query='vram' snap_hits=4 zim_hits=2");
    write_source_patch_detail_into(&mut out, 12, 5);
    assert_eq!(out, "snapshot=12 files=5");

    // 3. CranScript print/hex/audio parity.
    out.clear();
    let vals = [10i64, -20, 30];
    append_cranscript_print_line_into(&mut out, 3200, &vals, |&v, dst| {
        write_i64_dec_into(dst, v);
    });
    assert_eq!(out, "10 -20 30\n");
    // Respect cap: once >= max_len, no further bytes appended.
    let before = out.len();
    append_cranscript_print_line_into(&mut out, before, &vals, |&v, dst| {
        write_i64_dec_into(dst, v);
    });
    assert_eq!(out.len(), before);

    for v in [0u64, 15, 0x2a, u64::MAX] {
        write_cranscript_hex_into(&mut out, v);
        assert_eq!(out, format!("{v:#x}"));
    }
    write_cranscript_audio_played_into(&mut out, 16, 2400);
    assert_eq!(out, "played 16 steps (2400ms)");

    // 4. Model loader JSON & selector parity.
    write_model_not_found_json_into(&mut out, "qwen\"35b");
    assert_eq!(
        out,
        "{\"ok\":false,\"error\":\"no model matched 'qwen\\\"35b'\"}\n"
    );
    write_model_loaded_json_into(
        &mut out,
        1,
        "Qwen4-35B",
        13200,
        412,
        "{\"backend\":\"gpu\"}",
    );
    assert_eq!(
        out,
        "{\"ok\":true,\"index\":1,\"model\":\"Qwen4-35B\",\"size_mib\":13200,\"parse_ms\":412,\"inference\":{\"backend\":\"gpu\"}}\n"
    );
    write_gpu_start_failed_toast_into(&mut out, "timeout");
    assert_eq!(
        out,
        "The graphics card did not start. The processor does its work: timeout"
    );
    write_gguf_activation_failed_into(&mut out, "bad magic");
    assert_eq!(out, "GGUF activation failed: bad magic");

    let catalog = [
        MockModel {
            title: String::from("Qwen4 35B Q2_K"),
            filename: String::from("Qwen4-35B-A3B-Q2_K.gguf"),
            path: String::from("/models/Qwen4-35B-A3B-Q2_K.gguf"),
        },
        MockModel {
            title: String::from("MiniCPM5 2B Q8_0"),
            filename: String::from("minicpm5-2b-q8_0.gguf"),
            path: String::from("/models/minicpm5-2b-q8_0.gguf"),
        },
    ];
    for sel in [
        "0",
        " 1 ",
        "9",
        "q2_k",
        "MINICPM5",
        "/MODELS/minicpm",
        "missing",
    ] {
        assert_eq!(
            resolve_model_selector_index(&catalog, sel, |m| &m.title, |m| &m.filename, |m| &m.path),
            legacy_resolve_model(&catalog, sel),
            "selector={sel:?}"
        );
    }
}

#[test]
fn steady_state_zero_alloc_canary_10000_cycles() {
    let mut out = String::with_capacity(4096);
    let mut val_out = String::with_capacity(128);
    let mut key_scratch = String::with_capacity(64);
    let mut print_buf = String::with_capacity(256);

    let sample_bytes = [0x5Au8; 64];
    let sha = [0x3Cu8; 32];
    let policy = AutonomyPolicy::default();
    let ifaces = [(0u8, 0x03, 0x01, 0x01), (1, 0xff, 0x42, 0x01)];
    let eps = [(0x01u8, 0x02, 512u16, 0u8), (0x81, 0x03, 64, 4)];
    let catalog = [
        MockModel {
            title: String::from("Qwen4 35B Q2_K"),
            filename: String::from("Qwen4-35B-A3B-Q2_K.gguf"),
            path: String::from("/models/Qwen4-35B-A3B-Q2_K.gguf"),
        },
        MockModel {
            title: String::from("MiniCPM5 2B Q8_0"),
            filename: String::from("minicpm5-2b-q8_0.gguf"),
            path: String::from("/models/minicpm5-2b-q8_0.gguf"),
        },
    ];
    let payload = r#"{"action":"build","backend":"native_process","name":"counter"}"#;
    let test_view = DevTestStatusView {
        ok: true,
        test_id: 9,
        kind: "worker",
        exit_code: 0,
        fault_vector: None,
        artifact_sha256: &sha,
        receipt_id: Some(14),
        receipt_error: None,
        stdout: "ok",
        stderr: "",
        error: None,
        allocated_bytes: 4096,
    };
    let build_view = DevBuildStatusView {
        ok: true,
        build_id: 9,
        snapshot_id: 4,
        source_sha256: &sha,
        backend: "native_process",
        artifact_name: Some("app.elf"),
        artifact_sha256: Some(&sha),
        receipt_id: Some(15),
        receipt_error: None,
        metrics: "compile=50ms",
        log: "done",
        error: None,
        allocated_bytes: 8192,
    };

    let (checksum, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for step in 0..10_000usize {
            let found = parse_optional_json_str_field_into(
                black_box(payload),
                "backend",
                &mut val_out,
                &mut key_scratch,
            )
            .unwrap();
            acc = acc.wrapping_add(u64::from(found) + val_out.len() as u64);

            out.clear();
            write_hex_dump_rows_into(&mut out, black_box(&sample_bytes), 0);
            write_dir_entry_line_into(&mut out, "kernel.elf", false, 4_194_304, true);
            write_pci_device_line_into(
                &mut out,
                1,
                0,
                0,
                0x10de,
                0x1f02,
                Some("RTX 2070"),
                "VGA",
                0xfb00_0000,
            );
            write_usb_device_line_into(
                &mut out,
                3,
                0,
                4,
                "3.1",
                4,
                0x0310,
                0x2833,
                0x0186,
                Some("Quest 3"),
                None,
                0xef,
                2,
                1,
            );
            write_usb_interfaces_line_into(&mut out, &ifaces, |_, _, _| false, &mut key_scratch);
            write_usb_endpoints_line_into(&mut out, &eps);
            acc = acc.wrapping_add(out.len() as u64);

            write_calc_result_into(&mut out, (step as f64) + 16.0);
            write_script_outcome_body_into(&mut out, "ok", "42", step, 250, false);
            write_script_outcome_display_into(&mut out, "run_script", "42", step, 250, false);
            acc = acc.wrapping_add(out.len() as u64);

            acc = acc.wrapping_add(u64::from(parse_esp_rescue_action("list").is_some()));
            acc = acc.wrapping_add(u64::from(parse_wifi_tool_action("status").is_some()));
            acc = acc.wrapping_add(u64::from(
                parse_nvme_smart_action("errlog") == NvmeSmartAction::ErrorLog,
            ));
            acc = acc.wrapping_add(u64::from(parse_net_diag_action("arp_scan").is_some()));

            write_dev_test_status_json_into(&mut out, black_box(&test_view));
            acc = acc.wrapping_add(out.len() as u64);
            write_dev_build_status_json_into(&mut out, black_box(&build_view));
            acc = acc.wrapping_add(out.len() as u64);
            write_dev_policy_ok_json_into(&mut out, policy);
            write_hardware_inspect_detail_into(&mut out, 16, 4, 1, true, "stable");
            acc = acc.wrapping_add(out.len() as u64);

            print_buf.clear();
            let nums = [step as i64, -1, 42];
            append_cranscript_print_line_into(&mut print_buf, 3200, &nums, |&v, dst| {
                write_i64_dec_into(dst, v);
            });
            write_cranscript_hex_into(&mut out, step as u64);
            write_cranscript_audio_played_into(&mut out, 8, 1200);
            acc = acc.wrapping_add((print_buf.len() + out.len()) as u64);

            let idx = resolve_model_selector_index(
                &catalog,
                black_box("minicpm5"),
                |m| &m.title,
                |m| &m.filename,
                |m| &m.path,
            );
            write_model_loaded_json_into(&mut out, idx.unwrap_or(0), "MiniCPM5", 2048, 95, "{}");
            write_model_not_found_json_into(&mut out, "missing");
            acc = acc.wrapping_add(out.len() as u64);
        }
        acc
    });

    assert!(checksum > 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "expected strict (0, 0, 0) steady-state allocations over 10,000 cycles"
    );
}

#[test]
fn adversarial_probes_600_plus_fail_closed_zero_panics() {
    let mut out = String::new();
    let mut kscratch = String::new();
    let mut probes = 0usize;

    // 1. Hostile & malformed JSON payloads for parse_optional_json_str_field_into.
    let bad_json = [
        "",
        "   ",
        "{",
        "}",
        "{\"k\":",
        "{\"k\":01}",
        "{\"k\":1.}",
        "{\"k\":1e}",
        "{\"k\":-}",
        "{\"k\":\"unterminated",
        "{\"k\":\"raw\nnewline\"}",
        "{\"k\":\"raw\x00nul\"}",
        "{\"k\":\"\\x20\"}",
        "{\"k\":\"\\u12\"}",
        "{\"k\":\"\\u+123\"}",
        "{\"k\":\"\\uD800\"}",
        "{\"k\":\"\\uDC00\"}",
        "{\"k\":\"\\uD83D\\u0041\"}",
        "{\"k\":\"\\é\"}",
        "{\"k\":\"ok\",}",
        "{\"k\":\"ok\"} extra",
        "{\"k\":true} {}",
    ];
    for case in bad_json {
        assert_eq!(
            parse_optional_json_str_field_into(case, "k", &mut out, &mut kscratch),
            Err("invalid JSON payload"),
            "must reject invalid JSON: {case:?}"
        );
        probes += 1;
    }

    // 2. Valid non-object JSON roots must return Err("expected JSON object").
    for non_obj in [
        "null",
        "true",
        "false",
        "0",
        "-42.5e-2",
        "\"hello\"",
        "[]",
        "[1,2]",
    ] {
        assert_eq!(
            parse_optional_json_str_field_into(non_obj, "k", &mut out, &mut kscratch),
            Err("expected JSON object"),
            "non_obj={non_obj:?}"
        );
        probes += 1;
    }

    // 3. Valid object with non-string field values must return Err("field must be a string").
    for non_str in [
        "{\"k\":null}",
        "{\"k\":true}",
        "{\"k\":false}",
        "{\"k\":123}",
        "{\"k\":[1]}",
        "{\"k\":{\"nested\":1}}",
    ] {
        assert_eq!(
            parse_optional_json_str_field_into(non_str, "k", &mut out, &mut kscratch),
            Err("field must be a string"),
            "non_str={non_str:?}"
        );
        probes += 1;
    }

    // 4. Deep nesting boundary 1..=80 (must reject past MAX_JSON_DEPTH=48).
    for depth in 1..=80usize {
        let mut s = String::with_capacity(depth * 2 + 12);
        s.push_str("{\"a\":");
        for _ in 0..depth {
            s.push('[');
        }
        s.push('0');
        for _ in 0..depth {
            s.push(']');
        }
        s.push('}');
        let res = parse_optional_json_str_field_into(&s, "b", &mut out, &mut kscratch);
        if depth <= 47 {
            assert_eq!(res, Ok(false), "depth={depth}");
        } else {
            assert_eq!(res, Err("invalid JSON payload"), "depth={depth}");
        }
        probes += 1;
    }

    // 5. Pseudo-random fuzzing over JSON field parser, action parsers & model selectors (300 probes).
    let mut rng = 0x517C_C1B7_2722_0A95u64;
    let alphabet = b"{}[]\":,\\u0123456789-+eEtfnal \t\n\x01abcXYZ";
    let mut fuzz = String::new();
    let corrupt_catalog = [
        MockModel {
            title: String::from("corrupt\x00\"\\model\n\r"),
            filename: String::from("../../etc/passwd.gguf"),
            path: String::from("/models/\u{FFFD}_bad.gguf"),
        },
        MockModel {
            title: String::new(),
            filename: String::new(),
            path: String::new(),
        },
    ];
    for i in 0..300usize {
        fuzz.clear();
        let len = (i % 72) + 1;
        for _ in 0..len {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            fuzz.push(alphabet[(rng as usize) % alphabet.len()] as char);
        }
        let _ = parse_optional_json_str_field_into(&fuzz, "backend", &mut out, &mut kscratch);
        let _ = parse_esp_rescue_action(&fuzz);
        let _ = parse_wifi_tool_action(&fuzz);
        let _ = parse_nvme_smart_action(&fuzz);
        let _ = parse_net_diag_action(&fuzz);
        let _ = resolve_model_selector_index(
            &corrupt_catalog,
            &fuzz,
            |m| &m.title,
            |m| &m.filename,
            |m| &m.path,
        );
        write_model_not_found_json_into(&mut out, &fuzz);
        assert!(out.starts_with("{\"ok\":false,\"error\":\"no model matched '"));
        assert!(out.ends_with("'\"}\n"));
        probes += 1;
    }

    // 6. Extreme numeric, float, hex, receipt & USB/PCI boundary probes (200+ probes).
    let edge_floats = [
        0.0f64,
        -0.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1e20,
        -1e20,
        1e-12,
        -1e-12,
        1e-6,
    ];
    for &fv in &edge_floats {
        write_calc_result_into(&mut out, fv);
        probes += 1;
    }

    for b in 0..=255u8 {
        out.clear();
        write_usb_endpoints_line_into(&mut out, &[(b, b, u16::from(b) * 4, b)]);
        assert!(out.starts_with("    endpoints: 0x"));
        probes += 1;
    }

    let max_sha = [0xFFu8; 32];
    let extreme_test = DevTestStatusView {
        ok: false,
        test_id: u64::MAX,
        kind: "worker",
        exit_code: i32::MIN,
        fault_vector: Some(u64::MAX),
        artifact_sha256: &max_sha,
        receipt_id: Some(u64::MAX),
        receipt_error: Some("\x00\x01\x1f\"\\\n\r\t"),
        stdout: "🚀\x00\x07",
        stderr: "",
        error: Some("err"),
        allocated_bytes: usize::MAX,
    };
    write_dev_test_status_json_into(&mut out, &extreme_test);
    assert_eq!(out, legacy_test_status_json(&extreme_test));
    probes += 1;

    assert!(
        probes >= 600,
        "expected >= 600 adversarial probes, ran {probes}"
    );
}

#[test]
fn paired_abab_release_benchmarks() {
    fn bench_abab<R, FLeg, FOpt>(name: &str, iters: usize, mut legacy_fn: FLeg, mut opt_fn: FOpt)
    where
        R: PartialEq + core::fmt::Debug,
        FLeg: FnMut(usize) -> R,
        FOpt: FnMut(usize) -> R,
    {
        let w_leg = legacy_fn(2);
        let w_opt = opt_fn(2);
        assert_eq!(w_leg, w_opt, "{name} warmup checksum mismatch");

        let t_a1 = Instant::now();
        let (c_a1, a_leg, r_leg, b_leg) = measure_allocs(|| legacy_fn(iters));
        let dt_a1 = t_a1.elapsed().as_nanos() as f64;

        let t_b1 = Instant::now();
        let (c_b1, a_opt, r_opt, b_opt) = measure_allocs(|| opt_fn(iters));
        let dt_b1 = t_b1.elapsed().as_nanos() as f64;

        let t_a2 = Instant::now();
        let c_a2 = legacy_fn(iters);
        let dt_a2 = t_a2.elapsed().as_nanos() as f64;

        let t_b2 = Instant::now();
        let c_b2 = opt_fn(iters);
        let dt_b2 = t_b2.elapsed().as_nanos() as f64;

        assert_eq!(c_a1, c_b1, "{name} pair1 mismatch");
        assert_eq!(c_a2, c_b2, "{name} pair2 mismatch");
        assert_eq!(c_a1, c_a2, "{name} A1/A2 mismatch");

        let avg_a = (dt_a1 + dt_a2) * 0.5 / iters as f64;
        let avg_b = (dt_b1 + dt_b2) * 0.5 / iters as f64;
        let speedup = avg_a / avg_b.max(0.001);
        println!(
            "[ABAB] {name:<36} | A={avg_a:8.1} ns ({a_leg}+{r_leg} allocs, {b_leg} B) | B={avg_b:7.1} ns ({a_opt}+{r_opt} allocs, {b_opt} B) | {speedup:5.2}x"
        );
    }

    // 1. tools.rs ACPI 2 KiB hex dump (per-byte format! vs zero-alloc write_hex_dump_rows_into).
    let acpi_table: Vec<u8> = (0..2048usize).map(|i| (i * 31 + 7) as u8).collect();
    let mut dump_buf = String::with_capacity(8192);
    bench_abab(
        "tools_acpi_2kb_hex_dump",
        300,
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let s = legacy_hex_dump_rows(black_box(&acpi_table), 0);
                sum = sum.wrapping_add(s.len() as u64);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                dump_buf.clear();
                write_hex_dump_rows_into(&mut dump_buf, black_box(&acpi_table), 0);
                sum = sum.wrapping_add(dump_buf.len() as u64);
            }
            sum
        },
    );

    // 2. tools.rs PCI + USB + 20-entry dir listing report formatting.
    let ifaces = [(0u8, 0x03, 0x01, 0x01), (1, 0xff, 0x42, 0x01)];
    let eps = [(0x01u8, 0x02, 512u16, 0u8), (0x81, 0x03, 64, 4)];
    let mut rep_buf = String::with_capacity(4096);
    let mut scratch = String::with_capacity(64);
    bench_abab(
        "tools_pci_usb_dir_reports",
        2_000,
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let mut out = String::new();
                for i in 0..8u8 {
                    out.push_str(&format!(
                        "  {:02x}:{:02x}.{} {:04x}:{:04x} (Dev) [VGA] BAR0={:#x}\n",
                        i, 0, 0, 0x10de, 0x1f02, 0xfb00_0000u64
                    ));
                }
                let if_s: Vec<String> = ifaces
                    .iter()
                    .map(|&(num, c, s, p)| format!("if{num}={c:02x}.{s:02x}.{p:02x}"))
                    .collect();
                out.push_str(&format!("    interfaces: {}\n", if_s.join(", ")));
                let ep_s: Vec<String> = eps
                    .iter()
                    .map(|&(addr, attrs, mps, iv)| {
                        let dir = if (addr & 0x80) != 0 { "IN" } else { "OUT" };
                        let ty = match attrs & 0x3 {
                            0 => "ctrl",
                            1 => "iso",
                            2 => "bulk",
                            _ => "intr",
                        };
                        format!("{addr:#04x}({dir}/{ty} mps={mps} iv={iv})")
                    })
                    .collect();
                out.push_str(&format!("    endpoints: {}\n", ep_s.join(", ")));
                for i in 0..16u64 {
                    let name = if i % 3 == 0 { "subdir" } else { "file.rs" };
                    if i % 3 == 0 {
                        out.push_str(&format!("  [DIR]  {name}/\n"));
                    } else {
                        out.push_str(&format!("  [FILE] {name} ({} B)\n", i * 1024));
                    }
                }
                sum = sum.wrapping_add(out.len() as u64);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                rep_buf.clear();
                for i in 0..8u8 {
                    write_pci_device_line_into(
                        &mut rep_buf,
                        i,
                        0,
                        0,
                        0x10de,
                        0x1f02,
                        Some("Dev"),
                        "VGA",
                        0xfb00_0000,
                    );
                }
                write_usb_interfaces_line_into(
                    &mut rep_buf,
                    &ifaces,
                    |_, _, _| false,
                    &mut scratch,
                );
                write_usb_endpoints_line_into(&mut rep_buf, &eps);
                for i in 0..16u64 {
                    write_dir_entry_line_into(
                        &mut rep_buf,
                        if i % 3 == 0 { "subdir" } else { "file.rs" },
                        i % 3 == 0,
                        i * 1024,
                        true,
                    );
                }
                sum = sum.wrapping_add(rep_buf.len() as u64);
            }
            sum
        },
    );

    // 3. dev_loop.rs build.status + test.status JSON serialization.
    let sha_a = [0xABu8; 32];
    let sha_b = [0x12u8; 32];
    let test_view = DevTestStatusView {
        ok: true,
        test_id: 21,
        kind: "worker",
        exit_code: 0,
        fault_vector: None,
        artifact_sha256: &sha_a,
        receipt_id: Some(77),
        receipt_error: None,
        stdout: "PASS 42 tests in 11ms\n",
        stderr: "",
        error: None,
        allocated_bytes: 32768,
    };
    let build_view = DevBuildStatusView {
        ok: true,
        build_id: 11,
        snapshot_id: 6,
        source_sha256: &sha_a,
        backend: "native_process",
        artifact_name: Some("driver.elf"),
        artifact_sha256: Some(&sha_b),
        receipt_id: Some(76),
        receipt_error: None,
        metrics: "compile=88ms link=9ms",
        log: "built driver.elf cleanly\n",
        error: None,
        allocated_bytes: 65536,
    };
    let mut json_buf = String::with_capacity(2048);
    bench_abab(
        "dev_loop_build_and_test_status_json",
        3_000,
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let t = legacy_test_status_json(black_box(&test_view));
                let b = legacy_build_status_json(black_box(&build_view));
                sum = sum.wrapping_add((t.len() + b.len()) as u64);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                write_dev_test_status_json_into(&mut json_buf, black_box(&test_view));
                let tl = json_buf.len();
                write_dev_build_status_json_into(&mut json_buf, black_box(&build_view));
                sum = sum.wrapping_add((tl + json_buf.len()) as u64);
            }
            sum
        },
    );

    // 4. cranscript.rs print loop + hex + calc formatting.
    let mut cs_out = String::with_capacity(256);
    let mut hex_out = String::with_capacity(32);
    let mut calc_out = String::with_capacity(32);
    bench_abab(
        "cranscript_print_hex_and_calc",
        5_000,
        |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let mut out = String::with_capacity(64);
                let items = [i as i64, 42, -99];
                let line: Vec<String> = items.iter().map(|v| format!("{v}")).collect();
                if out.len() < 3200 {
                    out.push_str(&line.join(" "));
                    out.push('\n');
                }
                let hx = format!("{:#x}", i as u64);
                let cr = legacy_calc_result((i as f64) + 16.0);
                sum = sum.wrapping_add((out.len() + hx.len() + cr.len()) as u64);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for i in 0..n {
                cs_out.clear();
                let items = [i as i64, 42, -99];
                append_cranscript_print_line_into(&mut cs_out, 3200, &items, |&v, dst| {
                    write_i64_dec_into(dst, v);
                });
                write_cranscript_hex_into(&mut hex_out, i as u64);
                write_calc_result_into(&mut calc_out, (i as f64) + 16.0);
                sum = sum.wrapping_add((cs_out.len() + hex_out.len() + calc_out.len()) as u64);
            }
            sum
        },
    );

    // 5. model_loader.rs selector + loaded/not-found JSON formatting.
    let catalog = [
        MockModel {
            title: String::from("Qwen4 35B Q2_K"),
            filename: String::from("Qwen4-35B-A3B-Q2_K.gguf"),
            path: String::from("/models/Qwen4-35B-A3B-Q2_K.gguf"),
        },
        MockModel {
            title: String::from("MiniCPM5 2B Q8_0"),
            filename: String::from("minicpm5-2b-q8_0.gguf"),
            path: String::from("/models/minicpm5-2b-q8_0.gguf"),
        },
    ];
    let mut ml_buf = String::with_capacity(256);
    bench_abab(
        "model_loader_select_and_status_json",
        5_000,
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let idx = legacy_resolve_model(&catalog, black_box("q8_0")).unwrap();
                let loaded = format!(
                    "{{\"ok\":true,\"index\":{},\"model\":\"{}\",\"size_mib\":{},\"parse_ms\":{},\"inference\":{}}}\n",
                    idx,
                    legacy_json_escape_loose(&catalog[idx].title),
                    2048u64,
                    95u64,
                    "{\"backend\":\"gpu\"}"
                );
                let miss = format!(
                    "{{\"ok\":false,\"error\":\"no model matched '{}'\"}}\n",
                    legacy_json_escape_loose("missing")
                );
                sum = sum.wrapping_add((idx + loaded.len() + miss.len()) as u64);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let idx = resolve_model_selector_index(
                    &catalog,
                    black_box("q8_0"),
                    |m| &m.title,
                    |m| &m.filename,
                    |m| &m.path,
                )
                .unwrap();
                write_model_loaded_json_into(
                    &mut ml_buf,
                    idx,
                    &catalog[idx].title,
                    2048,
                    95,
                    "{\"backend\":\"gpu\"}",
                );
                let l1 = ml_buf.len();
                write_model_not_found_json_into(&mut ml_buf, "missing");
                sum = sum.wrapping_add((idx + l1 + ml_buf.len()) as u64);
            }
            sum
        },
    );
}
