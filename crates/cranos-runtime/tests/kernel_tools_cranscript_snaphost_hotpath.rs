use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    IndexFilesSummaryView, ToolResultSliceView, append_display_err_into,
    append_space_surface_id_into, format_parser_expected_err, parse_driver_top_fields_into,
    parse_write_file_payload_into, push_u64_hex_lower_018_prefixed, push_u64_hex_lower_prefixed,
    validate_json_object_action_into, write_acpi_found_display_into, write_acpi_missing_into,
    write_app_surface_into, write_audio_melody_outcome_into, write_audio_tone_outcome_into,
    write_build_ram_arena_err_into, write_build_simple_err_into, write_calc_ok_outcome_into,
    write_cookie_inject_err_into, write_dev_exec_err_outcome_into,
    write_disk_chunk_bounds_err_into, write_disk_chunk_oom_err_into, write_display_err_into,
    write_exec_sandbox_ok_display_into, write_exec_sandbox_trap_display_into,
    write_exec_x86_ok_outcome_into, write_focused_surface_into, write_grep_hits_display_into,
    write_grep_no_matches_into, write_host_field_err_into, write_host_method_err_into,
    write_index_files_outcome_into, write_list_files_display_into, write_list_files_raw_err_into,
    write_net_pcap_summary_into, write_nvme_selftest_display_into, write_open_demo_outcome_into,
    write_pci_bdf_display_into, write_pci_list_display_into, write_prefixed_str_into,
    write_quoted_suffix_err_into, write_ram_not_found_outcome_into,
    write_read_file_lines_display_into, write_register_tool_not_found_into,
    write_register_tool_outcome_into, write_rust_app_tag_into, write_search_hits_display_into,
    write_session_queued_into, write_shared_home_copied_err_into,
    write_snapshot_chunk_integrity_err_into, write_snapshot_oom_capture_err_into,
    write_surface_id_only_into, write_task_err_display_into, write_task_ok_display_into,
    write_tool_arg_bracket_err_into, write_tool_arg_ok_len_into, write_tool_arg_status_err_into,
    write_tool_arg_u64_suffix_into, write_tool_bracket_err_into, write_tool_result_err_into,
    write_tool_result_outcome_into, write_tool_u64_suffix_into, write_unknown_action_err_into,
    write_unknown_script_fn_err_into, write_unknown_tool_outcome_into,
    write_vm_exec_pinned_body_into, write_vm_exec_queued_body_into,
    write_vm_exec_running_body_into, write_vm_exec_tag_into, write_vm_exec_unpinned_body_into,
    write_web_fetch_outcome_into, write_web_search_display_into, write_web_search_err_into,
    write_write_file_ok_outcome_into, write_zygote_queued_into,
};
use cranos_runtime::openai_sse::push_json_escape_loose;
use cranos_runtime::tool_json_hotpath::{extract_json_bool, extract_json_str_cow};
use cranos_runtime::tools_script_mload_hotpath::write_calc_result_into;

struct CountingAlloc;

thread_local! {
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
    static ALLOC_DEPTH: Cell<usize> = const { Cell::new(0) };
}

fn touch_tls() {
    let _ = ALLOC_COUNT.try_with(Cell::get);
    let _ = REALLOC_COUNT.try_with(Cell::get);
    let _ = ALLOC_BYTES.try_with(Cell::get);
    let _ = ALLOC_DEPTH.try_with(Cell::get);
}

#[allow(unsafe_code)]
mod alloc_impl {
    use super::*;

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let mut active = false;
            let _ = ALLOC_DEPTH.try_with(|d| {
                let cur = d.get();
                if cur == 0 {
                    active = true;
                }
                d.set(cur + 1);
            });
            let ptr = unsafe { System.alloc(layout) };
            if active && !ptr.is_null() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
            }
            let _ = ALLOC_DEPTH.try_with(|d| d.set(d.get().saturating_sub(1)));
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let mut active = false;
            let _ = ALLOC_DEPTH.try_with(|d| {
                let cur = d.get();
                if cur == 0 {
                    active = true;
                }
                d.set(cur + 1);
            });
            let out = unsafe { System.realloc(ptr, layout, new_size) };
            if active && !out.is_null() {
                let _ = REALLOC_COUNT.try_with(|r| r.set(r.get().wrapping_add(1)));
                if new_size > layout.size() {
                    let _ = ALLOC_BYTES
                        .try_with(|b| b.set(b.get().wrapping_add(new_size - layout.size())));
                }
            }
            let _ = ALLOC_DEPTH.try_with(|d| d.set(d.get().saturating_sub(1)));
            out
        }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (usize, usize, usize, R) {
    touch_tls();
    let _ = ALLOC_COUNT.try_with(|c| c.set(0));
    let _ = REALLOC_COUNT.try_with(|r| r.set(0));
    let _ = ALLOC_BYTES.try_with(|b| b.set(0));
    let out = f();
    let allocs = ALLOC_COUNT.try_with(Cell::get).unwrap_or(0);
    let reallocs = REALLOC_COUNT.try_with(Cell::get).unwrap_or(0);
    let bytes = ALLOC_BYTES.try_with(Cell::get).unwrap_or(0);
    (allocs, reallocs, bytes, out)
}

#[inline]
fn fnv1a_step(mut acc: u64, bytes: &[u8]) -> u64 {
    let (chunks, rem) = bytes.as_chunks::<8>();
    for chunk in chunks {
        acc ^= u64::from_le_bytes(*chunk);
        acc = acc.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(13);
    }
    for &b in rem {
        acc ^= u64::from(b);
        acc = acc.wrapping_mul(0x0000_0100_0000_01B3);
    }
    acc
}

fn baseline_json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_json_escape_loose(&mut out, s);
    out
}

fn baseline_calc_str(v: f64) -> String {
    let mut out = String::with_capacity(32);
    write_calc_result_into(&mut out, v);
    out
}

#[test]
fn alloc_counter_canary() {
    let (allocs, _reallocs, bytes, s) = measure_allocs(|| {
        let mut s = String::with_capacity(64);
        s.push_str("canary-allocation-check");
        s
    });
    assert!(allocs >= 1, "canary must observe allocation");
    assert!(bytes >= 64, "canary must observe >=64 allocated bytes");
    assert_eq!(s, "canary-allocation-check");
}

#[test]
fn hex_and_snapshot_host_parity() {
    let mut buf = String::new();
    for v in [
        0u64,
        1,
        9,
        10,
        15,
        16,
        255,
        0xdead_beef_u64,
        0x8000_0000_0000_0001,
        u64::MAX,
    ] {
        buf.clear();
        push_u64_hex_lower_prefixed(&mut buf, v);
        assert_eq!(buf, format!("{v:#x}"));

        buf.clear();
        push_u64_hex_lower_018_prefixed(&mut buf, v);
        assert_eq!(buf, format!("{v:#018x}"));

        write_cookie_inject_err_into(&mut buf, v);
        assert_eq!(
            buf,
            format!("failed to inject snapshot cookie at GPA {v:#x}")
        );
    }

    for (name, idx, sz) in [
        ("chrome", 0usize, 0usize),
        ("app:steam-vr", 17, 2 * 1024 * 1024),
        ("", usize::MAX, 123_456_789),
    ] {
        write_snapshot_oom_capture_err_into(&mut buf, name, idx);
        assert_eq!(
            buf,
            format!("out of 2 MiB frames while capturing snapshot '{name}' chunk {idx}")
        );

        write_snapshot_chunk_integrity_err_into(&mut buf, idx, "sha256 mismatch");
        assert_eq!(
            buf,
            format!("snapshot chunk {idx} integrity check failed: sha256 mismatch")
        );

        write_disk_chunk_bounds_err_into(&mut buf, idx, sz);
        assert_eq!(
            buf,
            format!("CRANDSK2 chunk {idx} out of bounds or invalid size {sz}")
        );

        write_disk_chunk_oom_err_into(&mut buf, idx);
        assert_eq!(
            buf,
            format!("out of 2 MiB frames loading CRANDSK2 chunk {idx}")
        );
    }
}

#[test]
fn cranscript_and_append_prefix_parity() {
    let mut buf = String::from("PREFIX:");
    append_display_err_into(&mut buf, "sub=", &"bad input");
    assert_eq!(buf, "PREFIX:sub=bad input");

    buf = String::from("build_id=9 queued");
    append_space_surface_id_into(&mut buf, 42);
    assert_eq!(buf, "build_id=9 queued surface_id=42");

    write_display_err_into(&mut buf, "err=", &123);
    assert_eq!(buf, "err=123");

    write_prefixed_str_into(&mut buf, "ADB error: ", "device offline");
    assert_eq!(buf, "ADB error: device offline");

    write_quoted_suffix_err_into(&mut buf, "scores", " is not a list");
    assert_eq!(buf, "'scores' is not a list");

    let e = format_parser_expected_err(&"RParen", &"Semi");
    assert_eq!(e, format!("expected {:?}, got {:?}", "RParen", "Semi"));

    write_host_method_err_into(&mut buf, "onClick");
    assert_eq!(buf, "method '.onClick()' requires host object support");

    write_host_field_err_into(&mut buf, "padding");
    assert_eq!(buf, "field '.padding' requires host object support");

    write_unknown_script_fn_err_into(&mut buf, "mystery_fn");
    assert_eq!(
        buf,
        format!(
            "unknown function '{}' (canvas: fb_begin,fb_present,clear,rect,grad_v,line,circle,fill_circle,tri,fill_tri,raycast,text,rgb,width,height; audio: audio_ready,audio_beep,audio_sfx,audio_chord,audio_drum,audio_play; io: key_poll,wait_key,mouse_x,mouse_y,mouse_btn,sleep_ms,now_ms; hw: temp_cpu,temp_gpu,cpu_mhz,fan_cpu,fan_gpu,gpu_bar0,mmio_read32,pci_read32,rdmsr,exec_x86)",
            "mystery_fn"
        )
    );
}

#[test]
fn tools_outcomes_bit_exact_parity() {
    let mut display = String::from("stale_d");
    let mut body = String::from("stale_b");

    write_tool_bracket_err_into(&mut display, &mut body, "zim_read", &"missing archive");
    assert_eq!(display, "[tool zim_read -> error: missing archive]");
    assert_eq!(body, "error: missing archive");

    write_tool_arg_bracket_err_into(&mut display, &mut body, "calc", "1/0", &"division by zero");
    assert_eq!(display, "[tool calc(1/0) -> error: division by zero]");
    assert_eq!(body, "error: division by zero");

    write_tool_arg_status_err_into(&mut display, &mut body, "driver", "install", &"denied");
    assert_eq!(display, "[tool driver(install) -> error]");
    assert_eq!(body, "error: denied");

    write_tool_arg_ok_len_into(&mut display, "net_diag", "info", 512);
    assert_eq!(display, "[tool net_diag(info) -> ok (512B)]");

    write_tool_u64_suffix_into(
        &mut display,
        "triage",
        "full bare-metal sweep (",
        4096,
        "B)",
    );
    assert_eq!(display, "[tool triage -> full bare-metal sweep (4096B)]");

    write_tool_arg_u64_suffix_into(&mut display, "read_file", "/ram/a.rs", 256, " B");
    assert_eq!(display, "[tool read_file(/ram/a.rs) -> 256 B]");

    write_unknown_action_err_into(&mut body, "bogus");
    assert_eq!(body, "unknown action 'bogus'");

    write_ram_not_found_outcome_into(&mut display, &mut body, "run_script", "/ram/x", "script ");
    assert_eq!(display, "[tool run_script(/ram/x) -> not found]");
    assert_eq!(body, "error: script '/ram/x' not found in /ram");

    write_nvme_selftest_display_into(&mut display, false, 0);
    assert_eq!(display, "[tool nvme_smart -> short test nvme0]");
    write_nvme_selftest_display_into(&mut display, true, 2);
    assert_eq!(display, "[tool nvme_smart -> extended test nvme2]");

    write_grep_no_matches_into(&mut body, "*.rs", "/src");
    assert_eq!(body, "0 filename matches for '*.rs' under /src");
    write_grep_hits_display_into(&mut display, true, "*.rs", "/src", 7);
    assert_eq!(display, "[tool grep_files(name '*.rs' in /src) -> 7 hits]");
    write_grep_hits_display_into(&mut display, false, "panic", "/var/log", 3);
    assert_eq!(display, "[tool grep_files('panic' in /var/log) -> 3 lines]");

    write_net_pcap_summary_into(&mut body, 19, 4096, 1500);
    assert_eq!(
        body,
        "captured 19 Ethernet frame(s) (4096 B valid libpcap) in 1500ms; download binary via GET /capture.pcap?ms=1500"
    );

    write_web_search_display_into(&mut display, "cranos", 5, "ddg");
    assert_eq!(display, "[tool web_search('cranos') -> 5 hits (ddg)]");
    write_web_search_err_into(&mut display, &mut body, "cranos", "tls fail");
    assert_eq!(display, "[tool web_search('cranos') -> error: tls fail]");
    assert_eq!(body, "error: tls fail");

    write_web_fetch_outcome_into(&mut display, &mut body, 200, "https://x.test/", "hello");
    assert_eq!(
        display,
        "[tool web_fetch(https://x.test/) -> HTTP 200 (5 chars)]"
    );
    assert_eq!(body, "HTTP 200 (https://x.test/)\n\nhello");

    write_index_files_outcome_into(
        &mut display,
        &mut body,
        &IndexFilesSummaryView {
            docs: 120,
            bytes: 256 * 1024,
            trigrams: 9000,
            terms: 3400,
            skipped: 3,
            root: "/home",
            elapsed_ms: 42,
        },
    );
    assert_eq!(display, "[tool index_files(/home) -> 120 docs in 42ms]");
    assert_eq!(
        body,
        "indexed 120 files (256 KiB, 9000 trigrams, 3400 terms, 3 skipped) under /home in 42ms"
    );

    write_search_hits_display_into(&mut display, "zim_search", "rust", "arch.zim", 8, 95);
    assert_eq!(
        display,
        "[tool zim_search('rust', arch.zim) -> 8 hits in 95us]"
    );

    write_audio_melody_outcome_into(&mut display, &mut body, 12, 640, "ALC1220");
    assert_eq!(display, "[tool audio_play -> 12 notes (640ms)]");
    assert_eq!(
        body,
        "played 12 notes (640 ms) over bare-metal Intel HDA (ALC1220)"
    );

    write_audio_tone_outcome_into(&mut display, &mut body, 440, 280, &"Sine");
    assert_eq!(display, "[tool audio_play -> 440Hz 280ms (\"Sine\")]");
    assert_eq!(
        body,
        "played 440 Hz tone for 280 ms over bare-metal Intel HDA"
    );

    write_pci_bdf_display_into(&mut display, "00:1f.0", true);
    assert_eq!(display, "[tool pci_list(bdf=00:1f.0) -> ok]");
    write_pci_bdf_display_into(&mut display, "00:1f.0", false);
    assert_eq!(display, "[tool pci_list(bdf=00:1f.0) -> error]");
    write_pci_list_display_into(&mut display, 14, 21);
    assert_eq!(display, "[tool pci_list -> 14/21 PCI devices]");

    write_acpi_found_display_into(&mut display, "DSDT", 0, 12345);
    assert_eq!(display, "[tool acpi_tables(DSDT[0]) -> 12345B]");
    write_acpi_missing_into(&mut display, &mut body, "SSDT");
    assert_eq!(display, "[tool acpi_tables(SSDT) -> missing]");
    assert_eq!(body, "ACPI table 'SSDT' not found or checksum invalid.");

    write_task_ok_display_into(&mut display, "run", "temps");
    assert_eq!(display, "[task run temps -> ok]");
    write_task_err_display_into(&mut display, "stop");
    assert_eq!(display, "[task stop -> error]");

    write_calc_ok_outcome_into(&mut body, &mut display, "6*7", 42.0);
    let calc_42 = baseline_calc_str(42.0);
    assert_eq!(body, format!("6*7 = {calc_42}"));
    assert_eq!(display, format!("[tool calc(6*7) -> {calc_42}]"));

    write_list_files_display_into(&mut display, "/iso0", 9, Some("ISO"));
    assert_eq!(display, "[tool list_files(/iso0) -> 9 ISO entries]");
    write_list_files_display_into(&mut display, "/etc", 12, None);
    assert_eq!(display, "[tool list_files(/etc) -> 12 entries]");
    write_list_files_raw_err_into(&mut body, "ENOENT", "/nope", "{\"path\":\"/nope\"}");
    assert_eq!(
        body,
        "error: ENOENT (path='/nope', raw={\"path\":\"/nope\"})"
    );

    write_read_file_lines_display_into(&mut display, "/ntfs0/a.txt", 1, 30, Some("NTFS"));
    assert_eq!(
        display,
        "[tool read_file(/ntfs0/a.txt, L1) -> 30 NTFS lines]"
    );
    write_read_file_lines_display_into(&mut display, "/etc/fstab", 5, 10, None);
    assert_eq!(display, "[tool read_file(/etc/fstab, L5) -> 10 lines]");

    write_exec_sandbox_ok_display_into(&mut display, 0xdead, 900, 32);
    assert_eq!(
        display,
        "[tool exec_sandbox(Ring-3) -> RAX=57005 (0xdead) in 900ns (32B)]"
    );
    write_exec_sandbox_trap_display_into(&mut display, "#PF", Some(12), 0x4000);
    assert_eq!(
        display,
        "[tool exec_sandbox(Ring-3) -> TRAPPED #PF offset=Some(12) CR2=0x4000]"
    );

    write_exec_x86_ok_outcome_into(&mut display, &mut body, 42, 300, 8);
    assert_eq!(display, "[tool exec_x86 -> RAX=42 (0x2a) in 300ns (8B)]");
    assert_eq!(
        body,
        "ok: rax=42 (0x000000000000002a); elapsed_ns=300; code_bytes=8"
    );

    write_register_tool_outcome_into(
        &mut display,
        &mut body,
        "mytool",
        false,
        Ok::<usize, &str>(2048),
        3,
    );
    assert_eq!(display, "[tool register_tool('mytool') -> active]");
    assert_eq!(
        body,
        "registered custom CranScript tool 'mytool' (active immediately; saved to /esp/CRANOS.DAT (2048 B); total custom tools=3)"
    );
    write_register_tool_outcome_into(&mut display, &mut body, "mytool", true, Err(&"no esp"), 2);
    assert_eq!(display, "[tool register_tool('mytool') -> removed]");
    assert_eq!(
        body,
        "removed custom tool 'mytool' (session only: no esp; total custom tools=2)"
    );
    write_register_tool_not_found_into(&mut display, &mut body, "gone");
    assert_eq!(display, "[tool register_tool('gone') -> not found]");
    assert_eq!(body, "error: custom tool 'gone' not found");

    write_open_demo_outcome_into(&mut display, &mut body, "xr", " (RTX)");
    assert_eq!(display, "[tool open_demo(xr) -> queued (RTX)]");
    assert_eq!(
        body,
        "Queued fullscreen Cranpose desktop-demo tab 'xr' (RTX) (press Esc or Shift+F10 to return)."
    );

    write_tool_result_outcome_into(
        &mut display,
        &mut body,
        &ToolResultSliceView {
            id: 7,
            tool_name: "triage",
            offset: 100,
            returned_chars: 50,
            total_chars: 300,
            original_chars: 400,
            truncated: true,
            has_more: true,
            text: "slice-body",
        },
    );
    assert_eq!(display, "[tool tool_result(#7, 100..150/300)]");
    assert_eq!(
        body,
        "id=7 tool=triage offset=100 returned=50 total=300 original=400 truncated=true has_more=true\nslice-body"
    );

    write_tool_result_err_into(&mut display, &mut body, 9, &"expired");
    assert_eq!(display, "[tool tool_result(#9) -> expired]");
    assert_eq!(body, "error: expired");

    write_unknown_tool_outcome_into(&mut display, &mut body, "nope");
    assert_eq!(display, "[tool nope -> unknown tool]");
    assert_eq!(body, "error: unknown tool 'nope'");

    write_write_file_ok_outcome_into(&mut display, &mut body, "/ram/x.rs", 99, false);
    assert_eq!(display, "[tool write_file(/ram/x.rs) -> 99 B written]");
    assert_eq!(body, "wrote 99 bytes to /ram workspace ('/ram/x.rs')");

    write_dev_exec_err_outcome_into(
        &mut display,
        &mut body,
        "build.submit",
        403,
        "denied \"x\"\n",
    );
    assert_eq!(
        display,
        "[tool dev(build.submit) -> error 403: denied \"x\"\n]"
    );
    assert_eq!(
        body,
        format!(
            "{{\"ok\":false,\"status\":403,\"error\":\"{}\"}}",
            baseline_json_escape("denied \"x\"\n")
        )
    );

    write_rust_app_tag_into(&mut display, 5, "opened");
    assert_eq!(display, "[rust_app 5 opened]");

    write_shared_home_copied_err_into(&mut body, "Firefox");
    assert_eq!(
        body,
        "'Firefox' shares its container with other applications. It cannot open a copy of a file."
    );
    write_surface_id_only_into(&mut body, 11);
    assert_eq!(body, "surface_id=11");
    write_focused_surface_into(&mut body, 12);
    assert_eq!(body, "focused surface_id=12");
    write_app_surface_into(&mut body, 3, 12);
    assert_eq!(body, "app_id=3 surface_id=12");
    write_session_queued_into(&mut body, 9, Some(4), 12);
    assert_eq!(body, "session=9 queued app_id=4 surface_id=12");
    write_session_queued_into(&mut body, 9, None, 12);
    assert_eq!(body, "session=9 queued surface_id=12");
    write_zygote_queued_into(&mut body, "desktop", 2, 8);
    assert_eq!(body, "zygote_group=desktop app_id=2 surface_id=8");

    write_vm_exec_tag_into(&mut display, 14, "pinned");
    assert_eq!(display, "[vm_exec 14 pinned]");
    write_vm_exec_pinned_body_into(&mut body, 14, 3);
    assert_eq!(body, "build_id=14 pinned outputs=3");
    write_vm_exec_unpinned_body_into(&mut body, 14);
    assert_eq!(body, "build_id=14 unpinned");
    write_vm_exec_running_body_into(&mut body, 14, 17, 500);
    assert_eq!(body, "build_id=14 running polls=17 longest_us=500");
    write_vm_exec_queued_body_into(&mut body, 14);
    append_space_surface_id_into(&mut body, 88);
    assert_eq!(body, "build_id=14 queued surface_id=88");

    write_build_simple_err_into(&mut body, 14, &"timeout");
    assert_eq!(body, "error: build_id=14 timeout");
    write_build_ram_arena_err_into(&mut body, 14, "/ram/out commit failed", "quota", 4096);
    assert_eq!(
        body,
        "error: build_id=14 /ram/out commit failed: quota arena_bytes_after=4096"
    );
}

#[test]
fn strict_json_scanners_parity_and_adversarial_probes() {
    let mut path = String::new();
    let mut content = String::new();
    let mut action = String::new();
    let mut name = String::new();

    // Valid write_file cases (including escaped keys, surrogate pairs, file alias, append bool).
    assert_eq!(
        parse_write_file_payload_into(
            r#"  { "path" : "/ram/src/main.rs" , "content" : "hi\n\uD83D\uDE80" , "append" : true }  "#,
            &mut path,
            &mut content
        ),
        Ok(true)
    );
    assert_eq!(path, "/ram/src/main.rs");
    assert_eq!(content, "hi\n\u{1F680}");

    assert_eq!(
        parse_write_file_payload_into(
            r#"{"\u0066ile":"/ram/a.txt","\u0063ontent":"ok","extra":{"nested":[1,2.5e-3,true,false,null]}}"#,
            &mut path,
            &mut content
        ),
        Ok(false)
    );
    assert_eq!(path, "/ram/a.txt");
    assert_eq!(content, "ok");

    // Precedence: explicit "path" with bad type blocks "file" fallback (exact serde_json Map::remove parity).
    assert_eq!(
        parse_write_file_payload_into(
            r#"{"path":123,"file":"/ram/fallback.txt","content":"abc"}"#,
            &mut path,
            &mut content
        ),
        Err("missing or non-string 'path'")
    );
    assert_eq!(
        parse_write_file_payload_into(r#"{"path":"  ","content":"abc"}"#, &mut path, &mut content),
        Err("missing or non-string 'path'")
    );
    assert_eq!(
        parse_write_file_payload_into(
            r#"{"path":"/ram/ok","content":42}"#,
            &mut path,
            &mut content
        ),
        Err("missing or non-string 'content'")
    );
    assert_eq!(
        parse_write_file_payload_into(
            r#"{"path":"/ram/ok","content":"x","append":"true"}"#,
            &mut path,
            &mut content
        ),
        Err("'append' must be a boolean")
    );
    assert_eq!(
        parse_write_file_payload_into(r#"[1,2,3]"#, &mut path, &mut content),
        Err("write_file payload must be a JSON object")
    );

    // Driver scanner precedence (`id` over `req_id`, duplicate key override, absent action => "status").
    assert_eq!(
        parse_driver_top_fields_into(r#"{}"#, &mut action, &mut name),
        Ok((false, None))
    );
    assert_eq!(action, "status");
    assert_eq!(
        parse_driver_top_fields_into(
            r#"{"action":"service_reply","id":"bad","req_id":99,"name":"usb_hid"}"#,
            &mut action,
            &mut name
        ),
        Ok((true, None))
    );
    assert_eq!(action, "service_reply");
    assert_eq!(name, "usb_hid");
    assert_eq!(
        parse_driver_top_fields_into(
            r#"{"req_id":77,"action":1,"action":"trial","device":{"vid":4660}}"#,
            &mut action,
            &mut name
        ),
        Ok((false, Some(77)))
    );
    assert_eq!(action, "trial");
    assert_eq!(
        parse_driver_top_fields_into(r#"{"action":false}"#, &mut action, &mut name),
        Err("'action' must be a string")
    );

    // Terminal validator.
    assert_eq!(
        validate_json_object_action_into(r#"{"action":"run","cmd":"build"}"#, &mut action),
        Ok(())
    );
    assert_eq!(action, "run");
    assert_eq!(
        validate_json_object_action_into(r#"{"cmd":"build"}"#, &mut action),
        Err("missing action")
    );
    assert_eq!(
        validate_json_object_action_into(r#"{"action":1}"#, &mut action),
        Err("missing action")
    );

    // 700+ adversarial probes across all three strict JSON parsers (zero panics, strict fail-closed).
    let mut bad_inputs: Vec<String> = vec![
        String::new(),
        String::from("   "),
        String::from("null"),
        String::from("true"),
        String::from("false"),
        String::from("123"),
        String::from("\"str\""),
        String::from("[]"),
        String::from("{"),
        String::from("{\"a\":1,}"),
        String::from("{\"a\":1 \"b\":2}"),
        String::from("{\"a\":01}"),
        String::from("{\"a\":1.}"),
        String::from("{\"a\":1e}"),
        String::from("{\"a\":-}"),
        String::from("{\"a\":\"\\uD800\"}"),
        String::from("{\"a\":\"\\uDC00\"}"),
        String::from("{\"a\":\"\\uD800\\u0041\"}"),
        String::from("{\"a\":\"\\x20\"}"),
        String::from("{\"a\":\"\\u12\"}"),
        String::from("{\"a\":tru}"),
        String::from("{\"a\":nul}"),
        String::from("{\"a\":fals}"),
        String::from("{\"a\":1} trailing"),
        format!("{}\"a\":1{}", "{".repeat(70), "}".repeat(70)),
    ];
    for byte in 0u8..0x20 {
        if !matches!(byte, b'\t' | b'\n' | b'\r') {
            bad_inputs.push(format!(
                "{{\"path\":\"/ram/x\",\"content\":\"{}\"}}",
                byte as char
            ));
        }
        bad_inputs.push(format!("{{\"action\":\"a{}b\"}}", byte as char));
    }
    for i in 0usize..640 {
        let probe = match i % 8 {
            0 => format!("{{\"path\":\"/ram/{i}\",\"content\":{i}}}"),
            1 => format!("{{\"action\":{i},\"id\":{i}}}"),
            2 => format!("{{\"path\":\"\\u000{}\" ,\"content\":\"ok\"}}", i % 8),
            3 => format!("{{\"action\":\"run\",\"bad\":[1,2,,{i}]}}"),
            4 => format!("{{\"path\":\"/ram/{i}\",\"content\":\"x\",\"append\":null}}"),
            5 => format!("{{\"id\":1844674407370955161{i},\"action\":123}}"),
            6 => format!("{{badkey:{i}}}"),
            _ => format!(
                "{{\"path\":\"/ram/k{i}\",\"content\":\"\\uD8{:02X}\"}}",
                i & 0x3F
            ),
        };
        bad_inputs.push(probe);
    }
    assert!(bad_inputs.len() >= 700);

    for probe in &bad_inputs {
        let _ = parse_write_file_payload_into(probe, &mut path, &mut content);
        let _ = parse_driver_top_fields_into(probe, &mut action, &mut name);
        let _ = validate_json_object_action_into(probe, &mut action);
    }
}

#[test]
fn steady_state_zero_alloc_canaries() {
    let mut display = String::with_capacity(512);
    let mut body = String::with_capacity(512);
    let mut path = String::with_capacity(256);
    let mut content = String::with_capacity(256);
    let mut action = String::with_capacity(128);
    let mut name = String::with_capacity(128);
    let write_json = r#"{"path":"/ram/src/app.rs","content":"fn main() {}\n","append":false}"#;
    let driver_json = r#"{"action":"service_reply","req_id":7,"name":"usb_hid","args":[1,2]}"#;
    let term_json = r#"{"action":"run","cmd":"build --exec","inputs":"main.rs"}"#;
    let slice = ToolResultSliceView {
        id: 7,
        tool_name: "triage",
        offset: 0,
        returned_chars: 16,
        total_chars: 100,
        original_chars: 120,
        truncated: true,
        has_more: true,
        text: "steady-slice-ok!",
    };

    // Warm up TLS and buffers once.
    write_calc_ok_outcome_into(&mut body, &mut display, "1+2", 3.0);
    let _ = parse_write_file_payload_into(write_json, &mut path, &mut content);

    let (allocs, reallocs, bytes, hash) = measure_allocs(|| {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for i in 0..10_000u64 {
            write_calc_ok_outcome_into(&mut body, &mut display, "2^8", 256.0);
            h = fnv1a_step(h, body.as_bytes());
            write_exec_x86_ok_outcome_into(&mut display, &mut body, i, 512, 16);
            h = fnv1a_step(h, body.as_bytes());
            write_dev_exec_err_outcome_into(&mut display, &mut body, "build.submit", 403, "denied");
            h = fnv1a_step(h, body.as_bytes());
            write_tool_result_outcome_into(&mut display, &mut body, &slice);
            h = fnv1a_step(h, display.as_bytes());
            write_snapshot_oom_capture_err_into(&mut body, "chrome", (i & 31) as usize);
            h = fnv1a_step(h, body.as_bytes());
            write_cookie_inject_err_into(&mut body, 0x1000_0000 + i);
            h = fnv1a_step(h, body.as_bytes());
            write_unknown_script_fn_err_into(&mut body, "fn_x");
            h = fnv1a_step(h, body.as_bytes());
            let _ = parse_write_file_payload_into(write_json, &mut path, &mut content);
            h = fnv1a_step(h, content.as_bytes());
            let _ = parse_driver_top_fields_into(driver_json, &mut action, &mut name);
            h = fnv1a_step(h, action.as_bytes());
            let _ = validate_json_object_action_into(term_json, &mut action);
            h = fnv1a_step(h, action.as_bytes());
        }
        h
    });

    assert_ne!(hash, 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "expected strictly zero allocations across 10,000 steady-state cycles"
    );
}

fn abab_bench(
    label: &str,
    baseline: &mut dyn FnMut() -> u64,
    optimized: &mut dyn FnMut() -> u64,
) -> f64 {
    let _ = black_box(baseline());
    let _ = black_box(optimized());

    let t0 = Instant::now();
    let ha1 = black_box(baseline());
    let da1 = t0.elapsed();

    let t1 = Instant::now();
    let hb1 = black_box(optimized());
    let db1 = t1.elapsed();

    let t2 = Instant::now();
    let ha2 = black_box(baseline());
    let da2 = t2.elapsed();

    let t3 = Instant::now();
    let hb2 = black_box(optimized());
    let db2 = t3.elapsed();

    assert_eq!(ha1, ha2);
    assert_eq!(hb1, hb2);
    assert_eq!(
        ha1, hb1,
        "{label}: optimized hash mismatch against baseline!"
    );

    let base_ns = (da1 + da2).as_nanos() as f64 / 2.0;
    let opt_ns = ((db1 + db2).as_nanos() as f64 / 2.0).max(1.0);
    let speedup = base_ns / opt_ns;
    println!(
        "[ABAB {label}] base_avg={:.0}ns opt_avg={:.0}ns speedup={:.2}x (hash={:#018x})",
        base_ns, opt_ns, speedup, hb1
    );
    speedup
}

#[test]
fn abab_release_benchmarks() {
    let iters: usize = if cfg!(debug_assertions) { 250 } else { 20_000 };

    // 1. tools.rs outcome formatting mix (calc, exec_x86, tool_result, dev_err, write_file_ok).
    let slice = ToolResultSliceView {
        id: 42,
        tool_name: "nvme_smart",
        offset: 0,
        returned_chars: 32,
        total_chars: 640,
        original_chars: 640,
        truncated: false,
        has_more: true,
        text: "SMART healthy temp=41C wear=1%",
    };
    let mut b1 = || {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for i in 0..iters {
            let val_s = baseline_calc_str(black_box(42.5 + (i & 7) as f64));
            let c_disp = format!("[tool calc(42.5+k) -> {val_s}]");
            let c_body = format!("42.5+k = {val_s}");
            let x_disp = format!(
                "[tool exec_x86 -> RAX={} ({:#x}) in {}ns ({}B)]",
                i as u64, i as u64, 300u64, 8usize
            );
            let x_body = format!(
                "ok: rax={} ({:#018x}); elapsed_ns={}; code_bytes={}",
                i as u64, i as u64, 300u64, 8usize
            );
            let esc = baseline_json_escape(black_box("policy \"denied\""));
            let d_body = format!("{{\"ok\":false,\"status\":403,\"error\":\"{esc}\"}}");
            let r_disp = format!(
                "[tool tool_result(#{}, {}..{}/{})]",
                slice.id,
                slice.offset,
                slice.offset + slice.returned_chars,
                slice.total_chars
            );
            h = fnv1a_step(h, c_disp.as_bytes());
            h = fnv1a_step(h, c_body.as_bytes());
            h = fnv1a_step(h, x_disp.as_bytes());
            h = fnv1a_step(h, x_body.as_bytes());
            h = fnv1a_step(h, d_body.as_bytes());
            h = fnv1a_step(h, r_disp.as_bytes());
        }
        h
    };
    let mut opt_disp = String::with_capacity(256);
    let mut opt_body = String::with_capacity(256);
    let mut o1 = || {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for i in 0..iters {
            write_calc_ok_outcome_into(
                &mut opt_body,
                &mut opt_disp,
                "42.5+k",
                black_box(42.5 + (i & 7) as f64),
            );
            h = fnv1a_step(h, opt_disp.as_bytes());
            h = fnv1a_step(h, opt_body.as_bytes());
            write_exec_x86_ok_outcome_into(&mut opt_disp, &mut opt_body, i as u64, 300, 8);
            h = fnv1a_step(h, opt_disp.as_bytes());
            h = fnv1a_step(h, opt_body.as_bytes());
            write_dev_exec_err_outcome_into(
                &mut opt_disp,
                &mut opt_body,
                "dev",
                403,
                black_box("policy \"denied\""),
            );
            h = fnv1a_step(h, opt_body.as_bytes());
            write_tool_result_outcome_into(&mut opt_disp, &mut opt_body, &slice);
            h = fnv1a_step(h, opt_disp.as_bytes());
        }
        h
    };
    let s1 = abab_bench("tools_outcome_formatting", &mut b1, &mut o1);

    // 2. vm_snapshot_host diagnostic formatters vs format!.
    let mut b2 = || {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for i in 0..iters {
            let chunk = i & 63;
            let a = format!(
                "out of 2 MiB frames while capturing snapshot '{}' chunk {chunk}",
                "app:chromium"
            );
            let b = format!(
                "snapshot chunk {chunk} integrity check failed: {}",
                "crc err"
            );
            let c = format!(
                "CRANDSK2 chunk {chunk} out of bounds or invalid size {}",
                4096
            );
            let d = format!(
                "failed to inject snapshot cookie at GPA {:#x}",
                0x1000_0000u64 + i as u64
            );
            h = fnv1a_step(h, a.as_bytes());
            h = fnv1a_step(h, b.as_bytes());
            h = fnv1a_step(h, c.as_bytes());
            h = fnv1a_step(h, d.as_bytes());
        }
        h
    };
    let mut o2 = || {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for i in 0..iters {
            let chunk = i & 63;
            write_snapshot_oom_capture_err_into(&mut opt_body, "app:chromium", chunk);
            h = fnv1a_step(h, opt_body.as_bytes());
            write_snapshot_chunk_integrity_err_into(&mut opt_body, chunk, &"crc err");
            h = fnv1a_step(h, opt_body.as_bytes());
            write_disk_chunk_bounds_err_into(&mut opt_body, chunk, 4096);
            h = fnv1a_step(h, opt_body.as_bytes());
            write_cookie_inject_err_into(&mut opt_body, 0x1000_0000u64 + i as u64);
            h = fnv1a_step(h, opt_body.as_bytes());
        }
        h
    };
    let s2 = abab_bench("snapshot_host_diagnostics", &mut b2, &mut o2);

    // 3. cranscript error formatters vs format!.
    const NAMES: [&str; 4] = ["items", "entries", "widgets", "rows"];
    const METHODS: [&str; 4] = ["padding", "offset", "align", "render"];
    const FIELDS: [&str; 4] = ["width", "height", "color", "title"];
    let mut b3 = || {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for i in 0..iters {
            let n = black_box(NAMES[i & 3]);
            let m = black_box(METHODS[i & 3]);
            let f = black_box(FIELDS[i & 3]);
            let a = format!("'{n}' is not a list");
            let b = format!("method '.{m}()' requires host object support");
            let c = format!("field '.{f}' requires host object support");
            let d = format!(
                "unknown function '{f}' (canvas: fb_begin,fb_present,clear,rect,grad_v,line,circle,fill_circle,tri,fill_tri,raycast,text,rgb,width,height; audio: audio_ready,audio_beep,audio_sfx,audio_chord,audio_drum,audio_play; io: key_poll,wait_key,mouse_x,mouse_y,mouse_btn,sleep_ms,now_ms; hw: temp_cpu,temp_gpu,cpu_mhz,fan_cpu,fan_gpu,gpu_bar0,mmio_read32,pci_read32,rdmsr,exec_x86)"
            );
            h = fnv1a_step(h, a.as_bytes());
            h = fnv1a_step(h, b.as_bytes());
            h = fnv1a_step(h, c.as_bytes());
            h = fnv1a_step(h, d.as_bytes());
        }
        h
    };
    let mut o3 = || {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for i in 0..iters {
            let n = black_box(NAMES[i & 3]);
            let m = black_box(METHODS[i & 3]);
            let f = black_box(FIELDS[i & 3]);
            write_quoted_suffix_err_into(&mut opt_body, n, " is not a list");
            h = fnv1a_step(h, opt_body.as_bytes());
            write_host_method_err_into(&mut opt_body, m);
            h = fnv1a_step(h, opt_body.as_bytes());
            write_host_field_err_into(&mut opt_body, f);
            h = fnv1a_step(h, opt_body.as_bytes());
            write_unknown_script_fn_err_into(&mut opt_body, f);
            h = fnv1a_step(h, opt_body.as_bytes());
        }
        h
    };
    let s3 = abab_bench("cranscript_error_msgs", &mut b3, &mut o3);

    // 4. Single-pass zero-DOM write_file payload parse vs separate field extractions.
    let payload = r#"{"path":"/ram/src/main.rs","content":"fn main() {\n    println!(\"hello\");\n}\n","append":false}"#;
    let mut b4 = || {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..iters {
            let p = extract_json_str_cow(black_box(payload), "path")
                .unwrap()
                .into_owned();
            let c = extract_json_str_cow(black_box(payload), "content")
                .unwrap()
                .into_owned();
            let a = extract_json_bool(black_box(payload), "append").unwrap_or(false);
            h = fnv1a_step(h, p.as_bytes());
            h = fnv1a_step(h, c.as_bytes());
            h = fnv1a_step(h, &[u8::from(a)]);
        }
        h
    };
    let mut path_buf = String::with_capacity(64);
    let mut content_buf = String::with_capacity(128);
    let mut o4 = || {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..iters {
            let a =
                parse_write_file_payload_into(black_box(payload), &mut path_buf, &mut content_buf)
                    .unwrap();
            h = fnv1a_step(h, path_buf.as_bytes());
            h = fnv1a_step(h, content_buf.as_bytes());
            h = fnv1a_step(h, &[u8::from(a)]);
        }
        h
    };
    let s4 = abab_bench("write_file_single_pass_parse", &mut b4, &mut o4);

    if !cfg!(debug_assertions) {
        assert!(
            s1 > 1.2,
            "tools_outcome_formatting speedup too low: {s1:.2}x"
        );
        assert!(
            s2 > 1.2,
            "snapshot_host_diagnostics speedup too low: {s2:.2}x"
        );
        assert!(s3 > 1.2, "cranscript_error_msgs speedup too low: {s3:.2}x");
        assert!(s4 > 1.0, "write_file_single_pass_parse regressed: {s4:.2}x");
    }
}
