use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::cow_snapshot_pool::{
    AccessMode, COW_POOL_VERSION, ContainerForkId, CowPoolError, CowPoolSelftestReport, Gfn,
    MAX_CONTAINER_FORKS, MAX_HOT_WORKING_SET, MAX_POOL_CAPACITY_FRAMES, MAX_SNAPSHOT_BASES,
    PAGE_SIZE_2M, PAGE_SIZE_4K, SnapshotBaseId, run_selftest as cow_run_selftest,
};
use cranos_runtime::gpu_hal_arch::{GpuArch, HalError};
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    AdbSyncStatusBuf, SnapshotFieldMismatch, SnapshotGuestShape, adb_next_stream_id,
    adb_rsa_pub_exponent_le, adb_sync_chunk_cap, align_down_snapshot_store_cap,
    collect_removed_snapshot_offsets, find_snapshot_expected_mismatch,
    gpu_hal_pci_is_display_class, gpu_hal_pci_max_functions, gpu_hal_pci_vendor_device,
    openai_completion_json_cap, openai_sse_content_cap, openai_sse_done_cap, openai_sse_role_cap,
    openai_sse_tool_call_cap, remaining_timeout_ms, remote_window_has_complete_frame,
    remote_window_parse_input_kind, remote_window_sample_corner_center, scan_inline_tool_calls,
    snapshot_load_percent_step5, snapshot_prefetch_room_bytes, snapshot_store_index_bank_offset,
    ui_chat_pinned_to_bottom, ui_cranvr_subtitle, ui_discovered_label_capacity, ui_scroll_moved,
    ui_scroll_needs_advance, utf8_vec_to_string_lossy, virtio_gpu_backing_size,
    virtio_gpu_encode_get_display_info, virtio_gpu_encode_resource_attach_backing,
    virtio_gpu_encode_resource_create_2d, virtio_gpu_encode_resource_flush,
    virtio_gpu_encode_resource_unref, virtio_gpu_encode_set_scanout,
    virtio_gpu_encode_transfer_to_host_2d, virtio_gpu_pack_bdf, virtio_gpu_parse_display_info,
    virtio_gpu_unpack_bdf, write_adb_banner_lossy_into, write_cow_pool_conservation_err_into,
    write_cow_pool_error_into, write_cow_pool_selftest_json_into, write_cow_pool_status_json_into,
    write_file_ops_service_start_err_into, write_file_ops_unknown_change_err_into,
    write_file_ops_vol_path_into, write_gpu_hal_error_into, write_remote_dims_err_into,
    write_remote_len_mismatch_err_into, write_remote_unsupported_fmt_err_into,
    write_snapshot_field_mismatch_into, write_tools_found_archives_into,
    write_tools_indexing_status_into, write_tools_prefixed_status_into, write_utf8_lossy_into,
    write_virtio_gpu_cmd_failed_err_into, write_virtio_gpu_controlq_small_err_into,
    write_virtio_gpu_reserved_bdf_err_into,
};
use cranos_runtime::openai_sse::{
    SseToolCall, SseUsage, write_completion_json_into, write_sse_content_chunk_into,
    write_sse_done_into, write_sse_role_chunk_into, write_sse_tool_call_chunk_into,
};
use cranos_runtime::usb_adb::SYNC_DATA_MAX;

struct CountingAlloc;

thread_local! {
    static COUNTING_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                ALLOC_CALLS.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                ALLOC_CALLS.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                REALLOC_CALLS.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn touch_tls() {
    ALLOC_CALLS.with(|c| c.set(0));
    REALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING_ACTIVE.with(|a| a.set(false));
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    touch_tls();
    COUNTING_ACTIVE.with(|a| a.set(true));
    let res = f();
    COUNTING_ACTIVE.with(|a| a.set(false));
    let allocs = ALLOC_CALLS.with(Cell::get);
    let reallocs = REALLOC_CALLS.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (res, allocs, reallocs, bytes)
}

#[inline]
fn fnv_step(mut acc: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        acc ^= u64::from(b);
        acc = acc.wrapping_mul(0x0000_0100_0000_01B3);
    }
    acc.rotate_left(5)
}

#[inline]
fn next_xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

// ============================================================================
// Domain 1: adb.rs parity
// ============================================================================

#[test]
fn adb_parity_sync_status_buf_utf8_banner_and_helpers() {
    assert_eq!(remaining_timeout_ms(10_000_000, 10_000_000, 1), None);
    assert_eq!(remaining_timeout_ms(10_000_000, 12_000_000, 1), None);
    assert_eq!(remaining_timeout_ms(10_000_500, 10_000_000, 1), Some(1));
    assert_eq!(remaining_timeout_ms(10_000_500, 10_000_000, 200), Some(200));
    assert_eq!(
        remaining_timeout_ms(5_500_000_000, 1_000_000_000, 1),
        Some(4_500)
    );

    let mut status = AdbSyncStatusBuf::new();
    assert!(status.is_empty());
    assert!(status.is_inline());
    status.extend_from_slice(b"OKAY\x00\x00\x00\x00");
    assert_eq!(status.len(), 8);
    assert!(status.is_inline());
    assert_eq!(status.as_slice(), b"OKAY\x00\x00\x00\x00");

    // Exact 128-byte boundary remains inline with 0 heap allocations.
    status.clear();
    let (_, allocs, reallocs, bytes) = measure_allocs(|| {
        status.extend_from_slice(&[b'A'; 64]);
        status.extend_from_slice(&[b'B'; 64]);
    });
    assert_eq!((allocs, reallocs, bytes), (0, 0, 0));
    assert!(status.is_inline());
    assert_eq!(status.len(), 128);
    assert_eq!(&status.as_slice()[..64], &[b'A'; 64]);
    assert_eq!(&status.as_slice()[64..], &[b'B'; 64]);

    // 129th byte spills cleanly without losing data.
    status.extend_from_slice(b"Z");
    assert!(!status.is_inline());
    assert_eq!(status.len(), 129);
    assert_eq!(status.as_slice()[128], b'Z');
    status.clear();
    assert!(status.is_empty());
    status.extend_from_slice(b"FAIL\x03\x00\x00\x00err");
    assert_eq!(status.as_slice(), b"FAIL\x03\x00\x00\x00err");

    // Valid UTF-8 Vec -> String with zero extra allocation and exact pointer reuse.
    let raw = Vec::from(&b"Quest 3 shell output ok\n"[..]);
    let orig_ptr = raw.as_ptr();
    let (converted, allocs, reallocs, bytes) = measure_allocs(|| utf8_vec_to_string_lossy(raw));
    assert_eq!((allocs, reallocs, bytes), (0, 0, 0));
    assert_eq!(converted.as_ptr(), orig_ptr);
    assert_eq!(converted, "Quest 3 shell output ok\n");

    // Invalid UTF-8 sequences match String::from_utf8_lossy bit-for-bit.
    let cases: &[&[u8]] = &[
        b"",
        b"ascii only",
        b"caf\xC3\xA9",
        b"bad\xFFtail",
        b"\x80\x81\xC2\xE0\xA0\xF0\x90\x80",
        b"ok\xC3\x28mid\xED\xA0\x80end\xF4\x90\x80\x80!",
        b"\x00\x00device::ro.product.model=Quest 3\x00\x00",
        b"\x00\x00\x00",
        b"\x00bad\xFFbanner\x00",
    ];
    let mut banner = String::with_capacity(64);
    let mut lossy_buf = String::with_capacity(64);
    for &raw in cases {
        let expected_lossy = String::from_utf8_lossy(raw).into_owned();
        assert_eq!(utf8_vec_to_string_lossy(raw.to_vec()), expected_lossy);
        write_utf8_lossy_into(raw, &mut lossy_buf);
        assert_eq!(lossy_buf, expected_lossy);

        let expected_banner = String::from_utf8_lossy(raw).trim_matches('\0').to_owned();
        write_adb_banner_lossy_into(raw, &mut banner);
        assert_eq!(banner, expected_banner);
    }

    assert_eq!(adb_next_stream_id(0), 1);
    assert_eq!(adb_next_stream_id(1), 2);
    assert_eq!(adb_next_stream_id(u32::MAX - 1), u32::MAX);
    assert_eq!(adb_next_stream_id(u32::MAX), 1);

    assert_eq!(adb_sync_chunk_cap(0, SYNC_DATA_MAX), 4096);
    assert_eq!(adb_sync_chunk_cap(4096, SYNC_DATA_MAX), 4096);
    assert_eq!(adb_sync_chunk_cap(16384, SYNC_DATA_MAX), 16376);
    assert_eq!(adb_sync_chunk_cap(1_048_576, SYNC_DATA_MAX), SYNC_DATA_MAX);

    assert_eq!(adb_rsa_pub_exponent_le(&[]), 0);
    assert_eq!(adb_rsa_pub_exponent_le(&[0x01, 0x00, 0x01]), 65537);
    assert_eq!(
        adb_rsa_pub_exponent_le(&[0x78, 0x56, 0x34, 0x12, 0xFF]),
        0x1234_5678
    );
}

// ============================================================================
// Domain 2: ui.rs parity
// ============================================================================

#[test]
fn ui_parity_scroll_subtitle_and_capacity() {
    assert_eq!(ui_cranvr_subtitle(true), "Headset connected");
    assert_eq!(ui_cranvr_subtitle(false), "Waits for a headset");

    assert!(!ui_scroll_moved(0.0));
    assert!(!ui_scroll_moved(0.1));
    assert!(!ui_scroll_moved(-0.1));
    assert!(ui_scroll_moved(0.11));
    assert!(ui_scroll_moved(-0.11));
    assert!(!ui_scroll_moved(f32::NAN));
    assert!(!ui_scroll_moved(f32::INFINITY));
    assert!(!ui_scroll_moved(f32::NEG_INFINITY));

    assert!(ui_chat_pinned_to_bottom(100.0, 136.0));
    assert!(ui_chat_pinned_to_bottom(150.0, 136.0));
    assert!(!ui_chat_pinned_to_bottom(99.9, 136.0));
    assert!(!ui_chat_pinned_to_bottom(f32::NAN, 136.0));
    assert!(!ui_chat_pinned_to_bottom(100.0, f32::INFINITY));

    assert!(!ui_scroll_needs_advance(100.0, 100.5));
    assert!(!ui_scroll_needs_advance(100.5, 100.0));
    assert!(ui_scroll_needs_advance(100.0, 100.51));
    assert!(ui_scroll_needs_advance(100.51, 100.0));
    assert!(!ui_scroll_needs_advance(f32::NAN, 100.0));
    assert!(!ui_scroll_needs_advance(100.0, f32::INFINITY));

    assert_eq!(ui_discovered_label_capacity(0, 22), 22);
    assert_eq!(ui_discovered_label_capacity(7, 22), 7);
}

// ============================================================================
// Domain 3: openai.rs parity
// ============================================================================

fn legacy_extract_inline_parts(text: &str) -> (String, Vec<String>) {
    if !text.contains("<tool_call>") {
        return (String::from(text), Vec::new());
    }
    let mut visible = String::with_capacity(text.len());
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find("<tool_call>") {
        visible.push_str(&rest[..open]);
        let after = &rest[open + 11..];
        let Some(close) = after.find("</tool_call>") else {
            visible.push_str(&rest[open..]);
            rest = "";
            break;
        };
        calls.push(String::from(&after[..close]));
        rest = &after[close + 12..];
    }
    visible.push_str(rest);
    (visible, calls)
}

#[test]
fn openai_parity_inline_tool_scan_and_sse_capacities() {
    let inputs = [
        "",
        "Hello, world! No tools here.",
        "<tool_call>{\"name\":\"ls\",\"arguments\":{}}</tool_call>",
        "Prefix <tool_call><function=search><parameter=q>rust</parameter></function></tool_call> mid <tool_call>{\"name\":\"read\"}</tool_call> tail",
        "<tool_call>a</tool_call><tool_call>b</tool_call><tool_call></tool_call>",
        "Trailing unclosed <tool_call>{\"name\":\"partial\"",
        "Before <tool_call>first</tool_call> then unclosed <tool_call>oops",
        "UTF-8 café 🚀 <tool_call>{\"q\":\"日本語\"}</tool_call> fin",
    ];
    for text in inputs {
        let (exp_vis, exp_calls) = legacy_extract_inline_parts(text);
        let mut got_vis = String::with_capacity(text.len());
        let mut got_calls = Vec::new();
        let count = scan_inline_tool_calls(
            text,
            |v| got_vis.push_str(v),
            |c| got_calls.push(String::from(c)),
        );
        assert_eq!(count, exp_calls.len(), "text={text:?}");
        assert_eq!(got_vis, exp_vis, "text={text:?}");
        assert_eq!(got_calls, exp_calls, "text={text:?}");
    }

    // Verify SSE & completion capacity planners prevent reallocations on realistic payloads.
    let req_id = "chatcmpl-1234567890abcdef";
    let model = "Qwen4-35B-A3B-Q2_K";
    let content = "Three colors are red, green, and blue.";
    let tc = SseToolCall {
        id: "call_42_0",
        name: "search_files",
        arguments_json: "{\"query\":\"vulkan\"}",
    };
    let usage = SseUsage {
        prompt_tokens: 128,
        cached_tokens: 64,
        completion_tokens: 42,
    };

    let mut role_buf = String::with_capacity(openai_sse_role_cap(req_id.len(), model.len()));
    let (_, a, r, b) = measure_allocs(|| {
        write_sse_role_chunk_into(&mut role_buf, req_id, 1_765_432_100, model);
    });
    assert_eq!((a, r, b), (0, 0, 0), "role_len={}", role_buf.len());

    let mut cont_buf = String::with_capacity(openai_sse_content_cap(
        req_id.len(),
        model.len(),
        content.len(),
    ));
    let (_, a, r, b) = measure_allocs(|| {
        write_sse_content_chunk_into(&mut cont_buf, req_id, 1_765_432_100, model, content);
    });
    assert_eq!((a, r, b), (0, 0, 0), "cont_len={}", cont_buf.len());

    let mut tc_buf = String::with_capacity(openai_sse_tool_call_cap(
        req_id.len(),
        model.len(),
        tc.id.len(),
        tc.name.len(),
        tc.arguments_json.len(),
    ));
    let (_, a, r, b) = measure_allocs(|| {
        write_sse_tool_call_chunk_into(&mut tc_buf, req_id, 1_765_432_100, model, 0, tc);
    });
    assert_eq!((a, r, b), (0, 0, 0), "tc_len={}", tc_buf.len());

    let mut done_no_u =
        String::with_capacity(openai_sse_done_cap(req_id.len(), model.len(), false));
    let (_, a, r, b) = measure_allocs(|| {
        write_sse_done_into(&mut done_no_u, req_id, 1_765_432_100, model, "stop", None);
    });
    assert_eq!((a, r, b), (0, 0, 0), "done_no_u_len={}", done_no_u.len());

    let mut done_u = String::with_capacity(openai_sse_done_cap(req_id.len(), model.len(), true));
    let (_, a, r, b) = measure_allocs(|| {
        write_sse_done_into(
            &mut done_u,
            req_id,
            1_765_432_100,
            model,
            "tool_calls",
            Some(usage),
        );
    });
    assert_eq!((a, r, b), (0, 0, 0), "done_u_len={}", done_u.len());

    let tok_ids = [101u32, 2045, 38912, 7, 151645];
    let mut comp = String::with_capacity(openai_completion_json_cap(
        req_id.len(),
        model.len(),
        content.len(),
        1,
        tok_ids.len(),
    ));
    let (_, a, r, b) = measure_allocs(|| {
        write_completion_json_into(
            &mut comp,
            req_id,
            1_765_432_100,
            model,
            content,
            &[tc],
            "tool_calls",
            usage,
            Some(&tok_ids),
        );
    });
    assert_eq!((a, r, b), (0, 0, 0), "comp_len={}", comp.len());
}

// ============================================================================
// Domain 4: file_ops.rs parity
// ============================================================================

#[test]
fn file_ops_parity_paths_and_errors() {
    let mut buf = String::with_capacity(64);
    write_file_ops_vol_path_into(&mut buf, "vol0", "/home/docs/report.pdf");
    assert_eq!(buf, "/vol0/home/docs/report.pdf");

    write_file_ops_service_start_err_into(&mut buf, "NVMe busy");
    assert_eq!(buf, "The file service did not start: NVMe busy");

    write_file_ops_unknown_change_err_into(&mut buf, 9001);
    assert_eq!(buf, "CranOS does not know the change 9001");
}

// ============================================================================
// Domain 5: vm_snapshot_store.rs parity
// ============================================================================

#[test]
fn vm_snapshot_store_parity_mismatch_bank_and_math() {
    let slot = SnapshotGuestShape {
        image_size: 100,
        home_write_seq: 5,
        mem_mib: 4096,
        vcpus: 4,
    };
    assert_eq!(
        find_snapshot_expected_mismatch(
            slot,
            SnapshotGuestShape {
                image_size: 0,
                home_write_seq: 0,
                mem_mib: 0,
                vcpus: 0,
            }
        ),
        None
    );
    assert_eq!(find_snapshot_expected_mismatch(slot, slot), None);

    // Exact field priority: image_size > home_write_seq > mem_mib > vcpus.
    let m1 = find_snapshot_expected_mismatch(
        slot,
        SnapshotGuestShape {
            image_size: 200,
            home_write_seq: 6,
            mem_mib: 8192,
            vcpus: 8,
        },
    )
    .unwrap();
    assert_eq!(
        m1,
        SnapshotFieldMismatch {
            name: "image_size",
            saved: 100,
            now: 200,
        }
    );
    let mut buf = String::with_capacity(64);
    write_snapshot_field_mismatch_into(&mut buf, m1);
    assert_eq!(buf, "image_size 100 != 200");

    let m2 = find_snapshot_expected_mismatch(
        SnapshotGuestShape {
            image_size: 200,
            home_write_seq: 5,
            mem_mib: 4096,
            vcpus: 4,
        },
        SnapshotGuestShape {
            image_size: 200,
            home_write_seq: 9,
            mem_mib: 8192,
            vcpus: 8,
        },
    )
    .unwrap();
    write_snapshot_field_mismatch_into(&mut buf, m2);
    assert_eq!(buf, "home_write_seq 5 != 9");

    let m3 = find_snapshot_expected_mismatch(
        SnapshotGuestShape {
            image_size: 200,
            home_write_seq: 9,
            mem_mib: 4096,
            vcpus: 4,
        },
        SnapshotGuestShape {
            image_size: 200,
            home_write_seq: 9,
            mem_mib: 8192,
            vcpus: 8,
        },
    )
    .unwrap();
    write_snapshot_field_mismatch_into(&mut buf, m3);
    assert_eq!(buf, "mem_mib 4096 != 8192");

    let m4 = find_snapshot_expected_mismatch(
        SnapshotGuestShape {
            image_size: 200,
            home_write_seq: 9,
            mem_mib: 8192,
            vcpus: 4,
        },
        SnapshotGuestShape {
            image_size: 200,
            home_write_seq: 9,
            mem_mib: 8192,
            vcpus: 8,
        },
    )
    .unwrap();
    write_snapshot_field_mismatch_into(&mut buf, m4);
    assert_eq!(buf, "vcpus 4 != 8");

    assert_eq!(snapshot_store_index_bank_offset(0, 4096), 0);
    assert_eq!(snapshot_store_index_bank_offset(1, 4096), 4096);
    assert_eq!(snapshot_store_index_bank_offset(42, 4096), 0);
    assert_eq!(snapshot_store_index_bank_offset(u64::MAX, 4096), 4096);

    assert_eq!(snapshot_load_percent_step5(0, 50, 100), None);
    assert_eq!(snapshot_load_percent_step5(1, 50, 0), None);
    assert_eq!(snapshot_load_percent_step5(1, 0, 100), Some(0));
    assert_eq!(snapshot_load_percent_step5(1, 37, 100), Some(35));
    assert_eq!(snapshot_load_percent_step5(1, 150, 100), Some(100));

    assert_eq!(snapshot_prefetch_room_bytes(0, 1000), 500);
    assert_eq!(snapshot_prefetch_room_bytes(200, 1000), 400);
    assert_eq!(snapshot_prefetch_room_bytes(1000, 200), 0);

    const ALIGN_2M: u64 = 2 * 1024 * 1024;
    const MIN_64M: u64 = 64 * 1024 * 1024;
    assert_eq!(align_down_snapshot_store_cap(MIN_64M, 0, MIN_64M), None);
    assert_eq!(align_down_snapshot_store_cap(MIN_64M, 3, MIN_64M), None);
    assert_eq!(
        align_down_snapshot_store_cap(MIN_64M - 1, ALIGN_2M, MIN_64M),
        None
    );
    assert_eq!(
        align_down_snapshot_store_cap(MIN_64M + 123_456, ALIGN_2M, MIN_64M),
        Some(MIN_64M)
    );

    let mut left = Vec::new();
    collect_removed_snapshot_offsets(&[0x20_0000, 0x40_0000, 0x60_0000], &[0x40_0000], &mut left);
    assert_eq!(left, vec![0x20_0000, 0x60_0000]);
}

// ============================================================================
// Domain 6: virtio_gpu.rs parity
// ============================================================================

#[test]
fn virtio_gpu_parity_bdf_cmds_display_info_and_errors() {
    assert_eq!(virtio_gpu_unpack_bdf(0), None);
    for (bus, dev, func) in [(0, 0, 0), (0, 2, 0), (1, 0, 1), (0xFF, 0x1F, 7)] {
        let packed = virtio_gpu_pack_bdf(bus, dev, func);
        assert_ne!(packed, 0);
        assert_eq!(virtio_gpu_unpack_bdf(packed), Some((bus, dev, func)));
    }

    assert_eq!(virtio_gpu_backing_size(0, 64), None);
    assert_eq!(virtio_gpu_backing_size(64, 0), None);
    assert_eq!(virtio_gpu_backing_size(64, 64), Some((16384, 16384)));
    assert_eq!(virtio_gpu_backing_size(1, 1), Some((4, 4096)));

    let gdi = virtio_gpu_encode_get_display_info();
    assert_eq!(u32::from_le_bytes(gdi[0..4].try_into().unwrap()), 0x0100);
    assert!(gdi[4..].iter().all(|&b| b == 0));

    let mut disp_resp = [0u8; 24 + 16 * 24];
    assert_eq!(virtio_gpu_parse_display_info(&disp_resp), (0, 0));
    // Scanout 2 enabled with 0 width -> skipped; scanout 5 enabled with 2560x1440 -> chosen.
    let s2 = 24 + 2 * 24;
    disp_resp[s2 + 16..s2 + 20].copy_from_slice(&1u32.to_le_bytes());
    let s5 = 24 + 5 * 24;
    disp_resp[s5 + 8..s5 + 12].copy_from_slice(&2560u32.to_le_bytes());
    disp_resp[s5 + 12..s5 + 16].copy_from_slice(&1440u32.to_le_bytes());
    disp_resp[s5 + 16..s5 + 20].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(virtio_gpu_parse_display_info(&disp_resp), (2560, 1440));

    let unref = virtio_gpu_encode_resource_unref(7);
    assert_eq!(u32::from_le_bytes(unref[0..4].try_into().unwrap()), 0x0102);
    assert_eq!(u32::from_le_bytes(unref[24..28].try_into().unwrap()), 7);

    let cr_bgra = virtio_gpu_encode_resource_create_2d(9, 1920, 1080, true);
    assert_eq!(
        u32::from_le_bytes(cr_bgra[0..4].try_into().unwrap()),
        0x0101
    );
    assert_eq!(u32::from_le_bytes(cr_bgra[24..28].try_into().unwrap()), 9);
    assert_eq!(u32::from_le_bytes(cr_bgra[28..32].try_into().unwrap()), 1);
    assert_eq!(
        u32::from_le_bytes(cr_bgra[32..36].try_into().unwrap()),
        1920
    );
    assert_eq!(
        u32::from_le_bytes(cr_bgra[36..40].try_into().unwrap()),
        1080
    );

    let cr_rgba = virtio_gpu_encode_resource_create_2d(9, 64, 64, false);
    assert_eq!(u32::from_le_bytes(cr_rgba[28..32].try_into().unwrap()), 67);

    let attach = virtio_gpu_encode_resource_attach_backing(9, 0x1234_5000, 16384);
    assert_eq!(u32::from_le_bytes(attach[0..4].try_into().unwrap()), 0x0106);
    assert_eq!(u32::from_le_bytes(attach[24..28].try_into().unwrap()), 9);
    assert_eq!(u32::from_le_bytes(attach[28..32].try_into().unwrap()), 1);
    assert_eq!(
        u64::from_le_bytes(attach[32..40].try_into().unwrap()),
        0x1234_5000
    );
    assert_eq!(
        u32::from_le_bytes(attach[40..44].try_into().unwrap()),
        16384
    );

    let scanout = virtio_gpu_encode_set_scanout(9, 1920, 1080);
    assert_eq!(
        u32::from_le_bytes(scanout[0..4].try_into().unwrap()),
        0x0103
    );
    assert_eq!(
        u32::from_le_bytes(scanout[32..36].try_into().unwrap()),
        1920
    );
    assert_eq!(
        u32::from_le_bytes(scanout[36..40].try_into().unwrap()),
        1080
    );
    assert_eq!(u32::from_le_bytes(scanout[44..48].try_into().unwrap()), 9);

    let xfer = virtio_gpu_encode_transfer_to_host_2d(9, 1920, 1080);
    assert_eq!(u32::from_le_bytes(xfer[0..4].try_into().unwrap()), 0x0105);
    assert_eq!(u32::from_le_bytes(xfer[32..36].try_into().unwrap()), 1920);
    assert_eq!(u32::from_le_bytes(xfer[36..40].try_into().unwrap()), 1080);
    assert_eq!(u32::from_le_bytes(xfer[48..52].try_into().unwrap()), 9);

    let flush = virtio_gpu_encode_resource_flush(9, 1920, 1080);
    assert_eq!(u32::from_le_bytes(flush[0..4].try_into().unwrap()), 0x0104);
    assert_eq!(u32::from_le_bytes(flush[32..36].try_into().unwrap()), 1920);
    assert_eq!(u32::from_le_bytes(flush[36..40].try_into().unwrap()), 1080);
    assert_eq!(u32::from_le_bytes(flush[40..44].try_into().unwrap()), 9);

    let mut msg = String::with_capacity(96);
    write_virtio_gpu_cmd_failed_err_into(&mut msg, "RESOURCE_FLUSH", 0x1200);
    assert_eq!(
        msg,
        format!("virtio-gpu RESOURCE_FLUSH failed: resp={:#x}", 0x1200u32)
    );

    write_virtio_gpu_reserved_bdf_err_into(&mut msg, 0x03, 0x0a, 2);
    assert_eq!(
        msg,
        format!(
            "virtio-gpu-pci {:02x}:{:02x}.{} is reserved or quarantined by Ring-3 driver",
            0x03u8, 0x0au8, 2u8
        )
    );

    write_virtio_gpu_controlq_small_err_into(&mut msg, 2);
    assert_eq!(msg, "virtio-gpu controlq too small (2)");
}

// ============================================================================
// Domain 7: tools_look.rs parity
// ============================================================================

#[test]
fn tools_look_parity_status_writers() {
    let mut buf = String::with_capacity(64);
    write_tools_indexing_status_into(&mut buf, "/vol0/docs");
    assert_eq!(buf, "Indexing /vol0/docs...");

    write_tools_found_archives_into(&mut buf, 0);
    assert_eq!(buf, "Found 0 archives");
    write_tools_found_archives_into(&mut buf, 1);
    assert_eq!(buf, "Found 1 archive");
    write_tools_found_archives_into(&mut buf, 7);
    assert_eq!(buf, "Found 7 archives");

    write_tools_prefixed_status_into(&mut buf, "Read error: ", "no such article");
    assert_eq!(buf, "Read error: no such article");
}

// ============================================================================
// Domain 8: gpu_hal.rs parity (all 15 HalError variants + PCI decoders)
// ============================================================================

#[test]
fn gpu_hal_parity_pci_helpers_and_all_15_hal_errors() {
    assert_eq!(gpu_hal_pci_vendor_device(0x1050_1AF4), (0x1AF4, 0x1050));
    assert!(gpu_hal_pci_is_display_class(0x0300_00A1));
    assert!(!gpu_hal_pci_is_display_class(0x0200_0000));
    assert_eq!(gpu_hal_pci_max_functions(0x0080_0000), 8);
    assert_eq!(gpu_hal_pci_max_functions(0x0000_0000), 1);

    let all_errors = [
        HalError::UnsupportedArch(GpuArch::Other),
        HalError::IncompatibleQmdArch {
            arch: GpuArch::TuringSm75,
            expected_qmd_major: 3,
        },
        HalError::BinarySmMismatch {
            device_sm: 75,
            binary_sm: 89,
        },
        HalError::UnalignedAddress {
            field: "prog_va",
            addr: 0x1004,
            align: 256,
        },
        HalError::UnalignedAddress {
            field: "zero_va",
            addr: 0,
            align: 16,
        },
        HalError::AddressOverflow {
            field: "cbuf0",
            addr: 0x0001_0000_0000_0000,
            max_bits: 40,
        },
        HalError::ZeroDimension { field: "grid.x" },
        HalError::GridExceedsLimit {
            axis: "x",
            value: 1_000_000,
            max: 65535,
        },
        HalError::BlockExceedsLimit {
            dims: [32, 32, 2],
            threads_per_cta: 2048,
            max_threads: 1024,
        },
        HalError::SharedMemoryExceedsLimit {
            bytes: 131_072,
            max_bytes: 98_304,
        },
        HalError::RegisterCountExceedsLimit {
            regs: 300,
            max_regs: 255,
        },
        HalError::InvalidConstantBufferSize {
            bank: 0,
            bytes: 17,
            max_bytes: 65536,
        },
        HalError::InvalidSubchannel { subchannel: 9 },
        HalError::InvalidDmaRange {
            reason: "length is zero",
        },
        HalError::PushbufOverflow {
            needed_dwords: 12,
            remaining_dwords: 4,
        },
        HalError::MalformedCommand {
            reason: "header truncated",
        },
    ];
    let mut buf = String::with_capacity(128);
    for err in all_errors {
        write_gpu_hal_error_into(&mut buf, err);
        assert_eq!(buf, format!("{err}"), "HalError mismatch for {err:?}");
    }
}

// ============================================================================
// Domain 9: remote_window.rs parity
// ============================================================================

#[test]
fn remote_window_parity_input_sampling_and_errors() {
    assert_eq!(remote_window_parse_input_kind("2"), Some(2));
    assert_eq!(remote_window_parse_input_kind("move"), Some(2));
    assert_eq!(remote_window_parse_input_kind("pointer_move"), Some(2));
    assert_eq!(remote_window_parse_input_kind("3"), Some(3));
    assert_eq!(remote_window_parse_input_kind("button"), Some(3));
    assert_eq!(remote_window_parse_input_kind("pointer_button"), Some(3));
    assert_eq!(remote_window_parse_input_kind("4"), Some(4));
    assert_eq!(remote_window_parse_input_kind("key"), Some(4));
    assert_eq!(remote_window_parse_input_kind("key_event"), Some(4));
    assert_eq!(remote_window_parse_input_kind("1"), None);
    assert_eq!(remote_window_parse_input_kind("close"), None);

    // 4x4 frame: corner=(0,0) at offset 0; center=(2,2) at pixel 2*4+2=10 -> byte 40.
    let mut frame = vec![0u8; 4 * 4 * 4];
    frame[0..4].copy_from_slice(&[10, 20, 30, 255]);
    frame[40..44].copy_from_slice(&[99, 88, 77, 255]);
    assert_eq!(
        remote_window_sample_corner_center(&frame, 4, 4),
        ([10, 20, 30, 255], [99, 88, 77, 255])
    );
    assert_eq!(
        remote_window_sample_corner_center(&[], 4, 4),
        ([0; 4], [0; 4])
    );
    assert_eq!(
        remote_window_sample_corner_center(&frame, u32::MAX, u32::MAX),
        ([10, 20, 30, 255], [0; 4])
    );

    assert!(remote_window_has_complete_frame(4, 4, 64));
    assert!(remote_window_has_complete_frame(4, 4, 128));
    assert!(!remote_window_has_complete_frame(4, 4, 63));
    assert!(!remote_window_has_complete_frame(0, 4, 64));
    assert!(!remote_window_has_complete_frame(4, 0, 64));
    assert!(!remote_window_has_complete_frame(
        u32::MAX,
        u32::MAX,
        usize::MAX
    ));

    let mut msg = String::with_capacity(96);
    write_remote_unsupported_fmt_err_into(&mut msg, 99);
    assert_eq!(msg, "unsupported remote pixel format 99");
    write_remote_dims_err_into(&mut msg, 9999, 12000);
    assert_eq!(msg, "remote frame dimensions out of range (9999x12000)");
    write_remote_len_mismatch_err_into(&mut msg, 1024, 4096);
    assert_eq!(
        msg,
        "remote frame length mismatch (got 1024, expected 4096)"
    );
}

// ============================================================================
// Domain 10: cow_snapshot_pool.rs parity (JSON alphabetical order + all 14 errors)
// ============================================================================

fn legacy_cow_report_json_string(r: CowPoolSelftestReport) -> String {
    format!(
        "{{\"blocked_invalid_probes\":{},\"capacity_frames\":{},\"clean_base_evictions\":{},\"conservation_verified\":{},\"cow_copies\":{},\"cow_splits\":{},\"leaked_frames\":{},\"linux_forks_tested\":{},\"nvme_demand_loads\":{},\"peak_dedup_ratio_x100\":{},\"peak_dedup_savings_bps\":{},\"windows_forks_tested\":{}}}",
        r.blocked_invalid_probes,
        r.capacity_frames,
        r.clean_base_evictions,
        r.conservation_verified,
        r.cow_copies,
        r.cow_splits,
        r.leaked_frames,
        r.linux_forks_tested,
        r.nvme_demand_loads,
        r.peak_dedup_ratio_x100,
        r.peak_dedup_savings_bps,
        r.windows_forks_tested,
    )
}

fn legacy_cow_status_json(runs: u64, last: Option<CowPoolSelftestReport>) -> String {
    let last_s = match last {
        Some(r) => legacy_cow_report_json_string(r),
        None => String::from("null"),
    };
    format!(
        "{{\"bounds\":{{\"max_container_forks\":{},\"max_hot_working_set\":{},\"max_pool_capacity_frames\":{},\"max_snapshot_bases\":{},\"page_size_2m\":{},\"page_size_4k\":{}}},\"ok\":true,\"selftest\":{{\"last\":{},\"runs\":{}}},\"version\":{}}}\n",
        MAX_CONTAINER_FORKS,
        MAX_HOT_WORKING_SET,
        MAX_POOL_CAPACITY_FRAMES,
        MAX_SNAPSHOT_BASES,
        PAGE_SIZE_2M,
        PAGE_SIZE_4K,
        last_s,
        runs,
        COW_POOL_VERSION,
    )
}

fn legacy_cow_selftest_json(runs: u64, r: CowPoolSelftestReport) -> String {
    let rep = legacy_cow_report_json_string(r);
    format!(
        "{{\"ok\":true,\"report\":{},\"selftest_runs\":{},\"version\":{}}}\n",
        rep, runs, COW_POOL_VERSION
    )
}

#[test]
fn cow_snapshot_pool_parity_json_and_all_14_errors() {
    let report = cow_run_selftest().expect("cow pool selftest must pass");
    assert!(report.conservation_verified);
    assert_eq!(report.leaked_frames, 0);

    let mut out = String::with_capacity(640);
    write_cow_pool_status_json_into(&mut out, 0, None);
    assert_eq!(out, legacy_cow_status_json(0, None));

    write_cow_pool_status_json_into(&mut out, 3, Some(report));
    assert_eq!(out, legacy_cow_status_json(3, Some(report)));

    write_cow_pool_selftest_json_into(&mut out, 4, report);
    assert_eq!(out, legacy_cow_selftest_json(4, report));

    write_cow_pool_conservation_err_into(&mut out, 7);
    assert_eq!(
        out,
        "cow snapshot pool selftest failed conservation: leaked_frames=7"
    );

    let all_errors = [
        CowPoolError::InvalidCapacity,
        CowPoolError::InvalidDescriptor("empty name"),
        CowPoolError::DuplicateBase(SnapshotBaseId(3)),
        CowPoolError::BaseLimitExceeded,
        CowPoolError::BaseNotFound(SnapshotBaseId(9)),
        CowPoolError::BaseStillReferenced {
            base_id: SnapshotBaseId(2),
            active_forks: 5,
        },
        CowPoolError::ForkLimitExceeded,
        CowPoolError::ForkNotFound(ContainerForkId(11)),
        CowPoolError::GfnOutOfRange {
            gfn: Gfn(4096),
            total_gfns: 1024,
        },
        CowPoolError::PoolExhausted {
            needed: 8,
            free: 0,
            evictable: 2,
        },
        CowPoolError::BackingStoreError(String::from("NVMe timeout")),
        CowPoolError::PageSliceOutOfBounds {
            offset: 4000,
            len: 256,
        },
        CowPoolError::AccessModeDenied {
            gfn: Gfn(77),
            mode: AccessMode::Read,
        },
        CowPoolError::AccessModeDenied {
            gfn: Gfn(78),
            mode: AccessMode::Write,
        },
        CowPoolError::ConservationViolation(String::from("refcount mismatch")),
    ];
    for err in &all_errors {
        write_cow_pool_error_into(&mut out, err);
        assert_eq!(out, format!("{err}"), "CowPoolError mismatch for {err:?}");
    }
}

// ============================================================================
// Adversarial fail-closed probe suite (750 probes, 0 panics)
// ============================================================================

#[test]
fn adversarial_750_fail_closed_probes() {
    let mut seed = 0x5EED_2720_CAFE_BABEu64;
    let mut str_buf = String::with_capacity(256);
    let mut sync_buf = AdbSyncStatusBuf::new();
    let mut disp_resp = [0u8; 24 + 16 * 24];
    let mut out_left = Vec::with_capacity(16);
    let mut completed = 0usize;

    for i in 0..750usize {
        let r0 = next_xorshift(&mut seed);
        let r1 = next_xorshift(&mut seed);
        let r2 = next_xorshift(&mut seed);

        // 1. Arbitrary random bytes through ADB UTF-8/banner & sync status buffer.
        let raw = r0.to_le_bytes();
        write_adb_banner_lossy_into(&raw, &mut str_buf);
        assert!(!str_buf.starts_with('\0') && !str_buf.ends_with('\0'));
        sync_buf.clear();
        sync_buf.extend_from_slice(&raw[..(i % 8)]);
        assert_eq!(sync_buf.len(), i % 8);
        let _ = adb_next_stream_id(r0 as u32);
        let _ = adb_sync_chunk_cap(r1 as u32, SYNC_DATA_MAX);
        let _ = adb_rsa_pub_exponent_le(&raw[..(i % 9)]);
        let _ = remaining_timeout_ms(r0, r1, (r2 & 0xFF).max(1));

        // 2. NaN / Inf / subnormal UI scroll checks.
        let f_a = f32::from_bits(r0 as u32);
        let f_b = f32::from_bits(r1 as u32);
        if !f_a.is_finite() {
            assert!(!ui_scroll_moved(f_a));
            assert!(!ui_chat_pinned_to_bottom(f_a, f_b));
            assert!(!ui_scroll_needs_advance(f_a, f_b));
        }

        // 3. Adversarial inline tool-call tag permutations.
        let tag_samples = [
            "<tool_call><tool_call></tool_call>",
            "</tool_call><tool_call>",
            "<tool_call></tool_call></tool_call>",
            "<tool_call>unclosed",
            "plain<tool_call>ok</tool_call>tail",
        ];
        let mut vis_len = 0usize;
        let mut tc_len = 0usize;
        let _ = scan_inline_tool_calls(
            tag_samples[i % tag_samples.len()],
            |v| vis_len += v.len(),
            |c| tc_len += c.len(),
        );
        assert!(vis_len + tc_len <= tag_samples[i % tag_samples.len()].len());

        // 4. Snapshot math edge cases (zero align, non-pow2, huge values).
        let align = if i % 5 == 0 {
            0
        } else if i % 5 == 1 {
            3
        } else {
            1u64 << (r0 % 24)
        };
        let aligned = align_down_snapshot_store_cap(r1, align, r2 % (128 << 20));
        if align == 0 || !align.is_power_of_two() {
            assert_eq!(aligned, None);
        }
        let _ = snapshot_load_percent_step5(i % 3, r0, r1 % 1024);
        let _ = snapshot_prefetch_room_bytes(r0, r1);
        out_left.clear();
        collect_removed_snapshot_offsets(&[r0, r1], &[r1, r2], &mut out_left);

        // 5. VirtIO-GPU & Remote Window overflow dimensions & truncated buffers.
        let w = if i % 7 == 0 {
            u32::MAX
        } else {
            (r0 & 0xFFFF) as u32
        };
        let h = if i % 7 == 0 {
            u32::MAX
        } else {
            (r1 & 0xFFFF) as u32
        };
        let _ = virtio_gpu_backing_size(w, h);
        let _ = remote_window_has_complete_frame(w, h, (r2 & 0xFFFF) as usize);
        let (c, ctr) = remote_window_sample_corner_center(&raw, w, h);
        assert!(c.len() == 4 && ctr.len() == 4);
        disp_resp[24 + (i % 16) * 24..24 + (i % 16) * 24 + 8].copy_from_slice(&raw);
        let _ = virtio_gpu_parse_display_info(&disp_resp);

        // 6. BDF pack/unpack & PCI helpers.
        let packed = virtio_gpu_pack_bdf(r0 as u8, (r1 & 0x1F) as u8, (r2 & 0x7) as u8);
        assert_eq!(
            virtio_gpu_unpack_bdf(packed),
            Some((r0 as u8, (r1 & 0x1F) as u8, (r2 & 0x7) as u8))
        );
        let _ = gpu_hal_pci_vendor_device(r0 as u32);
        let _ = gpu_hal_pci_is_display_class(r1 as u32);
        let _ = gpu_hal_pci_max_functions(r2 as u32);

        completed += 1;
    }
    assert_eq!(completed, 750);
}

// ============================================================================
// Steady-state (0, 0, 0) allocation canary across 12,000 multi-domain cycles
// ============================================================================

#[test]
fn steady_state_zero_alloc_canary_12000_cycles() {
    let report = cow_run_selftest().expect("cow selftest");
    let mut str_buf = String::with_capacity(1024);
    let mut sync_buf = AdbSyncStatusBuf::new();
    let mut out_left = Vec::with_capacity(8);
    let mut disp_resp = [0u8; 24 + 16 * 24];
    disp_resp[24 + 8..24 + 12].copy_from_slice(&1920u32.to_le_bytes());
    disp_resp[24 + 12..24 + 16].copy_from_slice(&1080u32.to_le_bytes());
    disp_resp[24 + 16..24 + 20].copy_from_slice(&1u32.to_le_bytes());
    let frame = [42u8; 64];
    let banners: &[&[u8]] = &[
        b"\x00device::ro.product.model=Quest 3\x00",
        b"device::features=shell_v2,cmd\x00\x00",
        b"bad\xFFutf8\x00",
    ];
    let tool_texts = [
        "No tool call here, normal assistant response.",
        "Call: <tool_call>{\"name\":\"ls\",\"arguments\":{}}</tool_call> done.",
    ];
    let hal_err = HalError::InvalidConstantBufferSize {
        bank: 0,
        bytes: 32,
        max_bytes: 65536,
    };
    let cow_err = CowPoolError::GfnOutOfRange {
        gfn: Gfn(4096),
        total_gfns: 1024,
    };

    let (checksum, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0xCBF2_9CE4_8422_2325u64;
        for i in 0..12_000usize {
            // Domain 1: ADB
            sync_buf.clear();
            sync_buf.extend_from_slice(b"OKAY\x00\x00\x00\x00");
            acc = fnv_step(acc, sync_buf.as_slice());
            write_adb_banner_lossy_into(banners[i % banners.len()], &mut str_buf);
            acc = fnv_step(acc, str_buf.as_bytes());

            // Domain 2: UI
            let sub = ui_cranvr_subtitle((i & 1) == 0);
            acc = fnv_step(acc, sub.as_bytes());
            acc ^= u64::from(ui_scroll_moved(1.5));

            // Domain 3: OpenAI
            let mut tc_count = 0usize;
            let mut vis_acc = acc;
            let mut tc_acc = acc.rotate_left(11);
            scan_inline_tool_calls(
                tool_texts[i & 1],
                |v| vis_acc = fnv_step(vis_acc, v.as_bytes()),
                |c| {
                    tc_count += 1;
                    tc_acc = fnv_step(tc_acc, c.as_bytes());
                },
            );
            acc = vis_acc ^ tc_acc ^ (tc_count as u64);

            // Domain 4: file_ops
            write_file_ops_vol_path_into(&mut str_buf, "vol0", "/home/notes.txt");
            acc = fnv_step(acc, str_buf.as_bytes());
            write_file_ops_unknown_change_err_into(&mut str_buf, i as u64);
            acc = fnv_step(acc, str_buf.as_bytes());

            // Domain 5: vm_snapshot_store
            if let Some(m) = find_snapshot_expected_mismatch(
                SnapshotGuestShape {
                    image_size: 100,
                    home_write_seq: 1,
                    mem_mib: 4096,
                    vcpus: 4,
                },
                SnapshotGuestShape {
                    image_size: 100,
                    home_write_seq: 2,
                    mem_mib: 4096,
                    vcpus: 4,
                },
            ) {
                write_snapshot_field_mismatch_into(&mut str_buf, m);
                acc = fnv_step(acc, str_buf.as_bytes());
            }
            out_left.clear();
            collect_removed_snapshot_offsets(&[1, 2, 3], &[2], &mut out_left);
            acc ^= out_left.len() as u64;

            // Domain 6: virtio_gpu
            let create = virtio_gpu_encode_resource_create_2d(1, 1920, 1080, true);
            let flush = virtio_gpu_encode_resource_flush(1, 1920, 1080);
            let (dw, dh) = virtio_gpu_parse_display_info(&disp_resp);
            acc = fnv_step(acc, &create);
            acc = fnv_step(acc, &flush);
            acc ^= u64::from(dw ^ dh);
            write_virtio_gpu_reserved_bdf_err_into(&mut str_buf, 0, 2, 0);
            acc = fnv_step(acc, str_buf.as_bytes());

            // Domain 7: tools_look
            write_tools_indexing_status_into(&mut str_buf, "/vol0");
            acc = fnv_step(acc, str_buf.as_bytes());
            write_tools_found_archives_into(&mut str_buf, i & 7);
            acc = fnv_step(acc, str_buf.as_bytes());

            // Domain 8: gpu_hal
            write_gpu_hal_error_into(&mut str_buf, hal_err);
            acc = fnv_step(acc, str_buf.as_bytes());

            // Domain 9: remote_window
            let (c, ctr) = remote_window_sample_corner_center(&frame, 4, 4);
            acc = fnv_step(acc, &c);
            acc = fnv_step(acc, &ctr);
            write_remote_len_mismatch_err_into(&mut str_buf, 64, 128);
            acc = fnv_step(acc, str_buf.as_bytes());

            // Domain 10: cow_snapshot_pool
            write_cow_pool_status_json_into(&mut str_buf, i as u64, Some(report));
            acc = fnv_step(acc, str_buf.as_bytes());
            write_cow_pool_selftest_json_into(&mut str_buf, i as u64, report);
            acc = fnv_step(acc, str_buf.as_bytes());
            write_cow_pool_error_into(&mut str_buf, &cow_err);
            acc = fnv_step(acc, str_buf.as_bytes());
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "expected zero steady-state allocations across 12,000 cycles"
    );
}

// ============================================================================
// 5 Paired ABAB Benchmarks (A-B-A-B alternating, runtime black_box inputs)
// ============================================================================

struct BenchRow {
    name: &'static str,
    iters: usize,
    legacy_us: f64,
    fast_us: f64,
    legacy_allocs: usize,
    legacy_bytes: usize,
    fast_allocs: usize,
    fast_bytes: usize,
}

fn run_abab(
    name: &'static str,
    iters: usize,
    mut legacy: impl FnMut(usize) -> u64,
    mut fast: impl FnMut(usize) -> u64,
) -> BenchRow {
    // Warm up caches on both paths.
    let w_leg = black_box(legacy(64));
    let w_fast = black_box(fast(64));
    assert_eq!(w_leg, w_fast, "warmup checksum mismatch for {name}");
    assert_ne!(w_leg, 0, "warmup checksum must be non-zero for {name}");

    // Measure single-pass allocations before timing.
    let (m_leg, leg_a, leg_r, leg_b) = measure_allocs(|| legacy(iters));
    let (m_fast, fast_a, fast_r, fast_b) = measure_allocs(|| fast(iters));
    assert_eq!(m_leg, m_fast, "alloc-pass checksum mismatch for {name}");
    assert_eq!(
        (fast_a, fast_r, fast_b),
        (0, 0, 0),
        "fast path allocated in {name}: allocs={fast_a} reallocs={fast_r} bytes={fast_b}"
    );

    // Alternating A-B-A-B timing legs.
    let mut leg_ns = 0u128;
    let mut fast_ns = 0u128;
    for round in 0..2 {
        let t0 = Instant::now();
        let s_leg = black_box(legacy(iters));
        leg_ns += t0.elapsed().as_nanos();

        let t1 = Instant::now();
        let s_fast = black_box(fast(iters));
        fast_ns += t1.elapsed().as_nanos();

        assert_eq!(s_leg, s_fast, "round {round} checksum mismatch for {name}");
    }

    BenchRow {
        name,
        iters,
        legacy_us: (leg_ns as f64) / 2_000.0,
        fast_us: (fast_ns as f64) / 2_000.0,
        legacy_allocs: leg_a + leg_r,
        legacy_bytes: leg_b,
        fast_allocs: fast_a + fast_r,
        fast_bytes: fast_b,
    }
}

#[test]
fn paired_abab_release_benchmarks() {
    let report = cow_run_selftest().expect("cow selftest");
    let iters = if cfg!(debug_assertions) {
        1_000
    } else {
        20_000
    };

    // 1. cow_pool_status_selftest_json
    let reports_in = black_box([None, Some(report), Some(report), None]);
    let mut cow_buf = String::with_capacity(640);
    let r1 = run_abab(
        "cow_pool_status_selftest_json",
        iters,
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let s1 = legacy_cow_status_json(i as u64, reports_in[i & 3]);
                let s2 = legacy_cow_selftest_json(i as u64, report);
                acc = fnv_step(acc, s1.as_bytes());
                acc = fnv_step(acc, s2.as_bytes());
            }
            acc
        },
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                write_cow_pool_status_json_into(&mut cow_buf, i as u64, reports_in[i & 3]);
                acc = fnv_step(acc, cow_buf.as_bytes());
                write_cow_pool_selftest_json_into(&mut cow_buf, i as u64, report);
                acc = fnv_step(acc, cow_buf.as_bytes());
            }
            acc
        },
    );

    // 2. adb_sync_status_banner_utf8
    let raw_banners: [&[u8]; 4] = black_box([
        b"\x00device::ro.product.model=Quest 3;features=shell_v2,cmd\x00",
        b"device::ro.product.name=eureka;ro.product.device=eureka\x00\x00",
        b"\x00\x00device::ro.build.type=user;bad\xFFseq\x00",
        b"device::features=stat_v2,ls_v2,sendrecv_v2\x00",
    ]);
    let sync_replies: [&[u8]; 2] =
        black_box([b"OKAY\x00\x00\x00\x00", b"FAIL\x04\x00\x00\x00perm"]);
    let mut adb_banner_buf = String::with_capacity(128);
    let mut adb_sync_buf = AdbSyncStatusBuf::new();
    let r2 = run_abab(
        "adb_sync_status_banner_utf8",
        iters,
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let mut status = Vec::with_capacity(64);
                status.extend_from_slice(sync_replies[i & 1]);
                let banner: String = String::from_utf8_lossy(raw_banners[i & 3])
                    .trim_matches('\0')
                    .into();
                acc = fnv_step(acc, &status);
                acc = fnv_step(acc, banner.as_bytes());
            }
            acc
        },
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                adb_sync_buf.clear();
                adb_sync_buf.extend_from_slice(sync_replies[i & 1]);
                write_adb_banner_lossy_into(raw_banners[i & 3], &mut adb_banner_buf);
                acc = fnv_step(acc, adb_sync_buf.as_slice());
                acc = fnv_step(acc, adb_banner_buf.as_bytes());
            }
            acc
        },
    );

    // 3. openai_tool_scan_and_sse_stream
    let prompts: [&str; 4] = black_box([
        "Here is the answer: CranOS runs natively on bare metal with zero Linux overhead.",
        "Checking <tool_call><function=search><parameter=q>nvme</parameter></function></tool_call> done.",
        "Step 1 <tool_call>{\"name\":\"ls\",\"arguments\":{\"path\":\"/vol0\"}}</tool_call> ok.",
        "Streaming token chunk without any tool calls at all for fast path.",
    ]);
    let req_id = black_box("chatcmpl-9876543210");
    let model = black_box("Qwen4-35B-A3B-Q2_K");
    let mut vis_buf = String::with_capacity(256);
    let mut sse_buf = String::with_capacity(512);
    let r3 = run_abab(
        "openai_tool_scan_and_sse_stream",
        iters,
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let text = prompts[i & 3];
                let (vis, calls) = legacy_extract_inline_parts(text);
                let mut chunk = String::new();
                write_sse_content_chunk_into(&mut chunk, req_id, 1_765_432_100, model, &vis);
                acc = fnv_step(acc, chunk.as_bytes());
                for c in &calls {
                    acc = fnv_step(acc, c.as_bytes());
                }
            }
            acc
        },
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let text = prompts[i & 3];
                vis_buf.clear();
                let mut tc_slices = [""; 4];
                let mut tc_n = 0usize;
                scan_inline_tool_calls(
                    text,
                    |v| vis_buf.push_str(v),
                    |c| {
                        if tc_n < tc_slices.len() {
                            tc_slices[tc_n] = c;
                            tc_n += 1;
                        }
                    },
                );
                sse_buf.clear();
                write_sse_content_chunk_into(&mut sse_buf, req_id, 1_765_432_100, model, &vis_buf);
                acc = fnv_step(acc, sse_buf.as_bytes());
                for c in &tc_slices[..tc_n] {
                    acc = fnv_step(acc, c.as_bytes());
                }
            }
            acc
        },
    );

    // 4. virtio_gpu_2d_cmds_and_display_info
    let mut disp_resp = [0u8; 24 + 16 * 24];
    disp_resp[24 + 8..24 + 12].copy_from_slice(&1920u32.to_le_bytes());
    disp_resp[24 + 12..24 + 16].copy_from_slice(&1080u32.to_le_bytes());
    disp_resp[24 + 16..24 + 20].copy_from_slice(&1u32.to_le_bytes());
    let disp_resp = black_box(disp_resp);
    let dims: [(u32, u32, bool); 4] = black_box([
        (1920, 1080, true),
        (2560, 1440, false),
        (1280, 720, true),
        (64, 64, false),
    ]);
    let mut gpu_err_buf = String::with_capacity(96);
    let r4 = run_abab(
        "virtio_gpu_2d_cmds_and_display_info",
        iters,
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let (w, h, bgra) = dims[i & 3];
                let res_id = (i as u32).wrapping_add(1);
                let mut create = vec![0u8; 40];
                create[0..4].copy_from_slice(&0x0101u32.to_le_bytes());
                create[24..28].copy_from_slice(&res_id.to_le_bytes());
                create[28..32].copy_from_slice(&(if bgra { 1u32 } else { 67u32 }).to_le_bytes());
                create[32..36].copy_from_slice(&w.to_le_bytes());
                create[36..40].copy_from_slice(&h.to_le_bytes());
                let mut flush = vec![0u8; 48];
                flush[0..4].copy_from_slice(&0x0104u32.to_le_bytes());
                flush[32..36].copy_from_slice(&w.to_le_bytes());
                flush[36..40].copy_from_slice(&h.to_le_bytes());
                flush[40..44].copy_from_slice(&res_id.to_le_bytes());
                let (dw, dh) = virtio_gpu_parse_display_info(&disp_resp);
                let err = format!(
                    "virtio-gpu-pci {:02x}:{:02x}.{} is reserved or quarantined by Ring-3 driver",
                    (i & 0xFF) as u8,
                    (i & 0x1F) as u8,
                    (i & 7) as u8
                );
                acc = fnv_step(acc, &create);
                acc = fnv_step(acc, &flush);
                acc = fnv_step(acc, &dw.to_le_bytes());
                acc = fnv_step(acc, &dh.to_le_bytes());
                acc = fnv_step(acc, err.as_bytes());
            }
            acc
        },
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let (w, h, bgra) = dims[i & 3];
                let res_id = (i as u32).wrapping_add(1);
                let create = virtio_gpu_encode_resource_create_2d(res_id, w, h, bgra);
                let flush = virtio_gpu_encode_resource_flush(res_id, w, h);
                let (dw, dh) = virtio_gpu_parse_display_info(&disp_resp);
                write_virtio_gpu_reserved_bdf_err_into(
                    &mut gpu_err_buf,
                    (i & 0xFF) as u8,
                    (i & 0x1F) as u8,
                    (i & 7) as u8,
                );
                acc = fnv_step(acc, &create);
                acc = fnv_step(acc, &flush);
                acc = fnv_step(acc, &dw.to_le_bytes());
                acc = fnv_step(acc, &dh.to_le_bytes());
                acc = fnv_step(acc, gpu_err_buf.as_bytes());
            }
            acc
        },
    );

    // 5. snap_fileops_tools_hal_remote_fmt
    let hal_errs = black_box([
        HalError::BinarySmMismatch {
            device_sm: 75,
            binary_sm: 89,
        },
        HalError::InvalidConstantBufferSize {
            bank: 0,
            bytes: 32,
            max_bytes: 65536,
        },
        HalError::UnalignedAddress {
            field: "prog_va",
            addr: 0x1004,
            align: 256,
        },
        HalError::PushbufOverflow {
            needed_dwords: 12,
            remaining_dwords: 4,
        },
    ]);
    let cow_errs = [
        CowPoolError::GfnOutOfRange {
            gfn: Gfn(4096),
            total_gfns: 1024,
        },
        CowPoolError::PoolExhausted {
            needed: 8,
            free: 0,
            evictable: 2,
        },
        CowPoolError::PageSliceOutOfBounds {
            offset: 4000,
            len: 256,
        },
        CowPoolError::AccessModeDenied {
            gfn: Gfn(77),
            mode: AccessMode::Write,
        },
    ];
    let paths: [(&str, &str); 4] = black_box([
        ("vol0", "/home/notes.md"),
        ("vol1", "/cranos/snapshots.img"),
        ("usb0", "/docs/spec.pdf"),
        ("vol0", "/models/qwen4.gguf"),
    ]);
    let mut fmt_buf = String::with_capacity(160);
    let r5 = run_abab(
        "snap_fileops_tools_hal_remote_fmt",
        iters,
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let (vol, path) = paths[i & 3];
                let s_path = format!("/{vol}{path}");
                let s_chg = format!("CranOS does not know the change {}", i as u64);
                let s_snap = format!("home_write_seq {} != {}", i as u64, (i as u64) + 1);
                let s_idx = format!("Indexing {path}...");
                let s_hal = format!("{}", hal_errs[i & 3]);
                let s_rem = format!(
                    "remote frame length mismatch (got {}, expected {})",
                    1024 + (i & 63),
                    4096
                );
                let s_cow = format!("{}", cow_errs[i & 3]);
                acc = fnv_step(acc, s_path.as_bytes());
                acc = fnv_step(acc, s_chg.as_bytes());
                acc = fnv_step(acc, s_snap.as_bytes());
                acc = fnv_step(acc, s_idx.as_bytes());
                acc = fnv_step(acc, s_hal.as_bytes());
                acc = fnv_step(acc, s_rem.as_bytes());
                acc = fnv_step(acc, s_cow.as_bytes());
            }
            acc
        },
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let (vol, path) = paths[i & 3];
                write_file_ops_vol_path_into(&mut fmt_buf, vol, path);
                acc = fnv_step(acc, fmt_buf.as_bytes());
                write_file_ops_unknown_change_err_into(&mut fmt_buf, i as u64);
                acc = fnv_step(acc, fmt_buf.as_bytes());
                if let Some(m) = find_snapshot_expected_mismatch(
                    SnapshotGuestShape {
                        image_size: 100,
                        home_write_seq: i as u64,
                        mem_mib: 4096,
                        vcpus: 4,
                    },
                    SnapshotGuestShape {
                        image_size: 100,
                        home_write_seq: (i as u64) + 1,
                        mem_mib: 4096,
                        vcpus: 4,
                    },
                ) {
                    write_snapshot_field_mismatch_into(&mut fmt_buf, m);
                    acc = fnv_step(acc, fmt_buf.as_bytes());
                }
                write_tools_indexing_status_into(&mut fmt_buf, path);
                acc = fnv_step(acc, fmt_buf.as_bytes());
                write_gpu_hal_error_into(&mut fmt_buf, hal_errs[i & 3]);
                acc = fnv_step(acc, fmt_buf.as_bytes());
                write_remote_len_mismatch_err_into(&mut fmt_buf, 1024 + (i & 63), 4096);
                acc = fnv_step(acc, fmt_buf.as_bytes());
                write_cow_pool_error_into(&mut fmt_buf, &cow_errs[i & 3]);
                acc = fnv_step(acc, fmt_buf.as_bytes());
            }
            acc
        },
    );

    let rows = [r1, r2, r3, r4, r5];
    eprintln!(
        "\n{:<36} | {:>7} | {:>10} | {:>10} | {:>7} | {:>14} | {:>10}",
        "Benchmark", "Iters", "Legacy us", "Fast us", "Speedup", "Legacy Allocs", "Fast Allocs"
    );
    eprintln!("{}", "-".repeat(110));
    let mut total_leg_allocs = 0usize;
    let mut total_leg_bytes = 0usize;
    for r in &rows {
        total_leg_allocs += r.legacy_allocs;
        total_leg_bytes += r.legacy_bytes;
        let speedup = if r.fast_us > 0.0 {
            r.legacy_us / r.fast_us
        } else {
            0.0
        };
        eprintln!(
            "{:<36} | {:>7} | {:>10.1} | {:>10.1} | {:>6.2}x | {:>7} ({:>5.1}MB) | {:>4} ({}B)",
            r.name,
            r.iters,
            r.legacy_us,
            r.fast_us,
            speedup,
            r.legacy_allocs,
            (r.legacy_bytes as f64) / (1024.0 * 1024.0),
            r.fast_allocs,
            r.fast_bytes,
        );
        assert!(r.legacy_allocs > 0, "{} legacy must allocate", r.name);
        assert_eq!(r.fast_allocs, 0);
        assert_eq!(r.fast_bytes, 0);
    }
    eprintln!(
        "TOTAL eliminated: {} allocs / {:.2} MB -> 0 allocs / 0 B",
        total_leg_allocs,
        (total_leg_bytes as f64) / (1024.0 * 1024.0)
    );
}
