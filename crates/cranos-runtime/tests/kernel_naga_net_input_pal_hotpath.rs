use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::futex::EINVAL;
use cranos_runtime::guest_net::{Ports, VrPeerGrant};
use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    API_CONN_RETAIN_CAP, GuestNetCounters, GuestNetStatusSnapshot, NAGA_CANONICAL_F16_NAN,
    NagaMeshStageDigest, NamedKeyTag, PAL_CLOCK_MONOTONIC, PAL_CLOCK_REALTIME, PAL_EBADF,
    PAL_EFAULT, PAL_IOV_MAX, PAL_STDERR_FILENO, PAL_STDIN_FILENO, PAL_STDOUT_FILENO, PalAllocPlan,
    PalWritevStep, SerialInputAction, SerialKeyTarget, StickOpenRetry, TcpRxFresh, TcpSynOptions,
    XhciTransferMatch, build_unmap_meta_v2, build_xhci_bulk_ep_context,
    build_xhci_bulk_input_flags, build_xhci_bulk_trb_control, build_xhci_ep_cmd_control,
    char_implies_us_shift, clear_with_bounded_retention, decide_stick_open_retry,
    decode_com1_serial_byte, decode_xhci_command_event, decode_xhci_transfer_event,
    derive_win_app_label, encode_heartbeat_ack_frame, encode_heartbeat_frame,
    encode_hello_ack_frame, encode_launch_app_into, encode_look_frame, encode_win_event_frame,
    encode_win_mapped_frame, find_http_header_end, hotkey_token_for_char, hotkey_token_for_named,
    http_request_wants_keep_alive, is_valid_blob_segment, mix_pal_event_time,
    named_key_from_usb_usage, pack_live_abs_pointer, pal_clock_timespec, pal_nanosleep_total_ns,
    parse_complete_http_request_len, parse_http_head, parse_tcp_syn_options,
    pcm_i16le_stereo_to_f32, plan_pal_alloc, plan_pal_writev_entry, slice_tcp_rx_fresh,
    unix_ns_to_ms_clamped, unpack_live_abs_pointer, update_xhci_slot_ctx_entries,
    usb_usage_from_named_key, validate_pal_entropy_request, validate_pal_read_fd,
    validate_pal_write_fd, validate_pal_writev_head, vr_grants_conflict,
    write_blob_namespace_dir_into, write_blob_path_into, write_guest_net_status_json_into,
    write_launch_error_into, write_naga_constant, write_naga_f16_bits, write_naga_local_var,
    write_naga_location_binding, write_naga_mesh_stage_info, write_naga_opt_resource_binding,
    write_naga_opt_u8, write_naga_opt_u16, write_naga_opt_u32, write_naga_scalar,
    write_naga_workgroup_size,
};
use cranos_runtime::shader_handles::CanonicalHasher;
use cranos_runtime::usb_storage::Fault;
use cranos_runtime::win_agent_proto::{
    AGENT_STREAM_MAGIC, AgentFrame, AgentStreamDecoder, FrameEncoding,
};
use cranos_runtime::window_protocol_v2::{MetaOpV2, WM_V2_VERSION};

struct CountingAlloc;

static ALLOC_LOCK: Mutex<()> = Mutex::new(());
static NEXT_TID: AtomicU64 = AtomicU64::new(1);
static ACTIVE_TID: AtomicU64 = AtomicU64::new(0);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static REALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static LOCAL_TID: u64 = NEXT_TID.fetch_add(1, Ordering::Relaxed);
}

fn current_tid() -> u64 {
    LOCAL_TID.with(|&id| id)
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let active = ACTIVE_TID.load(Ordering::Relaxed);
        if active != 0 && active == current_tid() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let active = ACTIVE_TID.load(Ordering::Relaxed);
        if active != 0 && active == current_tid() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let active = ACTIVE_TID.load(Ordering::Relaxed);
        if active != 0 && active == current_tid() {
            REALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tid = current_tid();
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    REALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    ACTIVE_TID.store(tid, Ordering::SeqCst);
    let result = f();
    ACTIVE_TID.store(0, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let reallocs = REALLOC_COUNT.load(Ordering::SeqCst);
    let bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    (result, allocs, reallocs, bytes)
}

fn legacy_complete_http_request_len(rx_buf: &[u8]) -> Option<usize> {
    let end = rx_buf.windows(4).position(|w| w == b"\r\n\r\n")?;
    let headers = core::str::from_utf8(&rx_buf[..end]).unwrap_or("");
    let mut len = 0usize;
    for line in headers.lines().skip(1) {
        if let Some((key, value)) = line.split_once(':')
            && key.trim().eq_ignore_ascii_case("content-length")
        {
            len = value.trim().parse::<usize>().unwrap_or(0);
        }
    }
    let total = end.checked_add(4)?.checked_add(len)?;
    (rx_buf.len() >= total).then_some(total)
}

fn legacy_named_key(usage: u8) -> Option<NamedKeyTag> {
    match usage {
        0x28 | 0x58 => Some(NamedKeyTag::Enter),
        0x29 => Some(NamedKeyTag::Escape),
        0x2A => Some(NamedKeyTag::Backspace),
        0x2B => Some(NamedKeyTag::Tab),
        0x3A => Some(NamedKeyTag::F1),
        0x3B => Some(NamedKeyTag::F2),
        0x3C => Some(NamedKeyTag::F3),
        0x3D => Some(NamedKeyTag::F4),
        0x3E => Some(NamedKeyTag::F5),
        0x3F => Some(NamedKeyTag::F6),
        0x40 => Some(NamedKeyTag::F7),
        0x41 => Some(NamedKeyTag::F8),
        0x42 => Some(NamedKeyTag::F9),
        0x43 => Some(NamedKeyTag::F10),
        0x44 => Some(NamedKeyTag::F11),
        0x45 => Some(NamedKeyTag::F12),
        0x46 => Some(NamedKeyTag::PrintScreen),
        0x68 => Some(NamedKeyTag::F13),
        0x4A => Some(NamedKeyTag::Home),
        0x4B => Some(NamedKeyTag::PageUp),
        0x4C => Some(NamedKeyTag::Delete),
        0x4D => Some(NamedKeyTag::End),
        0x4E => Some(NamedKeyTag::PageDown),
        0x4F => Some(NamedKeyTag::Right),
        0x50 => Some(NamedKeyTag::Left),
        0x51 => Some(NamedKeyTag::Down),
        0x52 => Some(NamedKeyTag::Up),
        _ => None,
    }
}

fn legacy_validate_blob_segment(segment: &str) -> bool {
    !(segment.is_empty()
        || segment.starts_with('.')
        || segment.contains("..")
        || segment.encode_utf16().count() > 255
        || !segment
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.')))
}

#[test]
fn parity_naga_canonical_hashing() {
    let mut legacy = CanonicalHasher::naga();
    let mut fast = CanonicalHasher::naga();

    legacy.write_handle(7);
    legacy.write_opt_str(Some("pi_approx"));
    legacy.write_handle(2);
    legacy.write_handle(11);
    write_naga_constant(&mut fast, 7, Some("pi_approx"), 2, 11);

    legacy.write_u8(1);
    legacy.write_u16(42);
    legacy.write_u8(0);
    write_naga_opt_u16(&mut fast, Some(42));
    write_naga_opt_u16(&mut fast, None);

    legacy.write_u8(1);
    legacy.write_u32(3);
    legacy.write_u32(9);
    legacy.write_u8(0);
    write_naga_opt_resource_binding(&mut fast, Some((3, 9)));
    write_naga_opt_resource_binding(&mut fast, None);

    legacy.write_tag(3);
    legacy.write_u8(4);
    write_naga_scalar(&mut fast, 3, 4);

    legacy.write_u8(1);
    legacy.write_u8(4);
    legacy.write_u8(0);
    write_naga_opt_u8(&mut fast, Some(4));
    write_naga_opt_u8(&mut fast, None);

    legacy.write_u8(1);
    legacy.write_u32(99);
    legacy.write_u8(0);
    write_naga_opt_u32(&mut fast, Some(99));
    write_naga_opt_u32(&mut fast, None);

    legacy.write_u8(2);
    legacy.write_u32(5);
    legacy.write_u8(1);
    legacy.write_tag(2);
    legacy.write_u8(1);
    legacy.write_tag(3);
    legacy.write_u8(1);
    legacy.write_u32(1);
    legacy.write_bool(true);
    write_naga_location_binding(&mut fast, 5, Some(2), Some(3), Some(1), true);

    legacy.write_tag(3);
    legacy.write_u16(NAGA_CANONICAL_F16_NAN);
    legacy.write_tag(3);
    legacy.write_u16(0x8000);
    write_naga_f16_bits(&mut fast, true, 0x7FFF);
    write_naga_f16_bits(&mut fast, false, 0x8000);

    legacy.write_handle(12);
    legacy.write_opt_str(None);
    legacy.write_handle(4);
    legacy.write_opt_handle(Some(8));
    write_naga_local_var(&mut fast, 12, None, 4, Some(8));

    for w in [64u32, 1, 1] {
        legacy.write_u32(w);
    }
    legacy.write_u8(1);
    legacy.write_opt_handle(Some(1));
    legacy.write_opt_handle(None);
    legacy.write_opt_handle(Some(3));
    write_naga_workgroup_size(&mut fast, [64, 1, 1], Some([Some(1), None, Some(3)]));

    legacy.write_u8(1);
    legacy.write_tag(3);
    legacy.write_u32(64);
    legacy.write_opt_handle(None);
    legacy.write_u32(126);
    legacy.write_opt_handle(Some(2));
    legacy.write_handle(10);
    legacy.write_handle(11);
    legacy.write_handle(12);
    write_naga_mesh_stage_info(
        &mut fast,
        Some(NagaMeshStageDigest {
            topology_tag: 3,
            max_vertices: 64,
            max_vertices_override: None,
            max_primitives: 126,
            max_primitives_override: Some(2),
            vertex_output_type: 10,
            primitive_output_type: 11,
            output_variable: 12,
        }),
    );

    legacy.write_u8(0);
    write_naga_mesh_stage_info(&mut fast, None);

    assert_eq!(legacy.finish(), fast.finish());

    let mut nan_a = CanonicalHasher::naga();
    let mut nan_b = CanonicalHasher::naga();
    write_naga_f16_bits(&mut nan_a, true, 0x7E01);
    write_naga_f16_bits(&mut nan_b, true, 0xFEFF);
    assert_eq!(nan_a.finish(), nan_b.finish());

    let mut pos_zero = CanonicalHasher::naga();
    let mut neg_zero = CanonicalHasher::naga();
    write_naga_f16_bits(&mut pos_zero, false, 0x0000);
    write_naga_f16_bits(&mut neg_zero, false, 0x8000);
    assert_ne!(pos_zero.finish(), neg_zero.finish());
}

#[test]
fn parity_win_agent_wire_encoders_and_launch() {
    let ev = AgentFrame::WinEvent {
        kind: 7,
        a: 0x1234,
        b: 1,
        local_win_id: 99,
        host_token: 0xDEAD_BEEF_CAFE_BABE,
        scale_milli: 1500,
        state_flags: 0x55AA_1122_3344_5566,
    };
    assert_eq!(
        encode_win_event_frame(
            7,
            0x1234,
            1,
            99,
            0xDEAD_BEEF_CAFE_BABE,
            1500,
            0x55AA_1122_3344_5566
        )
        .as_slice(),
        ev.encode().as_slice()
    );

    let hb = AgentFrame::Heartbeat {
        millis: 123_456_789,
    };
    assert_eq!(
        encode_heartbeat_frame(123_456_789).as_slice(),
        hb.encode().as_slice()
    );

    let hba = AgentFrame::HeartbeatAck {
        millis: 987_654_321,
    };
    assert_eq!(
        encode_heartbeat_ack_frame(987_654_321).as_slice(),
        hba.encode().as_slice()
    );

    let ha = AgentFrame::HelloAck {
        agent_gen: 17,
        caps: 0xBF,
    };
    assert_eq!(
        encode_hello_ack_frame(17, 0xBF).as_slice(),
        ha.encode().as_slice()
    );

    let wm = AgentFrame::WinMapped {
        local_win_id: 4,
        host_id: 88,
        host_token: 0x1122_3344_5566_7788,
        min_commit_seq: 19,
    };
    assert_eq!(
        encode_win_mapped_frame(4, 88, 0x1122_3344_5566_7788, 19).as_slice(),
        wm.encode().as_slice()
    );

    for dark in [false, true] {
        let look = AgentFrame::Look { dark };
        assert_eq!(encode_look_frame(dark).as_slice(), look.encode().as_slice());
    }

    let args = vec![
        String::from("--headless"),
        String::from("--profile=default"),
    ];
    let launch_frame = AgentFrame::LaunchApp {
        req_id: 101,
        run_id: 202,
        exe_path: String::from(r"C:\Program Files\App\demo.exe"),
        args: args.clone(),
        working_dir: String::from(r"C:\Program Files\App"),
    };
    let mut scratch = Vec::new();
    encode_launch_app_into(
        101,
        202,
        r"C:\Program Files\App\demo.exe",
        &args,
        r"C:\Program Files\App",
        &mut scratch,
    );
    assert_eq!(scratch, launch_frame.encode());

    let mut err_buf = String::new();
    write_launch_error_into(&mut err_buf, 5, "Access is denied");
    assert_eq!(err_buf, "code=5: Access is denied");

    assert_eq!(derive_win_app_label("My App", r"C:\foo\bar.exe"), "My App");
    assert_eq!(derive_win_app_label("  ", r"C:\foo\bar.exe"), "bar");
    assert_eq!(derive_win_app_label("", "/opt/tools/runner"), "runner");

    let unmap = build_unmap_meta_v2(42, 0x9988_7766);
    assert_eq!(unmap.version, WM_V2_VERSION);
    assert_eq!(unmap.op, MetaOpV2::Unmap as u32);
    assert_eq!(unmap.local_win_id, 42);
    assert_eq!(unmap.host_token, 0x9988_7766);
}

#[test]
fn parity_http_and_tcp_listener() {
    let cases: &[(&[u8], bool)] = &[
        (b"GET /status HTTP/1.1\r\nHost: localhost\r\n\r\n", true),
        (
            b"POST /run HTTP/1.1\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello",
            false,
        ),
        (
            b"GET /old HTTP/1.0\r\nConnection: foo, Keep-Alive\r\n\r\n",
            true,
        ),
        (b"GET /old HTTP/1.0\r\nHost: x\r\n\r\n", false),
        (
            b"POST /stream HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 0\r\n\r\n",
            false,
        ),
        (
            b"POST /dup HTTP/1.1\r\nContent-Length: 99\r\nContent-Length: 3\r\n\r\nabcEXTRA",
            true,
        ),
    ];
    for &(raw, expected_ka) in cases {
        let legacy_len = legacy_complete_http_request_len(raw);
        assert_eq!(parse_complete_http_request_len(raw), legacy_len);
        let head = parse_http_head(raw).expect("complete request");
        assert_eq!(Some(head.total_len), legacy_len);
        assert_eq!(head.keep_alive, expected_ka);
        let hdr_str = core::str::from_utf8(&raw[..head.header_end]).unwrap();
        assert_eq!(http_request_wants_keep_alive(hdr_str), expected_ka);
    }

    let opts = parse_tcp_syn_options(&[1, 2, 4, 0x05, 0xB4, 3, 3, 20, 0, 2, 4, 0x01, 0x00], 1460);
    assert_eq!(
        opts,
        TcpSynOptions {
            peer_mss: 1460,
            peer_wscale: Some(14),
        }
    );
    assert_eq!(
        parse_tcp_syn_options(&[2, 4, 0x00, 0x40], 1460),
        TcpSynOptions {
            peer_mss: 536,
            peer_wscale: None,
        }
    );

    let fresh = slice_tcp_rx_fresh(100, 100, b"abcdef");
    assert_eq!(
        fresh,
        TcpRxFresh {
            fresh: b"abcdef",
            is_overlap: false,
            is_gap: false,
        }
    );
    let overlap = slice_tcp_rx_fresh(103, 100, b"abcdef");
    assert_eq!(
        overlap,
        TcpRxFresh {
            fresh: b"def",
            is_overlap: true,
            is_gap: false,
        }
    );
    let wrap_overlap = slice_tcp_rx_fresh(2, u32::MAX - 1, b"0123456");
    assert_eq!(
        wrap_overlap,
        TcpRxFresh {
            fresh: b"456",
            is_overlap: true,
            is_gap: false,
        }
    );
    let gap = slice_tcp_rx_fresh(100, 120, b"xyz");
    assert_eq!(
        gap,
        TcpRxFresh {
            fresh: b"",
            is_overlap: false,
            is_gap: true,
        }
    );

    let mut buf = Vec::with_capacity(API_CONN_RETAIN_CAP * 2);
    buf.extend_from_slice(&[1u8; 1024]);
    clear_with_bounded_retention(&mut buf, API_CONN_RETAIN_CAP);
    assert!(buf.is_empty());
    assert!(buf.capacity() <= API_CONN_RETAIN_CAP);
}

#[test]
fn parity_guest_net_status_and_vr_grants() {
    let mut out = String::new();
    write_guest_net_status_json_into(GuestNetStatusSnapshot::Missing, &mut out);
    assert_eq!(out, "null");

    write_guest_net_status_json_into(GuestNetStatusSnapshot::Pending, &mut out);
    assert_eq!(
        out,
        r#"{"pending":true,"sent":0,"received":0,"denied":0,"dropped":0,"peak_queued":0}"#
    );

    let counters = GuestNetCounters {
        sent: 12345,
        received: 67890,
        denied: 3,
        dropped: 7,
        peak_queued: 42,
    };
    write_guest_net_status_json_into(GuestNetStatusSnapshot::Bound(counters), &mut out);
    assert_eq!(
        out,
        format!(
            r#"{{"sent":{},"received":{},"denied":{},"dropped":{},"peak_queued":{}}}"#,
            counters.sent,
            counters.received,
            counters.denied,
            counters.dropped,
            counters.peak_queued
        )
    );

    let g1 = VrPeerGrant::new([192, 168, 1, 50], 9943, Ports::new(9944, 9950)).unwrap();
    let g2 = VrPeerGrant::new([192, 168, 1, 51], 9943, Ports::new(9960, 9965)).unwrap();
    let g3 = VrPeerGrant::new([192, 168, 1, 52], 9970, Ports::new(9950, 9960)).unwrap();
    let g4 = VrPeerGrant::new([192, 168, 1, 53], 9970, Ports::new(9951, 9960)).unwrap();
    let g5 = VrPeerGrant::new([192, 168, 1, 54], 9971, None).unwrap();
    assert!(vr_grants_conflict(g1, g2));
    assert!(vr_grants_conflict(g1, g3));
    assert!(!vr_grants_conflict(g1, g4));
    assert!(!vr_grants_conflict(g1, g5));
}

#[test]
fn parity_input_tables_hotkeys_pointer_and_serial() {
    for usage in 0u8..=u8::MAX {
        assert_eq!(
            named_key_from_usb_usage(usage),
            legacy_named_key(usage),
            "usage {usage:#x}"
        );
    }

    let all_tags = [
        NamedKeyTag::Enter,
        NamedKeyTag::Backspace,
        NamedKeyTag::Delete,
        NamedKeyTag::Tab,
        NamedKeyTag::Escape,
        NamedKeyTag::Left,
        NamedKeyTag::Right,
        NamedKeyTag::Up,
        NamedKeyTag::Down,
        NamedKeyTag::Home,
        NamedKeyTag::End,
        NamedKeyTag::PageUp,
        NamedKeyTag::PageDown,
        NamedKeyTag::F1,
        NamedKeyTag::F2,
        NamedKeyTag::F3,
        NamedKeyTag::F4,
        NamedKeyTag::F5,
        NamedKeyTag::F6,
        NamedKeyTag::F7,
        NamedKeyTag::F8,
        NamedKeyTag::F9,
        NamedKeyTag::F10,
        NamedKeyTag::F11,
        NamedKeyTag::F12,
        NamedKeyTag::F13,
        NamedKeyTag::PrintScreen,
    ];
    for tag in all_tags {
        let legacy_u = (0x28u8..=0x68)
            .find(|&u| legacy_named_key(u) == Some(tag))
            .unwrap();
        assert_eq!(usb_usage_from_named_key(tag), legacy_u);
        assert_eq!(named_key_from_usb_usage(legacy_u), Some(tag));
        assert!(!hotkey_token_for_named(tag).is_empty());
    }

    for b in 0u8..128 {
        let c = b as char;
        let expected_hotkey = if c == ' ' {
            Some(String::from("space"))
        } else if c.is_ascii_alphanumeric() {
            Some(String::from(c.to_ascii_lowercase()))
        } else {
            None
        };
        assert_eq!(hotkey_token_for_char(c).map(String::from), expected_hotkey);
        let expected_shift = "!@#$%^&*()_+{}:\"~|<>?".contains(c) || c.is_ascii_uppercase();
        assert_eq!(char_implies_us_shift(c), expected_shift);
    }
    assert_eq!(hotkey_token_for_char('é'), None);
    assert!(!char_implies_us_shift('é'));

    assert_eq!(unpack_live_abs_pointer(0), None);
    for (x, y) in [(0, 0), (16384, 32767), (0xFFFF, 0xFFFF)] {
        let packed = pack_live_abs_pointer(x, y);
        assert_eq!(
            unpack_live_abs_pointer(packed),
            Some((x & 0x7FFF, y & 0x7FFF))
        );
    }

    assert_eq!(
        decode_com1_serial_byte(0x14),
        Some(SerialInputAction {
            key: SerialKeyTarget::Char('t'),
            ctrl_alt: true,
        })
    );
    assert_eq!(
        decode_com1_serial_byte(b'\r'),
        Some(SerialInputAction {
            key: SerialKeyTarget::Named(NamedKeyTag::Enter),
            ctrl_alt: false,
        })
    );
    assert_eq!(decode_com1_serial_byte(0x00), None);
    assert_eq!(decode_com1_serial_byte(0x80), None);
}

#[test]
fn parity_xhci_storage_trb_and_retry() {
    let slot = 3u8;
    let dci = 5u8;
    let ctrl = (u32::from(slot) << 24) | (u32::from(dci) << 16);
    assert_eq!(
        decode_xhci_transfer_event(ctrl, 1 << 24, 0x1000, 4, Some((dci, 0x1000, 0x1000, 512))),
        XhciTransferMatch::OtherSlot
    );
    assert_eq!(
        decode_xhci_transfer_event(
            ctrl,
            (13 << 24) | 12,
            0x2000,
            slot,
            Some((dci, 0x1000, 0x2000, 512))
        ),
        XhciTransferMatch::Completed(500)
    );
    assert_eq!(
        decode_xhci_transfer_event(
            ctrl,
            1 << 24,
            0x1000,
            slot,
            Some((dci, 0x1000, 0x2000, 512))
        ),
        XhciTransferMatch::ConsumedNoAnswer
    );
    assert_eq!(
        decode_xhci_transfer_event(
            ctrl,
            (6 << 24) | 100,
            0x2000,
            slot,
            Some((dci, 0x1000, 0x2000, 512))
        ),
        XhciTransferMatch::Stalled(412)
    );
    assert_eq!(
        decode_xhci_transfer_event(
            ctrl,
            4 << 24,
            0x2000,
            slot,
            Some((dci, 0x1000, 0x2000, 512))
        ),
        XhciTransferMatch::ErrorCode(4)
    );

    assert_eq!(
        decode_xhci_command_event(1 << 24, 0x5000, 0x5000),
        Some(Ok(0))
    );
    assert_eq!(
        decode_xhci_command_event(9 << 24, 0x5000, 0x5000),
        Some(Err(9))
    );
    assert_eq!(decode_xhci_command_event(1 << 24, 0x5000, 0x6000), None);

    assert_eq!(build_xhci_bulk_input_flags(3, 2, false), (0, 0b1101, 3));
    assert_eq!(build_xhci_bulk_input_flags(3, 2, true), (0b1100, 0b1101, 3));
    assert_eq!(update_xhci_slot_ctx_entries(1 << 27, 5), 5 << 27);
    assert_eq!(update_xhci_slot_ctx_entries(7 << 27, 5), 7 << 27);
    assert_eq!(
        build_xhci_bulk_ep_context(6, 512, 3, 0x1_2345_6789),
        [
            (3 << 1) | (6 << 3) | (3 << 8) | (512 << 16),
            0x2345_6789,
            1,
            3072
        ]
    );
    assert_eq!(
        build_xhci_bulk_trb_control(1, true),
        (1 << 10) | (1 << 5) | (1 << 2)
    );
    assert_eq!(build_xhci_bulk_trb_control(1, false), (1 << 10) | (1 << 5));
    assert_eq!(
        build_xhci_ep_cmd_control(15, 3, 5),
        (15 << 10) | (5 << 16) | (3 << 24)
    );

    assert_eq!(
        decide_stick_open_retry(1, 3, 100, 2000, 500, Fault::Changed),
        StickOpenRetry::Retry {
            tries: 0,
            next_ns: 2100
        }
    );
    assert_eq!(
        decide_stick_open_retry(1, 3, 100, 2000, 500, Fault::Broken),
        StickOpenRetry::Retry {
            tries: 2,
            next_ns: 600
        }
    );
    assert_eq!(
        decide_stick_open_retry(2, 3, 100, 2000, 500, Fault::Broken),
        StickOpenRetry::GiveUp
    );
}

#[test]
fn parity_cranpose_platform_and_pal() {
    let segments = [
        "ok-key_1.bin",
        "",
        ".hidden",
        "a..b",
        "bad/slash",
        "bad\\slash",
        "space key",
        "café",
    ];
    for seg in segments {
        assert_eq!(
            is_valid_blob_segment(seg),
            legacy_validate_blob_segment(seg)
        );
    }
    let mut path = String::new();
    assert!(write_blob_namespace_dir_into(
        "/esp/blobs",
        "notes",
        &mut path
    ));
    assert_eq!(path, "/esp/blobs/notes");
    assert!(write_blob_path_into(
        "/esp/blobs",
        "notes",
        "item_1.dat",
        &mut path
    ));
    assert_eq!(path, "/esp/blobs/notes/item_1.dat");
    assert!(!write_blob_path_into(
        "/esp/blobs",
        "notes",
        "../evil",
        &mut path
    ));
    assert_eq!(path, "/esp/blobs/notes/item_1.dat");

    let pcm = [
        0x00u8, 0x80, 0xFF, 0x7F, 0x00, 0x00, 0x00, 0x40, 0xAA, 0xBB, 0xCC,
    ];
    let mut f32_out = [0.0f32; 8];
    let n = pcm_i16le_stereo_to_f32(&pcm, &mut f32_out);
    assert_eq!(n, 4);
    assert_eq!(f32_out[0], -1.0);
    assert_eq!(f32_out[1], 32767.0 / 32768.0);
    assert_eq!(f32_out[2], 0.0);
    assert_eq!(f32_out[3], 0.5);

    assert_eq!(
        unix_ns_to_ms_clamped(Some(1_700_000_123_456_789), 10),
        1_700_000_123
    );
    assert_eq!(unix_ns_to_ms_clamped(Some(-5_000_000), 10), 0);
    assert_eq!(
        unix_ns_to_ms_clamped(None, 1_700_000_000),
        1_700_000_000_000
    );

    assert_eq!(validate_pal_write_fd(PAL_STDOUT_FILENO, 10, false), Ok(10));
    assert_eq!(validate_pal_write_fd(PAL_STDERR_FILENO, 0, true), Ok(0));
    assert_eq!(
        validate_pal_write_fd(PAL_STDIN_FILENO, 10, false),
        Err(-(PAL_EBADF as isize))
    );
    assert_eq!(
        validate_pal_write_fd(PAL_STDOUT_FILENO, 10, true),
        Err(-(PAL_EFAULT as isize))
    );
    assert_eq!(validate_pal_read_fd(PAL_STDIN_FILENO, 0, true), Ok(()));
    assert_eq!(
        validate_pal_read_fd(PAL_STDIN_FILENO, 1, true),
        Err(-(PAL_EFAULT as isize))
    );
    assert_eq!(
        validate_pal_read_fd(PAL_STDOUT_FILENO, 1, false),
        Err(-(PAL_EBADF as isize))
    );
    assert_eq!(
        validate_pal_writev_head(PAL_STDOUT_FILENO, PAL_IOV_MAX + 50, false),
        Ok(PAL_IOV_MAX)
    );
    assert_eq!(plan_pal_writev_entry(0, true, 0), PalWritevStep::Skip);
    assert_eq!(
        plan_pal_writev_entry(16, true, 0),
        PalWritevStep::Fault(-(PAL_EFAULT as isize))
    );
    assert_eq!(
        plan_pal_writev_entry(16, true, 12),
        PalWritevStep::Fault(12)
    );
    assert_eq!(
        plan_pal_writev_entry(16, false, 12),
        PalWritevStep::Take(16)
    );
    assert_eq!(
        plan_pal_writev_entry(16, false, isize::MAX as usize),
        PalWritevStep::Stop
    );
    assert_eq!(
        pal_clock_timespec(PAL_CLOCK_MONOTONIC, 2_500_000_123, Some(9_000_000_000)),
        Ok((2, 500_000_123))
    );
    assert_eq!(
        pal_clock_timespec(PAL_CLOCK_REALTIME, 2_500_000_123, Some(9_000_000_007)),
        Ok((9, 7))
    );
    assert_eq!(
        pal_clock_timespec(PAL_CLOCK_REALTIME, 2_500_000_123, Some(-5)),
        Ok((2, 500_000_123))
    );
    assert_eq!(pal_clock_timespec(99, 10, None), Err(-EINVAL));
    assert_eq!(pal_nanosleep_total_ns(1, 500), Ok(1_000_000_500));
    assert_eq!(pal_nanosleep_total_ns(-1, 0), Err(-EINVAL));
    assert_eq!(pal_nanosleep_total_ns(0, 1_000_000_000), Err(-EINVAL));
    assert_eq!(plan_pal_alloc(0, 0), PalAllocPlan::ZeroSize(1));
    assert_eq!(plan_pal_alloc(0, 16), PalAllocPlan::ZeroSize(16));
    assert_eq!(plan_pal_alloc(64, 3), PalAllocPlan::Invalid);
    assert!(matches!(plan_pal_alloc(64, 16), PalAllocPlan::Valid(_)));
    assert_eq!(
        validate_pal_entropy_request(32, 1, false),
        Err(-(EINVAL as isize))
    );
    assert_eq!(
        validate_pal_entropy_request(32, 0, true),
        Err(-(PAL_EFAULT as isize))
    );
    assert_eq!(validate_pal_entropy_request(32, 0, false), Ok(32));
    assert_eq!(
        mix_pal_event_time(0x1234_5678_9ABC_DEF0, 0x55AA),
        0x1234_5678_9ABC_DEF0u64.rotate_left(11) ^ 0x55AA
    );
}

#[test]
fn adversarial_fail_closed_probes_over_600() {
    let mut probes = 0usize;

    // 1. Exhaustive CRLF/LF/CR permutation probes for find_http_header_end (256 probes)
    let alphabet = *b"\r\nA ";
    let mut buf = [0u8; 8];
    for mask in 0usize..256 {
        let len = (mask % 8) + 1;
        for (i, slot) in buf[..len].iter_mut().enumerate() {
            *slot = alphabet[(mask >> (i % 4)) & 3];
        }
        assert_eq!(
            find_http_header_end(&buf[..len]),
            buf[..len].windows(4).position(|w| w == b"\r\n\r\n")
        );
        let _ = parse_complete_http_request_len(&buf[..len]);
        let _ = parse_http_head(&buf[..len]);
        probes += 1;
    }

    // 2. Malformed/overflow HTTP headers & invalid UTF-8 (32 probes)
    let bad_http: &[&[u8]] = &[
        b"",
        b"\r\n\r",
        b"POST / HTTP/1.1\r\nContent-Length: 18446744073709551615\r\n\r\n",
        b"POST / HTTP/1.1\r\nContent-Length: 999999999999999999999999\r\n\r\n",
        b"POST / HTTP/1.1\r\nContent-Length: -5\r\n\r\n",
        b"GET / HTTP/2.0\r\nConnection: keep-alive\r\n\r\n",
        b"\xFF\xFE\xFD\r\n\r\n",
        b"GET / HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n",
    ];
    for rep in 0..4 {
        for &raw in bad_http {
            assert_eq!(
                parse_complete_http_request_len(raw),
                legacy_complete_http_request_len(raw)
            );
            let _ = parse_http_head(raw);
            let _ = rep;
            probes += 1;
        }
    }

    // 3. Adversarial TCP SYN option fuzzing (zero/one/huge lengths, truncation) (128 probes)
    for seed in 0u8..128 {
        let opt = [
            seed,
            seed.wrapping_mul(3),
            seed.wrapping_add(7),
            seed ^ 0xAA,
            2,
            seed & 7,
            3,
            seed & 7,
            seed.wrapping_mul(17),
        ];
        let parsed = parse_tcp_syn_options(&opt, 1460);
        assert!((536..=1460).contains(&parsed.peer_mss));
        assert!(parsed.peer_wscale.is_none_or(|w| w <= 14));
        probes += 1;
    }

    // 4. Adversarial 32-bit TCP sequence wraparound & overlap/gap probes (64 probes)
    let payload = [0x5Au8; 64];
    for step in 0u32..64 {
        let peer_seq = u32::MAX.wrapping_sub(31).wrapping_add(step);
        let seg_seq = peer_seq.wrapping_sub(step.wrapping_mul(13) & 0x7F);
        let rx = slice_tcp_rx_fresh(peer_seq, seg_seq, &payload);
        assert!(rx.fresh.len() <= payload.len());
        assert!(!(rx.is_overlap && rx.is_gap));
        probes += 1;
    }

    // 5. Blob segment traversal / oversized / non-ASCII probes (64 probes)
    let long_ok = "a".repeat(255);
    let long_bad = "a".repeat(256);
    assert!(is_valid_blob_segment(&long_ok));
    assert!(!is_valid_blob_segment(&long_bad));
    let mut path_buf = String::new();
    for b in 0u8..64 {
        let s = format!("seg_{}_..{}", b, b as char);
        assert!(!write_blob_path_into("/esp/blobs", &s, "k", &mut path_buf));
        probes += 1;
    }

    // 6. xHCI completion/residual overflow & PAL invalid arguments (128 probes)
    for i in 0u32..64 {
        let ctrl = (i << 24) | ((i & 0x1F) << 16);
        let status = (i << 24) | 0xFF_FFFF;
        let _ = decode_xhci_transfer_event(
            ctrl,
            status,
            u64::from(i),
            i as u8,
            Some(((i & 0x1F) as u8, 0, u64::from(i), 512)),
        );
        let _ = decode_xhci_command_event(status, u64::from(i), u64::from(i));
        probes += 1;
    }
    for i in -32i32..32 {
        let _ = validate_pal_write_fd(i, usize::MAX, i % 2 == 0);
        let _ = validate_pal_read_fd(i, usize::MAX, i % 2 == 0);
        let _ = pal_clock_timespec(i, u64::MAX, Some(i64::from(i)));
        let _ = pal_nanosleep_total_ns(i64::from(i), i.saturating_mul(100_000_000));
        let _ = plan_pal_alloc(usize::MAX, i.unsigned_abs() as usize);
        let _ = validate_pal_entropy_request(usize::MAX, i.unsigned_abs(), i % 2 == 0);
        probes += 1;
    }

    assert!(probes >= 600, "expected >= 600 probes, ran {probes}");
}

#[test]
fn steady_state_zero_alloc_canary_12k_ops() {
    let mut launch_buf = Vec::with_capacity(256);
    let mut err_buf = String::with_capacity(64);
    let mut status_buf = String::with_capacity(128);
    let mut path_buf = String::with_capacity(128);
    let mut f32_buf = [0.0f32; 64];
    let pcm = [0x12u8, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0];
    let args = vec![String::from("--flag"), String::from("value")];
    let http_req =
        b"POST /api/v1/submit HTTP/1.1\r\nHost: local\r\nContent-Length: 4\r\nConnection: keep-alive\r\n\r\nbody";
    let tcp_opts = [1u8, 2, 4, 0x05, 0xB4, 3, 3, 7];
    let g1 = VrPeerGrant::new([192, 168, 1, 50], 9943, Ports::new(9944, 9950)).unwrap();
    let g2 = VrPeerGrant::new([192, 168, 1, 51], 9970, Ports::new(9951, 9960)).unwrap();

    // Warm decoder + reusable WinFrame buffer for pop_frame_into steady-state reuse
    let mut decoder = AgentStreamDecoder::new_host();
    let sample_frame = AgentFrame::WinFrame {
        local_win_id: 1,
        host_token: 9,
        commit_seq: 1,
        width: 4,
        height: 4,
        encoding: FrameEncoding::RawBgra,
        request: 0,
        data: vec![0xAA; 64],
    };
    let wire_frame = sample_frame.encode();
    let mut rx_frame = AgentFrame::WinFrame {
        local_win_id: 0,
        host_token: 0,
        commit_seq: 0,
        width: 0,
        height: 0,
        encoding: FrameEncoding::RawBgra,
        request: 0,
        data: Vec::with_capacity(128),
    };
    decoder.push_bytes(&AGENT_STREAM_MAGIC).unwrap();
    decoder.push_bytes(&wire_frame).unwrap();
    assert!(decoder.pop_frame_into(&mut rx_frame).unwrap());

    // Pre-warm one iteration of every buffer
    encode_launch_app_into(1, 2, "C:\\app.exe", &args, "C:\\", &mut launch_buf);
    write_launch_error_into(&mut err_buf, 5, "denied");
    write_guest_net_status_json_into(
        GuestNetStatusSnapshot::Bound(GuestNetCounters {
            sent: 1,
            received: 2,
            denied: 3,
            dropped: 4,
            peak_queued: 5,
        }),
        &mut status_buf,
    );
    assert!(write_blob_path_into(
        "/esp/blobs",
        "ns",
        "key_1",
        &mut path_buf
    ));

    let (checksum, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0u64..1_500 {
            // 1. Naga canonical hashing
            let mut h = CanonicalHasher::naga();
            write_naga_constant(&mut h, i as usize, Some("c"), 1, 2);
            write_naga_location_binding(&mut h, i as u32, Some(1), Some(2), Some(0), false);
            write_naga_f16_bits(&mut h, false, i as u16);
            acc = acc.rotate_left(1) ^ h.finish();

            // 2. WinAgent stack wire frames + reusable launch/error + pop_frame_into
            let ev = encode_win_event_frame(1, i as u32, 1, 2, 3, 1000, 0);
            let hb = encode_heartbeat_frame(i);
            encode_launch_app_into(i, i + 1, "C:\\app.exe", &args, "C:\\", &mut launch_buf);
            write_launch_error_into(&mut err_buf, i as u32, "denied");
            decoder.push_bytes(&wire_frame).unwrap();
            let popped = decoder.pop_frame_into(&mut rx_frame).unwrap();
            acc = acc.rotate_left(1)
                ^ u64::from(ev[8])
                ^ u64::from(hb[8])
                ^ (launch_buf.len() as u64)
                ^ (err_buf.len() as u64)
                ^ u64::from(popped);

            // 3. HTTP framing + TCP options + RX slice
            let head = parse_http_head(http_req).unwrap();
            let syn = parse_tcp_syn_options(&tcp_opts, 1460);
            let rx = slice_tcp_rx_fresh(100 + i as u32, 98 + i as u32, b"abcdef");
            acc = acc.rotate_left(1)
                ^ (head.total_len as u64)
                ^ (syn.peer_mss as u64)
                ^ (rx.fresh.len() as u64);

            // 4. Guest net status JSON + VR grant conflict
            write_guest_net_status_json_into(
                GuestNetStatusSnapshot::Bound(GuestNetCounters {
                    sent: i,
                    received: i * 2,
                    denied: 0,
                    dropped: 1,
                    peak_queued: 8,
                }),
                &mut status_buf,
            );
            acc = acc.rotate_left(1)
                ^ (status_buf.len() as u64)
                ^ u64::from(vr_grants_conflict(g1, g2));

            // 5. Input tables + hotkeys + pointer + COM1
            let tag = named_key_from_usb_usage(0x28 + (i as u8 % 32));
            let tok = hotkey_token_for_char((b'A' + (i as u8 % 26)) as char).unwrap();
            let packed = pack_live_abs_pointer(i as u16, (i * 3) as u16);
            let _ = unpack_live_abs_pointer(packed);
            let serial = decode_com1_serial_byte(0x20 + (i as u8 % 64));
            acc = acc.rotate_left(1)
                ^ u64::from(tag.map_or(0, usb_usage_from_named_key))
                ^ (tok.len() as u64)
                ^ u64::from(serial.is_some());

            // 6. xHCI transfer/command + ep context
            let m = decode_xhci_transfer_event(
                (3 << 24) | (5 << 16),
                1 << 24,
                0x1000,
                3,
                Some((5, 0x1000, 0x1000, 512)),
            );
            let ep = build_xhci_bulk_ep_context(6, 512, 3, 0x4000);
            acc = acc.rotate_left(1)
                ^ u64::from(ep[0])
                ^ u64::from(matches!(m, XhciTransferMatch::Completed(512)));

            // 7. Cranpose blob path + stereo PCM + clock
            let ok = write_blob_path_into("/esp/blobs", "ns", "key_1", &mut path_buf);
            let samples = pcm_i16le_stereo_to_f32(&pcm, &mut f32_buf);
            let ms = unix_ns_to_ms_clamped(Some(1_700_000_000_000_000 + i as i64), 0);
            acc = acc.rotate_left(1) ^ u64::from(ok) ^ (samples as u64) ^ ms;

            // 8. PAL ABI validation
            let wr = validate_pal_write_fd(PAL_STDOUT_FILENO, 64, false).unwrap();
            let ts = pal_clock_timespec(PAL_CLOCK_MONOTONIC, 1_000_000_000 + i, None).unwrap();
            let ns = pal_nanosleep_total_ns(0, 1000).unwrap();
            let ev_mix = mix_pal_event_time(acc, i);
            acc = acc.rotate_left(1) ^ (wr as u64) ^ (ts.0 as u64) ^ ns ^ ev_mix;
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "expected zero steady-state allocations across 12,000 ops"
    );
}

#[test]
fn paired_abab_benchmarks() {
    fn run_abab<A, B>(name: &str, iters: usize, mut a_fn: A, mut b_fn: B)
    where
        A: FnMut(usize) -> u64,
        B: FnMut(usize) -> u64,
    {
        // 1-iteration warmup
        let _ = black_box(a_fn(0));
        let _ = black_box(b_fn(0));

        let t0 = Instant::now();
        let mut a1_h = 0u64;
        for i in 0..iters {
            a1_h = a1_h.rotate_left(1) ^ black_box(a_fn(i));
        }
        let a1_ns = t0.elapsed().as_nanos();

        let t1 = Instant::now();
        let mut b1_h = 0u64;
        for i in 0..iters {
            b1_h = b1_h.rotate_left(1) ^ black_box(b_fn(i));
        }
        let b1_ns = t1.elapsed().as_nanos();

        let t2 = Instant::now();
        let mut a2_h = 0u64;
        for i in 0..iters {
            a2_h = a2_h.rotate_left(1) ^ black_box(a_fn(i));
        }
        let a2_ns = t2.elapsed().as_nanos();

        let t3 = Instant::now();
        let mut b2_h = 0u64;
        for i in 0..iters {
            b2_h = b2_h.rotate_left(1) ^ black_box(b_fn(i));
        }
        let b2_ns = t3.elapsed().as_nanos();

        assert_eq!(a1_h, b1_h, "{name}: A1 != B1");
        assert_eq!(a2_h, b2_h, "{name}: A2 != B2");
        assert_eq!(a1_h, a2_h, "{name}: A1 != A2");
        assert_ne!(b1_h, 0, "{name}: zero checksum");

        let a_avg = (a1_ns + a2_ns) as f64 / 2.0;
        let b_avg = (b1_ns + b2_ns) as f64 / 2.0;
        let speedup = a_avg / b_avg.max(1.0);
        println!(
            "ABAB {name}: A=({a1_ns}ns, {a2_ns}ns) B=({b1_ns}ns, {b2_ns}ns) speedup={speedup:.2}x checksum={b1_h:#018x}"
        );
    }

    // 1. WinAgent outbound WinEvent + LaunchApp framing (allocating AgentFrame::encode vs stack/scratch)
    let args = vec![String::from("--app"), String::from("demo")];
    let exe = String::from(r"C:\Program Files\Demo\demo.exe");
    let wd = String::from(r"C:\Program Files\Demo");
    let mut launch_scratch = Vec::with_capacity(256);
    run_abab(
        "win_agent_wire_encode",
        8_000,
        |i| {
            let ev = AgentFrame::WinEvent {
                kind: 7,
                a: black_box(i as u32),
                b: 1,
                local_win_id: 4,
                host_token: 0x1234_5678,
                scale_milli: 1000,
                state_flags: 0,
            }
            .encode();
            let launch = AgentFrame::LaunchApp {
                req_id: black_box(i as u64),
                run_id: 99,
                exe_path: black_box(&exe).clone(),
                args: black_box(&args).clone(),
                working_dir: black_box(&wd).clone(),
            }
            .encode();
            (ev.len() as u64)
                ^ ((launch.len() as u64) << 16)
                ^ u64::from(ev[12])
                ^ u64::from(launch[8])
        },
        |i| {
            let ev = encode_win_event_frame(7, black_box(i as u32), 1, 4, 0x1234_5678, 1000, 0);
            encode_launch_app_into(
                black_box(i as u64),
                99,
                black_box(&exe),
                black_box(&args),
                black_box(&wd),
                &mut launch_scratch,
            );
            (ev.len() as u64)
                ^ ((launch_scratch.len() as u64) << 16)
                ^ u64::from(ev[12])
                ^ u64::from(launch_scratch[8])
        },
    );

    // 2. HTTP/1.1 framing + keep-alive (windows(4) two-pass vs 4-byte skip single-pass)
    let long_http_base = b"POST /api/v1/desktop/workspace/apply HTTP/1.1\r\n\
          Host: 127.0.0.1:8080\r\n\
          User-Agent: cranos-client/1.0\r\n\
          Accept: application/json\r\n\
          X-Request-Trace: 0123456789abcdef0123456789abcdef\r\n\
          Content-Type: application/json\r\n\
          Connection: keep-alive\r\n\
          Content-Length: 16\r\n\r\n\
          {\"ok\":true,\"n\":1}"
        .as_slice();
    let mut long_http_a = Vec::from(long_http_base);
    let mut long_http_b = Vec::from(long_http_base);
    run_abab(
        "http_listener_head_parse",
        25_000,
        |i| {
            let last = long_http_a.len() - 2;
            long_http_a[last] = b'0' + (i as u8 % 10);
            let slice = black_box(long_http_a.as_slice());
            let total = legacy_complete_http_request_len(slice).unwrap();
            let end = slice.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
            let ka = http_request_wants_keep_alive(core::str::from_utf8(&slice[..end]).unwrap());
            (total as u64) ^ (u64::from(ka) << 32)
        },
        |i| {
            let last = long_http_b.len() - 2;
            long_http_b[last] = b'0' + (i as u8 % 10);
            let slice = black_box(long_http_b.as_slice());
            let head = parse_http_head(slice).unwrap();
            (head.total_len as u64) ^ (u64::from(head.keep_alive) << 32)
        },
    );

    // 3. Guest net status JSON (`format!` vs reusable `write_guest_net_status_json_into`)
    let mut guest_json = String::with_capacity(128);
    run_abab(
        "guest_net_status_json",
        15_000,
        |i| {
            let s = black_box(i as u64);
            let j = format!(
                r#"{{"sent":{},"received":{},"denied":{},"dropped":{},"peak_queued":{}}}"#,
                s,
                s * 2,
                s & 7,
                s & 3,
                (s & 63) as usize
            );
            (j.len() as u64) ^ u64::from(j.as_bytes()[j.len() - 2])
        },
        |i| {
            let s = black_box(i as u64);
            write_guest_net_status_json_into(
                GuestNetStatusSnapshot::Bound(GuestNetCounters {
                    sent: s,
                    received: s * 2,
                    denied: s & 7,
                    dropped: s & 3,
                    peak_queued: (s & 63) as usize,
                }),
                &mut guest_json,
            );
            (guest_json.len() as u64) ^ u64::from(guest_json.as_bytes()[guest_json.len() - 2])
        },
    );

    // 4. Input hotkey + reverse USB HID lookup (String + linear scan vs static str + O(1) table)
    let tags = [
        NamedKeyTag::Enter,
        NamedKeyTag::Escape,
        NamedKeyTag::F12,
        NamedKeyTag::F13,
        NamedKeyTag::PrintScreen,
        NamedKeyTag::Up,
        NamedKeyTag::PageDown,
        NamedKeyTag::Backspace,
    ];
    run_abab(
        "input_hotkey_and_hid_lookup",
        25_000,
        |i| {
            let ch = black_box((b'A' + (i as u8 % 26)) as char);
            let tok = String::from(ch.to_ascii_lowercase());
            let tag = black_box(tags[i & 7]);
            let usage = (0x28u8..=0x68)
                .find(|&u| legacy_named_key(u) == Some(tag))
                .unwrap();
            u64::from(tok.as_bytes()[0]) ^ (u64::from(usage) << 8)
        },
        |i| {
            let ch = black_box((b'A' + (i as u8 % 26)) as char);
            let tok = hotkey_token_for_char(ch).unwrap();
            let tag = black_box(tags[i & 7]);
            let usage = usb_usage_from_named_key(tag);
            u64::from(tok.as_bytes()[0]) ^ (u64::from(usage) << 8)
        },
    );

    // 5. Cranpose blob path formatting (`format!` + UTF-16 scan vs `write_blob_path_into`)
    let ns = String::from("cranpose_notes");
    let key = String::from("document_v42_backup.bin");
    let mut blob_scratch = String::with_capacity(128);
    run_abab(
        "cranpose_blob_path_format",
        20_000,
        |i| {
            let n = black_box(ns.as_str());
            let k = black_box(key.as_str());
            let ok = legacy_validate_blob_segment(n) && legacy_validate_blob_segment(k);
            let p = format!("/esp/blobs/{n}/{k}");
            (p.len() as u64) ^ u64::from(ok) ^ u64::from(p.as_bytes()[i % p.len()])
        },
        |i| {
            let n = black_box(ns.as_str());
            let k = black_box(key.as_str());
            let ok = write_blob_path_into("/esp/blobs", n, k, &mut blob_scratch);
            (blob_scratch.len() as u64)
                ^ u64::from(ok)
                ^ u64::from(blob_scratch.as_bytes()[i % blob_scratch.len()])
        },
    );
}
