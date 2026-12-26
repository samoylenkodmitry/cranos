#[path = "../../../tools/cranos-win-agent/src/proto.rs"]
#[allow(dead_code)]
mod guest_proto;

use cranos_runtime::focus_contract::{HostWindowId, WindowKind};
use cranos_runtime::guest_eth::{
    ETHER_HDR_LEN, GATEWAY_IP_ADDR, GATEWAY_MAC, GUEST_IP, GUEST_MAC, GuestEthBridge,
    ipv4_checksum, ipv4_transport_checksum,
};
use cranos_runtime::guest_tcp::{LocalTcpServer, LocalTcpState, TcpEvent, WIN_AGENT_TCP_PORT};
use cranos_runtime::surface::{BUTTON, FOCUS, KEY, MOTION, RESIZE, WHEEL};
use cranos_runtime::win_agent_proto::{
    AGENT_PROTO_VERSION, AGENT_STREAM_MAGIC, AgentFrame, AgentStreamDecoder, CAP_FRAME_REQUEST,
    CAP_HOST_FILE_GRANTS, FIRST_PROOF_HOST_CAPS, FrameEncoding, GuestSessionState, LaunchOutcome,
    MAX_CONTROL_PAYLOAD, MSG_HELLO, MSG_WIN_FRAME_V2, StreamError, decode_frame_to_rgba8,
    encode_rle_bgra,
};
use cranos_runtime::win_lifecycle::{
    AgentGen, EnvId, RequestId, RunId, SessionGen, WindowContinuityProof, WindowsEnvController,
    WindowsLaunchInbox,
};
use cranos_runtime::window_protocol_v2::{
    CLOSE_REQUEST, DEFAULT_SESSION_BYTE_BUDGET, MetaOpV2, MetaResultV2, POINTER_LEAVE,
    PRESENT_FLAG_OPAQUE, PixelFormatV2, PresentResultV2, PresentV2, REQUEST_SHIFT, STATE_ACTIVATED,
    WM_V2_VERSION, WindowMetaV2, WindowSurfaceTableV2,
};

const TCP_FIN: u8 = 0x01;
const TCP_SYN: u8 = 0x02;
const TCP_RST: u8 = 0x04;
const TCP_PSH: u8 = 0x08;
const TCP_ACK: u8 = 0x10;

#[allow(clippy::too_many_arguments)]
fn build_guest_tcp_eth(
    src_port: u16,
    dst_port: u16,
    seq: u32,
    ack: u32,
    flags: u8,
    win: u16,
    opts: &[u8],
    payload: &[u8],
) -> Vec<u8> {
    let tcp_hdr_len = 20 + opts.len();
    assert_eq!(tcp_hdr_len % 4, 0);
    let ip_len = 20 + tcp_hdr_len + payload.len();
    let frame_len = (ETHER_HDR_LEN + ip_len).max(60);
    let mut frame = vec![0u8; frame_len];
    frame[0..6].copy_from_slice(&GATEWAY_MAC);
    frame[6..12].copy_from_slice(&GUEST_MAC);
    frame[12..14].copy_from_slice(&0x0800u16.to_be_bytes());
    let ip = &mut frame[ETHER_HDR_LEN..ETHER_HDR_LEN + ip_len];
    ip[0] = 0x45;
    ip[2..4].copy_from_slice(&(ip_len as u16).to_be_bytes());
    ip[8] = 64;
    ip[9] = 6; // TCP
    ip[12..16].copy_from_slice(&GUEST_IP);
    ip[16..20].copy_from_slice(&GATEWAY_IP_ADDR);
    let ip_ck = ipv4_checksum(&ip[..20]);
    ip[10..12].copy_from_slice(&ip_ck.to_be_bytes());

    let tcp = &mut ip[20..];
    tcp[0..2].copy_from_slice(&src_port.to_be_bytes());
    tcp[2..4].copy_from_slice(&dst_port.to_be_bytes());
    tcp[4..8].copy_from_slice(&seq.to_be_bytes());
    tcp[8..12].copy_from_slice(&ack.to_be_bytes());
    tcp[12] = ((tcp_hdr_len / 4) as u8) << 4;
    tcp[13] = flags;
    tcp[14..16].copy_from_slice(&win.to_be_bytes());
    tcp[20..20 + opts.len()].copy_from_slice(opts);
    tcp[tcp_hdr_len..].copy_from_slice(payload);
    let tcp_ck = ipv4_transport_checksum(GUEST_IP, GATEWAY_IP_ADDR, 6, tcp);
    tcp[16..18].copy_from_slice(&tcp_ck.to_be_bytes());
    frame
}

fn parse_eth_tcp(frame: &[u8]) -> (u16, u16, u32, u32, u8, u16, Vec<u8>) {
    assert!(frame.len() >= ETHER_HDR_LEN + 40);
    assert_eq!(&frame[12..14], &0x0800u16.to_be_bytes());
    let ip = &frame[ETHER_HDR_LEN..];
    let ihl = usize::from(ip[0] & 0x0F) * 4;
    let total_len = usize::from(u16::from_be_bytes([ip[2], ip[3]]));
    assert_eq!(ip[9], 6);
    let tcp = &ip[ihl..total_len];
    let src_port = u16::from_be_bytes([tcp[0], tcp[1]]);
    let dst_port = u16::from_be_bytes([tcp[2], tcp[3]]);
    let seq = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]);
    let ack = u32::from_be_bytes([tcp[8], tcp[9], tcp[10], tcp[11]]);
    let data_off = usize::from(tcp[12] >> 4) * 4;
    let flags = tcp[13];
    let win = u16::from_be_bytes([tcp[14], tcp[15]]);
    let payload = tcp[data_off..].to_vec();
    (src_port, dst_port, seq, ack, flags, win, payload)
}

fn handshake_guest(
    bridge: &mut GuestEthBridge,
    srv: &mut LocalTcpServer,
    client_port: u16,
    client_isn: u32,
    now_ns: u64,
) -> (u32, u32) {
    // MSS=1460 + NOP + WSCALE=4
    let opts = [2, 4, 0x05, 0xB4, 1, 3, 3, 4];
    let syn = build_guest_tcp_eth(
        client_port,
        WIN_AGENT_TCP_PORT,
        client_isn,
        0,
        TCP_SYN,
        65535,
        &opts,
        &[],
    );
    let mut external_forwarded = 0usize;
    let ev = bridge.handle_tx_frame_with_tcp(&syn, Some(srv), now_ns, |_| {
        external_forwarded += 1;
        false
    });
    assert_eq!(external_forwarded, 0);
    assert_eq!(ev, TcpEvent::None);

    let syn_ack_frame = bridge.pop_local_rx().expect("SYN-ACK reply");
    let (sp, dp, srv_isn, ack, flags, _, _) = parse_eth_tcp(&syn_ack_frame);
    assert_eq!(sp, WIN_AGENT_TCP_PORT);
    assert_eq!(dp, client_port);
    assert_eq!(ack, client_isn.wrapping_add(1));
    assert_eq!(flags, TCP_SYN | TCP_ACK);

    let ack_frame = build_guest_tcp_eth(
        client_port,
        WIN_AGENT_TCP_PORT,
        client_isn.wrapping_add(1),
        srv_isn.wrapping_add(1),
        TCP_ACK,
        65535,
        &[],
        &[],
    );
    let ev2 = bridge.handle_tx_frame_with_tcp(&ack_frame, Some(srv), now_ns + 1_000, |_| {
        external_forwarded += 1;
        false
    });
    assert_eq!(external_forwarded, 0);
    assert_eq!(ev2, TcpEvent::Connected);
    assert!(srv.is_connected());
    (client_isn.wrapping_add(1), srv_isn.wrapping_add(1))
}

#[test]
fn offline_local_tcp_handles_magic_hello_concurrent_syn_reset_and_http_probe_reset() {
    let mut bridge = GuestEthBridge::new(GUEST_MAC);
    let mut srv = LocalTcpServer::new(WIN_AGENT_TCP_PORT);
    let mut dec = AgentStreamDecoder::new_host();

    // 1. Rogue HTTP probe to 10.77.0.1:47701 fails on byte 0 -> immediate force_reset() TCP RST!
    let (cseq, sseq) = handshake_guest(&mut bridge, &mut srv, 50001, 1000, 10_000);
    let http_probe = build_guest_tcp_eth(
        50001,
        WIN_AGENT_TCP_PORT,
        cseq,
        sseq,
        TCP_ACK | TCP_PSH,
        65535,
        &[],
        b"GET / HTTP/1.1\r\n\r\n",
    );
    let ev = bridge.handle_tx_frame_with_tcp(&http_probe, Some(&mut srv), 20_000, |_| {
        panic!("local agent port must never forward externally")
    });
    assert_eq!(ev, TcpEvent::DataAvailable);
    let _ = bridge.pop_local_rx(); // ACK for received bytes
    let raw = srv.take_rx_bytes(64);
    assert_eq!(dec.push_bytes(&raw), Err(StreamError::BadMagic));
    srv.force_reset();
    bridge.drain_local_tcp(&mut srv);
    let rst_frame = bridge.pop_local_rx().expect("forced TCP RST");
    let (_, dp, _, _, flags, _, _) = parse_eth_tcp(&rst_frame);
    assert_eq!(dp, 50001);
    assert_ne!(flags & TCP_RST, 0);
    assert_eq!(srv.state(), LocalTcpState::Listen);
    assert_eq!(srv.stats().forced_resets, 1);

    // 2. Legitimate agent connects offline (external route returning false / never called).
    dec.reset();
    let (mut cseq, sseq) = handshake_guest(&mut bridge, &mut srv, 50002, 2000, 30_000);

    // 3. Concurrent second SYN from port 50003 while 50002 is established -> immediate RST!
    let syn2 = build_guest_tcp_eth(
        50003,
        WIN_AGENT_TCP_PORT,
        9000,
        0,
        TCP_SYN,
        65535,
        &[],
        &[],
    );
    let ev_dup = bridge.handle_tx_frame_with_tcp(&syn2, Some(&mut srv), 31_000, |_| false);
    assert_eq!(ev_dup, TcpEvent::None);
    let rst2 = bridge.pop_local_rx().expect("concurrent SYN RST");
    let (_, dp2, _, _, flags2, _, _) = parse_eth_tcp(&rst2);
    assert_eq!(dp2, 50003);
    assert_ne!(flags2 & TCP_RST, 0);
    assert_eq!(srv.stats().concurrent_syn_resets, 1);
    assert!(srv.is_connected());

    // 4. Original connection #50002 sends magic + Hello + SessionState + WinMeta + RLE WinFrame
    //    split across 1-byte TCP segments and coalesced chunks!
    let mut wire = Vec::new();
    wire.extend_from_slice(&AGENT_STREAM_MAGIC);
    let hello = AgentFrame::Hello {
        proto_ver: AGENT_PROTO_VERSION,
        caps: FIRST_PROOF_HOST_CAPS,
        win_session_id: 1,
        user_sid_hash: 0x1122_3344_5566_7788,
        agent_boot_nonce: 0xCAFE_BABE,
        live_windows: vec![],
        completed_receipts: vec![],
    };
    let ready = AgentFrame::SessionState {
        state: GuestSessionState::DesktopReadyUnlocked,
        win_session_id: 1,
        user_sid_hash: 0x1122_3344_5566_7788,
    };
    let mut title = [0u8; 64];
    title[..7].copy_from_slice(b"Notepad");
    let mut app_id = [0u8; 48];
    app_id[..11].copy_from_slice(b"notepad.exe");
    let meta = WindowMetaV2 {
        version: WM_V2_VERSION,
        op: MetaOpV2::Map as u32,
        local_win_id: 1,
        parent_local_id: 0,
        launch_id: 7,
        kind: WindowKind::Normal as u32,
        modal_scope: 0,
        flags: 0,
        min_w: 0,
        min_h: 0,
        max_w: 0,
        max_h: 0,
        anchor_x: 0,
        anchor_y: 0,
        anchor_w: 0,
        anchor_h: 0,
        host_token: 0,
        configure_serial: 0,
        title,
        app_id,
        reserved: [0u8; 8],
    };
    let proof = WindowContinuityProof {
        hwnd: 0x5555,
        pid: 4242,
        process_create_time_100ns: 123_456,
        win_token_prop: 0xABCD_EF01,
    };
    let win_meta = AgentFrame::WinMeta { meta, proof };
    // 4x2 BGRA image (blue pixel [0xFF, 0x20, 0x10, 0x00] repeated)
    let mut bgra = Vec::new();
    for _ in 0..8 {
        bgra.extend_from_slice(&[0xFF, 0x20, 0x10, 0x00]);
    }
    let rle = encode_rle_bgra(&bgra);
    let win_frame = AgentFrame::WinFrame {
        local_win_id: 1,
        host_token: 0x9999,
        commit_seq: 1,
        width: 4,
        height: 2,
        encoding: FrameEncoding::RleBgra,
        request: 0,
        data: rle,
    };

    wire.extend_from_slice(&hello.encode());
    wire.extend_from_slice(&ready.encode());
    wire.extend_from_slice(&win_meta.encode());
    wire.extend_from_slice(&win_frame.encode());

    // First 24 bytes sent 1 byte per TCP segment; remainder coalesced in one segment.
    let mut t = 40_000u64;
    for b in &wire[..24] {
        let seg = build_guest_tcp_eth(
            50002,
            WIN_AGENT_TCP_PORT,
            cseq,
            sseq,
            TCP_ACK | TCP_PSH,
            65535,
            &[],
            &[*b],
        );
        cseq = cseq.wrapping_add(1);
        t += 100;
        let _ = bridge.handle_tx_frame_with_tcp(&seg, Some(&mut srv), t, |_| false);
        while bridge.pop_local_rx().is_some() {}
    }
    let rest_seg = build_guest_tcp_eth(
        50002,
        WIN_AGENT_TCP_PORT,
        cseq,
        sseq,
        TCP_ACK | TCP_PSH,
        65535,
        &[],
        &wire[24..],
    );
    cseq = cseq.wrapping_add((wire.len() - 24) as u32);
    let _ = bridge.handle_tx_frame_with_tcp(&rest_seg, Some(&mut srv), t + 100, |_| false);
    while bridge.pop_local_rx().is_some() {}

    let rx_all = srv.take_rx_bytes(1024 * 1024);
    dec.push_bytes(&rx_all).expect("valid stream");
    let mut decoded = Vec::new();
    while let Some(f) = dec.pop_frame().expect("frame decode") {
        decoded.push(f);
    }
    assert_eq!(decoded.len(), 4);
    assert_eq!(decoded[0], hello);
    assert_eq!(decoded[1], ready);
    assert_eq!(decoded[2], win_meta);
    assert_eq!(decoded[3], win_frame);
    assert_eq!(FIRST_PROOF_HOST_CAPS & CAP_HOST_FILE_GRANTS, 0);

    // Decode RLE frame to RGBA8 and confirm BGRA -> opaque RGBA conversion.
    if let AgentFrame::WinFrame {
        width,
        height,
        encoding,
        data,
        ..
    } = &decoded[3]
    {
        let rgba = decode_frame_to_rgba8(*width, *height, *encoding, data).expect("decode rle");
        assert_eq!(rgba.len(), 4 * 2 * 4);
        assert_eq!(&rgba[0..4], &[0x10, 0x20, 0xFF, 0xFF]);
    } else {
        panic!("expected WinFrame");
    }

    // 5. Clean guest FIN transitions server to FinWait and immediately accepts reconnect SYN.
    let fin = build_guest_tcp_eth(
        50002,
        WIN_AGENT_TCP_PORT,
        cseq,
        sseq,
        TCP_FIN | TCP_ACK,
        65535,
        &[],
        &[],
    );
    let ev_fin = bridge.handle_tx_frame_with_tcp(&fin, Some(&mut srv), t + 1000, |_| false);
    assert_eq!(ev_fin, TcpEvent::Disconnected);
    assert!(!srv.is_connected());
    while bridge.pop_local_rx().is_some() {}
    let (_c2, _s2) = handshake_guest(&mut bridge, &mut srv, 50009, 8888, t + 2000);
    assert!(srv.is_connected());
    let _ = sseq;
}

#[test]
fn urgent_close_and_input_preempt_queued_normal_frames_at_exact_frame_boundary() {
    let mut bridge = GuestEthBridge::new(GUEST_MAC);
    let mut srv = LocalTcpServer::new(WIN_AGENT_TCP_PORT);

    // Establish connection with small peer window (1460 bytes = 1 MSS) so normal frames queue!
    let (cseq, mut sseq) = handshake_guest(&mut bridge, &mut srv, 51000, 3000, 1_000);
    let shrink_win = build_guest_tcp_eth(
        51000,
        WIN_AGENT_TCP_PORT,
        cseq,
        sseq,
        TCP_ACK,
        92, // 92 << 4 = 1472 bytes advertised window
        &[],
        &[],
    );
    bridge.handle_tx_frame_with_tcp(&shrink_win, Some(&mut srv), 2_000, |_| false);

    // Enqueue two large normal LaunchApp frames (each ~1600 bytes) so frame #1 fills window
    // and frame #2 waits in `normal_queue`.
    let big_arg = "A".repeat(1500);
    let norm1 = AgentFrame::LaunchApp {
        req_id: 1,
        run_id: 10,
        exe_path: String::from("notepad.exe"),
        args: vec![big_arg.clone()],
        working_dir: String::new(),
    };
    let norm2 = AgentFrame::LaunchApp {
        req_id: 2,
        run_id: 11,
        exe_path: String::from("calc.exe"),
        args: vec![big_arg],
        working_dir: String::new(),
    };
    let urgent_close = AgentFrame::WinEvent {
        kind: 6, // EV_CLOSE_REQUEST
        a: 0,
        b: 0,
        local_win_id: 1,
        host_token: 0x7777,
        scale_milli: 0,
        state_flags: 0,
    };

    assert!(srv.send_normal(&norm1.encode(), 3_000));
    assert!(srv.send_normal(&norm2.encode(), 3_000));
    // Now queue urgent CLOSE_REQUEST while norm1 is mid-flight and norm2 is waiting.
    assert!(srv.send_urgent(&urgent_close.encode(), 3_000));
    bridge.drain_local_tcp(&mut srv);

    // Client ACKs all received segments with an opened window and reassembles frames in order.
    let mut client_dec = AgentStreamDecoder::new_client();
    let mut rx_frames = Vec::new();
    let mut now = 4_000u64;
    for _ in 0..16 {
        let mut progressed = false;
        while let Some(eth) = bridge.pop_local_rx() {
            let (_, _, seg_seq, _, _, _, payload) = parse_eth_tcp(&eth);
            if !payload.is_empty() && seg_seq == sseq {
                sseq = sseq.wrapping_add(payload.len() as u32);
                client_dec.push_bytes(&payload).expect("valid host frame stream");
                while let Some(f) = client_dec.pop_frame().expect("decode host frame") {
                    rx_frames.push(f);
                }
                progressed = true;
            }
        }
        if rx_frames.len() == 3 {
            break;
        }
        now += 1_000;
        let ack = build_guest_tcp_eth(
            51000,
            WIN_AGENT_TCP_PORT,
            cseq,
            sseq,
            TCP_ACK,
            4096, // 4096 << 4 = 64 KiB
            &[],
            &[],
        );
        bridge.handle_tx_frame_with_tcp(&ack, Some(&mut srv), now, |_| false);
        bridge.drain_local_tcp(&mut srv);
        if !progressed && !bridge.has_local_rx() {
            break;
        }
    }

    // Exact frame integrity preserved AND urgent_close preempted norm2!
    assert_eq!(rx_frames.len(), 3);
    assert_eq!(rx_frames[0], norm1);
    assert_eq!(rx_frames[1], urgent_close);
    assert_eq!(rx_frames[2], norm2);
}

#[test]
fn frame_decoder_rejects_oversized_control_and_malformed_rle_bounds() {
    let mut dec = AgentStreamDecoder::new_host();
    dec.push_bytes(&AGENT_STREAM_MAGIC).unwrap();
    // Claim MSG_HELLO with payload larger than MAX_CONTROL_PAYLOAD.
    let mut bad_hdr = Vec::new();
    bad_hdr.extend_from_slice(&MSG_HELLO.to_le_bytes());
    bad_hdr.extend_from_slice(&0u16.to_le_bytes());
    bad_hdr.extend_from_slice(&((MAX_CONTROL_PAYLOAD + 1) as u32).to_le_bytes());
    dec.push_bytes(&bad_hdr).unwrap();
    assert_eq!(dec.pop_frame(), Err(StreamError::PayloadTooLarge));

    // Malformed RLE: truncated span, overflow pixel count, underflow pixel count, zero dim.
    assert!(decode_frame_to_rgba8(2, 2, FrameEncoding::RleBgra, &[0, 1, 2]).is_none());
    assert!(decode_frame_to_rgba8(2, 2, FrameEncoding::RleBgra, &[4, 0, 0, 0, 255]).is_none());
    assert!(decode_frame_to_rgba8(2, 2, FrameEncoding::RleBgra, &[2, 0, 0, 0, 255]).is_none());
    assert!(decode_frame_to_rgba8(0, 2, FrameEncoding::RawBgra, &[]).is_none());

    // Round-trip LaunchResult + RunExited.
    for frame in [
        AgentFrame::LaunchResult {
            req_id: 9,
            run_id: 42,
            outcome: LaunchOutcome::Started { pid: 1337 },
        },
        AgentFrame::LaunchResult {
            req_id: 10,
            run_id: 43,
            outcome: LaunchOutcome::Adopted { existing_run_id: 42 },
        },
        AgentFrame::LaunchResult {
            req_id: 11,
            run_id: 44,
            outcome: LaunchOutcome::Failed {
                code: 2,
                message: String::from("file not found"),
            },
        },
        AgentFrame::RunExited {
            run_id: 42,
            exit_code: 0,
        },
    ] {
        let mut cdec = AgentStreamDecoder::new_client();
        cdec.push_bytes(&frame.encode()).unwrap();
        assert_eq!(cdec.pop_frame().unwrap(), Some(frame));
    }
}

#[test]
fn cross_module_host_and_guest_wire_and_event_constants_parity() {
    // 1. Verify exact constant equality between host `surface`/`window_protocol_v2` and guest `proto.rs`.
    assert_eq!(guest_proto::AGENT_STREAM_MAGIC, AGENT_STREAM_MAGIC);
    assert_eq!(guest_proto::EV_MOTION, MOTION);
    assert_eq!(guest_proto::EV_BUTTON, BUTTON);
    assert_eq!(guest_proto::EV_KEY, KEY);
    assert_eq!(guest_proto::EV_WHEEL, WHEEL);
    assert_eq!(guest_proto::EV_RESIZE, RESIZE);
    assert_eq!(guest_proto::EV_FOCUS, FOCUS);
    assert_eq!(guest_proto::EV_CLOSE_REQUEST, CLOSE_REQUEST);
    assert_eq!(guest_proto::EV_POINTER_LEAVE, POINTER_LEAVE);
    assert_eq!(guest_proto::CAP_FRAME_REQUEST, CAP_FRAME_REQUEST);
    assert_eq!(guest_proto::FIRST_PROOF_AGENT_CAPS, FIRST_PROOF_HOST_CAPS);
    assert_eq!(guest_proto::MSG_WIN_FRAME_V2, MSG_WIN_FRAME_V2);
    assert_eq!(guest_proto::REQUEST_SHIFT, REQUEST_SHIFT);

    // 2. Host encodes every Host->Guest frame; actual guest `HostFrameDecoder` decodes them!
    let mut gdec = guest_proto::HostFrameDecoder::new();
    let host_frames = [
        AgentFrame::HelloAck {
            agent_gen: 9,
            caps: FIRST_PROOF_HOST_CAPS,
        },
        AgentFrame::WinMapped {
            local_win_id: 3,
            host_id: 42,
            host_token: 0xDEAD_1234,
            min_commit_seq: 17,
        },
        AgentFrame::WinEvent {
            kind: KEY,
            a: 30,
            b: 1,
            local_win_id: 3,
            host_token: 0xDEAD_1234,
            scale_milli: 1000,
            state_flags: 1,
        },
        AgentFrame::WinEvent {
            kind: WHEEL,
            a: 5,
            b: 2,
            local_win_id: 3,
            host_token: 0xDEAD_1234,
            scale_milli: 1000,
            state_flags: 0,
        },
        AgentFrame::WinEvent {
            kind: RESIZE,
            a: 1024,
            b: 768,
            local_win_id: 3,
            host_token: 0xDEAD_1234,
            scale_milli: 1000,
            state_flags: 1,
        },
        AgentFrame::WinEvent {
            kind: FOCUS,
            a: 1,
            b: 0,
            local_win_id: 3,
            host_token: 0xDEAD_1234,
            scale_milli: 1000,
            state_flags: 1,
        },
        AgentFrame::WinEvent {
            kind: CLOSE_REQUEST,
            a: 0,
            b: 0,
            local_win_id: 3,
            host_token: 0xDEAD_1234,
            scale_milli: 0,
            state_flags: 0,
        },
        AgentFrame::LaunchApp {
            req_id: 5,
            run_id: 77,
            exe_path: String::from("C:\\Program Files\\Test\\привет.exe"),
            args: vec![String::from("doc—αβγ.txt")],
            working_dir: String::from("C:\\Users\\s"),
        },
        AgentFrame::Heartbeat { millis: 12345 },
        AgentFrame::Look { dark: true },
        AgentFrame::Look { dark: false },
    ];
    let mut wire_h2g = Vec::new();
    for f in &host_frames {
        wire_h2g.extend_from_slice(&f.encode());
    }
    // Feed in 3-byte chunks matching Codex's adversarial chunk-split harness.
    for chunk in wire_h2g.chunks(3) {
        gdec.push(chunk);
    }
    assert_eq!(
        gdec.pop().unwrap(),
        Some(guest_proto::HostFrame::HelloAck {
            agent_gen: 9,
            caps: FIRST_PROOF_HOST_CAPS
        })
    );
    assert_eq!(
        gdec.pop().unwrap(),
        Some(guest_proto::HostFrame::WinMapped {
            local_win_id: 3,
            host_id: 42,
            host_token: 0xDEAD_1234,
            min_commit_seq: 17
        })
    );
    // Verify KEY decoded as EV_KEY (not EV_WHEEL!), WHEEL as EV_WHEEL, RESIZE as EV_RESIZE, FOCUS as EV_FOCUS!
    for (exp_kind, exp_a, exp_b) in [
        (guest_proto::EV_KEY, 30, 1),
        (guest_proto::EV_WHEEL, 5, 2),
        (guest_proto::EV_RESIZE, 1024, 768),
        (guest_proto::EV_FOCUS, 1, 0),
        (guest_proto::EV_CLOSE_REQUEST, 0, 0),
    ] {
        match gdec.pop().unwrap() {
            Some(guest_proto::HostFrame::WinEvent { kind, a, b, .. }) => {
                assert_eq!((kind, a, b), (exp_kind, exp_a, exp_b));
            }
            other => panic!("unexpected guest frame: {other:?}"),
        }
    }
    assert_eq!(
        gdec.pop().unwrap(),
        Some(guest_proto::HostFrame::LaunchApp {
            req_id: 5,
            run_id: 77,
            exe_path: String::from("C:\\Program Files\\Test\\привет.exe"),
            args: vec![String::from("doc—αβγ.txt")],
            working_dir: String::from("C:\\Users\\s"),
        })
    );
    assert_eq!(
        gdec.pop().unwrap(),
        Some(guest_proto::HostFrame::Heartbeat { millis: 12345 })
    );
    assert_eq!(gdec.pop().unwrap(), Some(guest_proto::HostFrame::Look { dark: true }));
    assert_eq!(gdec.pop().unwrap(), Some(guest_proto::HostFrame::Look { dark: false }));
    assert_eq!(gdec.pop().unwrap(), None);

    // 3. Actual guest `proto.rs` encodes Guest->Host frames; host `AgentStreamDecoder` decodes them in 7-byte chunks!
    let mut wire_g2h = Vec::new();
    wire_g2h.extend_from_slice(&guest_proto::AGENT_STREAM_MAGIC);
    let gp = guest_proto::WindowContinuityProof {
        hwnd: 0x7001,
        pid: 4444,
        process_create_time_100ns: 987654321,
        win_token_prop: 0xC4A0_0000_0000_0003,
    };
    let gmeta = guest_proto::WindowMetaV2 {
        op: guest_proto::META_OP_MAP,
        local_win_id: 3,
        parent_local_id: 0,
        launch_id: 77,
        kind: guest_proto::WIN_KIND_NORMAL,
        modal_scope: guest_proto::MODAL_SCOPE_NONE,
        flags: guest_proto::META_FLAG_RESIZABLE,
        host_token: 0,
        title: guest_proto::copy_c_utf8("Notepad"),
        app_id: guest_proto::copy_c_utf8("notepad.exe"),
    };
    wire_g2h.extend_from_slice(&guest_proto::encode_hello(1, 0xCAFE, 99, &[(77, gp)], &[]));
    wire_g2h.extend_from_slice(&guest_proto::encode_session_state(
        guest_proto::GuestSessionState::DesktopReadyUnlocked,
        1,
        0xCAFE,
    ));
    wire_g2h.extend_from_slice(&guest_proto::encode_win_meta(&gmeta, gp));
    let bgra = [0x11u8, 0x22, 0x33, 0xFF].repeat(257);
    let rle = guest_proto::encode_rle_bgra(&bgra);
    wire_g2h.extend_from_slice(&guest_proto::encode_win_frame(
        3,
        0xDEAD_1234,
        6,
        257,
        1,
        guest_proto::FrameEncoding::RleBgra,
        &rle,
    ));
    wire_g2h.extend_from_slice(&guest_proto::encode_win_frame_v2(
        3,
        0xDEAD_1234,
        7,
        257,
        1,
        guest_proto::FrameEncoding::RleBgra,
        42,
        &rle,
    ));
    wire_g2h.extend_from_slice(&guest_proto::encode_launch_started(5, 77, 4444));
    wire_g2h.extend_from_slice(&guest_proto::encode_run_exited(77, 0));
    wire_g2h.extend_from_slice(&guest_proto::encode_heartbeat_ack(12345));

    let mut hdec = AgentStreamDecoder::new_host();
    for chunk in wire_g2h.chunks(7) {
        hdec.push_bytes(chunk).unwrap();
    }
    assert!(matches!(hdec.pop_frame().unwrap(), Some(AgentFrame::Hello { .. })));
    assert!(matches!(
        hdec.pop_frame().unwrap(),
        Some(AgentFrame::SessionState {
            state: GuestSessionState::DesktopReadyUnlocked,
            ..
        })
    ));
    assert!(matches!(
        hdec.pop_frame().unwrap(),
        Some(AgentFrame::WinMeta { .. })
    ));
    assert!(matches!(
        hdec.pop_frame().unwrap(),
        Some(AgentFrame::WinFrame {
            commit_seq: 6,
            width: 257,
            height: 1,
            request: 0,
            ..
        })
    ));
    assert!(matches!(
        hdec.pop_frame().unwrap(),
        Some(AgentFrame::WinFrame {
            commit_seq: 7,
            width: 257,
            height: 1,
            request: 42,
            ..
        })
    ));
    assert!(matches!(
        hdec.pop_frame().unwrap(),
        Some(AgentFrame::LaunchResult {
            outcome: LaunchOutcome::Started { pid: 4444 },
            ..
        })
    ));
    assert!(matches!(
        hdec.pop_frame().unwrap(),
        Some(AgentFrame::RunExited { run_id: 77, exit_code: 0 })
    ));
    assert!(matches!(
        hdec.pop_frame().unwrap(),
        Some(AgentFrame::HeartbeatAck { millis: 12345 })
    ));
    assert_eq!(hdec.pop_frame().unwrap(), None);

    // 4. Incompressible 3000x1600 alternating-pixel window stays within 16 MiB wire cap via
    //    `select_wire_frame` and decodes cleanly on host `AgentStreamDecoder` without `PayloadTooLarge`.
    let w = 3000u32;
    let h = 1600u32;
    let mut noisy = Vec::with_capacity((w as usize) * (h as usize) * 4);
    for i in 0..(w as usize) * (h as usize) {
        if i % 2 == 0 {
            noisy.extend_from_slice(&[0x10, 0x20, 0x30, 0xFF]);
        } else {
            noisy.extend_from_slice(&[0xE0, 0xD0, 0xC0, 0xFF]);
        }
    }
    let (fw, fh, fenc, fdata) = guest_proto::select_wire_frame(w, h, &noisy).expect("bounded");
    let frame_wire = guest_proto::encode_win_frame(3, 0xDEAD_1234, 7, fw, fh, fenc, &fdata);
    hdec.push_bytes(&frame_wire).expect("within 16 MiB wire cap");
    match hdec.pop_frame().expect("decodes without PayloadTooLarge") {
        Some(AgentFrame::WinFrame {
            width,
            height,
            encoding,
            data,
            ..
        }) => {
            assert_eq!((width, height), (fw, fh));
            let rgba = decode_frame_to_rgba8(width, height, encoding, &data)
                .expect("host decodes downsampled frame cleanly");
            assert_eq!(rgba.len(), (width as usize) * (height as usize) * 4);
        }
        other => panic!("expected WinFrame, got {other:?}"),
    }
}

#[test]
fn fresh_helper_restart_reconciles_surviving_app_and_resumes_commit_seq_for_first_fresh_paint() {
    let mut ctrl = WindowsEnvController::new(EnvId(1));
    let mut table = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let s1 = SessionGen(1);
    let a1 = AgentGen(1);
    let a2 = AgentGen(2);
    let run_id = RunId(77);

    // 1. Helper 1 connects, unlocks desktop, maps Notepad (run_id=77, local_win_id=3), paints seq 1..=5.
    ctrl.on_agent_connected(s1, a1);
    assert!(ctrl.on_desktop_ready(s1, a1, true));

    let proof = WindowContinuityProof {
        hwnd: 0xABCD,
        pid: 8001,
        process_create_time_100ns: 555_555,
        win_token_prop: 0xC4A0_0000_0000_0003,
    };
    let gmeta = guest_proto::WindowMetaV2 {
        op: guest_proto::META_OP_MAP,
        local_win_id: 3,
        parent_local_id: 0,
        launch_id: 77,
        kind: guest_proto::WIN_KIND_NORMAL,
        modal_scope: guest_proto::MODAL_SCOPE_NONE,
        flags: guest_proto::META_FLAG_RESIZABLE,
        host_token: 0,
        title: guest_proto::copy_c_utf8("Untitled - Notepad"),
        app_id: guest_proto::copy_c_utf8("notepad.exe"),
    };
    let meta = WindowMetaV2::from_bytes(&gmeta.encode_200()).unwrap();
    let (host_id, host_token) = match table.handle_meta(&meta, || HostWindowId(100)) {
        MetaResultV2::Mapped {
            host_id,
            host_token,
        } => (host_id, host_token),
        other => panic!("expected Mapped, got {other:?}"),
    };
    ctrl.register_mapped_window(host_id, run_id, s1, proof);

    for seq in 1..=5u64 {
        let desc = PresentV2 {
            version: WM_V2_VERSION,
            local_win_id: 3,
            host_token,
            commit_seq: seq,
            pixels_gva: 1,
            pixel_format: PixelFormatV2::Xrgb8888 as u32,
            stride_bytes: 8,
            raster_w: 2,
            raster_h: 2,
            logical_buffer_w: 2,
            logical_buffer_h: 2,
            geom_x: 0,
            geom_y: 0,
            geom_w: 2,
            geom_h: 2,
            opaque_flags: PRESENT_FLAG_OPAQUE,
            request: 0,
        };
        assert_eq!(
            table.present(&desc, vec![seq as u8; 16]),
            PresentResultV2::Accepted {
                host_id,
                commit_seq: seq
            }
        );
    }
    assert_eq!(table.by_host_id(host_id).unwrap().newest_accepted_seq, 5);

    // 2. Helper 1 dies and a brand-new Helper 2 starts fresh with commit_seq = 0 and empty Job map,
    //    recovering `(run_id = 77, proof)` from `CRANOS_RUN_ID` + `CRANOS_WIN_TOKEN` HWND props!
    ctrl.on_agent_disconnected();
    let summary = ctrl.on_agent_reconnected(s1, a2, &[(run_id, proof)], &[]);
    assert_eq!(summary.survived_host_ids, vec![host_id]);
    assert!(summary.retired_host_ids.is_empty());
    assert!(ctrl.on_desktop_ready(s1, a2, true));

    // Host sends `WinMapped { min_commit_seq: 5 }` to Helper 2; Helper 2 decodes it via guest_proto!
    let min_seq = table.by_host_id(host_id).unwrap().newest_accepted_seq;
    assert_eq!(min_seq, 5);
    let win_mapped = AgentFrame::WinMapped {
        local_win_id: 3,
        host_id: host_id.0,
        host_token,
        min_commit_seq: min_seq,
    };
    let mut gdec = guest_proto::HostFrameDecoder::new();
    gdec.push(&win_mapped.encode());
    let mut helper2_commit_seq = 0u64;
    match gdec.pop().unwrap() {
        Some(guest_proto::HostFrame::WinMapped {
            local_win_id,
            host_token: tok,
            min_commit_seq,
            ..
        }) => {
            assert_eq!(local_win_id, 3);
            assert_eq!(tok, host_token);
            assert_eq!(min_commit_seq, 5);
            helper2_commit_seq = helper2_commit_seq.max(min_commit_seq);
        }
        other => panic!("expected WinMapped, got {other:?}"),
    }

    // Confirm an unresumed `commit_seq = 1` WOULD have been dropped, while resumed `min_seq + 1 = 6`
    // is accepted immediately and latches as the new front frame!
    let stale_desc = PresentV2 {
        version: WM_V2_VERSION,
        local_win_id: 3,
        host_token,
        commit_seq: 1,
        pixels_gva: 1,
        pixel_format: PixelFormatV2::Xrgb8888 as u32,
        stride_bytes: 8,
        raster_w: 2,
        raster_h: 2,
        logical_buffer_w: 2,
        logical_buffer_h: 2,
        geom_x: 0,
        geom_y: 0,
        geom_w: 2,
        geom_h: 2,
        opaque_flags: PRESENT_FLAG_OPAQUE,
        request: 0,
    };
    assert_eq!(
        table.present(&stale_desc, vec![0x11; 16]),
        PresentResultV2::DroppedOutOfOrder
    );

    helper2_commit_seq += 1;
    let fresh_desc = PresentV2 {
        commit_seq: helper2_commit_seq,
        ..stale_desc
    };
    assert_eq!(
        table.present(&fresh_desc, vec![0x99; 16]),
        PresentResultV2::Accepted {
            host_id,
            commit_seq: 6
        }
    );
    let latched = table.latch_front(host_id).expect("latched fresh frame");
    assert_eq!(latched.commit_seq, 6);
    assert_eq!(latched.pixels[0], 0x99);
}

#[test]
fn a_program_that_the_ended_guest_did_not_get_waits_for_the_next_guest() {
    let mut inbox = WindowsLaunchInbox::new();
    let open = |inbox: &mut WindowsLaunchInbox, name: &str| {
        inbox.enqueue(name.into(), format!("{name}.exe"), vec!["a.txt".into()], "C:\\Docs".into())
    };
    let ready = |env| {
        let mut ctrl = WindowsEnvController::new(EnvId(env));
        ctrl.on_agent_connected(SessionGen(1), AgentGen(1));
        assert!(ctrl.on_desktop_ready(SessionGen(1), AgentGen(1), true));
        ctrl
    };
    let mut old = ready(1);
    let opened = open(&mut inbox, "Editor");
    let waits = open(&mut inbox, "Viewer");
    assert_eq!(inbox.dispatch_next(&mut old, |_| true), Some(opened));
    inbox.guest_ended();
    assert!(inbox.pending().map(|(run, _)| run).eq([waits]));

    let later = open(&mut inbox, "Player");
    let mut new = ready(2);
    for (run, name) in [(waits, "Viewer.exe"), (later, "Player.exe")] {
        let sent = inbox.dispatch_next(&mut new, |cmd| {
            assert_eq!((cmd.exe_path.as_str(), cmd.args.len(), cmd.working_dir.as_str()), (name, 1, "C:\\Docs"));
            true
        });
        assert_eq!(sent, Some(run));
    }
    assert_eq!(inbox.dispatch_next(&mut new, |_| true), None);
}

#[test]
fn cancelling_a_pending_launch_keeps_only_its_sibling_on_the_guest_stream() {
    let mut bridge = GuestEthBridge::new(GUEST_MAC);
    let mut srv = LocalTcpServer::new(WIN_AGENT_TCP_PORT);
    handshake_guest(&mut bridge, &mut srv, 52000, 4000, 1_000);
    let mut ctrl = WindowsEnvController::new(EnvId(9));
    let mut inbox = WindowsLaunchInbox::new();
    let mut launch = |arg: &str| {
        inbox.enqueue(
            "Editor".into(),
            "editor.exe".into(),
            vec![arg.into()],
            "C:\\Docs".into(),
        )
    };
    let first = launch("one.txt");
    let second = launch("two.txt");
    inbox.sync(&mut ctrl);
    let req = ctrl.queued_launches()[1].req_id;
    ctrl.on_agent_connected(SessionGen(1), AgentGen(1));
    assert!(ctrl.on_desktop_ready(SessionGen(1), AgentGen(1), true));
    assert!(inbox.cancel(first));
    while ctrl.peek_ready_launch().is_some() {
        let sent = inbox.dispatch_next(&mut ctrl, |cmd| {
            srv.send_normal(&AgentFrame::from(cmd).encode(), 3_000)
        });
        assert_eq!(sent, Some(second));
        assert_eq!(inbox.label_for_window(second.0 as u32), Some("Editor"));
    }
    assert!(!inbox.cancel(second));
    bridge.drain_local_tcp(&mut srv);
    let mut guest = guest_proto::HostFrameDecoder::new();
    while let Some(eth) = bridge.pop_local_rx() {
        let (_, _, _, _, _, _, payload) = parse_eth_tcp(&eth);
        guest.push(&payload);
    }
    assert_eq!(
        guest.pop().unwrap(),
        Some(guest_proto::HostFrame::LaunchApp {
            req_id: req.0,
            run_id: second.0,
            exe_path: "editor.exe".into(),
            args: vec!["two.txt".into()],
            working_dir: "C:\\Docs".into(),
        })
    );
    assert_eq!(guest.pop().unwrap(), None);
}

#[test]
fn guest_failure_names_only_the_matching_host_app_once() {
    let mut ctrl = WindowsEnvController::new(EnvId(9));
    ctrl.on_agent_connected(SessionGen(1), AgentGen(1));
    assert!(ctrl.on_desktop_ready(SessionGen(1), AgentGen(1), true));
    let mut inbox = WindowsLaunchInbox::new();
    let editor = inbox.enqueue("Editor".into(), "edit.exe".into(), vec![], String::new());
    let viewer = inbox.enqueue(
        "Viewer".into(),
        "missing.exe".into(),
        vec!["private.txt".into()],
        String::new(),
    );
    inbox.sync(&mut ctrl);
    let a = ctrl.queued_launches()[0].req_id.0;
    let b = ctrl.queued_launches()[1].req_id.0;
    assert!(!inbox.record_result(RequestId(b), viewer, true));
    assert_eq!(inbox.dispatch_next(&mut ctrl, |_| true), Some(editor));
    assert_eq!(inbox.dispatch_next(&mut ctrl, |_| true), Some(viewer));

    let mut decoder = AgentStreamDecoder::new_host();
    decoder.push_bytes(&AGENT_STREAM_MAGIC).unwrap();
    let mut deliver = |bytes: Vec<u8>| {
        decoder.push_bytes(&bytes).unwrap();
        let Some(AgentFrame::LaunchResult {
            req_id,
            run_id,
            outcome,
        }) = decoder.pop_frame().unwrap()
        else {
            panic!("expected a launch result")
        };
        inbox.record_result(
            RequestId(req_id),
            RunId(run_id),
            matches!(outcome, LaunchOutcome::Failed { .. }),
        )
    };
    let fail = |req, run| guest_proto::encode_launch_failed(req, run, 2, "C:\\Docs\\private.txt");
    assert!(!deliver(fail(a, viewer.0)));
    assert!(!deliver(fail(b, viewer.0 + (1 << 32))));
    assert!(deliver(fail(b, viewer.0)));
    assert!(!deliver(fail(b, viewer.0)));
    assert!(deliver(guest_proto::encode_launch_started(a, editor.0, 99)));
    assert!(!deliver(fail(a, editor.0)));
    assert_eq!(inbox.label_for_window(editor.0 as u32), Some("Editor"));
    assert_eq!(inbox.label_for_window(viewer.0 as u32), None);
    assert_eq!(
        inbox.take_failure_notice().as_deref(),
        Some("Viewer did not start")
    );
    assert_eq!(inbox.take_failure_notice(), None);
}

#[test]
fn coalesced_35_frames_drain_across_polls_without_new_tcp_bytes_and_backpressure_preserves_launch() {
    let mut bridge = GuestEthBridge::new(GUEST_MAC);
    let mut srv = LocalTcpServer::new(WIN_AGENT_TCP_PORT);
    let mut dec = AgentStreamDecoder::new_host();
    let (mut cseq, mut sseq) = handshake_guest(&mut bridge, &mut srv, 52000, 4000, 1_000);

    // 1. Send 35 complete Heartbeat frames coalesced into ONE TCP segment.
    let mut burst = Vec::new();
    burst.extend_from_slice(&AGENT_STREAM_MAGIC);
    for i in 1..=35u64 {
        burst.extend_from_slice(&AgentFrame::Heartbeat { millis: i }.encode());
    }
    let seg = build_guest_tcp_eth(
        52000,
        WIN_AGENT_TCP_PORT,
        cseq,
        sseq,
        TCP_ACK | TCP_PSH,
        65535,
        &[],
        &burst,
    );
    cseq = cseq.wrapping_add(burst.len() as u32);
    bridge.handle_tx_frame_with_tcp(&seg, Some(&mut srv), 2_000, |_| false);
    while bridge.pop_local_rx().is_some() {}

    // Poll #1 reads TCP bytes and caps frame drain at 32 frames; TCP now has 0 unread bytes!
    let chunk = srv.take_rx_bytes(256 * 1024);
    assert!(!srv.has_rx_bytes());
    dec.push_bytes(&chunk).unwrap();
    let mut drained = Vec::new();
    for _ in 0..32 {
        if let Some(f) = dec.pop_frame().unwrap() {
            drained.push(f);
        }
    }
    assert_eq!(drained.len(), 32);
    assert!(dec.buffered_bytes() > 0);
    // Poll #2 drains remaining 3 buffered frames even though `srv.has_rx_bytes() == false`!
    assert!(!srv.has_rx_bytes());
    while let Some(f) = dec.pop_frame().unwrap() {
        drained.push(f);
    }
    assert_eq!(drained.len(), 35);
    assert_eq!(drained[34], AgentFrame::Heartbeat { millis: 35 });

    // 2. Fill `LocalTcpServer` normal TX buffer (512 KiB) under a 0-window peer so `send_normal`
    //    returns `false`, proving `peek_ready_launch` / `pop_ready_launch` never drops a launch!
    let zero_win = build_guest_tcp_eth(52000, WIN_AGENT_TCP_PORT, cseq, sseq, TCP_ACK, 0, &[], &[]);
    bridge.handle_tx_frame_with_tcp(&zero_win, Some(&mut srv), 3_000, |_| false);
    let filler = vec![0x41u8; 64 * 1024];
    while srv.send_normal(&filler, 3_000) {}

    let mut ctrl = WindowsEnvController::new(EnvId(9));
    ctrl.on_agent_connected(SessionGen(1), AgentGen(1));
    assert!(ctrl.on_desktop_ready(SessionGen(1), AgentGen(1), true));
    let req_id = ctrl.enqueue_app_launch(RunId(88), "calc.exe", vec![], "");
    let encoded = {
        let l = ctrl.peek_ready_launch().expect("launch pending");
        AgentFrame::LaunchApp {
            req_id: l.req_id.0,
            run_id: l.run_id.0,
            exe_path: l.exe_path.clone(),
            args: l.args.clone(),
            working_dir: l.working_dir.clone(),
        }
        .encode()
    };
    // TX buffer full -> returns false, launch MUST remain pending in `ctrl`!
    assert!(!srv.send_normal(&encoded, 3_000));
    assert_eq!(ctrl.peek_ready_launch().map(|l| l.req_id), Some(req_id));

    // Reopen peer window & ACK drained filler bytes so TX buffer clears, then pending launch sends!
    let mut now = 4_000u64;
    for _ in 0..64 {
        let ack = build_guest_tcp_eth(52000, WIN_AGENT_TCP_PORT, cseq, sseq, TCP_ACK, 4096, &[], &[]);
        bridge.handle_tx_frame_with_tcp(&ack, Some(&mut srv), now, |_| false);
        bridge.drain_local_tcp(&mut srv);
        while let Some(eth) = bridge.pop_local_rx() {
            let (_, _, seg_seq, _, _, _, payload) = parse_eth_tcp(&eth);
            if !payload.is_empty() && seg_seq == sseq {
                sseq = sseq.wrapping_add(payload.len() as u32);
            }
        }
        now += 1_000;
        if srv.send_normal(&encoded, now) {
            let popped = ctrl.pop_ready_launch().expect("pop after send_normal ok");
            assert_eq!(popped.req_id, req_id);
            break;
        }
    }
    assert!(ctrl.peek_ready_launch().is_none());
}

#[test]
fn windows_resize_request_end_to_end_backpressure_refused_resize_and_reconnect() {
    use std::io::{self, Write};

    struct OneByteBackpressureWriter {
        remaining_writes: usize,
        chunk: usize,
        out: Vec<u8>,
    }
    impl Write for OneByteBackpressureWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.remaining_writes == 0 {
                return Err(io::Error::from(io::ErrorKind::WouldBlock));
            }
            self.remaining_writes -= 1;
            let n = buf.len().min(self.chunk);
            self.out.extend_from_slice(&buf[..n]);
            Ok(n)
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    // Truncated MSG_WIN_FRAME_V2 (32-byte legacy prefix without the 4-byte request field) fails.
    assert_eq!(
        AgentFrame::decode(MSG_WIN_FRAME_V2, &[0u8; 32]),
        Err(StreamError::MalformedPayload)
    );

    // Full host <-> guest resize lifecycle:
    // WindowSurfaceTableV2 -> AgentFrame::WinEvent -> guest HostFrameDecoder -> WinEventQueue
    // -> ResizeAckTracker -> encode_win_frame_header_for_caps -> OutboundTxQueue -> Host decoder
    // -> WindowSurfaceTableV2::present.
    let mut table = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let gmeta = guest_proto::WindowMetaV2 {
        op: guest_proto::META_OP_MAP,
        local_win_id: 1,
        parent_local_id: 0,
        launch_id: 9,
        kind: guest_proto::WIN_KIND_DIALOG,
        modal_scope: guest_proto::MODAL_SCOPE_NONE,
        flags: guest_proto::META_FLAG_CSD | guest_proto::META_FLAG_RESIZABLE,
        host_token: 0,
        title: guest_proto::copy_c_utf8("Save As"),
        app_id: guest_proto::copy_c_utf8("notepad.exe"),
    };
    let meta = WindowMetaV2::from_bytes(&gmeta.encode_200()).unwrap();
    let (host_id, host_token) = match table.handle_meta(&meta, || HostWindowId(500)) {
        MetaResultV2::Mapped {
            host_id,
            host_token,
        } => (host_id, host_token),
        other => panic!("expected Mapped, got {other:?}"),
    };
    assert!(table.by_host_id(host_id).unwrap().has_frame, "Windows draws the title bar");
    assert!(table.set_window_numbered_resizes(host_id, true));

    let negotiated_caps = guest_proto::FIRST_PROOF_AGENT_CAPS & FIRST_PROOF_HOST_CAPS;
    assert_ne!(negotiated_caps & CAP_FRAME_REQUEST, 0);

    let mut host_dec = AgentStreamDecoder::new_host();
    let mut guest_dec = guest_proto::HostFrameDecoder::new();
    let mut ev_q = guest_proto::WinEventQueue::new();
    let mut tx_q = guest_proto::OutboundTxQueue::new();
    let mut tracker = guest_proto::ResizeAckTracker::new();
    let mut commit_seq = 0u64;
    let mut last_sig: Option<guest_proto::FrameSignature> = None;

    tx_q.push_control(guest_proto::AGENT_STREAM_MAGIC.to_vec());

    let solid_bgra = |w: u32, h: u32, b: u8| -> Vec<u8> {
        [b, 0x40, 0x80, 0xFF].repeat((w as usize) * (h as usize))
    };

    // Helper: capture + enqueue on guest side using exact main.rs logic.
    let enqueue_capture = |w: u32,
                           h: u32,
                           px: &[u8],
                           caps: u32,
                           tracker: &mut guest_proto::ResizeAckTracker,
                           last_sig: &mut Option<guest_proto::FrameSignature>,
                           commit_seq: &mut u64,
                           tx_q: &mut guest_proto::OutboundTxQueue|
     -> bool {
        let req = tracker.applied_request();
        let prev = if tracker.needs_ack() { None } else { *last_sig };
        let Some(frame) = guest_proto::encode_changed_frame(w, h, px, prev) else {
            return false;
        };
        let sig = frame.signature();
        let force = tracker.should_force_send(req);
        if !force && *last_sig == Some(sig) {
            return false;
        }
        let next_seq = commit_seq.saturating_add(1);
        let hdr = guest_proto::encode_win_frame_header_for_caps(
            1,
            host_token,
            next_seq,
            frame.wire_width,
            frame.wire_height,
            frame.encoding,
            req,
            caps,
            frame.data.len(),
        );
        if tx_q.enqueue_win_frame(1, hdr, frame.data) {
            tracker.record_enqueued(req);
            *last_sig = Some(sig);
            *commit_seq = next_seq;
            true
        } else {
            false
        }
    };

    // Initial dialog frame 300x200.
    let px_300 = solid_bgra(300, 200, 0x10);
    assert!(enqueue_capture(
        300,
        200,
        &px_300,
        negotiated_caps,
        &mut tracker,
        &mut last_sig,
        &mut commit_seq,
        &mut tx_q
    ));
    let mut wire = OneByteBackpressureWriter {
        remaining_writes: 64,
        chunk: 4096,
        out: Vec::new(),
    };
    tx_q.flush_nonblocking(&mut wire, 1024 * 1024).unwrap();
    host_dec.push_bytes(&wire.out).unwrap();
    wire.out.clear();
    let Some(AgentFrame::WinFrame {
        commit_seq: seq0,
        width,
        height,
        encoding,
        request,
        data,
        ..
    }) = host_dec.pop_frame().unwrap()
    else {
        panic!("expected initial WinFrame");
    };
    assert_eq!(request, 0);
    let rgba = decode_frame_to_rgba8(width, height, encoding, &data).unwrap();
    let desc0 = PresentV2 {
        version: WM_V2_VERSION,
        local_win_id: 1,
        host_token,
        commit_seq: seq0,
        pixels_gva: 1,
        pixel_format: PixelFormatV2::Xrgb8888 as u32,
        stride_bytes: width * 4,
        raster_w: width,
        raster_h: height,
        logical_buffer_w: width,
        logical_buffer_h: height,
        geom_x: 0,
        geom_y: 0,
        geom_w: width,
        geom_h: height,
        opaque_flags: PRESENT_FLAG_OPAQUE,
        request,
    };
    assert!(matches!(table.present(&desc0, rgba), PresentResultV2::Accepted { .. }));
    assert_eq!(table.by_host_id(host_id).unwrap().chosen_size(), Some((300, 200)));

    // Desktop requests 640x480; dialog refuses completely (stays 300x200 with IDENTICAL pixels).
    // Meanwhile 1 byte of backpressure sits on a preceding control frame so the first forced reply
    // stays queued in OutboundTxQueue when a subsequent changed frame replaces it!
    assert!(table.push_event(host_id, RESIZE, 640, 480, 1000, STATE_ACTIVATED));
    let host_ev = table.poll_event();
    let wire_ev = AgentFrame::WinEvent {
        kind: host_ev.kind(),
        a: host_ev.a(),
        b: host_ev.b(),
        local_win_id: host_ev.local_win_id(),
        host_token: host_ev.r8,
        scale_milli: host_ev.r9,
        state_flags: host_ev.r10,
    };
    let expected_req = (host_ev.r10 >> REQUEST_SHIFT) as u32;
    assert_ne!(expected_req, 0);

    guest_dec.push(&wire_ev.encode());
    match guest_dec.pop().unwrap() {
        Some(guest_proto::HostFrame::WinEvent {
            kind,
            a,
            b,
            local_win_id,
            host_token: tok,
            state_flags,
            ..
        }) => {
            ev_q.push(guest_proto::QueuedWinEvent {
                kind,
                a,
                b,
                local_win_id,
                host_token: tok,
                state_flags,
            });
        }
        other => panic!("expected WinEvent, got {other:?}"),
    }
    let batch = ev_q.pop_tick_batch(32);
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].resize_request(), expected_req);
    tracker.record_applied_state_flags(batch[0].state_flags);
    assert!(tracker.needs_ack());

    // Push a control frame and write EXACTLY 1 byte before WouldBlock!
    tx_q.push_control(guest_proto::encode_heartbeat_ack(999));
    wire.remaining_writes = 1;
    wire.chunk = 1;
    assert_eq!(tx_q.flush_nonblocking(&mut wire, 4096).unwrap(), 1);

    // First forced reply: identical pixels at 300x200 MUST enqueue (commit_seq = 2, request = req).
    assert!(enqueue_capture(
        300,
        200,
        &px_300,
        negotiated_caps,
        &mut tracker,
        &mut last_sig,
        &mut commit_seq,
        &mut tx_q
    ));
    assert!(!tracker.needs_ack());
    // While still idle with identical pixels, no second forced frame is emitted.
    assert!(!enqueue_capture(
        300,
        200,
        &px_300,
        negotiated_caps,
        &mut tracker,
        &mut last_sig,
        &mut commit_seq,
        &mut tx_q
    ));

    // Before byte 0 of the forced reply leaves TX, a changed paint arrives at 300x200 and replaces
    // the queued forced reply in OutboundTxQueue — it MUST still carry `expected_req`!
    let px_300_caret = solid_bgra(300, 200, 0x20);
    assert!(enqueue_capture(
        300,
        200,
        &px_300_caret,
        negotiated_caps,
        &mut tracker,
        &mut last_sig,
        &mut commit_seq,
        &mut tx_q
    ));
    assert_eq!(commit_seq, 3);

    // Release backpressure and inspect decoded frames at host receiver.
    wire.remaining_writes = 64;
    wire.chunk = 4096;
    tx_q.flush_nonblocking(&mut wire, 1024 * 1024).unwrap();
    host_dec.push_bytes(&wire.out).unwrap();
    wire.out.clear();
    assert_eq!(
        host_dec.pop_frame().unwrap(),
        Some(AgentFrame::HeartbeatAck { millis: 999 })
    );
    let Some(AgentFrame::WinFrame {
        commit_seq: seq_rx,
        width,
        height,
        encoding,
        request: req_rx,
        data,
        ..
    }) = host_dec.pop_frame().unwrap()
    else {
        panic!("expected replacement WinFrame");
    };
    assert_eq!(host_dec.pop_frame().unwrap(), None);
    assert_eq!(seq_rx, 3, "changed frame replaced queued forced reply in place");
    assert_eq!(
        req_rx, expected_req,
        "replacement frame under 1-byte backpressure must still carry applied resize request"
    );

    let rgba_rx = decode_frame_to_rgba8(width, height, encoding, &data).unwrap();
    let desc_rx = PresentV2 {
        commit_seq: seq_rx,
        request: req_rx,
        ..desc0
    };
    assert!(matches!(
        table.present(&desc_rx, rgba_rx),
        PresentResultV2::Accepted { .. }
    ));
    // Open request is now closed! Dialog expanding its Details pane (320x260) immediately works.
    let px_320 = solid_bgra(320, 260, 0x30);
    assert!(enqueue_capture(
        320,
        260,
        &px_320,
        negotiated_caps,
        &mut tracker,
        &mut last_sig,
        &mut commit_seq,
        &mut tx_q
    ));
    tx_q.flush_nonblocking(&mut wire, 1024 * 1024).unwrap();
    host_dec.push_bytes(&wire.out).unwrap();
    wire.out.clear();
    let Some(AgentFrame::WinFrame {
        commit_seq: seq_exp,
        width: ew,
        height: eh,
        encoding: eenc,
        request: ereq,
        data: edata,
        ..
    }) = host_dec.pop_frame().unwrap()
    else {
        panic!("expected expanded WinFrame");
    };
    let desc_exp = PresentV2 {
        commit_seq: seq_exp,
        stride_bytes: ew * 4,
        raster_w: ew,
        raster_h: eh,
        logical_buffer_w: ew,
        logical_buffer_h: eh,
        geom_w: ew,
        geom_h: eh,
        request: ereq,
        ..desc0
    };
    let rgba_exp = decode_frame_to_rgba8(ew, eh, eenc, &edata).unwrap();
    assert!(matches!(
        table.present(&desc_exp, rgba_exp),
        PresentResultV2::Accepted { .. }
    ));
    assert_eq!(table.by_host_id(host_id).unwrap().chosen_size(), Some((320, 260)));

    // Reconnect with a pending desktop resize: host retires old request on surviving WinMapped,
    // new helper resets tracker, and user resizing dialog to 360x280 works before any new resize.
    assert!(table.push_event(host_id, RESIZE, 700, 500, 1000, STATE_ACTIVATED));
    let _lost_req = table.poll_event();
    assert!(table.set_window_numbered_resizes(host_id, true));
    tracker.reset();
    last_sig = None;
    let px_360 = solid_bgra(360, 280, 0x40);
    assert!(enqueue_capture(
        360,
        280,
        &px_360,
        negotiated_caps,
        &mut tracker,
        &mut last_sig,
        &mut commit_seq,
        &mut tx_q
    ));
    tx_q.flush_nonblocking(&mut wire, 1024 * 1024).unwrap();
    host_dec.push_bytes(&wire.out).unwrap();
    wire.out.clear();
    let Some(AgentFrame::WinFrame {
        commit_seq: seq_rec,
        width: rw,
        height: rh,
        encoding: renc,
        request: rreq,
        data: rdata,
        ..
    }) = host_dec.pop_frame().unwrap()
    else {
        panic!("expected post-reconnect WinFrame");
    };
    assert_eq!(rreq, 0);
    let rgba_rec = decode_frame_to_rgba8(rw, rh, renc, &rdata).unwrap();
    let desc_rec = PresentV2 {
        commit_seq: seq_rec,
        stride_bytes: rw * 4,
        raster_w: rw,
        raster_h: rh,
        logical_buffer_w: rw,
        logical_buffer_h: rh,
        geom_w: rw,
        geom_h: rh,
        request: rreq,
        ..desc0
    };
    assert!(matches!(
        table.present(&desc_rec, rgba_rec),
        PresentResultV2::Accepted { .. }
    ));
    assert_eq!(table.by_host_id(host_id).unwrap().chosen_size(), Some((360, 280)));

    // Session lock BEFORE helper dispatches a queued EV_RESIZE + EV_KEY:
    // helper drops both queued events (take_all_modifier_releases), resets its resize tracker, and
    // sends SessionState(Locked); host retires open resizes on lock while preserving numbered mode
    // so after unlock the first clean frame + user dialog expansion works immediately, AND a later
    // desktop resize still operates in numbered mode (or legacy mode if downgraded).
    let mut ctrl = WindowsEnvController::new(EnvId(1));
    ctrl.on_agent_connected(SessionGen(1), AgentGen(1));
    assert!(ctrl.on_desktop_ready(SessionGen(1), AgentGen(1), true));

    assert!(table.push_event(host_id, RESIZE, 640, 480, 1000, STATE_ACTIVATED));
    let lock_resize = table.poll_event();
    let lock_req = (lock_resize.r10 >> REQUEST_SHIFT) as u32;
    assert_ne!(lock_req, 0);
    ev_q.push(guest_proto::QueuedWinEvent {
        kind: lock_resize.kind(),
        a: lock_resize.a(),
        b: lock_resize.b(),
        local_win_id: lock_resize.local_win_id(),
        host_token: lock_resize.r8,
        state_flags: lock_resize.r10,
    });
    ev_q.push(guest_proto::QueuedWinEvent {
        kind: guest_proto::EV_KEY,
        a: 30,
        b: 1,
        local_win_id: 1,
        host_token,
        state_flags: 0,
    });

    // Windows locks before dispatch: helper clears frames, resets resize tracker, drops queue.
    tx_q.clear_frames();
    tracker.reset();
    last_sig = None;
    assert!(ev_q.take_all_modifier_releases().is_empty());
    assert!(ev_q.is_empty());
    tx_q.push_control(guest_proto::encode_session_state(
        guest_proto::GuestSessionState::Locked,
        1,
        0xCAFE,
    ));
    tx_q.flush_nonblocking(&mut wire, 1024 * 1024).unwrap();
    host_dec.push_bytes(&wire.out).unwrap();
    wire.out.clear();
    assert!(matches!(
        host_dec.pop_frame().unwrap(),
        Some(AgentFrame::SessionState {
            state: GuestSessionState::Locked,
            ..
        })
    ));
    // Host mirrors WinAgentHost::handle_frame(SessionState::Locked): lock controller + retire.
    ctrl.on_session_locked();
    assert!(table.set_window_numbered_resizes(host_id, true));

    // Windows unlocks: first clean 360x280 frame carries request=0, then user expands dialog to
    // 410x305 (also request=0) -> chosen_size MUST immediately become Some((410, 305)).
    tx_q.push_control(guest_proto::encode_session_state(
        guest_proto::GuestSessionState::DesktopReadyUnlocked,
        1,
        0xCAFE,
    ));
    assert!(enqueue_capture(
        360,
        280,
        &px_360,
        negotiated_caps,
        &mut tracker,
        &mut last_sig,
        &mut commit_seq,
        &mut tx_q
    ));
    tx_q.flush_nonblocking(&mut wire, 1024 * 1024).unwrap();
    host_dec.push_bytes(&wire.out).unwrap();
    wire.out.clear();
    assert!(matches!(
        host_dec.pop_frame().unwrap(),
        Some(AgentFrame::SessionState {
            state: GuestSessionState::DesktopReadyUnlocked,
            ..
        })
    ));
    assert!(ctrl.on_desktop_ready(SessionGen(1), AgentGen(1), true));
    let Some(AgentFrame::WinFrame {
        commit_seq: seq_u1,
        width: u1w,
        height: u1h,
        encoding: u1enc,
        request: u1req,
        data: u1data,
        ..
    }) = host_dec.pop_frame().unwrap()
    else {
        panic!("expected post-unlock WinFrame");
    };
    assert_eq!(u1req, 0);
    let rgba_u1 = decode_frame_to_rgba8(u1w, u1h, u1enc, &u1data).unwrap();
    let desc_u1 = PresentV2 {
        commit_seq: seq_u1,
        stride_bytes: u1w * 4,
        raster_w: u1w,
        raster_h: u1h,
        logical_buffer_w: u1w,
        logical_buffer_h: u1h,
        geom_w: u1w,
        geom_h: u1h,
        request: u1req,
        ..desc0
    };
    assert!(matches!(
        table.present(&desc_u1, rgba_u1),
        PresentResultV2::Accepted { .. }
    ));
    assert_eq!(table.by_host_id(host_id).unwrap().chosen_size(), None);

    let px_410 = solid_bgra(410, 305, 0x55);
    assert!(enqueue_capture(
        410,
        305,
        &px_410,
        negotiated_caps,
        &mut tracker,
        &mut last_sig,
        &mut commit_seq,
        &mut tx_q
    ));
    tx_q.flush_nonblocking(&mut wire, 1024 * 1024).unwrap();
    host_dec.push_bytes(&wire.out).unwrap();
    wire.out.clear();
    let Some(AgentFrame::WinFrame {
        commit_seq: seq_u2,
        width: u2w,
        height: u2h,
        encoding: u2enc,
        request: u2req,
        data: u2data,
        ..
    }) = host_dec.pop_frame().unwrap()
    else {
        panic!("expected post-unlock user-resized WinFrame");
    };
    assert_eq!(u2req, 0);
    let rgba_u2 = decode_frame_to_rgba8(u2w, u2h, u2enc, &u2data).unwrap();
    let desc_u2 = PresentV2 {
        commit_seq: seq_u2,
        stride_bytes: u2w * 4,
        raster_w: u2w,
        raster_h: u2h,
        logical_buffer_w: u2w,
        logical_buffer_h: u2h,
        geom_w: u2w,
        geom_h: u2h,
        request: u2req,
        ..desc0
    };
    assert!(matches!(
        table.present(&desc_u2, rgba_u2),
        PresentResultV2::Accepted { .. }
    ));
    assert_eq!(
        table.by_host_id(host_id).unwrap().chosen_size(),
        Some((410, 305)),
        "first own size after lock/unlock must succeed without a second desktop resize"
    );

    // Numbered mode remains intact after unlock: a new desktop resize still ignores 35 unnumbered
    // frames and closes cleanly on the matching request number.
    assert!(table.push_event(host_id, RESIZE, 640, 480, 1000, STATE_ACTIVATED));
    let post_lock_req = (table.poll_event().r10 >> REQUEST_SHIFT) as u32;
    assert_ne!(post_lock_req, 0);
    for _ in 0..35 {
        commit_seq += 1;
        let still = PresentV2 {
            commit_seq,
            request: 0,
            ..desc_u2
        };
        assert!(matches!(
            table.present(&still, vec![0x55; 410 * 305 * 4]),
            PresentResultV2::Accepted { .. }
        ));
    }
    assert_eq!(table.by_host_id(host_id).unwrap().chosen_size(), None);
    commit_seq += 1;
    let acked = PresentV2 {
        commit_seq,
        request: post_lock_req,
        ..desc_u2
    };
    assert!(matches!(
        table.present(&acked, vec![0x55; 410 * 305 * 4]),
        PresentResultV2::Accepted { .. }
    ));
    commit_seq += 1;
    let after_ack = PresentV2 {
        commit_seq,
        stride_bytes: 430 * 4,
        raster_w: 430,
        raster_h: 320,
        logical_buffer_w: 430,
        logical_buffer_h: 320,
        geom_w: 430,
        geom_h: 320,
        request: post_lock_req,
        ..desc0
    };
    assert!(matches!(
        table.present(&after_ack, vec![0x66; 430 * 320 * 4]),
        PresentResultV2::Accepted { .. }
    ));
    assert_eq!(table.by_host_id(host_id).unwrap().chosen_size(), Some((430, 320)));
}

#[test]
fn a_connection_from_the_disk_ends_with_the_right_numbers() {
    let mut bridge = GuestEthBridge::new(GUEST_MAC);
    let mut srv = LocalTcpServer::new(WIN_AGENT_TCP_PORT);
    handshake_guest(&mut bridge, &mut srv, 50_001, 1000, 10_000);
    assert!(srv.send_normal(&[7; 100], 20_000));
    while srv.pop_out_ipv4().is_some() {}
    let mut copy = LocalTcpServer::decode_end(&srv.encode_end()).unwrap();
    let mut end = |tcp: &mut LocalTcpServer| {
        tcp.force_reset();
        bridge.drain_local_tcp(tcp);
        let (from, to, seq, ack, flags, ..) = parse_eth_tcp(&bridge.pop_local_rx().expect("no reset"));
        (from, to, seq, ack, flags)
    };
    let wanted = end(&mut srv);
    assert_ne!(wanted.4 & TCP_RST, 0);
    assert_eq!(end(&mut copy), wanted);

    // Without a connection nothing goes to the guest.
    let mut closed = LocalTcpServer::decode_end(&LocalTcpServer::new(WIN_AGENT_TCP_PORT).encode_end()).unwrap();
    closed.force_reset();
    assert!(!closed.has_out_ipv4());
}

#[test]
fn a_connection_names_the_time_of_its_next_repeat() {
    let mut bridge = GuestEthBridge::new(GUEST_MAC);
    let mut srv = LocalTcpServer::new(WIN_AGENT_TCP_PORT);
    assert_eq!(srv.next_timer_ns(), None);
    let (cseq, sseq) = handshake_guest(&mut bridge, &mut srv, 50_100, 1_000, 10_000);
    assert_eq!(srv.next_timer_ns(), None, "the guest has everything");

    assert!(srv.send_urgent(b"four", 20_000));
    let mut last = 20_000;
    for repeats in 1..=3 {
        let due = srv.next_timer_ns().expect("the guest did not answer");
        assert!(due > last);
        assert!(!srv.poll_timers(due - 1));
        assert_eq!(srv.stats().retransmits, repeats - 1);
        assert!(!srv.poll_timers(due));
        assert_eq!(srv.stats().retransmits, repeats);
        last = due;
    }
    let ack = build_guest_tcp_eth(50_100, WIN_AGENT_TCP_PORT, cseq, sseq + 4, TCP_ACK, 65535, &[], &[]);
    bridge.handle_tx_frame_with_tcp(&ack, Some(&mut srv), last + 1, |_| false);
    assert_eq!(srv.next_timer_ns(), None);
}
