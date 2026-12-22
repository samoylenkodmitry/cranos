use cranos_runtime::guest_eth::{
    ETHER_HDR_LEN, GATEWAY_IP_ADDR, GATEWAY_MAC, GUEST_IP, GUEST_MAC, GuestEthBridge,
    ipv4_checksum, ipv4_transport_checksum,
};
use cranos_runtime::guest_tcp::{LocalTcpServer, LocalTcpState, TcpEvent, WIN_AGENT_TCP_PORT};
use cranos_runtime::win_agent_proto::{
    AGENT_PROTO_VERSION, AGENT_STREAM_MAGIC, AgentFrame, AgentStreamDecoder,
    CAP_HOST_FILE_GRANTS, FIRST_PROOF_HOST_CAPS, FrameEncoding, GuestSessionState, LaunchOutcome,
    MAX_CONTROL_PAYLOAD, MSG_HELLO, StreamError, decode_frame_to_rgba8, encode_rle_bgra,
};
use cranos_runtime::win_lifecycle::WindowContinuityProof;
use cranos_runtime::focus_contract::WindowKind;
use cranos_runtime::window_protocol_v2::{MetaOpV2, WM_V2_VERSION, WindowMetaV2};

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
