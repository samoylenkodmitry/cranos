//! End-to-end host integration tests for `cranos-net`:
//! L2/L3/L4 wire framing, multi-interface `NetEngine` ARP/ICMP/UDP/WoL flows,
//! RFC 2131 DHCPv4 DORA + rogue-server auditing, TCP handshake + out-of-order reassembly,
//! HTTP/1.1 + SSE framing + Bearer auth, DNS A-record codec, PCAP capture, and malformed frames.

#![forbid(unsafe_code)]

use cranos_net::device::{
    BdfRegistry, DEFERRED_HOST_RX_CAP, DeferredRxQueue, IfaceId, Ipv4Lease, LinkKind, MemNetDevice,
    TcpTuple,
};
use cranos_net::dhcp::{
    DhcpAction, DhcpAuditCollector, DhcpClient, DhcpLease, build_discover_probe_packet,
    build_inform_packet,
};
use cranos_net::engine::{NetEngine, RxDispatch};
use cranos_net::http::{
    append_http_response, append_sse_chunk, append_sse_eof, append_sse_headers,
    build_http_get_request, check_bearer_auth, dev_http_status, extract_json_object_field,
    parse_http_get_url, parse_http_request, query_param, url_decode, write_debug_ok_error_into,
};
use cranos_net::tcp_stream::{
    HandshakeStep, PingCollector, PortProbeState, PortScanCollector, TCP_SYN_MSS_OPT,
    TcpStreamCore, classify_syn_reply,
};
use cranos_net::wire::{
    ARP_ETH_FRAME_LEN, ArpFrameSpec, ETH_TYPE_ARP, ETH_TYPE_IPV4, ETH_TYPE_WOL, IP_PROTO_ICMP,
    Ipv4RawFrameSpec, MAX_ETH_FRAME, PING_ICMP_LEN, PcapWriter, TCP_ACK, TCP_FIN, TCP_PSH, TCP_RST,
    TCP_SYN, TcpEthFrameSpec, UdpFrameSpec, build_arp_eth_frame_into, build_beacon_message,
    build_icmp_echo_request_into, build_ipv4_raw_eth_frame_into, build_tcp_ipv4_eth_frame_into,
    build_udp_ipv4_eth_frame_into, encode_dns_a_query_into, format_ip, format_mac,
    parse_arp_packet, parse_dns_a_record, parse_eth_header, parse_icmp_ipv4_frame, parse_ipv4,
    parse_mac,
};

#[test]
fn engine_arp_icmp_udp_wol_and_malformed_frames() {
    let local_mac = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
    let peer_mac = [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0x01];
    let local_ip = [10, 0, 2, 15];
    let peer_ip = [10, 0, 2, 99];

    let mut engine = NetEngine::new();
    let nic = MemNetDevice::new("e1000-sim", LinkKind::Ethernet, local_mac);
    let (iface, pci) = engine
        .register_device(Box::new(nic), 1_000_000)
        .expect("register nic");
    assert_eq!(pci, (0, 3, 0));

    engine.router.set_ipv4(
        iface,
        Some(Ipv4Lease {
            ip: local_ip,
            mask: [255, 255, 255, 0],
            gw: [10, 0, 2, 2],
            dns: [10, 0, 2, 3],
            from_dhcp: true,
        }),
    );

    let link = engine.desktop_link().expect("desktop link");
    assert!(!link.wireless && link.up && link.address == Some(local_ip));
    let summaries = engine.interface_summaries();
    assert_eq!(summaries.len(), 1);
    assert_eq!(summaries[0].ip, "10.0.2.15");
    assert!(engine.format_summary_line(5900).contains("10.0.2.15"));
    assert!(engine.format_info_report(7, 5900).contains("served=7"));
    let mut api_json = String::new();
    engine.write_api_net_json_into(0, &mut api_json);
    assert!(api_json.contains("\"name\":\"eth0\""));

    // 1. ARP Who-Has for local_ip -> neighbor learned + ARP Reply transmitted.
    let mut arp_req = [0u8; ARP_ETH_FRAME_LEN];
    let arp_len = build_arp_eth_frame_into(
        ArpFrameSpec {
            eth_dst: [0xFF; 6],
            src_mac: peer_mac,
            src_ip: peer_ip,
            target_mac: [0; 6],
            target_ip: local_ip,
            op: 1,
        },
        &mut arp_req,
    );
    assert_eq!(
        engine.classify_and_reply_l2(iface, &arp_req[..arp_len]),
        RxDispatch::Handled
    );
    let cached = engine
        .router
        .interface(iface)
        .and_then(|i| i.neighbors.lookup(peer_ip));
    assert_eq!(cached, Some(peer_mac));

    // 2. Local-MAC frame must be dropped silently (loop suppression).
    let mut self_arp = [0u8; ARP_ETH_FRAME_LEN];
    let self_len = build_arp_eth_frame_into(
        ArpFrameSpec {
            eth_dst: [0xFF; 6],
            src_mac: local_mac,
            src_ip: local_ip,
            target_mac: [0; 6],
            target_ip: local_ip,
            op: 1,
        },
        &mut self_arp,
    );
    assert_eq!(
        engine.classify_and_reply_l2(iface, &self_arp[..self_len]),
        RxDispatch::Handled
    );

    // 3. Truncated & garbage frames fail closed without panic.
    for bad in [&[][..], &[0u8; 13][..], &[0xFFu8; 20][..]] {
        assert_eq!(
            engine.classify_and_reply_l2(iface, bad),
            RxDispatch::Handled
        );
    }

    // 4. ICMP Echo Request -> LocalIpv4 -> reply_icmp_echo transmits ICMP Echo Reply.
    let mut icmp_req = [0u8; PING_ICMP_LEN];
    build_icmp_echo_request_into(0x434F, 7, &mut icmp_req);
    let mut icmp_frame = [0u8; MAX_ETH_FRAME];
    let icmp_len = build_ipv4_raw_eth_frame_into(
        Ipv4RawFrameSpec {
            src_mac: peer_mac,
            dst_mac: local_mac,
            src_ip: peer_ip,
            dst_ip: local_ip,
            ip_id: 11,
            proto: IP_PROTO_ICMP,
        },
        &icmp_req,
        &mut icmp_frame,
    )
    .unwrap();
    let l4_copy = match engine.classify_and_reply_l2(iface, &icmp_frame[..icmp_len]) {
        RxDispatch::LocalIpv4 { proto, l4, .. } => {
            assert_eq!(proto, IP_PROTO_ICMP);
            l4.to_vec()
        }
        other => panic!("expected LocalIpv4, got {other:?}"),
    };
    assert!(engine.reply_icmp_echo(iface, peer_mac, local_ip, peer_ip, &l4_copy));

    // 5. Broadcast UDP subscription delivery + batched TX + Wake-on-LAN.
    let sub = engine.subscribe_udp(9951, true).expect("subscribe udp");
    let mut bcast_frame = [0u8; MAX_ETH_FRAME];
    let bcast_len = build_udp_ipv4_eth_frame_into(
        UdpFrameSpec {
            src_mac: peer_mac,
            dst_mac: [0xFF; 6],
            src_ip: peer_ip,
            dst_ip: [10, 0, 2, 255],
            ip_id: 12,
            src_port: 55555,
            dst_port: 9951,
        },
        b"CRANVR_HELLO",
        &mut bcast_frame,
    )
    .unwrap();
    match engine.classify_and_reply_l2(iface, &bcast_frame[..bcast_len]) {
        RxDispatch::BroadcastUdp {
            src_mac,
            src_ip,
            dst_ip,
            udp,
            ..
        } => {
            let udp_copy = udp.to_vec();
            engine.dispatch_udp_subs(iface, src_mac, src_ip, dst_ip, &udp_copy, 42);
        }
        other => panic!("expected BroadcastUdp, got {other:?}"),
    }
    let mut dgrams = Vec::new();
    engine.drain_udp(sub, &mut dgrams);
    assert_eq!(dgrams.len(), 1);
    assert_eq!(dgrams[0].payload, b"CRANVR_HELLO");
    assert!(engine.unsubscribe_udp(sub));

    let sent = engine.send_udp_batch(
        Some(iface),
        peer_ip,
        None, // resolved via neighbor table learned in step 1
        49152,
        9951,
        &[b"pkt1".to_vec(), b"pkt2".to_vec()],
    );
    assert_eq!(sent, 2);

    let wol_msg = engine.send_wol_all(peer_mac);
    assert!(wol_msg.contains("aa:bb:cc:dd:ee:01"));

    // Verify TX packet count on underlying MemNetDevice:
    // 1 ARP reply + 1 ICMP reply + 2 UDP batch + 2 WoL (L2 + UDP) = 6 frames.
    assert_eq!(engine.ifaces[0].hw.counters().0, 6);

    let beacon = build_beacon_message(local_ip, local_mac, 5900, true, 1000, "e1000-sim");
    assert!(beacon.as_str().contains("ip=10.0.2.15"));
}

#[test]
fn dhcp_dora_exchange_timeout_nak_and_rogue_server_audit() {
    let mac = [0x52, 0x54, 0x00, 0xAA, 0xBB, 0xCC];
    let mut cli = DhcpClient::start_for(1_000, 500, 1);
    let disc_pkt = cli.packet(mac, None);
    assert_eq!(&disc_pkt[236..240], &[99, 130, 83, 99]);
    assert_eq!(&disc_pkt[240..243], &[53, 1, 1]);

    // First timeout retries Discover; second timeout yields Timeout.
    assert_eq!(cli.tick(1_499), None);
    assert_eq!(cli.tick(1_500), Some(DhcpAction::Discover));
    assert_eq!(cli.tick(2_000), Some(DhcpAction::Timeout));

    // Fresh DORA flow: Offer -> Request -> Ack -> Bind.
    let mut cli2 = DhcpClient::start_for(10_000, 1_000, 2);
    let lease = DhcpLease {
        ip: [192, 168, 1, 50],
        mask: [255, 255, 255, 0],
        gw: [192, 168, 1, 1],
        dns: [1, 1, 1, 1],
        ntp: [192, 168, 1, 1],
    };
    let srv = [192, 168, 1, 1];
    assert_eq!(
        cli2.receive(10_100, 2, srv, lease),
        Some(DhcpAction::Request {
            ip: lease.ip,
            server: srv,
        })
    );
    let req_pkt = cli2.packet(mac, Some((lease.ip, srv)));
    assert_eq!(&req_pkt[240..243], &[53, 1, 3]);
    // NAK from unselected server is ignored.
    assert_eq!(cli2.receive(10_200, 6, [192, 168, 1, 99], lease), None);
    // ACK from selected server binds the lease.
    assert_eq!(
        cli2.receive(10_300, 5, srv, lease),
        Some(DhcpAction::Bind(lease))
    );

    // DHCP rogue-server audit across INFORM + passive DISCOVER replies.
    let xid_inform = 0x494E_464F;
    let xid_disc = 0x524F_4755;
    let inform_pkt = build_inform_packet(xid_inform, lease.ip, mac);
    assert_eq!(inform_pkt[242], 8);
    let probe_pkt = build_discover_probe_packet(xid_disc, [0x02, 1, 2, 3, 4, 5]);
    assert_eq!(probe_pkt[242], 1);

    let make_dhcp_reply_frame =
        |src_mac: [u8; 6], srv_ip: [u8; 4], xid: u32, msg_type: u8, yiaddr: [u8; 4]| {
            let mut bootp = [0u8; 300];
            bootp[0] = 2; // BOOTREPLY
            bootp[1] = 1;
            bootp[2] = 6;
            bootp[4..8].copy_from_slice(&xid.to_be_bytes());
            bootp[16..20].copy_from_slice(&yiaddr);
            bootp[28..34].copy_from_slice(&mac);
            bootp[236..240].copy_from_slice(&[99, 130, 83, 99]);
            bootp[240..243].copy_from_slice(&[53, 1, msg_type]);
            bootp[243..249].copy_from_slice(&[54, 4, srv_ip[0], srv_ip[1], srv_ip[2], srv_ip[3]]);
            bootp[249..255].copy_from_slice(&[1, 4, 255, 255, 255, 0]);
            bootp[255..261].copy_from_slice(&[3, 4, srv_ip[0], srv_ip[1], srv_ip[2], srv_ip[3]]);
            bootp[261..267].copy_from_slice(&[6, 4, 1, 1, 1, 1]);
            bootp[267] = 255;

            let mut frame = [0u8; MAX_ETH_FRAME];
            let len = build_udp_ipv4_eth_frame_into(
                UdpFrameSpec {
                    src_mac,
                    dst_mac: [0xFF; 6],
                    src_ip: srv_ip,
                    dst_ip: [255; 4],
                    ip_id: 1,
                    src_port: 67,
                    dst_port: 68,
                },
                &bootp,
                &mut frame,
            )
            .unwrap();
            frame[..len].to_vec()
        };

    let mut audit = DhcpAuditCollector::new(xid_inform, xid_disc);
    let f1 = make_dhcp_reply_frame(
        [0x00, 0x11, 0x22, 0x33, 0x44, 0x01],
        [192, 168, 1, 1],
        xid_inform,
        5,
        [0; 4],
    );
    let f2 = make_dhcp_reply_frame(
        [0x00, 0x11, 0x22, 0x33, 0x44, 0x02],
        [192, 168, 1, 250],
        xid_disc,
        2,
        [192, 168, 1, 200],
    );
    assert!(audit.observe_frame(&f1));
    assert!(audit.observe_frame(&f1)); // duplicate deduped
    assert!(audit.observe_frame(&f2));
    assert_eq!(audit.servers().len(), 2);
    let report = audit.format_report(1000);
    assert!(report.contains("ALERT: MULTIPLE / ROGUE DHCP SERVERS DETECTED!"));
}

#[test]
fn tcp_stream_handshake_ooo_reassembly_wraparound_and_diagnostics() {
    let local_mac = [0x52, 0x54, 0x00, 0x00, 0x00, 0x01];
    let peer_mac = [0x52, 0x54, 0x00, 0x00, 0x00, 0x02];
    let local_ip = [10, 0, 2, 15];
    let peer_ip = [93, 184, 216, 34];
    let tuple = TcpTuple {
        iface: IfaceId(0),
        local_ip,
        local_port: 50000,
        peer_mac,
        peer_ip,
        peer_port: 80,
    };

    let build_peer_tcp = |seq: u32, ack: u32, flags: u8, opts: &[u8], data: &[u8]| {
        let mut frame = [0u8; MAX_ETH_FRAME];
        let len = build_tcp_ipv4_eth_frame_into(
            TcpEthFrameSpec {
                src_mac: peer_mac,
                dst_mac: local_mac,
                local_ip: peer_ip,
                peer_ip: local_ip,
                ip_id: 5,
                local_port: 80,
                peer_port: 50000,
                seq,
                ack,
                flags,
            },
            opts,
            data,
            &mut frame,
        )
        .unwrap();
        frame[..len].to_vec()
    };

    // 1. Handshake classification: RST -> Refused; SYN|ACK -> Established with MSS.
    let rst = build_peer_tcp(100, 1, TCP_RST | TCP_ACK, &[], &[]);
    assert_eq!(
        classify_syn_reply(&rst, peer_ip, 80, 50000),
        HandshakeStep::Refused
    );
    let syn_ack = build_peer_tcp(1000, 0xFFFF_FFF1, TCP_SYN | TCP_ACK, &TCP_SYN_MSS_OPT, &[]);
    let (peer_seq, peer_mss) = match classify_syn_reply(&syn_ack, peer_ip, 80, 50000) {
        HandshakeStep::Established { peer_seq, peer_mss } => (peer_seq, peer_mss),
        other => panic!("expected Established, got {other:?}"),
    };
    assert_eq!((peer_seq, peer_mss), (1001, 1460));

    // 2. Out-of-order reassembly + overlapping retransmit + FIN + u32 ACK wraparound.
    let mut stream = TcpStreamCore::established(tuple, 0xFFFF_FFF1, peer_seq, peer_mss);
    let (s_seq, s_end, s_flags, chunk) = stream.next_tx_chunk(b"GET / HTTP/1.1\r\n\r\n", 0);
    assert_eq!(s_seq, 0xFFFF_FFF1);
    assert_eq!(s_flags, TCP_ACK | TCP_PSH);
    assert_eq!(chunk.len(), 18);
    assert!(TcpStreamCore::ack_covers(s_end, s_end));
    assert!(!TcpStreamCore::ack_covers(s_seq, s_end));

    // Arrive out of order: bytes [6..12] ("WORLD!"), then [0..6] ("HELLO "), then overlap [4..12]+FIN.
    let f_seg2 = build_peer_tcp(1007, s_end, TCP_ACK | TCP_PSH, &[], b"WORLD!");
    let tcp2 = stream.match_eth_frame(&f_seg2).unwrap();
    let r2 = stream.ingest_tcp(tcp2);
    assert_eq!(r2.ack, Some(s_end));
    assert!(r2.need_ack);
    assert_eq!(stream.ooo_len(), 1);
    assert!(!stream.has_rx_data());

    let f_seg1 = build_peer_tcp(1001, s_end, TCP_ACK, &[], b"HELLO ");
    let tcp1 = stream.match_eth_frame(&f_seg1).unwrap();
    let _ = stream.ingest_tcp(tcp1);
    assert_eq!(stream.ooo_len(), 0);
    assert!(stream.has_rx_data());

    let f_fin = build_peer_tcp(1005, s_end, TCP_ACK | TCP_FIN, &[], b"O WORLD!\n");
    let tcp_fin = stream.match_eth_frame(&f_fin).unwrap();
    let _ = stream.ingest_tcp(tcp_fin);
    assert!(stream.is_peer_closed());

    let mut out = [0u8; 32];
    let n = stream.read_buffered(&mut out);
    assert_eq!(&out[..n], b"HELLO WORLD!\n");
    assert!(stream.mark_closed());
    assert!(!stream.mark_closed());

    // 3. PortScanCollector + PingCollector formatters.
    let mut scan = PortScanCollector::new();
    scan.record(80, PortProbeState::Open);
    scan.record(443, PortProbeState::Open);
    scan.record(22, PortProbeState::Closed);
    scan.record(8080, PortProbeState::Filtered);
    assert_eq!(scan.open_ports(), &[80, 443]);
    let scan_str = scan.format_summary("example.com", peer_ip);
    assert!(scan_str.contains("80") && scan_str.contains("443"));

    let mut ping = PingCollector::new();
    ping.record_us(420);
    ping.record_us(510);
    assert_eq!(ping.samples_us(), &[420, 510]);
    assert!(
        ping.format_summary("1.1.1.1", [1, 1, 1, 1], 2)
            .contains("2/2")
    );
}

#[test]
fn http_wire_bearer_auth_sse_pcap_dns_deferred_rx_and_bdf_registry() {
    let raw = "POST /v1/chat?model=qwen%204b&token=secret123 HTTP/1.1\r\nHost: 10.0.2.15:8080\r\nAuthorization: Bearer secret123\r\n\r\n{\"prompt\":\"hi\",\"meta\":{\"k\":1}}";
    let ctx = parse_http_request(raw);
    assert_eq!(ctx.method, "POST");
    assert_eq!(ctx.path_base, "/v1/chat");
    assert_eq!(query_param(ctx.path, "model").as_deref(), Some("qwen 4b"));
    assert_eq!(url_decode("a%2Fb+c"), "a/b c");
    assert_eq!(
        extract_json_object_field(ctx.body_part, "meta").as_deref(),
        Some("{\"k\":1}")
    );
    assert!(check_bearer_auth(ctx.hdr_part, ctx.path, "secret123"));
    assert!(!check_bearer_auth(ctx.hdr_part, "/v1/chat", "wrong"));
    assert_eq!(dev_http_status(403), "403 Forbidden");

    let mut resp = Vec::new();
    append_http_response(&mut resp, "200 OK", "application/json", "", b"{}", true);
    let resp_str = core::str::from_utf8(&resp).unwrap();
    assert!(resp_str.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(resp_str.ends_with("\r\n\r\n{}"));

    let mut sse = Vec::new();
    append_sse_headers(&mut sse);
    append_sse_chunk(&mut sse, b"data: hi\n\n");
    append_sse_eof(&mut sse);
    let sse_str = core::str::from_utf8(&sse).unwrap();
    assert!(sse_str.contains("text/event-stream"));
    assert!(sse_str.contains("a\r\ndata: hi\n\n\r\n0\r\n\r\n"));

    let url = parse_http_get_url("http://10.0.2.15:8080/health");
    assert_eq!(
        (url.host, url.port, url.path),
        ("10.0.2.15", 8080, "/health")
    );
    let get_req = build_http_get_request(url.path, url.host);
    assert!(get_req.starts_with(b"GET /health HTTP/1.1\r\n"));

    let mut err_json = String::new();
    write_debug_ok_error_into(&mut err_json, "boom");
    assert_eq!(err_json, "{\"ok\":false,\"error\":\"boom\"}\n");

    // PCAP global header + Ethernet packet record.
    let mut pcap = PcapWriter::new(4096);
    assert!(pcap.has_capacity());
    let mut arp = [0u8; ARP_ETH_FRAME_LEN];
    let n = build_arp_eth_frame_into(
        ArpFrameSpec {
            eth_dst: [0xFF; 6],
            src_mac: [1, 2, 3, 4, 5, 6],
            src_ip: [10, 0, 2, 15],
            target_mac: [0; 6],
            target_ip: [10, 0, 2, 2],
            op: 1,
        },
        &mut arp,
    );
    assert!(pcap.push_frame(1_250_000, &arp[..n]));
    assert!(!pcap.push_frame(2_000_000, &[0u8; 8])); // < 14 bytes rejected
    let (bytes, count) = pcap.finish();
    assert_eq!(count, 1);
    assert_eq!(&bytes[0..4], &0xA1B2_C3D4u32.to_le_bytes());
    assert_eq!(bytes.len(), 24 + 16 + n);
    let eth = parse_eth_header(&arp[..n]).unwrap();
    assert_eq!(eth.eth_type, ETH_TYPE_ARP);
    assert!(parse_arp_packet(eth.payload).is_some());
    assert!(parse_icmp_ipv4_frame(&arp[..n]).is_none());

    // DNS A-record query encode & response parse.
    let mut qbuf = [0u8; 256];
    let qlen = encode_dns_a_query_into("cran.os", 0xBEEF, &mut qbuf).expect("encode dns");
    let mut dns_resp = qbuf[..qlen].to_vec();
    dns_resp[2] = 0x81; // QR=1, RD=1
    dns_resp[3] = 0x80; // RA=1, NOERROR
    dns_resp[6..8].copy_from_slice(&1u16.to_be_bytes()); // ANCOUNT = 1
    // Answer: compressed ptr 0xC00C, TYPE A (1), CLASS IN (1), TTL 60, RDLEN 4, 93.184.216.34
    dns_resp.extend_from_slice(&[0xC0, 0x0C, 0, 1, 0, 1, 0, 0, 0, 60, 0, 4, 93, 184, 216, 34]);
    assert_eq!(
        parse_dns_a_record(0xBEEF, &dns_resp),
        Some(Ok([93, 184, 216, 34]))
    );
    assert_eq!(parse_dns_a_record(0x1234, &dns_resp), None);

    // DeferredRxQueue FIFO + capacity + BdfRegistry deduplication.
    let mut rxq = DeferredRxQueue::new();
    for i in 0..DEFERRED_HOST_RX_CAP {
        assert!(rxq.push(IfaceId(i as u16), &[i as u8; 16]));
    }
    assert!(rxq.is_full());
    assert!(!rxq.push(IfaceId(99), &[0u8; 16]));
    let mut dst = [0u8; 64];
    let (id0, l0) = rxq.pop_into(&mut dst).unwrap();
    assert_eq!((id0, l0, dst[0]), (IfaceId(0), 16, 0));

    let bdfs = BdfRegistry::new();
    bdfs.record((0, 0, 0)); // ignored
    bdfs.record((0, 3, 0));
    bdfs.record((0, 3, 0)); // deduped
    bdfs.record((2, 0, 0));
    assert_eq!(bdfs.list(), vec![(0, 3, 0), (2, 0, 0)]);

    // Format / parse round-trips + PCI NIC ID / link-status decoders.
    assert_eq!(
        format_ip(parse_ipv4("192.168.50.1").unwrap()),
        "192.168.50.1"
    );
    assert_eq!(
        format_mac(parse_mac("aa:bb:cc:dd:ee:ff").unwrap()),
        "aa:bb:cc:dd:ee:ff"
    );
    assert_ne!(ETH_TYPE_IPV4, ETH_TYPE_WOL);

    use cranos_net::nic_regs::{
        PCI_VENDOR_INTEL, PCI_VENDOR_REALTEK, decode_e1000_link_status, decode_rtl8168_link_status,
        is_e1000_pci_id, is_rtl8168_pci_id,
    };
    assert!(is_rtl8168_pci_id(PCI_VENDOR_REALTEK, 0x8168));
    assert!(is_rtl8168_pci_id(PCI_VENDOR_REALTEK, 0x8125));
    assert!(!is_rtl8168_pci_id(PCI_VENDOR_INTEL, 0x8168));
    assert!(is_e1000_pci_id(PCI_VENDOR_INTEL, 0x100E));
    assert!(is_e1000_pci_id(PCI_VENDOR_INTEL, 0x10D3));
    assert!(!is_e1000_pci_id(PCI_VENDOR_REALTEK, 0x100E));
    assert_eq!(decode_rtl8168_link_status(0x13), (true, 1000, true));
    assert_eq!(decode_rtl8168_link_status(0x0A), (true, 100, false));
    assert_eq!(decode_rtl8168_link_status(0x00), (false, 0, false));
    assert_eq!(decode_e1000_link_status(0x83), (true, 1000, true));
    assert_eq!(decode_e1000_link_status(0x42), (true, 100, false));
    assert_eq!(decode_e1000_link_status(0x00), (false, 10, false));
}

#[test]
fn multi_interface_failover_info_json_and_truncated_frames_fail_closed() {
    let mut engine = NetEngine::new();
    let eth_mac = [0x52, 0x54, 0x00, 0x11, 0x22, 0x33];
    let wlan_mac = [0x52, 0x54, 0x00, 0x44, 0x55, 0x66];
    let (eth_id, eth_bdf) = engine
        .register_device(
            Box::new(MemNetDevice::new("e1000", LinkKind::Ethernet, eth_mac)),
            1_000,
        )
        .unwrap();
    let (wlan_id, _) = engine
        .register_device(
            Box::new(MemNetDevice::new("ax200", LinkKind::Wifi, wlan_mac)),
            2_000,
        )
        .unwrap();
    assert_eq!(eth_bdf, (0, 3, 0));

    engine.router.set_ipv4(
        eth_id,
        Some(Ipv4Lease {
            ip: [10, 0, 2, 15],
            mask: [255, 255, 255, 0],
            gw: [10, 0, 2, 2],
            dns: [10, 0, 2, 3],
            from_dhcp: true,
        }),
    );
    engine.router.set_ipv4(
        wlan_id,
        Some(Ipv4Lease {
            ip: [192, 168, 1, 50],
            mask: [255, 255, 255, 0],
            gw: [192, 168, 1, 1],
            dns: [192, 168, 1, 1],
            from_dhcp: false,
        }),
    );
    assert!(engine.has_static_assigned());

    // Primary prefers Ethernet when up, fails over to Wi-Fi when Ethernet goes down.
    let link_eth = engine.desktop_link().unwrap();
    assert!(!link_eth.wireless && link_eth.up && link_eth.address == Some([10, 0, 2, 15]));
    assert!(engine.format_summary_line(5900).contains("10.0.2.15"));
    assert!(engine.format_info_report(7, 5900).contains("served=7"));

    let mut api_json = String::new();
    engine.write_api_net_json_into(12, &mut api_json);
    assert!(api_json.contains("\"eth0\"") && api_json.contains("\"wlan0\""));
    assert_eq!(engine.interface_summaries().len(), 2);

    // Take Ethernet link down -> Wi-Fi becomes primary desktop link.
    assert!(engine.router.set_link(eth_id, false, 0, false));
    let link_wifi = engine.desktop_link().unwrap();
    assert!(link_wifi.wireless && link_wifi.up && link_wifi.address == Some([192, 168, 1, 50]));

    // Pinned send on down interface fails closed (returns 0).
    let sent_down = engine.send_udp_batch(
        Some(eth_id),
        [10, 0, 2, 2],
        Some([0xAA; 6]),
        50000,
        9951,
        &[b"pkt".to_vec()],
    );
    assert_eq!(sent_down, 0);

    // Truncated / garbage Ethernet / IPv4 / ARP / TCP frames must never panic.
    for bad in [
        &[][..],
        &[0u8; 13],
        &[0xFF; 14],
        &[0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 0x08, 0x00, 0x45, 0x00],
        &[0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 0x08, 0x06, 0x00, 0x01],
    ] {
        assert_eq!(
            engine.classify_and_reply_l2(wlan_id, bad),
            RxDispatch::Handled
        );
    }
    // Own-MAC looped-back frame is silently ignored.
    let mut loopback = [0u8; 64];
    loopback[6..12].copy_from_slice(&wlan_mac);
    loopback[12..14].copy_from_slice(&ETH_TYPE_IPV4.to_be_bytes());
    assert_eq!(
        engine.classify_and_reply_l2(wlan_id, &loopback),
        RxDispatch::Handled
    );
}

#[test]
fn engine_dhcp_lifecycle_static_fallback_and_beacons() {
    use cranos_net::engine::EngineEvent;

    let mac = [0x52, 0x54, 0x00, 0xAA, 0xBB, 0xCC];
    let mut engine = NetEngine::new();
    engine.set_static_fallback(Some(DhcpLease {
        ip: [192, 168, 77, 10],
        mask: [255, 255, 255, 0],
        gw: [192, 168, 77, 1],
        dns: [0; 4],
        ntp: [0; 4],
    }));
    let (id, _) = engine
        .register_device(
            Box::new(MemNetDevice::new("e1000", LinkKind::Ethernet, mac)),
            0,
        )
        .unwrap();

    // Poll at t=0 triggers initial DHCPDISCOVER; advance past retry and timeout to bind static fallback.
    let mut events = Vec::new();
    engine.poll_interfaces(0, &mut events);
    assert!(engine.ifaces[0].acquiring.is_some());
    assert!(events.is_empty());

    // First retry at 1s -> still acquiring.
    engine.poll_interfaces(1_000_000_000, &mut events);
    assert!(engine.ifaces[0].acquiring.is_some());
    assert!(events.is_empty());

    // Second timeout at 2s -> binds static fallback (with effective DNS defaulting to gw).
    engine.poll_interfaces(2_000_000_000, &mut events);
    assert!(engine.ifaces[0].acquiring.is_none());
    assert_eq!(events.len(), 1);
    match events[0] {
        EngineEvent::AddressBound {
            iface,
            lease,
            effective_dns,
            from_dhcp,
        } => {
            assert_eq!(iface, id);
            assert_eq!(lease.ip, [192, 168, 77, 10]);
            assert_eq!(effective_dns, [192, 168, 77, 1]);
            assert!(!from_dhcp);
        }
        other => panic!("expected AddressBound, got {other:?}"),
    }
    assert_eq!(
        engine.primary_ipv4_bits(),
        u32::from_be_bytes([192, 168, 77, 10])
    );

    // Boot beacon broadcasts UDP :9999 during first 30s and respects 3s cadence.
    let before_tx = engine.ifaces[0].hw.counters().0;
    engine.send_beacons(3_000_000_000, 5900);
    assert_eq!(engine.ifaces[0].hw.counters().0, before_tx + 1);
    engine.send_beacons(4_000_000_000, 5900);
    assert_eq!(engine.ifaces[0].hw.counters().0, before_tx + 1);
    engine.send_beacons(31_000_000_000, 5900);
    assert_eq!(engine.ifaces[0].hw.counters().0, before_tx + 1);
}
