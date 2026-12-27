use cranos_runtime::surface::Binding;
use cranos_runtime::usb_ipv6::{
    IPV6_ALL_NODES, IPV6_TCP_MSS, UsbIpv6Event, UsbIpv6Stack, derive_host_mac, eui64_link_local,
    ipv6_multicast_mac, ipv6_upper_checksum, solicited_node_multicast,
};
use cranos_runtime::usb_ncm::UsbNetBridge;

const DEVICE_MAC: [u8; 6] = [0x02, 0x11, 0x22, 0x33, 0x44, 0x55];
const QUEST_MAC: [u8; 6] = [0x02, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE];

fn build_ipv6_eth(
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    src_ip: [u8; 16],
    dst_ip: [u8; 16],
    next_hdr: u8,
    hop_limit: u8,
    l4: &[u8],
) -> Vec<u8> {
    let mut frame = vec![0u8; 14 + 40 + l4.len()];
    frame[0..6].copy_from_slice(&dst_mac);
    frame[6..12].copy_from_slice(&src_mac);
    frame[12..14].copy_from_slice(&0x86DDu16.to_be_bytes());
    frame[14] = 0x60;
    frame[18..20].copy_from_slice(&(l4.len() as u16).to_be_bytes());
    frame[20] = next_hdr;
    frame[21] = hop_limit;
    frame[22..38].copy_from_slice(&src_ip);
    frame[38..54].copy_from_slice(&dst_ip);
    frame[54..].copy_from_slice(l4);
    frame
}

fn build_udp(
    src_mac: [u8; 6],
    dst_mac: [u8; 6],
    src_ip: [u8; 16],
    dst_ip: [u8; 16],
    src_port: u16,
    dst_port: u16,
    payload: &[u8],
) -> Vec<u8> {
    let len = 8 + payload.len();
    let mut udp = vec![0u8; len];
    udp[0..2].copy_from_slice(&src_port.to_be_bytes());
    udp[2..4].copy_from_slice(&dst_port.to_be_bytes());
    udp[4..6].copy_from_slice(&(len as u16).to_be_bytes());
    udp[8..].copy_from_slice(payload);
    let mut csum = ipv6_upper_checksum(src_ip, dst_ip, 17, &udp);
    if csum == 0 {
        csum = 0xFFFF;
    }
    udp[6..8].copy_from_slice(&csum.to_be_bytes());
    build_ipv6_eth(dst_mac, src_mac, src_ip, dst_ip, 17, 64, &udp)
}

struct TcpSegment<'a> {
    src_mac: [u8; 6],
    dst_mac: [u8; 6],
    src_ip: [u8; 16],
    dst_ip: [u8; 16],
    src_port: u16,
    dst_port: u16,
    seq: u32,
    ack: u32,
    flags: u8,
    wnd: u16,
    opts: &'a [u8],
    payload: &'a [u8],
}

fn build_tcp(seg: TcpSegment<'_>) -> Vec<u8> {
    let hdr_len = 20 + seg.opts.len();
    let mut tcp = vec![0u8; hdr_len + seg.payload.len()];
    tcp[0..2].copy_from_slice(&seg.src_port.to_be_bytes());
    tcp[2..4].copy_from_slice(&seg.dst_port.to_be_bytes());
    tcp[4..8].copy_from_slice(&seg.seq.to_be_bytes());
    tcp[8..12].copy_from_slice(&seg.ack.to_be_bytes());
    tcp[12] = ((hdr_len / 4) as u8) << 4;
    tcp[13] = seg.flags;
    tcp[14..16].copy_from_slice(&seg.wnd.to_be_bytes());
    tcp[20..hdr_len].copy_from_slice(seg.opts);
    tcp[hdr_len..].copy_from_slice(seg.payload);
    let csum = ipv6_upper_checksum(seg.src_ip, seg.dst_ip, 6, &tcp);
    tcp[16..18].copy_from_slice(&csum.to_be_bytes());
    build_ipv6_eth(
        seg.dst_mac,
        seg.src_mac,
        seg.src_ip,
        seg.dst_ip,
        6,
        64,
        &tcp,
    )
}

#[test]
fn ndp_neighbor_solicitation_and_ff02_1_discovery_udp() {
    let mut stack = UsbIpv6Stack::new(DEVICE_MAC, 9950);
    let host_mac = derive_host_mac(DEVICE_MAC);
    assert_ne!(host_mac, DEVICE_MAC);
    assert_eq!(host_mac[0] & 0x03, 0x02); // locally administered unicast
    let host_ip = eui64_link_local(host_mac);
    assert_eq!(stack.host_ip(), host_ip);

    let quest_ip = eui64_link_local(QUEST_MAC);
    let sol_ip = solicited_node_multicast(host_ip);

    // 1. Quest sends ICMPv6 Neighbor Solicitation for host_ip.
    let mut ns = [0u8; 32];
    ns[0] = 135; // NS
    ns[8..24].copy_from_slice(&host_ip);
    ns[24] = 1; // Source Link-Layer Address
    ns[25] = 1;
    ns[26..32].copy_from_slice(&QUEST_MAC);
    let csum = ipv6_upper_checksum(quest_ip, sol_ip, 58, &ns);
    ns[2..4].copy_from_slice(&csum.to_be_bytes());
    let ns_frame = build_ipv6_eth(
        ipv6_multicast_mac(sol_ip),
        QUEST_MAC,
        quest_ip,
        sol_ip,
        58,
        255,
        &ns,
    );
    stack.handle_frame(&ns_frame, 1_000);

    // Host replies with valid Solicited+Override Neighbor Advertisement carrying host_mac.
    let na_frame = stack.pop_tx_frame().expect("expected NA reply");
    assert_eq!(&na_frame[0..6], &QUEST_MAC);
    assert_eq!(&na_frame[6..12], &host_mac);
    assert_eq!(na_frame[20], 58); // ICMPv6
    assert_eq!(na_frame[21], 255); // Hop limit 255 required by RFC 4861
    assert_eq!(na_frame[54], 136); // NA
    assert_eq!(na_frame[58], 0x60); // Solicited | Override
    assert_eq!(&na_frame[62..78], &host_ip);
    assert_eq!(&na_frame[80..86], &host_mac);
    assert_eq!(
        ipv6_upper_checksum(host_ip, quest_ip, 58, &na_frame[54..]),
        0
    );
    assert_eq!(stack.lookup_neighbor(quest_ip), Some(QUEST_MAC));

    // 2. Quest sends CranVR discovery query UDP to ff02::1:9950.
    let query = b"CRVD\x01query-payload";
    let udp_frame = build_udp(
        QUEST_MAC,
        ipv6_multicast_mac(IPV6_ALL_NODES),
        quest_ip,
        IPV6_ALL_NODES,
        45123,
        9950,
        query,
    );
    stack.handle_frame(&udp_frame, 2_000);
    assert_eq!(
        stack.pop_event(),
        Some(UsbIpv6Event::Udp {
            src_ip: quest_ip,
            src_mac: QUEST_MAC,
            src_port: 45123,
            dst_port: 9950,
            payload: query.to_vec(),
        })
    );

    // 3. Host sends UDP Answer back to Quest using cached neighbor MAC.
    assert!(stack.send_udp(quest_ip, None, 9950, 45123, b"CRVD\x02answer"));
    let reply = stack.pop_tx_frame().expect("expected UDP answer");
    assert_eq!(&reply[0..6], &QUEST_MAC);
    assert_eq!(reply[20], 17);
    assert_eq!(ipv6_upper_checksum(host_ip, quest_ip, 17, &reply[54..]), 0);
    assert_eq!(&reply[62..], b"CRVD\x02answer");
}

fn established() -> (UsbIpv6Stack, u32, u32) {
    let mut stack = UsbIpv6Stack::new(DEVICE_MAC, 9950);
    let host_mac = stack.host_mac();
    let host_ip = stack.host_ip();
    let quest_ip = eui64_link_local(QUEST_MAC);

    // 1. Quest SYN with MSS=1440, WScale=2.
    let syn_opts = [
        2,
        4,
        (IPV6_TCP_MSS >> 8) as u8,
        (IPV6_TCP_MSS & 0xFF) as u8,
        1,
        3,
        3,
        2,
    ];
    let syn = build_tcp(TcpSegment {
        src_mac: QUEST_MAC,
        dst_mac: host_mac,
        src_ip: quest_ip,
        dst_ip: host_ip,
        src_port: 50000,
        dst_port: 9950,
        seq: 1000,
        ack: 0,
        flags: 0x02,
        wnd: 16384,
        opts: &syn_opts,
        payload: &[],
    });
    stack.handle_frame(&syn, 10_000);
    let syn_ack = stack.pop_tx_frame().expect("expected SYN+ACK");
    assert_eq!(ipv6_upper_checksum(host_ip, quest_ip, 6, &syn_ack[54..]), 0);
    let host_isn = u32::from_be_bytes(syn_ack[58..62].try_into().unwrap());
    let ack_num = u32::from_be_bytes(syn_ack[62..66].try_into().unwrap());
    assert_eq!(ack_num, 1001);
    assert_eq!(syn_ack[67], 0x12); // SYN|ACK

    // 2. Quest completes handshake with ACK + initial CranVR preamble bytes.
    let ack = build_tcp(TcpSegment {
        src_mac: QUEST_MAC,
        dst_mac: host_mac,
        src_ip: quest_ip,
        dst_ip: host_ip,
        src_port: 50000,
        dst_port: 9950,
        seq: 1001,
        ack: host_isn.wrapping_add(1),
        flags: 0x10,
        wnd: 16384,
        opts: &[],
        payload: b"CRANVR",
    });
    stack.handle_frame(&ack, 20_000);
    let conn_id = match stack.pop_event() {
        Some(UsbIpv6Event::TcpAccepted {
            conn_id,
            peer_port: 50000,
            local_port: 9950,
            ..
        }) => conn_id,
        other => panic!("expected TcpAccepted, got {other:?}"),
    };
    assert_eq!(
        stack.pop_event(),
        Some(UsbIpv6Event::TcpData {
            conn_id,
            data: b"CRANVR".to_vec(),
        })
    );
    // Drain immediate ACK for data.
    let _ = stack.pop_tx_frame();

    (stack, conn_id, host_isn)
}

#[test]
fn ipv6_tcp_handshake_multi_segment_transfer_retransmit_and_close() {
    let (mut stack, conn_id, host_isn) = established();
    let host_mac = stack.host_mac();
    let host_ip = stack.host_ip();
    let quest_ip = eui64_link_local(QUEST_MAC);

    // 3. Host sends 4000 bytes (> 2 MSS segments), verifies segmentation + RTO retransmit + ACK.
    let payload: Vec<u8> = (0..4000).map(|i| (i % 251) as u8).collect();
    assert!(stack.tcp_send(conn_id, &payload, 30_000));
    let mut seg_bytes = Vec::new();
    while let Some(f) = stack.pop_tx_frame() {
        assert_eq!(ipv6_upper_checksum(host_ip, quest_ip, 6, &f[54..]), 0);
        let hdr_len = ((f[66] >> 4) as usize) * 4;
        seg_bytes.extend_from_slice(&f[54 + hdr_len..]);
    }
    assert_eq!(seg_bytes, payload);

    // No ACK after 200 ms -> RTO retransmits cleanly.
    stack.poll_timers(30_000 + 200_000_000);
    assert!(stack.pop_tx_frame().is_some());
    while stack.pop_tx_frame().is_some() {}

    // Quest ACKs all 4000 bytes and closes with FIN.
    let fin = build_tcp(TcpSegment {
        src_mac: QUEST_MAC,
        dst_mac: host_mac,
        src_ip: quest_ip,
        dst_ip: host_ip,
        src_port: 50000,
        dst_port: 9950,
        seq: 1007,
        ack: host_isn.wrapping_add(1 + 4000),
        flags: 0x11, // FIN|ACK
        wnd: 16384,
        opts: &[],
        payload: &[],
    });
    stack.handle_frame(&fin, 30_000 + 210_000_000);
    assert_eq!(stack.pop_event(), Some(UsbIpv6Event::TcpClosed { conn_id }));
}

#[test]
fn usb_net_bridge_host_mode_yields_to_exclusive_guest_lease() {
    let mut bridge = UsbNetBridge::new();
    bridge.attach_device(0x2833, 0x5018, DEVICE_MAC);
    bridge.set_host_active(true);

    let frame = [0xAAu8; 64];
    bridge.push_from_usb(&frame);
    assert_eq!(bridge.host_recv().as_deref(), Some(&frame[..]));
    assert!(bridge.host_send(&frame));
    assert_eq!(bridge.pop_for_usb().as_deref(), Some(&frame[..]));

    // Once a legacy guest claims exclusive Lease, host access yields completely.
    let guest = Binding {
        instance: 1,
        surface: 1,
    };
    assert!(bridge.open_lease(guest));
    bridge.push_from_usb(&frame);
    assert!(bridge.host_recv().is_none());
    assert!(!bridge.host_send(&frame));
    let mut dst = [0u8; 128];
    assert_eq!(bridge.guest_recv(guest, &mut dst), Some(64));

    bridge.release_lease(guest);
    bridge.push_from_usb(&frame);
    assert_eq!(bridge.host_recv().as_deref(), Some(&frame[..]));
}

fn usb_burst(count: u32) -> Vec<Vec<u8>> {
    (0..count)
        .map(|seq| {
            let mut packet = vec![0; 1400];
            packet[..4].copy_from_slice(&seq.to_be_bytes());
            packet
        })
        .collect()
}

#[test]
fn usb_udp_burst_uses_both_queues_in_order() {
    let mut stack = UsbIpv6Stack::new(DEVICE_MAC, 9950);
    let mut bridge = UsbNetBridge::new();
    bridge.attach_device(0x2833, 0x5018, DEVICE_MAC);
    bridge.set_host_active(true);
    let ip = eui64_link_local(QUEST_MAC);
    let packets = usb_burst(640);
    assert!(stack.send_udp(ip, Some(QUEST_MAC), 9950, 50000, b"first"));
    let rejected = stack.send_udp_batch(ip, Some(QUEST_MAC), 9951, 50001, &packets, |s| {
        s.flush_tx(&mut bridge);
    });
    assert_eq!(rejected, 0);
    stack.flush_tx(&mut bridge);
    assert_eq!(&bridge.pop_for_usb().unwrap()[62..], b"first");
    for packet in &packets {
        if !bridge.has_tx_pending() {
            stack.flush_tx(&mut bridge);
        }
        let frame = bridge.pop_for_usb().unwrap();
        assert_eq!(&frame[62..], packet);
        assert_eq!(
            ipv6_upper_checksum(stack.host_ip(), ip, 17, &frame[54..]),
            0
        );
    }
    assert!(stack.pop_tx_frame().is_none());
    assert!(!bridge.has_tx_pending());
    assert_eq!(bridge.stats().tx_frames, 641);
    assert_eq!(bridge.stats().tx_dropped, 0);
}

#[test]
fn usb_udp_full_bridge_never_spins_or_forwards_to_a_guest() {
    let mut stack = UsbIpv6Stack::new(DEVICE_MAC, 9950);
    let mut bridge = UsbNetBridge::new();
    bridge.attach_device(0x2833, 0x5018, DEVICE_MAC);
    bridge.set_host_active(true);
    let guest = Binding {
        instance: 1,
        surface: 1,
    };
    assert!(bridge.open_lease(guest));
    let ip = eui64_link_local(QUEST_MAC);
    let packets = usb_burst(520);
    let mut flushes = 0;
    let rejected = stack.send_udp_batch(ip, Some(QUEST_MAC), 9951, 50001, &packets, |s| {
        flushes += 1;
        s.flush_tx(&mut bridge);
    });
    assert_eq!(flushes, 1);
    assert_eq!(rejected, 8);
    assert!(!bridge.has_tx_pending());
    bridge.release_lease(guest);
    stack.flush_tx(&mut bridge);
    assert_eq!(bridge.stats().tx_frames, 512);
    assert_eq!(bridge.stats().tx_dropped, 0);
    let invalid = vec![vec![0; 1453], vec![0; 1452]];
    assert_eq!(
        stack.send_udp_batch(ip, Some(QUEST_MAC), 9951, 50001, &invalid, |_| {}),
        1
    );
    stack.flush_tx(&mut bridge);
    assert_eq!(bridge.stats().tx_queue_drops, 0);
    for packet in &packets[..512] {
        assert_eq!(&bridge.pop_for_usb().unwrap()[62..], packet);
    }
    stack.flush_tx(&mut bridge);
    assert_eq!(&bridge.pop_for_usb().unwrap()[62..], &invalid[1]);
    assert!(stack.pop_tx_frame().is_none());
}

#[test]
fn tcp_reclaims_partial_ack_before_rejecting_a_record() {
    let (mut stack, id, isn) = established();
    let ip = eui64_link_local(QUEST_MAC);
    let capacity = 4 * 1024 * 1024;
    assert!(stack.tcp_send(id, &vec![1; capacity], 30_000));
    let mut sent = 0;
    while let Some(frame) = stack.pop_tx_frame() {
        sent += frame.len() - 74;
    }
    assert_eq!(sent, 65536);
    let ack = build_tcp(TcpSegment {
        src_mac: QUEST_MAC,
        dst_mac: stack.host_mac(),
        src_ip: ip,
        dst_ip: stack.host_ip(),
        src_port: 50000,
        dst_port: 9950,
        seq: 1007,
        ack: isn.wrapping_add(1 + 32768),
        flags: 0x10,
        wnd: 16384,
        opts: &[],
        payload: &[],
    });
    stack.handle_frame(&ack, 40_000);
    assert!(!stack.tcp_send(id, &vec![2; 32769], 41_000));
    assert!(stack.tcp_send(id, &vec![3; 32768], 42_000));
    assert!(!stack.tcp_send(id, &[0], 43_000));
    let mut bridge = UsbNetBridge::new();
    bridge.attach_device(0x2833, 0x5018, DEVICE_MAC);
    bridge.set_host_active(true);
    let audio = [4; 960];
    assert_eq!(
        stack.send_udp_batch(ip, Some(QUEST_MAC), 9951, 50001, &[audio], |s| {
            s.flush_tx(&mut bridge);
        }),
        0
    );
    stack.flush_tx(&mut bridge);
    let mut next = isn.wrapping_add(1 + sent as u32);
    while let Some(frame) = bridge.pop_for_usb() {
        if frame[20] == 17 {
            assert_eq!(&frame[62..], &audio);
            assert!(!bridge.has_tx_pending());
            assert_eq!(next, isn.wrapping_add(1 + 65536 + 32768));
            return;
        }
        assert_eq!(&frame[58..62], &next.to_be_bytes());
        next = next.wrapping_add((frame.len() - 74) as u32);
    }
    panic!("missing UDP audio");
}
