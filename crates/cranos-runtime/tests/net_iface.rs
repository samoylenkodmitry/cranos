use cranos_runtime::net_iface::{
    BROADCAST_DEDUP_WINDOW_NS, Ipv4Lease, LinkKind, NetRouter,
};

fn build_udp(src_port: u16, dst_port: u16, payload: &[u8]) -> Vec<u8> {
    let total = (8 + payload.len()) as u16;
    let mut pkt = Vec::with_capacity(total as usize);
    pkt.extend_from_slice(&src_port.to_be_bytes());
    pkt.extend_from_slice(&dst_port.to_be_bytes());
    pkt.extend_from_slice(&total.to_be_bytes());
    pkt.extend_from_slice(&0u16.to_be_bytes());
    pkt.extend_from_slice(payload);
    pkt
}

fn lease(ip: [u8; 4], gw: [u8; 4]) -> Ipv4Lease {
    Ipv4Lease {
        ip,
        mask: [255, 255, 255, 0],
        gw,
        dns: gw,
        from_dhcp: true,
    }
}

#[test]
fn per_interface_addressing_ingress_source_and_independent_udp_listeners() {
    let mut router = NetRouter::new();
    let eth0 = router.register_interface("eth0".into(), LinkKind::Ethernet, [0x02, 0, 0, 0, 0, 1], None);
    let wlan0 = router.register_interface("wlan0".into(), LinkKind::Wifi, [0x02, 0, 0, 0, 0, 2], None);
    router.set_link(eth0, true, 1000, true);
    router.set_link(wlan0, true, 866, true);
    router.set_ipv4(eth0, Some(lease([198, 51, 100, 10], [198, 51, 100, 1])));
    router.set_ipv4(wlan0, Some(lease([198, 51, 100, 20], [198, 51, 100, 1])));

    let peer_ip = [198, 51, 100, 50];
    let peer_mac_eth = [0xAA, 0xBB, 0xCC, 0x00, 0x00, 0x01];
    let peer_mac_wlan = [0xAA, 0xBB, 0xCC, 0x00, 0x00, 0x02];
    router.record_neighbor(eth0, peer_ip, peer_mac_eth);
    router.record_neighbor(wlan0, peer_ip, peer_mac_wlan);

    // Two completely independent services subscribing to different ports.
    let svc_a_disc = router.subscribe_udp(9950, true).unwrap();
    let svc_a_media = router.subscribe_udp(9951, false).unwrap();
    let svc_b = router.subscribe_udp(5353, true).unwrap();
    let svc_c = router.subscribe_udp(12345, false).unwrap();

    assert!(router.wants_udp_broadcast(9950));
    assert!(!router.wants_udp_broadcast(9951));
    assert!(router.wants_udp_broadcast(5353));
    assert!(!router.wants_udp_broadcast(12345));

    // Unicast arriving on wlan0 preserves wlan0's interface & local IP even though eth0 has lower priority.
    let udp_c = build_udp(40000, 12345, b"hello-service-c");
    let delivered = router.dispatch_udp(wlan0, peer_mac_wlan, peer_ip, [198, 51, 100, 20], &udp_c, 1_000);
    assert_eq!(delivered.len(), 1);
    assert_eq!(delivered[0].0, svc_c);
    assert_eq!(delivered[0].1.iface, wlan0);
    assert_eq!(delivered[0].1.local_ip, [198, 51, 100, 20]);
    assert_eq!(delivered[0].1.payload, b"hello-service-c");
    assert!(!delivered[0].1.is_broadcast);

    // Pinned reply uses exact ingress interface, source IP, source MAC, and that interface's ARP cache.
    let reply_route = router.select_egress(Some(delivered[0].1.iface), peer_ip).unwrap();
    assert_eq!(reply_route.iface, wlan0);
    assert_eq!(reply_route.local_ip, [198, 51, 100, 20]);
    assert_eq!(reply_route.local_mac, [0x02, 0, 0, 0, 0, 2]);
    assert_eq!(reply_route.next_hop_mac, Some(peer_mac_wlan));

    // Unpinned same-subnet lookup prefers lower-priority Ethernet interface.
    let default_route = router.select_egress(None, peer_ip).unwrap();
    assert_eq!(default_route.iface, eth0);
    assert_eq!(default_route.local_ip, [198, 51, 100, 10]);
    assert_eq!(default_route.next_hop_mac, Some(peer_mac_eth));

    // Broadcast to unicast-only subscription is rejected; broadcast to svc_b reaches only svc_b.
    let bcast_media = build_udp(50000, 9951, b"nope");
    assert!(router.dispatch_udp(eth0, peer_mac_eth, peer_ip, [255, 255, 255, 255], &bcast_media, 2_000).is_empty());
    let bcast_b = build_udp(5353, 5353, b"mdns-query");
    let got_b = router.dispatch_udp(eth0, peer_mac_eth, peer_ip, [198, 51, 100, 255], &bcast_b, 3_000);
    assert_eq!(got_b.len(), 1);
    assert_eq!(got_b[0].0, svc_b);
    assert!(got_b[0].1.is_broadcast);

    // Unsubscribing cleanly stops delivery without affecting other subscribers.
    assert!(router.unsubscribe_udp(svc_b));
    assert!(!router.wants_udp_broadcast(5353));
    assert!(router.wants_udp_broadcast(9950));
    let _ = (svc_a_disc, svc_a_media);
}

#[test]
fn duplicate_broadcast_suppression_across_same_lan_interfaces_and_self_loop_drop() {
    let mut router = NetRouter::new();
    let eth0 = router.register_interface("eth0".into(), LinkKind::Ethernet, [0x02, 0, 0, 0, 0, 1], None);
    let wlan0 = router.register_interface("wlan0".into(), LinkKind::Wifi, [0x02, 0, 0, 0, 0, 2], None);
    router.set_link(eth0, true, 1000, true);
    router.set_link(wlan0, true, 866, true);
    router.set_ipv4(eth0, Some(lease([198, 51, 100, 10], [198, 51, 100, 1])));
    router.set_ipv4(wlan0, Some(lease([198, 51, 100, 20], [198, 51, 100, 1])));
    let sub = router.subscribe_udp(9950, true).unwrap();

    let peer_ip = [198, 51, 100, 50];
    let peer_mac = [0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x01];
    let probe = build_udp(45000, 9950, b"DISCOVER_V1");

    // 1. First arrival on eth0 is delivered.
    let t0 = 100_000_000u64;
    let d1 = router.dispatch_udp(eth0, peer_mac, peer_ip, [255, 255, 255, 255], &probe, t0);
    assert_eq!(d1.len(), 1);
    assert_eq!(d1[0].0, sub);
    assert_eq!(d1[0].1.iface, eth0);

    // 2. Identical broadcast from the same sender MAC arriving 2 ms later on wlan0 is suppressed.
    let d2 = router.dispatch_udp(wlan0, peer_mac, peer_ip, [255, 255, 255, 255], &probe, t0 + 2_000_000);
    assert!(d2.is_empty(), "cross-interface broadcast duplicate should be suppressed");

    // 2b. Distinct sender MAC on another link using the same IP/ports/payload must NOT be suppressed.
    let other_mac = [0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x02];
    let d_other = router.dispatch_udp(wlan0, other_mac, peer_ip, [255, 255, 255, 255], &probe, t0 + 3_000_000);
    assert_eq!(d_other.len(), 1, "distinct sender MAC on separate link must be delivered");

    // 3. Legitimate retry on the SAME interface (eth0) is still delivered.
    let d3 = router.dispatch_udp(eth0, peer_mac, peer_ip, [255, 255, 255, 255], &probe, t0 + 10_000_000);
    assert_eq!(d3.len(), 1);

    // 4. After the dedup window expires, arrival on wlan0 is delivered normally.
    let d4 = router.dispatch_udp(
        wlan0,
        peer_mac,
        peer_ip,
        [255, 255, 255, 255],
        &probe,
        t0 + 10_000_000 + BROADCAST_DEDUP_WINDOW_NS + 1,
    );
    assert_eq!(d4.len(), 1);
    assert_eq!(d4[0].1.iface, wlan0);
    assert_eq!(d4[0].1.local_ip, [198, 51, 100, 20]);

    // 5. Frame sourced from our own local eth0 MAC arriving back on wlan0 is dropped.
    let self_loop = router.dispatch_udp(
        wlan0,
        [0x02, 0, 0, 0, 0, 1],
        [198, 51, 100, 10],
        [255, 255, 255, 255],
        &probe,
        t0 + 500_000_000,
    );
    assert!(self_loop.is_empty(), "self-looped broadcast from local MAC must be ignored");
}

#[test]
fn link_loss_isolates_affected_interface_while_unrelated_connection_survives() {
    let mut router = NetRouter::new();
    let eth0 = router.register_interface("eth0".into(), LinkKind::Ethernet, [0x02, 0, 0, 0, 0, 1], None);
    let wlan0 = router.register_interface("wlan0".into(), LinkKind::Wifi, [0x02, 0, 0, 0, 0, 2], None);
    router.set_link(eth0, true, 1000, true);
    router.set_link(wlan0, true, 866, true);
    router.set_ipv4(eth0, Some(lease([198, 51, 100, 10], [198, 51, 100, 1])));
    router.set_ipv4(wlan0, Some(lease([10, 42, 0, 15], [10, 42, 0, 1])));

    router.record_neighbor(eth0, [198, 51, 100, 1], [0x11; 6]);
    router.record_neighbor(wlan0, [10, 42, 0, 88], [0x22; 6]);
    router.record_neighbor(wlan0, [10, 42, 0, 1], [0x33; 6]);

    // Drop eth0 link.
    assert!(router.set_link(eth0, false, 0, false));
    assert!(router.interface(eth0).unwrap().neighbors.is_empty());

    // Connection pinned to eth0 fails closed (never leaks onto wlan0).
    assert_eq!(router.select_egress(Some(eth0), [198, 51, 100, 1]), None);

    // Unrelated connection pinned to wlan0 survives completely intact with its ARP entry preserved.
    let wlan_conn = router.select_egress(Some(wlan0), [10, 42, 0, 88]).unwrap();
    assert_eq!(wlan_conn.iface, wlan0);
    assert_eq!(wlan_conn.local_ip, [10, 42, 0, 15]);
    assert_eq!(wlan_conn.next_hop_mac, Some([0x22; 6]));

    // Unpinned internet traffic automatically fails over to wlan0's gateway.
    let internet = router.select_egress(None, [1, 1, 1, 1]).unwrap();
    assert_eq!(internet.iface, wlan0);
    assert_eq!(internet.local_ip, [10, 42, 0, 15]);
    assert_eq!(internet.next_hop, [10, 42, 0, 1]);
    assert_eq!(internet.next_hop_mac, Some([0x33; 6]));
    assert_eq!(router.primary_interface().unwrap().id, wlan0);
}

#[test]
fn longest_prefix_beats_wider_prefix_and_pinned_without_gateway_rejects_offlink() {
    let mut router = NetRouter::new();
    let wide = router.register_interface("eth0".into(), LinkKind::Ethernet, [2, 0, 0, 0, 0, 1], None);
    let narrow = router.register_interface("eth1".into(), LinkKind::Ethernet, [2, 0, 0, 0, 0, 2], None);
    router.set_link(wide, true, 1000, true);
    router.set_link(narrow, true, 1000, true);
    router.set_ipv4(
        wide,
        Some(Ipv4Lease {
            ip: [10, 0, 0, 1],
            mask: [255, 0, 0, 0],
            gw: [0; 4],
            dns: [0; 4],
            from_dhcp: false,
        }),
    );
    router.set_ipv4(
        narrow,
        Some(Ipv4Lease {
            ip: [10, 0, 1, 1],
            mask: [255, 255, 255, 0],
            gw: [0; 4],
            dns: [0; 4],
            from_dhcp: false,
        }),
    );

    // /24 must win over /8 even when both have equal priority and /8 has lower IfaceId.
    assert_eq!(
        router.select_egress(None, [10, 0, 1, 10]).unwrap().iface,
        narrow
    );
    // Pinned interface without a default gateway must reject off-link unicast destinations.
    assert!(router.select_egress(Some(narrow), [10, 0, 2, 10]).is_none());
    // Broadcast on a gateway-less pinned interface still succeeds.
    assert_eq!(
        router
            .select_egress(Some(narrow), [255, 255, 255, 255])
            .unwrap()
            .next_hop_mac,
        Some([0xFF; 6])
    );
}

#[test]
fn udp_subscription_id_wrap_skips_live_subscriptions() {
    let mut router = NetRouter::new();
    let long_lived = router.subscribe_udp(1000, true).unwrap();
    for _ in 1..65535 {
        let ephemeral = router.subscribe_udp(1001, false).unwrap();
        assert_ne!(ephemeral, long_lived);
        assert!(router.unsubscribe_udp(ephemeral));
    }
    let after_wrap = router.subscribe_udp(1001, false).unwrap();
    assert_ne!(after_wrap, long_lived);
}

#[test]
fn no_interface_yet_then_first_wireless_arrives_and_airgap_refuses_registration() {
    let mut router = NetRouter::new();
    // 1. Before any wired or wireless interface arrives, stack exists but is not ready.
    assert!(!router.is_airgap());
    assert!(!router.has_interfaces());
    assert!(!router.is_ready());
    assert!(router.primary_interface().is_none());
    assert!(router.select_egress(None, [198, 51, 100, 1]).is_none());
    // Services may still subscribe before the first interface registers.
    let sub = router.subscribe_udp(5353, true).unwrap();

    // 2. First interface arrives as Wi-Fi on a machine with zero Ethernet NICs.
    let wlan0 = router
        .try_register_interface("wlan0".into(), LinkKind::Wifi, [0x02, 0, 0, 0, 0, 9], None)
        .unwrap();
    assert!(router.has_interfaces());
    assert!(router.is_ready());
    assert_eq!(router.primary_interface().unwrap().id, wlan0);

    router.set_link(wlan0, true, 866, true);
    router.set_ipv4(wlan0, Some(lease([198, 51, 100, 40], [198, 51, 100, 1])));
    let pkt = build_udp(5353, 5353, b"mdns-wifi-first");
    let got = router.dispatch_udp(
        wlan0,
        [0xAA, 0xBB, 0xCC, 0x00, 0x00, 0x09],
        [198, 51, 100, 77],
        [255, 255, 255, 255],
        &pkt,
        5_000,
    );
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].0, sub);
    assert_eq!(got[0].1.iface, wlan0);
    assert_eq!(
        router.select_egress(None, [198, 51, 100, 77]).unwrap().iface,
        wlan0
    );

    // 3. Air-gap mode refuses first/subsequent interface registrations and UDP subscriptions.
    let mut airgapped = NetRouter::new();
    airgapped.set_airgap(true);
    assert!(airgapped.is_airgap());
    assert!(!airgapped.is_ready());
    assert!(
        airgapped
            .try_register_interface("wlan0".into(), LinkKind::Wifi, [0x02, 0, 0, 0, 0, 9], None)
            .is_err()
    );
    assert!(airgapped.subscribe_udp(5353, true).is_err());
    assert!(!airgapped.has_interfaces());
    assert!(!airgapped.is_ready());
}
