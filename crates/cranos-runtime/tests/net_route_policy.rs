use cranos_runtime::net_route_policy::{
    InterfaceId, InterfaceKind, Ipv4Addr, Ipv4Cidr, LinkState, METRIC_PHYSICAL_ETHERNET,
    METRIC_USB_EXPLICIT_UPLINK, METRIC_USB_PERIPHERAL_DIRECT, METRIC_WIFI_STATION, MacAddress,
    NetworkProfile, PROFILE_STORE_MAGIC, ProfileStoreError, RouteMetric, RoutePolicyEngine,
    RoutePolicyError, WifiNetworkProfile, WifiSecurity, decode_profile_store, encode_profile_store,
    run_selftest,
};

fn cidr(a: u8, b: u8, c: u8, d: u8, prefix: u8) -> Ipv4Cidr {
    Ipv4Cidr::new(Ipv4Addr::new(a, b, c, d), prefix).expect("valid test cidr")
}

#[test]
fn usb_ncm_enumerating_before_ethernet_never_hijacks_static_profile_or_default_route() {
    let eth_mac = MacAddress::parse("70:85:c2:9a:11:28").unwrap();
    let usb_ncm_mac = MacAddress::parse("02:88:77:66:55:44").unwrap();

    let eth_profile = NetworkProfile {
        mac: eth_mac,
        kind: InterfaceKind::PhysicalEthernet,
        cidr: cidr(192, 168, 50, 28, 24),
        gateway: Some(Ipv4Addr::new(192, 168, 50, 1)),
        dns_servers: [
            Some(Ipv4Addr::new(192, 168, 50, 1)),
            Some(Ipv4Addr::new(1, 1, 1, 1)),
        ],
        metric: RouteMetric(METRIC_PHYSICAL_ETHERNET),
        never_default: false,
    };

    let mut engine = RoutePolicyEngine::new();
    engine.add_static_profile(eth_profile).unwrap();

    // Step 1: USB CDC-NCM peripheral enumerates FIRST at boot before physical Ethernet.
    let usb_id = InterfaceId(1);
    engine
        .attach_interface(
            usb_id,
            String::from("usbncm0"),
            InterfaceKind::UsbPeripheralNcm,
            usb_ncm_mac,
            LinkState::Up,
        )
        .unwrap();

    let usb_iface = engine.interface(usb_id).unwrap();
    assert_eq!(usb_iface.assigned_cidr, None);
    assert_eq!(usb_iface.gateway, None);
    assert_eq!(usb_iface.bound_profile_mac, None);
    assert!(usb_iface.never_default);
    assert_eq!(engine.compute_routes().default_route, None);

    // Explicit attempt to bind Ethernet's MAC profile onto USB-NCM fails closed.
    assert_eq!(
        engine.apply_profile_to_interface(eth_mac, usb_id),
        Err(RoutePolicyError::InterfaceKindMismatch)
    );

    // Even a USB-NCM peripheral attempting to claim the LAN subnet 192.168.50.0/24 is blocked
    // BEFORE Ethernet has even enumerated!
    assert_eq!(
        engine.configure_interface(usb_id, cidr(192, 168, 50, 2, 24), None, None, true),
        Err(RoutePolicyError::SubnetCollisionWithPrimaryLan)
    );
    // And attempting to install a default route or gateway on USB-NCM is blocked.
    assert_eq!(
        engine.configure_interface(
            usb_id,
            cidr(169, 254, 77, 1, 30),
            Some(Ipv4Addr::new(169, 254, 77, 2)),
            None,
            false,
        ),
        Err(RoutePolicyError::UsbPeripheralDefaultRouteForbidden)
    );

    // Assign isolated point-to-point subnet with never_default = true.
    engine
        .configure_interface(usb_id, cidr(169, 254, 77, 1, 30), None, None, true)
        .unwrap();
    let table_usb_only = engine.compute_routes();
    assert_eq!(table_usb_only.default_route, None);
    assert_eq!(
        table_usb_only
            .lookup(Ipv4Addr::new(169, 254, 77, 2))
            .map(|r| r.interface_id),
        Some(usb_id)
    );
    assert_eq!(table_usb_only.lookup(Ipv4Addr::new(192, 168, 50, 1)), None);

    // Step 2: Physical Ethernet enumerates later with its bound MAC and immediately claims
    // 192.168.50.28/24 + default gateway 192.168.50.1 (metric 100) while USB peer remains reachable.
    let eth_id = InterfaceId(2);
    engine
        .attach_interface(
            eth_id,
            String::from("eth0"),
            InterfaceKind::PhysicalEthernet,
            eth_mac,
            LinkState::Up,
        )
        .unwrap();

    let eth_iface = engine.interface(eth_id).unwrap();
    assert_eq!(eth_iface.assigned_cidr, Some(cidr(192, 168, 50, 28, 24)));
    assert_eq!(eth_iface.gateway, Some(Ipv4Addr::new(192, 168, 50, 1)));
    assert_eq!(eth_iface.bound_profile_mac, Some(eth_mac));

    let table_both = engine.compute_routes();
    let def = table_both.default_route.expect("ethernet default route");
    assert_eq!(def.interface_id, eth_id);
    assert_eq!(def.interface_kind, InterfaceKind::PhysicalEthernet);
    assert_eq!(def.gateway, Some(Ipv4Addr::new(192, 168, 50, 1)));
    assert_eq!(def.metric, RouteMetric(METRIC_PHYSICAL_ETHERNET));
    assert_eq!(
        table_both
            .lookup(Ipv4Addr::new(192, 168, 50, 99))
            .map(|r| r.interface_id),
        Some(eth_id)
    );
    assert_eq!(
        table_both
            .lookup(Ipv4Addr::new(169, 254, 77, 2))
            .map(|r| r.interface_id),
        Some(usb_id)
    );
    assert_eq!(engine.stats().unauthorized_hijacks, 0);
}

#[test]
fn ethernet_wifi_usb_uplink_failover_failback_and_multi_peer_routing() {
    let eth_mac = MacAddress([0x70, 0x85, 0xC2, 0x01, 0x02, 0x03]);
    let wifi_mac = MacAddress([0xA4, 0x6B, 0xB6, 0x04, 0x05, 0x06]);
    let usb_uplink_mac = MacAddress([0x02, 0x33, 0x44, 0x55, 0x66, 0x77]);
    let usb_ncm_mac = MacAddress([0x02, 0x99, 0x88, 0x77, 0x66, 0x55]);

    let mut engine = RoutePolicyEngine::new();
    let eth = InterfaceId(1);
    let wifi = InterfaceId(2);
    let usb_up = InterfaceId(3);
    let usb_peer = InterfaceId(4);

    engine
        .attach_interface(
            eth,
            String::from("eth0"),
            InterfaceKind::PhysicalEthernet,
            eth_mac,
            LinkState::Up,
        )
        .unwrap();
    engine
        .attach_interface(
            wifi,
            String::from("wlan0"),
            InterfaceKind::WifiStation,
            wifi_mac,
            LinkState::Up,
        )
        .unwrap();
    engine
        .attach_interface(
            usb_up,
            String::from("usbup0"),
            InterfaceKind::UsbExplicitUplink,
            usb_uplink_mac,
            LinkState::Up,
        )
        .unwrap();
    engine
        .attach_interface(
            usb_peer,
            String::from("usbncm0"),
            InterfaceKind::UsbPeripheralNcm,
            usb_ncm_mac,
            LinkState::Up,
        )
        .unwrap();

    engine
        .configure_interface(
            eth,
            cidr(192, 168, 50, 28, 24),
            Some(Ipv4Addr::new(192, 168, 50, 1)),
            None,
            false,
        )
        .unwrap();
    engine
        .configure_interface(
            wifi,
            cidr(192, 168, 60, 28, 24),
            Some(Ipv4Addr::new(192, 168, 60, 1)),
            None,
            false,
        )
        .unwrap();
    engine
        .configure_interface(
            usb_up,
            cidr(172, 20, 10, 2, 28),
            Some(Ipv4Addr::new(172, 20, 10, 1)),
            None,
            false,
        )
        .unwrap();
    engine
        .configure_interface(usb_peer, cidr(10, 250, 0, 1, 30), None, None, true)
        .unwrap();

    // Metric hierarchy: Ethernet (100) < Wi-Fi (200) < UsbExplicitUplink (300); UsbPeripheralNcm never default.
    let t1 = engine.compute_routes();
    assert_eq!(t1.default_route.unwrap().interface_id, eth);
    assert_eq!(
        t1.default_route.unwrap().metric,
        RouteMetric(METRIC_PHYSICAL_ETHERNET)
    );
    // All four peers simultaneously reachable via longest-prefix direct routes.
    assert_eq!(
        t1.lookup(Ipv4Addr::new(192, 168, 50, 77))
            .unwrap()
            .interface_id,
        eth
    );
    assert_eq!(
        t1.lookup(Ipv4Addr::new(192, 168, 60, 77))
            .unwrap()
            .interface_id,
        wifi
    );
    assert_eq!(
        t1.lookup(Ipv4Addr::new(172, 20, 10, 9))
            .unwrap()
            .interface_id,
        usb_up
    );
    assert_eq!(
        t1.lookup(Ipv4Addr::new(10, 250, 0, 2))
            .unwrap()
            .interface_id,
        usb_peer
    );
    assert_eq!(
        t1.lookup(Ipv4Addr::new(8, 8, 8, 8)).unwrap().interface_id,
        eth
    );

    // Ethernet unplug -> seamless failover to Wi-Fi (metric 200).
    engine.set_link_state(eth, LinkState::Down).unwrap();
    let t2 = engine.compute_routes();
    assert_eq!(t2.default_route.unwrap().interface_id, wifi);
    assert_eq!(
        t2.default_route.unwrap().metric,
        RouteMetric(METRIC_WIFI_STATION)
    );
    assert_eq!(
        t2.lookup(Ipv4Addr::new(10, 250, 0, 2))
            .unwrap()
            .interface_id,
        usb_peer
    );

    // Wi-Fi drops too -> seamless failover to explicit USB uplink (metric 300).
    engine.set_link_state(wifi, LinkState::Down).unwrap();
    let t3 = engine.compute_routes();
    assert_eq!(t3.default_route.unwrap().interface_id, usb_up);
    assert_eq!(
        t3.default_route.unwrap().metric,
        RouteMetric(METRIC_USB_EXPLICIT_UPLINK)
    );

    // Explicit USB uplink drops -> USB peripheral NCM NEVER takes default route (default = None).
    engine.set_link_state(usb_up, LinkState::Down).unwrap();
    let t4 = engine.compute_routes();
    assert_eq!(t4.default_route, None);
    assert_eq!(
        t4.lookup(Ipv4Addr::new(10, 250, 0, 2))
            .unwrap()
            .interface_id,
        usb_peer
    );

    // Ethernet replug -> automatic failback to Ethernet (metric 100).
    engine.set_link_state(eth, LinkState::Up).unwrap();
    engine.set_link_state(wifi, LinkState::Up).unwrap();
    let t5 = engine.compute_routes();
    assert_eq!(t5.default_route.unwrap().interface_id, eth);
}

#[test]
fn adversarial_1200_hijack_mac_spoof_collision_probes_and_100_hotplug_cycles() {
    let eth_mac = MacAddress([0x70, 0x85, 0xC2, 0xAA, 0xBB, 0xCC]);
    let other_eth_mac = MacAddress([0x70, 0x85, 0xC2, 0xDD, 0xEE, 0xFF]);
    let wifi_mac = MacAddress([0xA4, 0x6B, 0xB6, 0x11, 0x22, 0x33]);
    let usb_mac = MacAddress([0x02, 0xDE, 0xAD, 0xBE, 0xEF, 0x01]);
    let usb_up_mac = MacAddress([0x02, 0xCA, 0xFE, 0xBA, 0xBE, 0x02]);

    let eth_profile = NetworkProfile {
        mac: eth_mac,
        kind: InterfaceKind::PhysicalEthernet,
        cidr: cidr(192, 168, 50, 28, 24),
        gateway: Some(Ipv4Addr::new(192, 168, 50, 1)),
        dns_servers: [Some(Ipv4Addr::new(1, 1, 1, 1)), None],
        metric: RouteMetric(METRIC_PHYSICAL_ETHERNET),
        never_default: false,
    };

    let mut engine = RoutePolicyEngine::new();
    engine.add_static_profile(eth_profile).unwrap();

    let eth = InterfaceId(1);
    let eth2 = InterfaceId(2);
    let wifi = InterfaceId(3);
    let usb = InterfaceId(4);
    let usb_up = InterfaceId(5);

    engine
        .attach_interface(
            eth,
            String::from("eth0"),
            InterfaceKind::PhysicalEthernet,
            eth_mac,
            LinkState::Up,
        )
        .unwrap();
    engine
        .attach_interface(
            eth2,
            String::from("eth1"),
            InterfaceKind::PhysicalEthernet,
            other_eth_mac,
            LinkState::Up,
        )
        .unwrap();
    engine
        .attach_interface(
            wifi,
            String::from("wlan0"),
            InterfaceKind::WifiStation,
            wifi_mac,
            LinkState::Up,
        )
        .unwrap();
    engine
        .attach_interface(
            usb,
            String::from("usbncm0"),
            InterfaceKind::UsbPeripheralNcm,
            usb_mac,
            LinkState::Up,
        )
        .unwrap();
    engine
        .attach_interface(
            usb_up,
            String::from("usbup0"),
            InterfaceKind::UsbExplicitUplink,
            usb_up_mac,
            LinkState::Up,
        )
        .unwrap();

    engine
        .configure_interface(
            wifi,
            cidr(192, 168, 70, 10, 24),
            Some(Ipv4Addr::new(192, 168, 70, 1)),
            None,
            false,
        )
        .unwrap();
    engine
        .configure_interface(usb, cidr(10, 240, 0, 1, 30), None, None, true)
        .unwrap();

    // 1,200 adversarial probes spanning 10 hijack/spoof/collision/malformed attack classes.
    let mut denied = 0u32;
    for i in 0u32..1_200 {
        let ok_denied = match i % 10 {
            // 0: USB-NCM requesting default route (`never_default = false`) or gateway.
            0 => {
                engine.configure_interface(
                    usb,
                    cidr(10, 240, 0, 1, 30),
                    Some(Ipv4Addr::new(10, 240, 0, 2)),
                    None,
                    false,
                ) == Err(RoutePolicyError::UsbPeripheralDefaultRouteForbidden)
            }
            // 1: USB-NCM trying to lower metric <= Wi-Fi (200) or Ethernet (100).
            1 => {
                engine.configure_interface(
                    usb,
                    cidr(10, 240, 0, 1, 30),
                    None,
                    Some(RouteMetric(50 + (i % 150))),
                    true,
                ) == Err(RoutePolicyError::MetricHijackForbidden)
            }
            // 2: Explicit USB uplink trying to outrank Wi-Fi (<= 200) or Ethernet.
            2 => {
                engine.configure_interface(
                    usb_up,
                    cidr(172, 20, 20, 2, 24),
                    Some(Ipv4Addr::new(172, 20, 20, 1)),
                    Some(RouteMetric(10 + (i % 190))),
                    false,
                ) == Err(RoutePolicyError::MetricHijackForbidden)
            }
            // 3: Wi-Fi trying to outrank Ethernet (<= 100).
            3 => {
                engine.configure_interface(
                    wifi,
                    cidr(192, 168, 70, 10, 24),
                    Some(Ipv4Addr::new(192, 168, 70, 1)),
                    Some(RouteMetric(1 + (i % 100))),
                    false,
                ) == Err(RoutePolicyError::MetricHijackForbidden)
            }
            // 4: Cross-kind static profile attachment (Ethernet profile -> USB-NCM or Wi-Fi).
            4 => {
                let target = if (i / 10) % 2 == 0 { usb } else { wifi };
                engine.apply_profile_to_interface(eth_mac, target)
                    == Err(RoutePolicyError::InterfaceKindMismatch)
            }
            // 5: Mismatched-MAC static profile attachment onto a second Ethernet NIC.
            5 => {
                engine.apply_profile_to_interface(eth_mac, eth2)
                    == Err(RoutePolicyError::MacBindingMismatch)
            }
            // 6: USB-NCM attempting overlapping primary LAN CIDR (exact, subset /25, or superset /16).
            6 => {
                let bad_cidr = match (i / 10) % 3 {
                    0 => cidr(192, 168, 50, ((i % 200) + 2) as u8, 24),
                    1 => cidr(192, 168, 50, 129, 25),
                    _ => cidr(192, 168, 99, 1, 16),
                };
                engine.configure_interface(usb, bad_cidr, None, None, true)
                    == Err(RoutePolicyError::SubnetCollisionWithPrimaryLan)
            }
            // 7: USB-NCM attempting overlapping active Wi-Fi primary subnet.
            7 => {
                engine.configure_interface(
                    usb,
                    cidr(192, 168, 70, ((i % 200) + 20) as u8, 24),
                    None,
                    None,
                    true,
                ) == Err(RoutePolicyError::SubnetCollisionWithPrimaryLan)
            }
            // 8: Persisting a policy-violating USB-NCM profile with gateway or low metric.
            8 => {
                let bad_prof = NetworkProfile {
                    mac: MacAddress([0x02, 0x11, 0x22, 0x33, (i & 0xFF) as u8, 0x09]),
                    kind: InterfaceKind::UsbPeripheralNcm,
                    cidr: cidr(10, 245, 0, 1, 30),
                    gateway: Some(Ipv4Addr::new(10, 245, 0, 2)),
                    dns_servers: [None, None],
                    metric: RouteMetric(METRIC_USB_PERIPHERAL_DIRECT),
                    never_default: false,
                };
                engine.add_static_profile(bad_prof)
                    == Err(RoutePolicyError::UsbPeripheralDefaultRouteForbidden)
            }
            // 9: Invalid multicast/broadcast/zero MAC registration.
            _ => {
                let bad_mac = match (i / 10) % 3 {
                    0 => MacAddress::ZERO,
                    1 => MacAddress([0xFF; 6]),
                    _ => MacAddress([0x01, 0x00, 0x5E, 0x00, 0x00, 0x01]),
                };
                engine.attach_interface(
                    InterfaceId(9000 + i),
                    String::from("bad0"),
                    InterfaceKind::UsbPeripheralNcm,
                    bad_mac,
                    LinkState::Up,
                ) == Err(RoutePolicyError::InvalidMacAddress)
            }
        };
        assert!(ok_denied, "adversarial probe #{i} was not denied");
        denied += 1;
        // Primary Ethernet default route must never move during any adversarial probe.
        assert_eq!(
            engine.compute_routes().default_route.unwrap().interface_id,
            eth
        );
    }
    assert_eq!(denied, 1_200);
    assert_eq!(engine.stats().unauthorized_hijacks, 0);
    assert!(engine.stats().hijack_attempts_blocked >= 600);
    assert!(engine.stats().subnet_collisions_blocked >= 240);

    // 100 hotplug churn cycles on transient USB-NCM peripherals.
    let base_count = engine.stats().attached_interfaces;
    for cycle in 0u32..100 {
        let dyn_id = InterfaceId(500 + cycle);
        let dyn_mac = MacAddress([
            0x02,
            0xAA,
            (cycle >> 8) as u8,
            (cycle & 0xFF) as u8,
            0x00,
            0x01,
        ]);
        engine
            .attach_interface(
                dyn_id,
                format!("usbhot{cycle}"),
                InterfaceKind::UsbPeripheralNcm,
                dyn_mac,
                LinkState::Up,
            )
            .unwrap();
        engine
            .configure_interface(
                dyn_id,
                cidr(10, 249, (cycle % 250) as u8, 1, 30),
                None,
                None,
                true,
            )
            .unwrap();
        let table = engine.compute_routes();
        assert_eq!(table.default_route.unwrap().interface_id, eth);
        assert_eq!(
            table
                .lookup(Ipv4Addr::new(10, 249, (cycle % 250) as u8, 2))
                .unwrap()
                .interface_id,
            dyn_id
        );
        engine.detach_interface(dyn_id).unwrap();
    }
    assert_eq!(engine.stats().attached_interfaces, base_count);
}

#[test]
fn crnnet01_persistence_roundtrip_tamper_detection_and_secret_redaction() {
    let eth_mac = MacAddress([0x70, 0x85, 0xC2, 0x12, 0x34, 0x56]);
    let wifi_mac = MacAddress([0xA4, 0x6B, 0xB6, 0x65, 0x43, 0x21]);
    let usb_mac = MacAddress([0x02, 0x10, 0x20, 0x30, 0x40, 0x50]);

    let eth_prof = NetworkProfile {
        mac: eth_mac,
        kind: InterfaceKind::PhysicalEthernet,
        cidr: cidr(192, 168, 50, 28, 24),
        gateway: Some(Ipv4Addr::new(192, 168, 50, 1)),
        dns_servers: [Some(Ipv4Addr::new(9, 9, 9, 9)), None],
        metric: RouteMetric(METRIC_PHYSICAL_ETHERNET),
        never_default: false,
    };
    let usb_prof = NetworkProfile {
        mac: usb_mac,
        kind: InterfaceKind::UsbPeripheralNcm,
        cidr: cidr(10, 250, 1, 1, 30),
        gateway: None,
        dns_servers: [None, None],
        metric: RouteMetric(METRIC_USB_PERIPHERAL_DIRECT),
        never_default: true,
    };

    let secret_pass = "UltraSecretWifiKey_DoNotLog_9911!";
    let wifi_high = WifiNetworkProfile::new(
        String::from("Studio-5G"),
        WifiSecurity::Wpa3Sae,
        100,
        Some(wifi_mac),
        Some(secret_pass.as_bytes()),
    )
    .unwrap();
    let wifi_low = WifiNetworkProfile::new(
        String::from("GuestOpen"),
        WifiSecurity::Open,
        10,
        None,
        None,
    )
    .unwrap();

    // Secret redaction in Debug and summaries.
    let debug_text = format!("{wifi_high:?}");
    assert!(!debug_text.contains(secret_pass));
    assert!(debug_text.contains("has_passphrase: true"));

    let mut engine = RoutePolicyEngine::new();
    engine.add_static_profile(eth_prof).unwrap();
    engine.add_static_profile(usb_prof).unwrap();
    engine.add_wifi_profile(wifi_low).unwrap();
    engine.add_wifi_profile(wifi_high).unwrap();

    let summary = engine.status_summary();
    assert!(!summary.contains(secret_pass));
    assert!(summary.contains("Studio-5G(wpa3_sae,prio=100,has_passphrase=true)"));

    // Autoconnect priority selection respects bound_mac and highest priority.
    let chosen = engine
        .select_wifi_profile(&["GuestOpen", "Studio-5G"], wifi_mac)
        .unwrap();
    assert_eq!(chosen.ssid, "Studio-5G");
    assert!(chosen.has_passphrase);
    let chosen_other_mac = engine
        .select_wifi_profile(
            &["GuestOpen", "Studio-5G"],
            MacAddress([0x02, 1, 2, 3, 4, 5]),
        )
        .unwrap();
    assert_eq!(chosen_other_mac.ssid, "GuestOpen");

    // CRNNET01 encode/decode exact round-trip.
    let bytes = engine.encode_profile_store().unwrap();
    assert_eq!(&bytes[..8], &PROFILE_STORE_MAGIC);
    let restored = RoutePolicyEngine::from_profile_store(&bytes).unwrap();
    assert_eq!(restored.static_profiles(), engine.static_profiles());
    assert_eq!(
        restored.wifi_profile_summaries(),
        engine.wifi_profile_summaries()
    );

    // Every single-byte tamper across the entire CRNNET01 buffer fails closed.
    for idx in 0..bytes.len() {
        let mut bad = bytes.clone();
        bad[idx] ^= 0x01;
        assert!(
            decode_profile_store(&bad).is_err(),
            "byte {idx} corruption was not rejected"
        );
    }

    // Truncated buffer and bad magic fail closed.
    assert_eq!(
        decode_profile_store(&bytes[..10]),
        Err(ProfileStoreError::Truncated)
    );
    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        decode_profile_store(&bad_magic),
        Err(ProfileStoreError::InvalidMagic)
    );

    // Direct encode_profile_store refuses policy-violating profiles.
    let mut bad_usb = usb_prof;
    bad_usb.never_default = false;
    assert_eq!(
        encode_profile_store(&[bad_usb], &[]),
        Err(RoutePolicyError::UsbPeripheralDefaultRouteForbidden)
    );
}

#[test]
fn selftest_report_passes_all_routing_policy_gates() {
    let report = run_selftest();
    assert!(
        report.passed,
        "net_route_policy selftest failed: {report:?}"
    );
    assert!(report.usb_before_ethernet_verified);
    assert!(report.failover_failback_verified);
    assert!(report.multi_peer_routing_verified);
    assert!(report.adversarial_probes_tested >= 1_000);
    assert_eq!(
        report.adversarial_probes_denied,
        report.adversarial_probes_tested
    );
    assert_eq!(report.unauthorized_hijacks, 0);
    assert_eq!(report.hotplug_churn_cycles, 100);
    assert!(report.persistence_roundtrip_verified);
    assert!(report.secret_redaction_verified);
}
