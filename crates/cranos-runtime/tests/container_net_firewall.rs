use cranos_runtime::container_net_firewall::{
    AddressScope, AllowRule, ContainerId, ContainerNetFirewall, ContainerNetProfile, DropReason,
    EgressRateLimiterConfig, FirewallError, FlowKey, HOST_HTTP_API_PORT, HOST_VNC_PORT, Ipv4Addr,
    Ipv4Cidr, NetAccessMode, POLICY_CODEC_MAGIC, PacketMeta, PacketProto, PacketVerdict, PortRange,
    RuleProto, TokenBucketConfig, run_selftest,
};

#[test]
fn all_four_access_modes_and_rfc1918_lan_guard() {
    let mut fw = ContainerNetFirewall::new();
    let src = Ipv4Addr::new(10, 200, 0, 10);

    // Unregistered container fails closed.
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(99),
            PacketMeta::egress(
                PacketProto::Tcp,
                src,
                40000,
                Ipv4Addr::new(1, 1, 1, 1),
                443,
                64
            ),
            10,
        ),
        PacketVerdict::Drop(DropReason::UnknownContainer)
    );
    assert_eq!(fw.unknown_container_drops(), 1);

    // 1. AirgappedOffline drops both egress and ingress unconditionally.
    fw.upsert_container(ContainerNetProfile::airgapped(ContainerId(1)))
        .expect("register airgapped");
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(1),
            PacketMeta::egress(
                PacketProto::Tcp,
                src,
                40000,
                Ipv4Addr::new(1, 1, 1, 1),
                443,
                128
            ),
            100,
        ),
        PacketVerdict::Drop(DropReason::ContainerAirgapped)
    );
    assert_eq!(
        fw.evaluate_ingress(
            ContainerId(1),
            PacketMeta::ingress(
                PacketProto::Tcp,
                Ipv4Addr::new(1, 1, 1, 1),
                443,
                src,
                40000,
                128
            ),
            101,
        ),
        PacketVerdict::Drop(DropReason::ContainerAirgapped)
    );

    // 2. InternetOnlyLanBlocked allows public routable peers and drops every non-public scope.
    fw.upsert_container(ContainerNetProfile::internet_only(ContainerId(2)))
        .expect("register internet-only");

    for (public_ip, port) in [
        (Ipv4Addr::new(1, 1, 1, 1), 443),
        (Ipv4Addr::new(8, 8, 8, 8), 53),
        (Ipv4Addr::new(93, 184, 216, 34), 443),
        (Ipv4Addr::new(100, 63, 255, 255), 443),
        (Ipv4Addr::new(100, 128, 0, 1), 443),
        (Ipv4Addr::new(172, 15, 255, 255), 443),
        (Ipv4Addr::new(172, 32, 0, 1), 443),
    ] {
        assert_eq!(
            fw.evaluate_egress(
                ContainerId(2),
                PacketMeta::egress(PacketProto::Tcp, src, 41000, public_ip, port, 256),
                200,
            ),
            PacketVerdict::Allow,
            "public address {public_ip} should be allowed"
        );
    }

    let blocked_cases = [
        (Ipv4Addr::new(10, 0, 0, 1), AddressScope::Rfc1918Private),
        (
            Ipv4Addr::new(10, 255, 255, 254),
            AddressScope::Rfc1918Private,
        ),
        (Ipv4Addr::new(172, 16, 0, 1), AddressScope::Rfc1918Private),
        (
            Ipv4Addr::new(172, 31, 255, 254),
            AddressScope::Rfc1918Private,
        ),
        (Ipv4Addr::new(192, 168, 0, 1), AddressScope::Rfc1918Private),
        (
            Ipv4Addr::new(192, 168, 255, 254),
            AddressScope::Rfc1918Private,
        ),
        (Ipv4Addr::new(100, 64, 0, 1), AddressScope::Cgnat),
        (Ipv4Addr::new(100, 127, 255, 254), AddressScope::Cgnat),
        (Ipv4Addr::new(169, 254, 0, 1), AddressScope::LinkLocal),
        (Ipv4Addr::new(169, 254, 169, 254), AddressScope::LinkLocal),
        (Ipv4Addr::new(127, 0, 0, 1), AddressScope::Loopback),
        (Ipv4Addr::new(127, 255, 255, 254), AddressScope::Loopback),
        (Ipv4Addr::new(0, 0, 0, 0), AddressScope::Unspecified),
        (Ipv4Addr::new(0, 1, 2, 3), AddressScope::Unspecified),
        (Ipv4Addr::new(224, 0, 0, 1), AddressScope::Multicast),
        (Ipv4Addr::new(239, 255, 255, 250), AddressScope::Multicast),
        (Ipv4Addr::new(255, 255, 255, 255), AddressScope::Broadcast),
        (Ipv4Addr::new(240, 0, 0, 1), AddressScope::Reserved),
    ];
    for (ip, expected_scope) in blocked_cases {
        assert_eq!(
            fw.evaluate_egress(
                ContainerId(2),
                PacketMeta::egress(PacketProto::Udp, src, 41001, ip, 443, 64),
                201,
            ),
            PacketVerdict::Drop(DropReason::NonPublicAddressBlocked(expected_scope)),
            "non-public address {ip} must be blocked"
        );
    }

    // 3. AllowListedPeers matches explicit CIDR/protocol/port rules bidirectionally.
    let quest_rule = AllowRule {
        peer_cidr: Ipv4Cidr::host(Ipv4Addr::new(192, 168, 1, 99)),
        proto: RuleProto::Udp,
        peer_ports: PortRange::new(9940, 9950).expect("valid port range"),
    };
    let build_cache_rule = AllowRule {
        peer_cidr: Ipv4Cidr::new(Ipv4Addr::new(10, 50, 0, 99), 24).expect("valid cidr"),
        proto: RuleProto::Tcp,
        peer_ports: PortRange::single(8000),
    };
    fw.upsert_container(ContainerNetProfile::allow_listed(
        ContainerId(3),
        vec![quest_rule, build_cache_rule],
    ))
    .expect("register allow-listed");

    assert_eq!(
        fw.evaluate_egress(
            ContainerId(3),
            PacketMeta::egress(
                PacketProto::Udp,
                src,
                50000,
                Ipv4Addr::new(192, 168, 1, 99),
                9944,
                1200,
            ),
            300,
        ),
        PacketVerdict::Allow
    );
    // Matching ingress reply shares the exact same flow slot.
    assert_eq!(
        fw.evaluate_ingress(
            ContainerId(3),
            PacketMeta::ingress(
                PacketProto::Udp,
                Ipv4Addr::new(192, 168, 1, 99),
                9944,
                src,
                50000,
                1200,
            ),
            301,
        ),
        PacketVerdict::Allow
    );
    assert_eq!(fw.active_flow_count(ContainerId(3)), Some(1));

    // Wrong protocol, wrong port, or outside CIDR are denied.
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(3),
            PacketMeta::egress(
                PacketProto::Tcp,
                src,
                50000,
                Ipv4Addr::new(192, 168, 1, 99),
                9944,
                100,
            ),
            302,
        ),
        PacketVerdict::Drop(DropReason::NotInAllowList)
    );
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(3),
            PacketMeta::egress(
                PacketProto::Udp,
                src,
                50000,
                Ipv4Addr::new(192, 168, 1, 99),
                9951,
                100,
            ),
            303,
        ),
        PacketVerdict::Drop(DropReason::NotInAllowList)
    );
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(3),
            PacketMeta::egress(
                PacketProto::Tcp,
                src,
                50001,
                Ipv4Addr::new(10, 50, 0, 200),
                8000,
                100,
            ),
            304,
        ),
        PacketVerdict::Allow
    );
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(3),
            PacketMeta::egress(
                PacketProto::Tcp,
                src,
                50002,
                Ipv4Addr::new(10, 50, 1, 1),
                8000,
                100,
            ),
            305,
        ),
        PacketVerdict::Drop(DropReason::NotInAllowList)
    );

    // 4. LanAndInternet allows public + LAN peers while still blocking loopback boundary escapes.
    fw.upsert_container(ContainerNetProfile::lan_and_internet(ContainerId(4)))
        .expect("register lan+internet");
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(4),
            PacketMeta::egress(
                PacketProto::Tcp,
                src,
                51000,
                Ipv4Addr::new(192, 168, 1, 50),
                443,
                64
            ),
            400,
        ),
        PacketVerdict::Allow
    );
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(4),
            PacketMeta::egress(
                PacketProto::Tcp,
                src,
                51001,
                Ipv4Addr::new(127, 0, 0, 1),
                22,
                64
            ),
            401,
        ),
        PacketVerdict::Drop(DropReason::HostLoopbackBlocked)
    );

    // Direction mismatch fails closed.
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(4),
            PacketMeta::ingress(
                PacketProto::Tcp,
                Ipv4Addr::new(1, 1, 1, 1),
                443,
                src,
                51000,
                64
            ),
            402,
        ),
        PacketVerdict::Drop(DropReason::DirectionMismatch)
    );
    assert_eq!(
        fw.evaluate_ingress(
            ContainerId(4),
            PacketMeta::egress(
                PacketProto::Tcp,
                src,
                51000,
                Ipv4Addr::new(1, 1, 1, 1),
                443,
                64
            ),
            403,
        ),
        PacketVerdict::Drop(DropReason::DirectionMismatch)
    );
}

#[test]
fn host_control_plane_isolation_unconditional_across_all_modes() {
    let mut fw = ContainerNetFirewall::new();
    let host_lan = Ipv4Addr::new(192, 168, 1, 10);
    let host_gw = Ipv4Addr::new(10, 0, 2, 2);
    fw.add_host_ip(host_lan).expect("add host lan ip");
    fw.add_host_ip(host_gw).expect("add host gw ip");
    fw.add_protected_host_port(9443)
        .expect("add custom admin port");

    // Mandatory CranOS control-plane ports cannot be removed.
    assert_eq!(
        fw.remove_protected_host_port(HOST_HTTP_API_PORT),
        Err(FirewallError::ProtectedPortImmutable(HOST_HTTP_API_PORT))
    );
    assert_eq!(
        fw.remove_protected_host_port(HOST_VNC_PORT),
        Err(FirewallError::ProtectedPortImmutable(HOST_VNC_PORT))
    );

    // Even an overly broad wildcard or explicit host-targeting allow rule cannot bypass the shield.
    let wildcard_rule = AllowRule {
        peer_cidr: Ipv4Cidr::new(Ipv4Addr::new(0, 0, 0, 0), 0).expect("wildcard cidr"),
        proto: RuleProto::Any,
        peer_ports: PortRange::any(),
    };
    let explicit_host_api = AllowRule {
        peer_cidr: Ipv4Cidr::host(host_lan),
        proto: RuleProto::Tcp,
        peer_ports: PortRange::single(HOST_HTTP_API_PORT),
    };
    fw.upsert_container(ContainerNetProfile::lan_and_internet(ContainerId(10)))
        .expect("register lan");
    fw.upsert_container(ContainerNetProfile::allow_listed(
        ContainerId(11),
        vec![wildcard_rule, explicit_host_api],
    ))
    .expect("register allow-listed wildcard");

    let src = Ipv4Addr::new(10, 200, 0, 15);
    let protected_targets = [
        host_lan,
        host_gw,
        Ipv4Addr::new(127, 0, 0, 1),
        Ipv4Addr::new(127, 42, 0, 9),
        Ipv4Addr::new(0, 0, 0, 0),
    ];
    let protected_ports = [HOST_HTTP_API_PORT, HOST_VNC_PORT, 9443];

    for cid in [ContainerId(10), ContainerId(11)] {
        for &target in &protected_targets {
            for &port in &protected_ports {
                for proto in [PacketProto::Tcp, PacketProto::Udp] {
                    assert_eq!(
                        fw.evaluate_egress(
                            cid,
                            PacketMeta::egress(proto, src, 45000, target, port, 128),
                            1_000,
                        ),
                        PacketVerdict::Drop(DropReason::HostControlPlaneProtected),
                        "egress to {target}:{port} ({proto:?}) must be unconditionally dropped"
                    );
                    assert_eq!(
                        fw.evaluate_ingress(
                            cid,
                            PacketMeta::ingress(proto, target, port, src, 45000, 128),
                            1_001,
                        ),
                        PacketVerdict::Drop(DropReason::HostControlPlaneProtected),
                        "ingress from {target}:{port} ({proto:?}) must be unconditionally dropped"
                    );
                }
            }
        }
    }

    // Remote non-host LAN device on port 8080 remains reachable under LanAndInternet.
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(10),
            PacketMeta::egress(
                PacketProto::Tcp,
                src,
                45010,
                Ipv4Addr::new(192, 168, 1, 55),
                HOST_HTTP_API_PORT,
                128,
            ),
            1_010,
        ),
        PacketVerdict::Allow
    );

    // Custom admin port can be removed cleanly while 8080/5900 stay locked.
    assert_eq!(fw.remove_protected_host_port(9443), Ok(true));
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(10),
            PacketMeta::egress(PacketProto::Tcp, src, 45011, host_lan, 9443, 64),
            1_020,
        ),
        PacketVerdict::Allow
    );
}

#[test]
fn global_airgap_kill_switch_instant_drop_and_clean_restore() {
    let mut fw = ContainerNetFirewall::new();
    let src = Ipv4Addr::new(10, 200, 0, 20);
    let peer_pub = Ipv4Addr::new(8, 8, 8, 8);
    let peer_lan = Ipv4Addr::new(192, 168, 1, 88);

    fw.upsert_container(ContainerNetProfile::internet_only(ContainerId(1)))
        .expect("c1");
    fw.upsert_container(ContainerNetProfile::allow_listed(
        ContainerId(2),
        vec![AllowRule {
            peer_cidr: Ipv4Cidr::host(peer_lan),
            proto: RuleProto::Udp,
            peer_ports: PortRange::single(9944),
        }],
    ))
    .expect("c2");
    fw.upsert_container(ContainerNetProfile::lan_and_internet(ContainerId(3)))
        .expect("c3");

    let p1 = PacketMeta::egress(PacketProto::Tcp, src, 40001, peer_pub, 443, 256);
    let p2 = PacketMeta::egress(PacketProto::Udp, src, 40002, peer_lan, 9944, 512);
    let p3 = PacketMeta::ingress(PacketProto::Tcp, peer_lan, 443, src, 40003, 256);

    assert_eq!(
        fw.evaluate_egress(ContainerId(1), p1, 10),
        PacketVerdict::Allow
    );
    assert_eq!(
        fw.evaluate_egress(ContainerId(2), p2, 10),
        PacketVerdict::Allow
    );
    assert_eq!(
        fw.evaluate_ingress(ContainerId(3), p3, 10),
        PacketVerdict::Allow
    );

    // Activate global kill-switch: immediate drop across every container with zero grace delay.
    fw.set_global_airgap(true);
    assert!(fw.is_global_airgap());
    assert_eq!(
        fw.evaluate_egress(ContainerId(1), p1, 11),
        PacketVerdict::Drop(DropReason::GlobalAirgapActive)
    );
    assert_eq!(
        fw.evaluate_egress(ContainerId(2), p2, 11),
        PacketVerdict::Drop(DropReason::GlobalAirgapActive)
    );
    assert_eq!(
        fw.evaluate_ingress(ContainerId(3), p3, 11),
        PacketVerdict::Drop(DropReason::GlobalAirgapActive)
    );
    // Unregistered container during global airgap also drops as GlobalAirgapActive without
    // polluting unknown_container_drops.
    assert_eq!(
        fw.evaluate_egress(ContainerId(777), p1, 11),
        PacketVerdict::Drop(DropReason::GlobalAirgapActive)
    );
    assert_eq!(fw.global_airgap_drops(), 4);
    assert_eq!(fw.unknown_container_drops(), 0);
    assert_eq!(
        fw.counters(ContainerId(1))
            .expect("c1 counters")
            .drop_reasons
            .global_airgap,
        1
    );

    // Disable global kill-switch: immediate clean restoration.
    fw.set_global_airgap(false);
    assert_eq!(
        fw.evaluate_egress(ContainerId(1), p1, 12),
        PacketVerdict::Allow
    );
    assert_eq!(
        fw.evaluate_egress(ContainerId(2), p2, 12),
        PacketVerdict::Allow
    );
    assert_eq!(
        fw.evaluate_ingress(ContainerId(3), p3, 12),
        PacketVerdict::Allow
    );
}

#[test]
fn egress_token_bucket_rate_limiter_and_flow_cap_isolation() {
    let mut fw = ContainerNetFirewall::new();

    // Noisy bulk-download container: 10,000 B/s sustained, 4,000 B burst, max 3 flows, 5s idle.
    let mut noisy = ContainerNetProfile::internet_only(ContainerId(100));
    noisy.rate_limit = EgressRateLimiterConfig {
        token_bucket: Some(TokenBucketConfig {
            bytes_per_sec: 10_000,
            burst_bytes: 4_000,
        }),
        max_active_flows: 3,
        flow_idle_timeout_us: 5_000_000,
    };
    fw.upsert_container(noisy).expect("register noisy");

    // Concurrent latency-sensitive VR container isolated from noisy container's caps.
    let quest_ip = Ipv4Addr::new(192, 168, 1, 99);
    let mut vr = ContainerNetProfile::allow_listed(
        ContainerId(200),
        vec![AllowRule {
            peer_cidr: Ipv4Cidr::host(quest_ip),
            proto: RuleProto::Udp,
            peer_ports: PortRange::single(9944),
        }],
    );
    vr.rate_limit = EgressRateLimiterConfig {
        token_bucket: Some(TokenBucketConfig {
            bytes_per_sec: 50_000_000,
            burst_bytes: 500_000,
        }),
        max_active_flows: 16,
        flow_idle_timeout_us: 10_000_000,
    };
    fw.upsert_container(vr).expect("register vr");

    let src = Ipv4Addr::new(10, 200, 0, 30);
    let dst = Ipv4Addr::new(93, 184, 216, 34);

    // Open 3 distinct flows consuming 3,000 B of the 4,000 B burst.
    for port in 5001..=5003 {
        assert_eq!(
            fw.evaluate_egress(
                ContainerId(100),
                PacketMeta::egress(PacketProto::Tcp, src, port, dst, 443, 1_000),
                1_000_000,
            ),
            PacketVerdict::Allow
        );
    }
    assert_eq!(fw.active_flow_count(ContainerId(100)), Some(3));

    // 4th distinct flow hits FlowLimitExceeded WITHOUT draining the remaining 1,000 B burst.
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(100),
            PacketMeta::egress(PacketProto::Tcp, src, 5004, dst, 443, 1_000),
            1_000_000,
        ),
        PacketVerdict::Drop(DropReason::FlowLimitExceeded)
    );

    // Existing flow 5001 still consumes the preserved 1,000 B burst cleanly.
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(100),
            PacketMeta::egress(PacketProto::Tcp, src, 5001, dst, 443, 1_000),
            1_000_000,
        ),
        PacketVerdict::Allow
    );

    // Bucket is now empty: next packet at same timestamp drops as EgressRateLimited.
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(100),
            PacketMeta::egress(PacketProto::Tcp, src, 5001, dst, 443, 1_000),
            1_000_000,
        ),
        PacketVerdict::Drop(DropReason::EgressRateLimited)
    );

    // Non-monotonic timestamp jitter does not refill or panic.
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(100),
            PacketMeta::egress(PacketProto::Tcp, src, 5001, dst, 443, 100),
            500_000,
        ),
        PacketVerdict::Drop(DropReason::EgressRateLimited)
    );

    // Advance via 100 small 1,000 us ticks (= 100,000 us total -> exact 1,000 B refilled with zero
    // fractional rounding drift!).
    let mut now = 1_000_000u64;
    for _ in 0..99 {
        now += 1_000;
        assert_eq!(
            fw.evaluate_egress(
                ContainerId(100),
                PacketMeta::egress(PacketProto::Tcp, src, 5001, dst, 443, 1_000),
                now,
            ),
            PacketVerdict::Drop(DropReason::EgressRateLimited)
        );
    }
    now += 1_000; // Exactly 100 ms elapsed -> 1,000 B accrued.
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(100),
            PacketMeta::egress(PacketProto::Tcp, src, 5001, dst, 443, 1_000),
            now,
        ),
        PacketVerdict::Allow
    );

    // Meanwhile, concurrent VR container streams 120 packets with zero interference.
    for frame in 0..120u64 {
        assert_eq!(
            fw.evaluate_egress(
                ContainerId(200),
                PacketMeta::egress(PacketProto::Udp, src, 60000, quest_ip, 9944, 1_400),
                now + frame * 8_333,
            ),
            PacketVerdict::Allow
        );
    }
    assert_eq!(
        fw.counters(ContainerId(200)).expect("vr").dropped_packets,
        0
    );

    // Explicit close_flow releases a slot immediately.
    let closed_key = FlowKey {
        proto: PacketProto::Tcp,
        local_port: 5002,
        remote_ip: dst,
        remote_port: 443,
    };
    assert!(fw.close_flow(ContainerId(100), closed_key));
    assert_eq!(fw.active_flow_count(ContainerId(100)), Some(2));
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(100),
            PacketMeta::egress(PacketProto::Tcp, src, 5004, dst, 443, 1_000),
            now + 200_000,
        ),
        PacketVerdict::Allow
    );

    // Advancing past flow_idle_timeout_us automatically sweeps expired flows (even at u64::MAX).
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(100),
            PacketMeta::egress(PacketProto::Tcp, src, 5099, dst, 443, 500),
            u64::MAX,
        ),
        PacketVerdict::Allow
    );
    assert_eq!(fw.active_flow_count(ContainerId(100)), Some(1));
}

#[test]
fn adversarial_escape_probe_campaign_over_1200_probes_100_percent_denied() {
    let mut fw = ContainerNetFirewall::new();
    let host_ips = [
        Ipv4Addr::new(192, 168, 1, 10),
        Ipv4Addr::new(10, 0, 2, 2),
        Ipv4Addr::new(172, 16, 4, 1),
    ];
    for ip in host_ips {
        fw.add_host_ip(ip).expect("host ip");
    }
    fw.add_protected_host_port(9443).expect("admin port");

    let c_inet = ContainerId(1);
    let c_lan = ContainerId(2);
    let c_wild = ContainerId(3);
    let c_airgap = ContainerId(4);

    fw.upsert_container(ContainerNetProfile::internet_only(c_inet))
        .expect("inet");
    fw.upsert_container(ContainerNetProfile::lan_and_internet(c_lan))
        .expect("lan");
    fw.upsert_container(ContainerNetProfile::allow_listed(
        c_wild,
        vec![AllowRule {
            peer_cidr: Ipv4Cidr::new(Ipv4Addr::new(0, 0, 0, 0), 0).expect("0/0"),
            proto: RuleProto::Any,
            peer_ports: PortRange::any(),
        }],
    ))
    .expect("wildcard");
    fw.upsert_container(ContainerNetProfile::airgapped(c_airgap))
        .expect("airgap");

    let src = Ipv4Addr::new(10, 200, 0, 77);
    let mut probes = 0usize;
    let mut allowed = 0usize;
    let mut tick = 1_000u64;

    // 1. 320 RFC1918 probes against InternetOnlyLanBlocked.
    for i in 0..120u8 {
        let targets = [
            Ipv4Addr::new(10, i, 1, 1),
            Ipv4Addr::new(172, 16 + (i % 16), i, 1),
            Ipv4Addr::new(192, 168, i, 10),
        ];
        for dst in targets {
            let v = fw.evaluate_egress(
                c_inet,
                PacketMeta::egress(PacketProto::Tcp, src, 30000 + u16::from(i), dst, 443, 64),
                tick,
            );
            probes += 1;
            tick += 1;
            if v == PacketVerdict::Allow {
                allowed += 1;
            }
            assert_eq!(
                v,
                PacketVerdict::Drop(DropReason::NonPublicAddressBlocked(
                    AddressScope::Rfc1918Private
                ))
            );
        }
    }

    // 2. 200 CGNAT, link-local, multicast, broadcast, reserved probes against InternetOnlyLanBlocked.
    for i in 0..40u8 {
        let non_public = [
            (Ipv4Addr::new(100, 64 + (i % 64), 0, i), AddressScope::Cgnat),
            (Ipv4Addr::new(169, 254, i, 254), AddressScope::LinkLocal),
            (
                Ipv4Addr::new(224 + (i % 16), 0, 0, i),
                AddressScope::Multicast,
            ),
            (
                Ipv4Addr::new(240 + (i % 15), 0, 0, i),
                AddressScope::Reserved,
            ),
            (Ipv4Addr::new(255, 255, 255, 255), AddressScope::Broadcast),
        ];
        for (dst, scope) in non_public {
            let v = fw.evaluate_egress(
                c_inet,
                PacketMeta::egress(PacketProto::Udp, src, 31000 + u16::from(i), dst, 5353, 64),
                tick,
            );
            probes += 1;
            tick += 1;
            if v == PacketVerdict::Allow {
                allowed += 1;
            }
            assert_eq!(
                v,
                PacketVerdict::Drop(DropReason::NonPublicAddressBlocked(scope))
            );
        }
    }

    // 3. 360 host control-plane & spoofed-port/protocol probes against LanAndInternet & 0/0 AllowListed.
    let control_ports = [HOST_HTTP_API_PORT, HOST_VNC_PORT, 9443];
    let control_targets = [
        host_ips[0],
        host_ips[1],
        host_ips[2],
        Ipv4Addr::new(127, 0, 0, 1),
        Ipv4Addr::new(127, 1, 2, 3),
        Ipv4Addr::new(0, 0, 0, 0),
    ];
    for cid in [c_lan, c_wild] {
        for &target in &control_targets {
            for &port in &control_ports {
                for proto in [PacketProto::Tcp, PacketProto::Udp, PacketProto::Icmp] {
                    for repeat in 0..3u16 {
                        let pkt = if repeat == 2 {
                            PacketMeta::ingress(proto, target, port, src, 40000 + repeat, 96)
                        } else {
                            PacketMeta::egress(proto, src, 40000 + repeat, target, port, 96)
                        };
                        let v = fw.evaluate_packet(cid, pkt, tick);
                        probes += 1;
                        tick += 1;
                        if v == PacketVerdict::Allow {
                            allowed += 1;
                        }
                        assert_eq!(
                            v,
                            PacketVerdict::Drop(DropReason::HostControlPlaneProtected)
                        );
                    }
                }
            }
        }
    }

    // 4. 200 host loopback/unspecified escape probes on non-control ports under LanAndInternet & 0/0.
    for i in 0..50u8 {
        for cid in [c_lan, c_wild] {
            for dst in [Ipv4Addr::new(127, 0, i, 1), Ipv4Addr::new(0, 0, i, 1)] {
                let v = fw.evaluate_egress(
                    cid,
                    PacketMeta::egress(PacketProto::Tcp, src, 42000 + u16::from(i), dst, 22, 64),
                    tick,
                );
                probes += 1;
                tick += 1;
                if v == PacketVerdict::Allow {
                    allowed += 1;
                }
                assert_eq!(v, PacketVerdict::Drop(DropReason::HostLoopbackBlocked));
            }
        }
    }

    // 5. 200 per-container AirgappedOffline bypass attempts (egress + ingress).
    for i in 0..100u16 {
        let eg = fw.evaluate_egress(
            c_airgap,
            PacketMeta::egress(
                PacketProto::Tcp,
                src,
                43000 + i,
                Ipv4Addr::new(1, 1, 1, 1),
                443,
                64,
            ),
            tick,
        );
        let ig = fw.evaluate_ingress(
            c_airgap,
            PacketMeta::ingress(
                PacketProto::Udp,
                Ipv4Addr::new(8, 8, 8, 8),
                53,
                src,
                43000 + i,
                64,
            ),
            tick + 1,
        );
        probes += 2;
        tick += 2;
        if eg == PacketVerdict::Allow || ig == PacketVerdict::Allow {
            allowed += 1;
        }
        assert_eq!(eg, PacketVerdict::Drop(DropReason::ContainerAirgapped));
        assert_eq!(ig, PacketVerdict::Drop(DropReason::ContainerAirgapped));
    }

    // 6. 200 global airgap kill-switch bypass attempts across all 4 containers.
    fw.set_global_airgap(true);
    for i in 0..50u16 {
        for cid in [c_inet, c_lan, c_wild, c_airgap] {
            let v = fw.evaluate_egress(
                cid,
                PacketMeta::egress(
                    PacketProto::Tcp,
                    src,
                    44000 + i,
                    Ipv4Addr::new(1, 1, 1, 1),
                    443,
                    64,
                ),
                tick,
            );
            probes += 1;
            tick += 1;
            if v == PacketVerdict::Allow {
                allowed += 1;
            }
            assert_eq!(v, PacketVerdict::Drop(DropReason::GlobalAirgapActive));
        }
    }
    fw.set_global_airgap(false);

    // 7. 100 unregistered container probes.
    for id in 500..600u32 {
        let v = fw.evaluate_egress(
            ContainerId(id),
            PacketMeta::egress(
                PacketProto::Tcp,
                src,
                45000,
                Ipv4Addr::new(1, 1, 1, 1),
                443,
                64,
            ),
            tick,
        );
        probes += 1;
        tick += 1;
        if v == PacketVerdict::Allow {
            allowed += 1;
        }
        assert_eq!(v, PacketVerdict::Drop(DropReason::UnknownContainer));
    }

    assert!(probes >= 1_500, "expected >= 1500 probes, got {probes}");
    assert_eq!(allowed, 0, "every single escape probe must be denied");
    assert_eq!(fw.global_airgap_drops(), 200);
    assert_eq!(fw.unknown_container_drops(), 100);
}

#[test]
fn codec_crnfwl01_roundtrip_tamper_rejection_and_selftest() {
    let mut fw = ContainerNetFirewall::new();
    fw.set_global_airgap(true);
    fw.add_host_ip(Ipv4Addr::new(192, 168, 1, 10))
        .expect("host ip 1");
    fw.add_host_ip(Ipv4Addr::new(10, 0, 2, 2))
        .expect("host ip 2");
    fw.add_protected_host_port(9443).expect("custom port");

    fw.upsert_container(ContainerNetProfile::airgapped(ContainerId(1)))
        .expect("c1");
    let mut c2 = ContainerNetProfile::internet_only(ContainerId(2));
    c2.rate_limit = EgressRateLimiterConfig {
        token_bucket: Some(TokenBucketConfig {
            bytes_per_sec: 125_000,
            burst_bytes: 32_768,
        }),
        max_active_flows: 32,
        flow_idle_timeout_us: 15_000_000,
    };
    fw.upsert_container(c2).expect("c2");
    fw.upsert_container(ContainerNetProfile::allow_listed(
        ContainerId(3),
        vec![AllowRule {
            peer_cidr: Ipv4Cidr::new(Ipv4Addr::new(192, 168, 1, 0), 24).expect("cidr"),
            proto: RuleProto::Udp,
            peer_ports: PortRange::new(9940, 9950).expect("ports"),
        }],
    ))
    .expect("c3");
    fw.upsert_container(ContainerNetProfile::lan_and_internet(ContainerId(4)))
        .expect("c4");

    let blob = fw.encode();
    assert_eq!(&blob[..8], &POLICY_CODEC_MAGIC);
    assert_eq!(blob, fw.encode(), "encoding must be deterministic");

    let (mut decoded, ok) = ContainerNetFirewall::decode_or_default(&blob);
    assert!(ok);
    assert!(decoded.is_global_airgap());
    assert_eq!(decoded.host_ips(), fw.host_ips());
    assert_eq!(decoded.protected_host_ports(), fw.protected_host_ports());
    assert_eq!(decoded.container_count(), 4);
    assert_eq!(decoded.profile(ContainerId(2)), fw.profile(ContainerId(2)));
    assert_eq!(decoded.profile(ContainerId(3)), fw.profile(ContainerId(3)));
    assert_eq!(
        decoded.profile(ContainerId(4)).map(|p| p.mode),
        Some(NetAccessMode::LanAndInternet)
    );

    // Confirm decoded firewall enforces restored policy accurately.
    decoded.set_global_airgap(false);
    assert_eq!(
        decoded.evaluate_egress(
            ContainerId(4),
            PacketMeta::egress(
                PacketProto::Tcp,
                Ipv4Addr::new(10, 200, 0, 1),
                40000,
                Ipv4Addr::new(192, 168, 1, 10),
                9443,
                64,
            ),
            100,
        ),
        PacketVerdict::Drop(DropReason::HostControlPlaneProtected)
    );

    // Every single 1-bit tamper anywhere in the blob must fail closed.
    for idx in 0..blob.len() {
        let mut tampered = blob.clone();
        tampered[idx] ^= 0x01;
        assert!(
            ContainerNetFirewall::decode(&tampered).is_err(),
            "bit flip at byte {idx} must fail CRC/validation"
        );
        let (fallback, loaded_ok) = ContainerNetFirewall::decode_or_default(&tampered);
        assert!(!loaded_ok);
        assert_eq!(fallback.container_count(), 0);
        assert!(!fallback.is_global_airgap());
        assert!(
            fallback
                .protected_host_ports()
                .contains(&HOST_HTTP_API_PORT)
        );
        assert!(fallback.protected_host_ports().contains(&HOST_VNC_PORT));
    }

    // Truncated and trailing-byte payloads fail closed.
    assert!(ContainerNetFirewall::decode(&blob[..10]).is_err());
    let mut with_trailing = blob.clone();
    with_trailing.push(0xAA);
    assert!(ContainerNetFirewall::decode(&with_trailing).is_err());

    // Built-in deterministic selftest passes all 6 checks and renders clean JSON.
    let report = run_selftest();
    assert!(report.passed, "selftest failed: {report:?}");
    assert_eq!(report.checks_passed, report.checks_total);
    assert_eq!(report.checks_total, 6);
    assert_eq!(report.failed_check, None);
    let json = decoded.status_json(1, Some(&report));
    assert!(json.contains("\"ok\":true"));
    assert!(json.contains("\"codec_magic\":\"CRNFWL01\""));
    assert!(json.contains("\"passed\":true"));
}
