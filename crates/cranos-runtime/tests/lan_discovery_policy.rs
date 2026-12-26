use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::lan_discovery_policy::{
    BroadcastDecision, DiscoveryPolicy, IngestDecision, IngestRejectReason, InterfaceTrustLevel,
    LAN_DISCOVERY_MAGIC, LanAnnouncement, LanDiscoveryConfig, LanDiscoveryEngine, LanServiceKind,
    MAX_LAN_PEERS, PeerId, PeerTrustState, PinnedPeer, ServiceMask, is_valid_lan_unicast_ipv4,
    run_selftest,
};

struct CountingAlloc;

std::thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs(f: impl FnOnce()) -> usize {
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    f();
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.get())
}

#[test]
fn multi_service_discovery_ttl_expiry_and_lru_flood_protects_pinned_peers() {
    let mut engine = LanDiscoveryEngine::new(DiscoveryPolicy::default());

    let pinned_specs = [
        (
            "quest3-hmd.local",
            "Quest 3 VR",
            LanServiceKind::VrDisplayHost,
            [192, 168, 1, 44],
            9943u16,
            [0xA1u8; 32],
        ),
        (
            "workstation.local",
            "Desktop Companion",
            LanServiceKind::UnifiedWorkspacePeer,
            [10, 0, 1, 15],
            8443u16,
            [0xB2u8; 32],
        ),
        (
            "builder-node.local",
            "Offline Build Host",
            LanServiceKind::OfflineBuildNode,
            [172, 16, 4, 20],
            7070u16,
            [0xC3u8; 32],
        ),
        (
            "office-laser.local",
            "Office IPP Printer",
            LanServiceKind::NetworkPrinter,
            [169, 254, 10, 8],
            631u16,
            [0xD4u8; 32],
        ),
    ];

    for (raw_id, label, service, ip, port, fp) in pinned_specs {
        let id = PeerId::parse(raw_id).unwrap();
        engine.pair_trusted_peer(id, fp, ServiceMask::ALL).unwrap();
        let res = engine.ingest_announcement(
            &LanAnnouncement {
                raw_peer_id: raw_id,
                raw_label: label,
                service,
                ipv4: ip,
                port,
                fingerprint: fp,
                iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                ttl_sec: 120,
            },
            1_000,
        );
        assert!(matches!(
            res,
            IngestDecision::Accepted {
                trust_state: PeerTrustState::PinnedTrusted,
                updated: false,
                ..
            }
        ));
    }

    // Exercise remaining app-agnostic services including CustomService(42).
    for (raw_id, svc, port, b) in [
        (
            "kvm-rack.local",
            LanServiceKind::RemoteDesktopKvm,
            5900,
            0x11u8,
        ),
        (
            "nas-share.local",
            LanServiceKind::LocalFileShare,
            4445,
            0x22u8,
        ),
        (
            "custom-node.local",
            LanServiceKind::CustomService(42),
            9001,
            0x33u8,
        ),
    ] {
        let res = engine.ingest_announcement(
            &LanAnnouncement {
                raw_peer_id: raw_id,
                raw_label: raw_id,
                service: svc,
                ipv4: [192, 168, 10, b],
                port,
                fingerprint: [b; 32],
                iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                ttl_sec: 120,
            },
            1_000,
        );
        assert!(matches!(
            res,
            IngestDecision::Accepted {
                trust_state: PeerTrustState::UnverifiedDiscovered,
                ..
            }
        ));
    }

    // Flood 500 bogus unverified mDNS announcements within TTL: cache must cap cleanly at 64
    // and NEVER evict ANY pinned trusted peer!
    for i in 0..500u32 {
        let name = format!("flood-peer-{i}.local");
        let fp_byte = ((i % 250) + 1) as u8;
        let dec = engine.ingest_announcement(
            &LanAnnouncement {
                raw_peer_id: &name,
                raw_label: "Flood Peer",
                service: LanServiceKind::NetworkPrinter,
                ipv4: [10, 42, (i / 200) as u8, ((i % 200) + 2) as u8],
                port: 9100,
                fingerprint: [fp_byte; 32],
                iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                ttl_sec: 120,
            },
            2_000 + u64::from(i),
        );
        assert!(matches!(dec, IngestDecision::Accepted { .. }));
    }

    assert_eq!(engine.cached_peer_count(), MAX_LAN_PEERS);
    assert!(engine.telemetry().lru_flood_evictions > 400);

    for (raw_id, _label, service, ip, port, fp) in pinned_specs {
        let entry = engine
            .lookup_peer(PeerId::parse(raw_id).unwrap(), service, 5_000)
            .expect("pinned trusted peer must never be evicted by flood");
        assert_eq!(entry.ipv4, ip);
        assert_eq!(entry.port, port);
        assert_eq!(entry.fingerprint, fp);
        assert_eq!(entry.trust_state, PeerTrustState::PinnedTrusted);
    }

    // Advance past 120s TTL -> expired entries reap cleanly.
    let reaped = engine.expire_stale(130_000);
    assert_eq!(reaped, MAX_LAN_PEERS);
    assert_eq!(engine.cached_peer_count(), 0);
}

#[test]
fn strict_lan_ip_port_fingerprint_and_bidi_label_validation() {
    assert!(is_valid_lan_unicast_ipv4([10, 0, 0, 1]));
    assert!(is_valid_lan_unicast_ipv4([172, 16, 0, 1]));
    assert!(is_valid_lan_unicast_ipv4([172, 31, 255, 254]));
    assert!(is_valid_lan_unicast_ipv4([192, 168, 1, 100]));
    assert!(is_valid_lan_unicast_ipv4([169, 254, 12, 34]));

    for bad_ip in [
        [0, 0, 0, 0],
        [127, 0, 0, 1],
        [8, 8, 8, 8],
        [1, 1, 1, 1],
        [100, 64, 0, 5],
        [172, 15, 255, 254],
        [172, 32, 0, 1],
        [192, 169, 1, 1],
        [224, 0, 0, 251],
        [255, 255, 255, 255],
        [10, 0, 0, 0],
        [10, 255, 255, 255],
        [192, 168, 255, 255],
    ] {
        assert!(!is_valid_lan_unicast_ipv4(bad_ip), "accepted {bad_ip:?}");
    }

    let mut engine = LanDiscoveryEngine::new(DiscoveryPolicy::default());
    let base_fp = [0x44u8; 32];

    // Public WAN rejected.
    assert_eq!(
        engine.ingest_announcement(
            &LanAnnouncement {
                raw_peer_id: "wan.local",
                raw_label: "Public Host",
                service: LanServiceKind::UnifiedWorkspacePeer,
                ipv4: [8, 8, 8, 8],
                port: 8443,
                fingerprint: base_fp,
                iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                ttl_sec: 120,
            },
            100
        ),
        IngestDecision::Rejected(IngestRejectReason::InvalidLanIp)
    );

    // Zero port rejected.
    assert_eq!(
        engine.ingest_announcement(
            &LanAnnouncement {
                raw_peer_id: "zeroport.local",
                raw_label: "Zero Port",
                service: LanServiceKind::VrDisplayHost,
                ipv4: [192, 168, 1, 20],
                port: 0,
                fingerprint: base_fp,
                iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                ttl_sec: 120,
            },
            100
        ),
        IngestDecision::Rejected(IngestRejectReason::ZeroPort)
    );

    // All-zero fingerprint rejected.
    assert_eq!(
        engine.ingest_announcement(
            &LanAnnouncement {
                raw_peer_id: "zerofp.local",
                raw_label: "Zero Fingerprint",
                service: LanServiceKind::VrDisplayHost,
                ipv4: [192, 168, 1, 20],
                port: 9943,
                fingerprint: [0u8; 32],
                iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                ttl_sec: 120,
            },
            100
        ),
        IngestDecision::Rejected(IngestRejectReason::ZeroFingerprint)
    );

    // Bidi RLO spoof and ANSI escape control labels rejected fail-closed.
    for bad_label in [
        "Quest\u{202E}gpj.exe",
        "Term\x1b[31mEvil",
        "Line1\nLine2",
        "   ",
    ] {
        assert_eq!(
            engine.ingest_announcement(
                &LanAnnouncement {
                    raw_peer_id: "badlabel.local",
                    raw_label: bad_label,
                    service: LanServiceKind::VrDisplayHost,
                    ipv4: [192, 168, 1, 21],
                    port: 9943,
                    fingerprint: base_fp,
                    iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                    ttl_sec: 120,
                },
                100
            ),
            IngestDecision::Rejected(IngestRejectReason::InvalidLabel)
        );
    }
}

#[test]
fn mitm_fingerprint_pinning_blocks_spoofed_hijack_and_preserves_pinned_entry() {
    let mut engine = LanDiscoveryEngine::new(DiscoveryPolicy::default());
    let peer = PeerId::parse("quest3.local").unwrap();
    let real_fp = [0x91u8; 32];
    let evil_fp = [0x22u8; 32];

    engine
        .pair_trusted_peer(peer, real_fp, ServiceMask::ALL)
        .unwrap();
    assert!(matches!(
        engine.ingest_announcement(
            &LanAnnouncement {
                raw_peer_id: "quest3.local",
                raw_label: "Real Headset",
                service: LanServiceKind::VrDisplayHost,
                ipv4: [192, 168, 1, 50],
                port: 9943,
                fingerprint: real_fp,
                iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                ttl_sec: 120,
            },
            1_000,
        ),
        IngestDecision::Accepted {
            trust_state: PeerTrustState::PinnedTrusted,
            ..
        }
    ));

    // MITM announcement with same identity but altered fingerprint must alert and leave original intact!
    assert_eq!(
        engine.ingest_announcement(
            &LanAnnouncement {
                raw_peer_id: "quest3.local",
                raw_label: "Attacker MitM",
                service: LanServiceKind::VrDisplayHost,
                ipv4: [192, 168, 1, 250],
                port: 9999,
                fingerprint: evil_fp,
                iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                ttl_sec: 120,
            },
            2_000,
        ),
        IngestDecision::Rejected(IngestRejectReason::FingerprintMismatchAlert)
    );
    assert_eq!(engine.telemetry().fingerprint_mismatch_alerts, 1);

    let preserved = engine
        .lookup_peer(peer, LanServiceKind::VrDisplayHost, 3_000)
        .unwrap();
    assert_eq!(preserved.ipv4, [192, 168, 1, 50]);
    assert_eq!(preserved.port, 9943);
    assert_eq!(preserved.fingerprint, real_fp);
    assert_eq!(preserved.trust_state, PeerTrustState::PinnedTrusted);

    // Unpairing removes pin cleanly.
    assert!(engine.unpair_trusted_peer(peer));
    let downgraded = engine
        .lookup_peer(peer, LanServiceKind::VrDisplayHost, 3_100)
        .unwrap();
    assert_eq!(downgraded.trust_state, PeerTrustState::UnverifiedDiscovered);
}

#[test]
fn airgap_untrusted_wifi_usb_isolation_and_lock_screen_broadcast_gating() {
    let mut pol = DiscoveryPolicy {
        broadcast_services: ServiceMask::ALL,
        ..DiscoveryPolicy::default()
    };
    let mut engine = LanDiscoveryEngine::new(pol);

    // Untrusted public Wi-Fi blocks both broadcasts and incoming announcements.
    assert_eq!(
        engine.evaluate_broadcast(
            InterfaceTrustLevel::UntrustedPublicWifi,
            LanServiceKind::VrDisplayHost,
            false,
            false,
        ),
        BroadcastDecision::UntrustedNetworkBlocked
    );
    assert_eq!(
        engine.ingest_announcement(
            &LanAnnouncement {
                raw_peer_id: "cafe-peer.local",
                raw_label: "Cafe Peer",
                service: LanServiceKind::UnifiedWorkspacePeer,
                ipv4: [192, 168, 4, 9],
                port: 8080,
                fingerprint: [0x31u8; 32],
                iface_trust: InterfaceTrustLevel::UntrustedPublicWifi,
                ttl_sec: 120,
            },
            100,
        ),
        IngestDecision::Rejected(IngestRejectReason::UntrustedNetworkBlocked)
    );

    // UsbPeripheralIsolated blocks until explicitly opted in per service.
    assert_eq!(
        engine.evaluate_broadcast(
            InterfaceTrustLevel::UsbPeripheralIsolated,
            LanServiceKind::VrDisplayHost,
            false,
            false,
        ),
        BroadcastDecision::UsbIsolationBlocked
    );
    pol.usb_isolated_opt_in_services = ServiceMask::from_kinds(&[LanServiceKind::VrDisplayHost]);
    engine.set_policy(pol);
    assert_eq!(
        engine.evaluate_broadcast(
            InterfaceTrustLevel::UsbPeripheralIsolated,
            LanServiceKind::VrDisplayHost,
            false,
            false,
        ),
        BroadcastDecision::Allowed { ttl_sec: 120 }
    );

    // Lock screen suppresses RemoteDesktopKvm / LocalFileShare while allowing paired VR/Workspace.
    assert_eq!(
        engine.evaluate_broadcast(
            InterfaceTrustLevel::TrustedHomeLan,
            LanServiceKind::RemoteDesktopKvm,
            false,
            true,
        ),
        BroadcastDecision::LockScreenSuppressed
    );
    assert_eq!(
        engine.evaluate_broadcast(
            InterfaceTrustLevel::TrustedHomeLan,
            LanServiceKind::LocalFileShare,
            false,
            true,
        ),
        BroadcastDecision::LockScreenSuppressed
    );
    assert_eq!(
        engine.evaluate_broadcast(
            InterfaceTrustLevel::TrustedHomeLan,
            LanServiceKind::VrDisplayHost,
            false,
            true,
        ),
        BroadcastDecision::Allowed { ttl_sec: 120 }
    );

    // Airgap blocks everything immediately.
    assert_eq!(
        engine.evaluate_broadcast(
            InterfaceTrustLevel::TrustedHomeLan,
            LanServiceKind::VrDisplayHost,
            true,
            false,
        ),
        BroadcastDecision::AirgapActive
    );
    pol.airgap_enabled = true;
    engine.set_policy(pol);
    assert_eq!(
        engine.ingest_announcement(
            &LanAnnouncement {
                raw_peer_id: "home-vr.local",
                raw_label: "Home VR",
                service: LanServiceKind::VrDisplayHost,
                ipv4: [192, 168, 1, 20],
                port: 9943,
                fingerprint: [0x55u8; 32],
                iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                ttl_sec: 120,
            },
            200,
        ),
        IngestDecision::Rejected(IngestRejectReason::AirgapActive)
    );
}

#[test]
fn adversarial_1500_probes_spoof_flood_wan_hijack_airgap_all_fail_closed() {
    let mut engine = LanDiscoveryEngine::new(DiscoveryPolicy::default());
    let pinned_id = PeerId::parse("core-workstation.local").unwrap();
    let pinned_fp = [0x7Fu8; 32];
    engine
        .pair_trusted_peer(pinned_id, pinned_fp, ServiceMask::ALL)
        .unwrap();
    assert!(matches!(
        engine.ingest_announcement(
            &LanAnnouncement {
                raw_peer_id: "core-workstation.local",
                raw_label: "Core Workstation",
                service: LanServiceKind::UnifiedWorkspacePeer,
                ipv4: [10, 0, 0, 5],
                port: 8443,
                fingerprint: pinned_fp,
                iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                ttl_sec: 3600,
            },
            1_000,
        ),
        IngestDecision::Accepted {
            trust_state: PeerTrustState::PinnedTrusted,
            ..
        }
    ));

    // 1,500 mixed adversarial probes covering WAN injection, multicast/loopback, zero ports,
    // zero fingerprints, bidi spoof labels, untrusted Wi-Fi, MITM key hijacks, airgap, and floods.
    for i in 0..1_500u32 {
        let now = 2_000 + u64::from(i);
        match i % 6 {
            0 => {
                // WAN/loopback/multicast spoof -> must reject InvalidLanIp
                let bad_ip = match (i / 6) % 3 {
                    0 => [8, 8, (i % 250) as u8, 8],
                    1 => [127, 0, 0, ((i % 200) + 1) as u8],
                    _ => [224, 0, 0, 251],
                };
                assert!(matches!(
                    engine.ingest_announcement(
                        &LanAnnouncement {
                            raw_peer_id: "spoof-ip.local",
                            raw_label: "Spoof IP",
                            service: LanServiceKind::RemoteDesktopKvm,
                            ipv4: bad_ip,
                            port: 5900,
                            fingerprint: [0x12u8; 32],
                            iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                            ttl_sec: 120,
                        },
                        now,
                    ),
                    IngestDecision::Rejected(IngestRejectReason::InvalidLanIp)
                ));
            }
            1 => {
                // MITM fingerprint swap targeting pinned peer -> must reject FingerprintMismatchAlert
                let mut evil_fp = [0x11u8; 32];
                evil_fp[0] = ((i % 250) + 1) as u8;
                assert_eq!(
                    engine.ingest_announcement(
                        &LanAnnouncement {
                            raw_peer_id: "core-workstation.local",
                            raw_label: "MITM Fake",
                            service: LanServiceKind::UnifiedWorkspacePeer,
                            ipv4: [10, 0, 0, 99],
                            port: 8443,
                            fingerprint: evil_fp,
                            iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                            ttl_sec: 120,
                        },
                        now,
                    ),
                    IngestDecision::Rejected(IngestRejectReason::FingerprintMismatchAlert)
                );
            }
            2 => {
                // Bidi/ANSI spoofed label or zero port -> must reject fail-closed
                let res = engine.ingest_announcement(
                    &LanAnnouncement {
                        raw_peer_id: "bad-pkt.local",
                        raw_label: if i % 2 == 0 {
                            "printer\u{202E}txt.exe"
                        } else {
                            "Clean Label"
                        },
                        service: LanServiceKind::NetworkPrinter,
                        ipv4: [192, 168, 1, 88],
                        port: if i % 2 == 0 { 631 } else { 0 },
                        fingerprint: [0x44u8; 32],
                        iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                        ttl_sec: 120,
                    },
                    now,
                );
                assert!(matches!(res, IngestDecision::Rejected(_)));
            }
            3 => {
                // Untrusted public Wi-Fi ingest & broadcast -> must block
                assert_eq!(
                    engine.ingest_announcement(
                        &LanAnnouncement {
                            raw_peer_id: "pubwifi.local",
                            raw_label: "Public",
                            service: LanServiceKind::LocalFileShare,
                            ipv4: [192, 168, 2, 10],
                            port: 445,
                            fingerprint: [0x55u8; 32],
                            iface_trust: InterfaceTrustLevel::UntrustedPublicWifi,
                            ttl_sec: 60,
                        },
                        now,
                    ),
                    IngestDecision::Rejected(IngestRejectReason::UntrustedNetworkBlocked)
                );
                assert_eq!(
                    engine.evaluate_broadcast(
                        InterfaceTrustLevel::UntrustedPublicWifi,
                        LanServiceKind::VrDisplayHost,
                        false,
                        false,
                    ),
                    BroadcastDecision::UntrustedNetworkBlocked
                );
            }
            4 => {
                // Airgap override broadcast gate -> must block every time
                assert_eq!(
                    engine.evaluate_broadcast(
                        InterfaceTrustLevel::TrustedHomeLan,
                        LanServiceKind::VrDisplayHost,
                        true,
                        false,
                    ),
                    BroadcastDecision::AirgapActive
                );
            }
            _ => {
                // Unverified peer LRU flood trying to evict pinned core-workstation.local
                let flood_id = format!("lru-flood-{i}.local");
                let _ = engine.ingest_announcement(
                    &LanAnnouncement {
                        raw_peer_id: &flood_id,
                        raw_label: "Flood Peer",
                        service: LanServiceKind::CustomService(i),
                        ipv4: [172, 16, (i % 200) as u8, ((i % 250) + 1) as u8],
                        port: 9000,
                        fingerprint: [((i % 250) + 1) as u8; 32],
                        iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                        ttl_sec: 3600,
                    },
                    now,
                );
            }
        }
    }

    assert!(engine.cached_peer_count() <= MAX_LAN_PEERS);
    assert_eq!(engine.telemetry().fingerprint_mismatch_alerts, 250);
    let pinned_alive = engine
        .lookup_peer(pinned_id, LanServiceKind::UnifiedWorkspacePeer, 5_000)
        .expect("pinned peer must survive 1,500 adversarial probes");
    assert_eq!(pinned_alive.ipv4, [10, 0, 0, 5]);
    assert_eq!(pinned_alive.fingerprint, pinned_fp);
}

#[test]
fn crnlan01_codec_roundtrip_and_every_byte_tamper_rejection() {
    let cfg = LanDiscoveryConfig {
        policy: DiscoveryPolicy {
            discovery_enabled: true,
            airgap_enabled: true,
            default_ttl_sec: 300,
            suppress_sensitive_on_lock_screen: true,
            allow_paired_vr_on_lock_screen: false,
            allow_untrusted_wifi_ingest: false,
            broadcast_services: ServiceMask::from_kinds(&[
                LanServiceKind::VrDisplayHost,
                LanServiceKind::UnifiedWorkspacePeer,
            ]),
            usb_isolated_opt_in_services: ServiceMask::from_kinds(&[LanServiceKind::VrDisplayHost]),
        },
        pinned_peers: vec![
            PinnedPeer {
                peer_id: PeerId::parse("quest3.local").unwrap(),
                fingerprint: [0xABu8; 32],
                allowed_services: ServiceMask::ALL,
            },
            PinnedPeer {
                peer_id: PeerId::parse("studio-node.local").unwrap(),
                fingerprint: [0xCDu8; 32],
                allowed_services: ServiceMask::HOME_DEFAULT,
            },
        ],
    };

    let bytes = cfg.encode().expect("valid config encodes");
    assert_eq!(&bytes[..8], &LAN_DISCOVERY_MAGIC);
    let (decoded, err) = LanDiscoveryConfig::decode_or_default(&bytes);
    assert_eq!(err, None);
    assert_eq!(decoded, cfg);

    let engine = LanDiscoveryEngine::from_config(&decoded).unwrap();
    assert_eq!(engine.pinned_peer_count(), 2);
    assert!(engine.policy().airgap_enabled);

    // Every single byte bit-flip across header, policy, pinned payloads, and CRC must fail closed!
    assert!(LanDiscoveryConfig::decode(&bytes[..bytes.len() - 1]).is_err());
    let mut padded = bytes.clone();
    padded.push(0);
    assert!(LanDiscoveryConfig::decode(&padded).is_err());

    for pos in 0..bytes.len() {
        let mut flipped = bytes.clone();
        flipped[pos] ^= 0x01;
        let (fallback, err) = LanDiscoveryConfig::decode_or_default(&flipped);
        assert!(err.is_some(), "bit flip at byte {pos} must fail closed");
        assert_eq!(fallback, LanDiscoveryConfig::default());
    }
}

#[test]
fn hot_path_zero_heap_allocations_over_five_thousand_operations() {
    let mut engine = LanDiscoveryEngine::new(DiscoveryPolicy::default());
    let vr_id = PeerId::parse("vr-headset.local").unwrap();
    let ws_id = PeerId::parse("ws-node.local").unwrap();
    let fp_vr = [0x1Au8; 32];
    let fp_ws = [0x2Bu8; 32];
    engine
        .pair_trusted_peer(vr_id, fp_vr, ServiceMask::ALL)
        .unwrap();

    let allocs = measure_allocs(|| {
        for i in 0..5_000u64 {
            let now = 1_000 + i * 10;
            if i % 2 == 0 {
                let _ = engine.ingest_announcement(
                    &LanAnnouncement {
                        raw_peer_id: "vr-headset.local",
                        raw_label: "VR Headset",
                        service: LanServiceKind::VrDisplayHost,
                        ipv4: [192, 168, 1, 44],
                        port: 9943,
                        fingerprint: fp_vr,
                        iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                        ttl_sec: 120,
                    },
                    now,
                );
                let _ = engine.lookup_peer(vr_id, LanServiceKind::VrDisplayHost, now);
            } else {
                let _ = engine.ingest_announcement(
                    &LanAnnouncement {
                        raw_peer_id: "ws-node.local",
                        raw_label: "Workspace Node",
                        service: LanServiceKind::UnifiedWorkspacePeer,
                        ipv4: [10, 0, 0, 12],
                        port: 8443,
                        fingerprint: fp_ws,
                        iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                        ttl_sec: 120,
                    },
                    now,
                );
                let _ = engine.lookup_peer(ws_id, LanServiceKind::UnifiedWorkspacePeer, now);
            }
            let _ = engine.evaluate_broadcast(
                InterfaceTrustLevel::TrustedHomeLan,
                LanServiceKind::VrDisplayHost,
                false,
                false,
            );
            let _ = engine.expire_stale(now);
        }
    });

    assert_eq!(
        allocs, 0,
        "LAN discovery hot path must perform 0 heap allocations"
    );
}

#[test]
fn selftest_and_status_json_report_expected_fields() {
    let (ok, selftest) = run_selftest();
    assert!(ok, "lan_discovery_policy selftest failed: {selftest}");
    assert!(selftest.contains("\"passed\":true"));
    assert!(selftest.contains("\"crnlan01_ok\":true"));

    let mut engine = LanDiscoveryEngine::default();
    engine
        .pair_trusted_peer(
            PeerId::parse("printer.local").unwrap(),
            [0xEE; 32],
            ServiceMask::ALL,
        )
        .unwrap();
    let json = engine.status_json();
    assert!(json.contains("\"pinned_peers\":1"));
    assert!(json.contains("\"discovery_enabled\":true"));
}
