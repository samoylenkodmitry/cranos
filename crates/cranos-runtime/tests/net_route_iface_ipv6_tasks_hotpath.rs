use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::task::Poll;
use std::time::Instant;

use cranos_runtime::net_iface::{
    BROADCAST_DEDUP_WINDOW_NS, Ipv4Lease, LinkKind, NeighborTable, NetRouter, UdpDatagram,
    UdpIngress, UdpSubId,
};
use cranos_runtime::net_route_policy::{
    ActiveRouteTable, InterfaceId, InterfaceKind, Ipv4Addr, Ipv4Cidr, LinkState,
    METRIC_PHYSICAL_ETHERNET, METRIC_USB_EXPLICIT_UPLINK, METRIC_USB_PERIPHERAL_DIRECT,
    METRIC_WIFI_STATION, MacAddress, NetworkProfile, ProfileStoreError, RouteMetric,
    RoutePolicyEngine, WifiNetworkProfile, WifiSecurity, decode_profile_store,
    encode_profile_store, encode_profile_store_into,
};
use cranos_runtime::net_tasks::{
    BoundedTaskQueue, DesktopSearchState, NetTaskSlot, join2, parse_dns_a_record, poll_once,
};
use cranos_runtime::usb_ipv6::{
    IPV6_ALL_NODES, IPV6_TCP_MSS, IPV6_UDP_MAX_PAYLOAD, UsbIpv6Event, UsbIpv6EventRef,
    UsbIpv6Stack, eui64_link_local, ipv6_multicast_mac, ipv6_upper_checksum,
    solicited_node_multicast,
};
use cranos_runtime::usb_ncm::MAX_ETH_FRAME;

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOCS.with(|flag| {
            if flag.get() {
                THREAD_ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_ALLOCS.with(|flag| {
            if flag.get() {
                THREAD_ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|flag| flag.set(true));
    let out = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));
    (
        out,
        THREAD_ALLOC_COUNT.with(|c| c.get()),
        THREAD_ALLOC_BYTES.with(|b| b.get()),
    )
}

fn cidr(a: u8, b: u8, c: u8, d: u8, prefix: u8) -> Ipv4Cidr {
    Ipv4Cidr::new(Ipv4Addr::new(a, b, c, d), prefix).expect("valid cidr")
}

fn ref_ipv6_upper_checksum(
    src_ip: [u8; 16],
    dst_ip: [u8; 16],
    next_hdr: u8,
    payload: &[u8],
) -> u16 {
    let mut sum: u32 = 0;
    let add_slice = |sum: &mut u32, bytes: &[u8]| {
        let mut i = 0usize;
        while i + 1 < bytes.len() {
            *sum += u32::from(u16::from_be_bytes([bytes[i], bytes[i + 1]]));
            i += 2;
        }
        if i < bytes.len() {
            *sum += u32::from(bytes[i]) << 8;
        }
    };
    add_slice(&mut sum, &src_ip);
    add_slice(&mut sum, &dst_ip);
    let len_be = (payload.len() as u32).to_be_bytes();
    add_slice(&mut sum, &len_be);
    add_slice(&mut sum, &[0, 0, 0, next_hdr]);
    add_slice(&mut sum, payload);
    while (sum >> 16) != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}

fn make_ipv6_frame(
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

fn make_ipv6_udp_frame(
    src_mac: [u8; 6],
    dst_mac: [u8; 6],
    src_ip: [u8; 16],
    dst_ip: [u8; 16],
    src_port: u16,
    dst_port: u16,
    payload: &[u8],
) -> Vec<u8> {
    let udp_len = 8 + payload.len();
    let mut udp = vec![0u8; udp_len];
    udp[0..2].copy_from_slice(&src_port.to_be_bytes());
    udp[2..4].copy_from_slice(&dst_port.to_be_bytes());
    udp[4..6].copy_from_slice(&(udp_len as u16).to_be_bytes());
    udp[8..].copy_from_slice(payload);
    let mut csum = ref_ipv6_upper_checksum(src_ip, dst_ip, 17, &udp);
    if csum == 0 {
        csum = 0xFFFF;
    }
    udp[6..8].copy_from_slice(&csum.to_be_bytes());
    make_ipv6_frame(dst_mac, src_mac, src_ip, dst_ip, 17, 64, &udp)
}

fn make_ipv4_udp(src_port: u16, dst_port: u16, payload: &[u8]) -> Vec<u8> {
    let total = (8 + payload.len()) as u16;
    let mut pkt = Vec::with_capacity(usize::from(total));
    pkt.extend_from_slice(&src_port.to_be_bytes());
    pkt.extend_from_slice(&dst_port.to_be_bytes());
    pkt.extend_from_slice(&total.to_be_bytes());
    pkt.extend_from_slice(&0u16.to_be_bytes());
    pkt.extend_from_slice(payload);
    pkt
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TestHit {
    name: String,
    source: u8,
}

#[test]
fn bit_exact_parity_across_all_four_networking_modules() {
    // 1. net_route_policy: resolve_route, default_route, compute_routes_into, status_summary_into,
    //    encode_profile_store_into, and select_wifi_profile_ref
    let eth_mac = MacAddress([0x70, 0x85, 0xC2, 0x01, 0x02, 0x03]);
    let wifi_mac = MacAddress([0xA4, 0x6B, 0xB6, 0x04, 0x05, 0x06]);
    let usb_up_mac = MacAddress([0x02, 0x10, 0x20, 0x30, 0x40, 0x50]);
    let usb_peer_mac = MacAddress([0x02, 0x60, 0x70, 0x80, 0x90, 0xA0]);

    let mut engine = RoutePolicyEngine::new();
    engine
        .add_static_profile(NetworkProfile {
            mac: eth_mac,
            kind: InterfaceKind::PhysicalEthernet,
            cidr: cidr(192, 168, 50, 28, 24),
            gateway: Some(Ipv4Addr::new(192, 168, 50, 1)),
            dns_servers: [Some(Ipv4Addr::new(1, 1, 1, 1)), None],
            metric: RouteMetric(METRIC_PHYSICAL_ETHERNET),
            never_default: false,
        })
        .unwrap();
    engine
        .add_static_profile(NetworkProfile {
            mac: usb_peer_mac,
            kind: InterfaceKind::UsbPeripheralNcm,
            cidr: cidr(10, 250, 0, 1, 30),
            gateway: None,
            dns_servers: [None, None],
            metric: RouteMetric(METRIC_USB_PERIPHERAL_DIRECT),
            never_default: true,
        })
        .unwrap();
    for i in 0..8u16 {
        engine
            .add_wifi_profile(
                WifiNetworkProfile::new(
                    format!("CranNet-{i}"),
                    if i % 2 == 0 {
                        WifiSecurity::Wpa3Sae
                    } else {
                        WifiSecurity::Open
                    },
                    i * 10,
                    (i == 6).then_some(wifi_mac),
                    (i % 2 == 0).then_some(b"SecretKey001!".as_slice()),
                )
                .unwrap(),
            )
            .unwrap();
    }

    let eth = InterfaceId(1);
    let wifi = InterfaceId(2);
    let usb_up = InterfaceId(3);
    let usb_peer = InterfaceId(4);
    let lo = InterfaceId(5);
    engine
        .attach_interface(
            usb_peer,
            String::from("usbncm0"),
            InterfaceKind::UsbPeripheralNcm,
            usb_peer_mac,
            LinkState::Up,
        )
        .unwrap();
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
            usb_up_mac,
            LinkState::Up,
        )
        .unwrap();
    engine
        .attach_interface(
            lo,
            String::from("lo"),
            InterfaceKind::Loopback,
            MacAddress::ZERO,
            LinkState::Up,
        )
        .unwrap();
    engine
        .configure_interface(
            wifi,
            cidr(192, 168, 60, 12, 24),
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
            Some(RouteMetric(METRIC_USB_EXPLICIT_UPLINK)),
            false,
        )
        .unwrap();
    engine
        .configure_interface(lo, cidr(127, 0, 0, 1, 8), None, None, true)
        .unwrap();

    let probes = [
        Ipv4Addr::new(127, 0, 0, 1),
        Ipv4Addr::new(192, 168, 50, 99),
        Ipv4Addr::new(192, 168, 60, 99),
        Ipv4Addr::new(172, 20, 10, 10),
        Ipv4Addr::new(10, 250, 0, 2),
        Ipv4Addr::new(8, 8, 8, 8),
        Ipv4Addr::new(169, 254, 1, 1),
    ];

    let mut table = ActiveRouteTable {
        default_route: None,
        routes: Vec::new(),
    };
    let mut summary = String::new();
    for step in 0..4 {
        let link_eth = if step % 2 == 0 {
            LinkState::Up
        } else {
            LinkState::Down
        };
        engine.set_link_state(eth, link_eth).unwrap();
        let expected_table = engine.compute_routes();
        engine.compute_routes_into(&mut table);
        assert_eq!(table, expected_table);
        assert_eq!(engine.default_route(), expected_table.default_route);
        for dst in probes {
            assert_eq!(engine.resolve_route(dst), expected_table.lookup(dst));
        }
        engine.status_summary_into(&mut summary);
        assert_eq!(summary, engine.status_summary());
    }

    let expected_wire = engine.encode_profile_store().unwrap();
    let mut into_wire = Vec::new();
    engine.encode_profile_store_into(&mut into_wire).unwrap();
    assert_eq!(into_wire, expected_wire);
    let mut big_wire = Vec::with_capacity(4096);
    encode_profile_store_into(engine.static_profiles(), &[], &mut big_wire).unwrap();
    assert_eq!(
        big_wire,
        encode_profile_store(engine.static_profiles(), &[]).unwrap()
    );
    let reloaded = RoutePolicyEngine::from_profile_store(&into_wire).unwrap();
    assert_eq!(reloaded.static_profiles(), engine.static_profiles());
    assert_eq!(
        reloaded.wifi_profile_summaries(),
        engine.wifi_profile_summaries()
    );

    assert_eq!(
        engine
            .select_wifi_profile_ref(&["CranNet-1", "CranNet-6", "CranNet-7"], wifi_mac)
            .map(WifiNetworkProfile::redacted_summary),
        engine.select_wifi_profile(&["CranNet-1", "CranNet-6", "CranNet-7"], wifi_mac)
    );
    let _ = METRIC_WIFI_STATION;

    // 2. net_iface: NeighborTable across eviction > 64 entries & dispatch_udp_with / into parity
    let mut nt = NeighborTable::new();
    assert!(nt.is_empty());
    for i in 1u8..=80 {
        nt.insert([10, 0, i / 64, i], [0x02, 0, 0, 0, 0, i]);
    }
    assert_eq!(nt.len(), 64);
    nt.insert([10, 0, 0, 1], [0x02, 0xFF, 0, 0, 0, 1]);
    assert_eq!(nt.lookup([10, 0, 0, 1]), Some([0x02, 0xFF, 0, 0, 0, 1]));
    nt.clear();
    assert!(nt.is_empty());

    let mut router = NetRouter::new();
    let r_eth =
        router.register_interface("eth0".into(), LinkKind::Ethernet, [2, 0, 0, 0, 0, 1], None);
    let r_wlan =
        router.register_interface("wlan0".into(), LinkKind::Wifi, [2, 0, 0, 0, 0, 2], None);
    router.set_link(r_eth, true, 1000, true);
    router.set_link(r_wlan, true, 866, true);
    router.set_ipv4(
        r_eth,
        Some(Ipv4Lease {
            ip: [192, 168, 50, 10],
            mask: [255, 255, 255, 0],
            gw: [192, 168, 50, 1],
            dns: [1, 1, 1, 1],
            from_dhcp: true,
        }),
    );
    router.set_ipv4(
        r_wlan,
        Some(Ipv4Lease {
            ip: [192, 168, 50, 20],
            mask: [255, 255, 255, 0],
            gw: [192, 168, 50, 1],
            dns: [1, 1, 1, 1],
            from_dhcp: true,
        }),
    );
    let sub1 = router.subscribe_udp(9950, true).unwrap();
    let sub2 = router.subscribe_udp(9950, false).unwrap();
    let udp_pkt = make_ipv4_udp(41000, 9950, b"CRVR-PROBE");
    let expected_unicast = router.dispatch_udp(
        r_eth,
        [0xAA, 1, 2, 3, 4, 5],
        [192, 168, 50, 55],
        [192, 168, 50, 10],
        &udp_pkt,
        1_000_000,
    );
    assert_eq!(expected_unicast.len(), 2);
    let mut got_into: Vec<(UdpSubId, UdpDatagram)> = Vec::new();
    router.dispatch_udp_into(
        UdpIngress {
            iface: r_eth,
            src_mac: [0xAA, 1, 2, 3, 4, 5],
            src_ip: [192, 168, 50, 55],
            dst_ip: [192, 168, 50, 10],
            udp: &udp_pkt,
            now_ns: 1_000_000,
        },
        &mut got_into,
    );
    assert_eq!(got_into, expected_unicast);
    assert_eq!(got_into[0].0, sub1);
    assert_eq!(got_into[1].0, sub2);

    // 3. usb_ipv6: exhaustive RFC 1071 checksum parity across all byte lengths 0..=1500
    let mut pattern = vec![0u8; 1500];
    for (idx, b) in pattern.iter_mut().enumerate() {
        *b = ((idx * 131 + 17) & 0xFF) as u8;
    }
    let src_ip = eui64_link_local([0x02, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE]);
    let dst_ip = eui64_link_local([0x02, 0x11, 0x22, 0x33, 0x44, 0x55]);
    for len in 0..=1500usize {
        for next_hdr in [6u8, 17, 58] {
            let got = ipv6_upper_checksum(src_ip, dst_ip, next_hdr, &pattern[..len]);
            let exp = ref_ipv6_upper_checksum(src_ip, dst_ip, next_hdr, &pattern[..len]);
            assert_eq!(got, exp, "checksum mismatch len={len} next_hdr={next_hdr}");
        }
    }
    let all_ff = [0xFFu8; 1460];
    assert_eq!(
        ipv6_upper_checksum([0xFF; 16], [0xFF; 16], 17, &all_ff),
        ref_ipv6_upper_checksum([0xFF; 16], [0xFF; 16], 17, &all_ff)
    );

    let dev_mac = [0x02, 0x12, 0x34, 0x56, 0x78, 0x9A];
    let peer_mac = [0x02, 0xDE, 0xAD, 0xBE, 0xEF, 0x01];
    let peer_ip = eui64_link_local(peer_mac);
    let mut st_q = UsbIpv6Stack::new(dev_mac, 9950);
    let mut st_w = UsbIpv6Stack::new(dev_mac, 9950);

    // NDP Solicitation parity
    let sol = solicited_node_multicast(st_q.host_ip());
    let mut ns = [0u8; 32];
    ns[0] = 135;
    ns[8..24].copy_from_slice(&st_q.host_ip());
    ns[24] = 1;
    ns[25] = 1;
    ns[26..32].copy_from_slice(&peer_mac);
    let ns_csum = ipv6_upper_checksum(peer_ip, sol, 58, &ns);
    ns[2..4].copy_from_slice(&ns_csum.to_be_bytes());
    let ns_frame = make_ipv6_frame(
        ipv6_multicast_mac(sol),
        peer_mac,
        peer_ip,
        sol,
        58,
        255,
        &ns,
    );
    st_q.handle_frame(&ns_frame, 100);
    let expected_na = st_q.pop_tx_frame().unwrap();
    let mut scratch = [0u8; MAX_ETH_FRAME];
    let mut got_na = Vec::new();
    st_w.handle_frame_with(
        &ns_frame,
        100,
        &mut scratch,
        |_| panic!("unexpected event"),
        |f| got_na.extend_from_slice(f),
    );
    assert_eq!(got_na, expected_na);

    // UDP TX encode_udp_frame_into & slice parity against queued send_udp
    assert!(st_q.send_udp(peer_ip, None, 9950, 40000, b"HELLO-QUEST"));
    let expected_udp_tx = st_q.pop_tx_frame().unwrap();
    let mut into_udp_tx = Vec::new();
    assert!(st_w.encode_udp_frame_into(
        peer_ip,
        None,
        9950,
        40000,
        b"HELLO-QUEST",
        &mut into_udp_tx
    ));
    assert_eq!(into_udp_tx, expected_udp_tx);
    let mut slice_tx = [0u8; MAX_ETH_FRAME];
    let n = st_w
        .encode_udp_frame_slice(peer_ip, None, 9950, 40000, b"HELLO-QUEST", &mut slice_tx)
        .unwrap();
    assert_eq!(&slice_tx[..n], expected_udp_tx.as_slice());

    // 4. net_tasks: BoundedTaskQueue::poll_each / poll_all_into + DesktopSearchState parity
    let mut q_a: BoundedTaskQueue<u32, u32, 4> = BoundedTaskQueue::new();
    let mut q_b: BoundedTaskQueue<u32, u32, 4> = BoundedTaskQueue::new();
    for id in 0..4u32 {
        q_a.spawn(id, async move { id * 10 }).unwrap();
        q_b.spawn(id, async move { id * 10 }).unwrap();
    }
    let exp_done = q_a.poll_all();
    let mut got_done = Vec::new();
    q_b.poll_each(|k, v| got_done.push((k, v)));
    assert_eq!(got_done, exp_done);

    let mut d_old: DesktopSearchState<TestHit, u8> = DesktopSearchState::new();
    let mut d_new: DesktopSearchState<TestHit, u8> = DesktopSearchState::new();
    let feat_old = || {
        vec![TestHit {
            name: String::from("firefox"),
            source: 1,
        }]
    };
    let feat_new = feat_old();
    assert_eq!(
        d_new.visible_results_ref(&feat_new),
        d_old.visible_results(feat_old).as_slice()
    );
    let (g_old, q_str) = d_old.begin("  vim  ", feat_old).unwrap().unwrap();
    let g_new = d_new.begin_query("  vim  ", Vec::new).unwrap().unwrap();
    assert_eq!(g_old, g_new);
    assert_eq!(d_new.query, q_str);
    assert_eq!(d_new.status, d_old.status);
    let hits_vec = vec![TestHit {
        name: String::from("neovim"),
        source: 2,
    }];
    let errs_vec = vec![String::from("aur timeout")];
    d_old
        .finish(g_old, &q_str, hits_vec.clone(), errs_vec.clone(), |h| {
            (h.name.clone(), h.source)
        })
        .unwrap()
        .unwrap();
    d_new
        .finish_in_place(g_new, "vim", hits_vec, &errs_vec, |h, buf| {
            buf.push_str(&h.name);
            h.source
        })
        .unwrap()
        .unwrap();
    assert_eq!(d_new.status, d_old.status);
    assert_eq!(d_new.error, d_old.error);
    assert_eq!(d_new.selected, d_old.selected);
    assert_eq!(d_new.results, d_old.results);
}

#[test]
fn steady_state_zero_allocations_across_all_four_networking_modules() {
    let (canary, c_allocs, _) = measure_allocs(|| {
        let v: Vec<u8> = Vec::with_capacity(64);
        std::hint::black_box(v)
    });
    assert!(c_allocs >= 1 && canary.capacity() >= 64);

    // 1. net_route_policy: 10,000 route lookups, default_route, compute_routes_into,
    //    status_summary_into, encode_profile_store_into, and select_wifi_profile_ref
    let eth_mac = MacAddress([0x70, 0x85, 0xC2, 0x01, 0x02, 0x03]);
    let wifi_mac = MacAddress([0xA4, 0x6B, 0xB6, 0x04, 0x05, 0x06]);
    let usb_mac = MacAddress([0x02, 0x1A, 0x2B, 0x3C, 0x4D, 0x5E]);
    let mut engine = RoutePolicyEngine::new();
    engine
        .add_static_profile(NetworkProfile {
            mac: eth_mac,
            kind: InterfaceKind::PhysicalEthernet,
            cidr: cidr(192, 168, 50, 28, 24),
            gateway: Some(Ipv4Addr::new(192, 168, 50, 1)),
            dns_servers: [Some(Ipv4Addr::new(1, 1, 1, 1)), None],
            metric: RouteMetric(METRIC_PHYSICAL_ETHERNET),
            never_default: false,
        })
        .unwrap();
    engine
        .add_wifi_profile(
            WifiNetworkProfile::new(
                String::from("Lab-5G"),
                WifiSecurity::Wpa3Sae,
                100,
                Some(wifi_mac),
                Some(b"VerySecretPass!"),
            )
            .unwrap(),
        )
        .unwrap();
    engine
        .attach_interface(
            InterfaceId(1),
            String::from("eth0"),
            InterfaceKind::PhysicalEthernet,
            eth_mac,
            LinkState::Up,
        )
        .unwrap();
    engine
        .attach_interface(
            InterfaceId(2),
            String::from("wlan0"),
            InterfaceKind::WifiStation,
            wifi_mac,
            LinkState::Up,
        )
        .unwrap();
    engine
        .configure_interface(
            InterfaceId(2),
            cidr(192, 168, 60, 10, 24),
            Some(Ipv4Addr::new(192, 168, 60, 1)),
            None,
            false,
        )
        .unwrap();
    engine
        .attach_interface(
            InterfaceId(3),
            String::from("usbncm0"),
            InterfaceKind::UsbPeripheralNcm,
            usb_mac,
            LinkState::Up,
        )
        .unwrap();
    engine
        .configure_interface(InterfaceId(3), cidr(10, 250, 0, 1, 30), None, None, true)
        .unwrap();

    let mut table = ActiveRouteTable {
        default_route: None,
        routes: Vec::with_capacity(8),
    };
    let mut summary = String::with_capacity(512);
    let mut wire = Vec::with_capacity(512);
    engine.compute_routes_into(&mut table);
    engine.status_summary_into(&mut summary);
    engine.encode_profile_store_into(&mut wire).unwrap();

    let dsts = [
        Ipv4Addr::new(192, 168, 50, 9),
        Ipv4Addr::new(10, 250, 0, 2),
        Ipv4Addr::new(8, 8, 8, 8),
    ];
    let ssids = ["Other", "Lab-5G"];
    let (hits, rp_allocs, rp_bytes) = measure_allocs(|| {
        let mut h = 0usize;
        for i in 0..2_500 {
            let r = engine.resolve_route(dsts[i % dsts.len()]);
            h += usize::from(r.is_some());
            h += usize::from(engine.default_route().is_some());
            engine.compute_routes_into(&mut table);
            engine.status_summary_into(&mut summary);
            let _ = engine.encode_profile_store_into(&mut wire);
            h += usize::from(engine.select_wifi_profile_ref(&ssids, wifi_mac).is_some());
        }
        h
    });
    assert!(hits > 0);
    assert_eq!(rp_allocs, 0, "net_route_policy allocated {rp_bytes} bytes");

    // 2. net_iface: NeighborTable + select_egress + dispatch_udp_with over 10,000 packets
    let mut router = NetRouter::new();
    let e0 = router.register_interface("eth0".into(), LinkKind::Ethernet, [2, 0, 0, 0, 0, 1], None);
    let w0 = router.register_interface("wlan0".into(), LinkKind::Wifi, [2, 0, 0, 0, 0, 2], None);
    router.set_link(e0, true, 1000, true);
    router.set_link(w0, true, 866, true);
    router.set_ipv4(
        e0,
        Some(Ipv4Lease {
            ip: [192, 168, 50, 10],
            mask: [255, 255, 255, 0],
            gw: [192, 168, 50, 1],
            dns: [1, 1, 1, 1],
            from_dhcp: true,
        }),
    );
    router.set_ipv4(
        w0,
        Some(Ipv4Lease {
            ip: [192, 168, 60, 10],
            mask: [255, 255, 255, 0],
            gw: [192, 168, 60, 1],
            dns: [1, 1, 1, 1],
            from_dhcp: true,
        }),
    );
    router.record_neighbor(e0, [192, 168, 50, 50], [0xAA, 0, 0, 0, 0, 1]);
    router.record_neighbor(w0, [192, 168, 60, 50], [0xBB, 0, 0, 0, 0, 1]);
    let _sub = router.subscribe_udp(9951, true).unwrap();
    let pkt_uni = make_ipv4_udp(45000, 9951, &[0x42u8; 1024]);
    let pkt_bc = make_ipv4_udp(45001, 9951, b"DISCOVER");

    let (delivered, if_allocs, if_bytes) = measure_allocs(|| {
        let mut total = 0usize;
        for i in 0..5_000u64 {
            let route = router.select_egress(None, [192, 168, 50, 50]);
            total += usize::from(route.is_some());
            total += router.dispatch_udp_with(
                UdpIngress {
                    iface: e0,
                    src_mac: [0xAA, 0, 0, 0, 0, 1],
                    src_ip: [192, 168, 50, 50],
                    dst_ip: [192, 168, 50, 10],
                    udp: &pkt_uni,
                    now_ns: i * 1_000_000,
                },
                |_, view| total += view.payload.len(),
            );
            total += router.dispatch_udp_with(
                UdpIngress {
                    iface: e0,
                    src_mac: [0xAA, 0, 0, 0, 0, 2],
                    src_ip: [192, 168, 50, 51],
                    dst_ip: [255, 255, 255, 255],
                    udp: &pkt_bc,
                    now_ns: i * 1_000_000,
                },
                |_, view| total += view.payload.len(),
            );
        }
        total
    });
    assert!(delivered > 10_000);
    assert_eq!(if_allocs, 0, "net_iface allocated {if_bytes} bytes");

    // 3. usb_ipv6: 10,000 TX encode_udp_frame_into/slice + RX NDP/Echo/UDP handle_frame_with
    let dev_mac = [0x02, 0x11, 0x22, 0x33, 0x44, 0x55];
    let q_mac = [0x02, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE];
    let q_ip = eui64_link_local(q_mac);
    let mut stack = UsbIpv6Stack::new(dev_mac, 9950);
    let mut tx_scratch = [0u8; MAX_ETH_FRAME];
    let mut tx_vec = Vec::with_capacity(MAX_ETH_FRAME);
    let udp_rx = make_ipv6_udp_frame(
        q_mac,
        ipv6_multicast_mac(IPV6_ALL_NODES),
        q_ip,
        IPV6_ALL_NODES,
        40000,
        9951,
        &[0x7Au8; 1200],
    );
    let mut ns = [0u8; 32];
    ns[0] = 135;
    ns[8..24].copy_from_slice(&stack.host_ip());
    ns[24] = 1;
    ns[25] = 1;
    ns[26..32].copy_from_slice(&q_mac);
    let sol = solicited_node_multicast(stack.host_ip());
    let ns_csum = ipv6_upper_checksum(q_ip, sol, 58, &ns);
    ns[2..4].copy_from_slice(&ns_csum.to_be_bytes());
    let ns_rx = make_ipv6_frame(ipv6_multicast_mac(sol), q_mac, q_ip, sol, 58, 255, &ns);
    let payload_tx = [0x55u8; IPV6_UDP_MAX_PAYLOAD];

    let (v6_work, v6_allocs, v6_bytes) = measure_allocs(|| {
        let mut cnt = 0usize;
        for i in 0..2_500u64 {
            stack.handle_frame_with(&ns_rx, i, &mut tx_scratch, |_| {}, |f| cnt += f.len());
            stack.handle_frame_with(
                &udp_rx,
                i,
                &mut tx_scratch,
                |ev| {
                    if let UsbIpv6EventRef::Udp { payload, .. } = ev {
                        cnt += payload.len();
                    }
                },
                |_| {},
            );
            assert!(stack.encode_udp_frame_into(q_ip, None, 9951, 40001, &payload_tx, &mut tx_vec));
            cnt += tx_vec.len();
            cnt += stack
                .encode_udp_frame_slice(q_ip, None, 9951, 40001, &payload_tx, &mut tx_scratch)
                .unwrap_or(0);
        }
        cnt
    });
    assert!(v6_work > 0);
    assert_eq!(v6_allocs, 0, "usb_ipv6 allocated {v6_bytes} bytes");

    // 4. net_tasks: 10,000 DNS parses, poll_each (idle + warm), and DesktopSearchState warm cycles
    let mut dns_pkt = Vec::new();
    dns_pkt.extend_from_slice(&0x1234u16.to_be_bytes());
    dns_pkt.extend_from_slice(&0x8180u16.to_be_bytes());
    dns_pkt.extend_from_slice(&1u16.to_be_bytes());
    dns_pkt.extend_from_slice(&1u16.to_be_bytes());
    dns_pkt.extend_from_slice(&0u32.to_be_bytes());
    dns_pkt.extend_from_slice(&[7]);
    dns_pkt.extend_from_slice(b"example");
    dns_pkt.extend_from_slice(&[3]);
    dns_pkt.extend_from_slice(b"org");
    dns_pkt.push(0);
    dns_pkt.extend_from_slice(&1u16.to_be_bytes());
    dns_pkt.extend_from_slice(&1u16.to_be_bytes());
    dns_pkt.extend_from_slice(&[0xC0, 0x0C, 0, 1, 0, 1, 0, 0, 0, 60, 0, 4, 93, 184, 216, 34]);

    let mut task_q: BoundedTaskQueue<u32, u32, 8> = BoundedTaskQueue::new();
    let mut slot: NetTaskSlot<u32> = NetTaskSlot::new();
    let mut done_buf = Vec::with_capacity(8);
    let mut dstate: DesktopSearchState<TestHit, u8> = DesktopSearchState::new();
    // Warm up search state capacities.
    dstate.query.reserve(128);
    dstate.status.reserve(128);
    dstate.selected = Some((String::with_capacity(64), 0));
    dstate.error = Some(String::with_capacity(64));
    let mut hits_pool = vec![TestHit {
        name: String::from("blender"),
        source: 1,
    }];
    let feat_slice = [TestHit {
        name: String::from("firefox"),
        source: 1,
    }];
    let empty_errs: [String; 0] = [];

    let (nt_cnt, nt_allocs, nt_bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..2_500 {
            if let Some(Ok(ip)) = parse_dns_a_record(0x1234, &dns_pkt) {
                acc += usize::from(ip[0]);
            }
            task_q.poll_each(|_, _| {});
            task_q.poll_all_into(&mut done_buf);
            let _ = slot.poll();
            let g = dstate.begin_query("blender", Vec::new).unwrap().unwrap();
            let taken = core::mem::take(&mut hits_pool);
            let _ = dstate.finish_in_place(g, "blender", taken, &empty_errs, |h, buf| {
                buf.push_str(&h.name);
                h.source
            });
            assert!(
                dstate.select_ref("blender", 1, &feat_slice, |h, n, s| h.name == n
                    && h.source == s)
            );
            acc += dstate.visible_results_ref(&feat_slice).len();
            hits_pool = core::mem::take(&mut dstate.results);
        }
        acc
    });
    assert!(nt_cnt > 0);
    assert_eq!(nt_allocs, 0, "net_tasks allocated {nt_bytes} bytes");
}

#[test]
fn adversarial_malformed_packets_dns_routing_and_slot_edge_cases_never_panic() {
    // 1. > 600 malformed Ethernet/IPv6/NDP/ICMPv6/UDP/TCP frames across truncation & bad fields
    let dev_mac = [0x02, 0x11, 0x22, 0x33, 0x44, 0x55];
    let q_mac = [0x02, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE];
    let q_ip = eui64_link_local(q_mac);
    let mut stack = UsbIpv6Stack::new(dev_mac, 9950);
    let mut scratch = [0u8; MAX_ETH_FRAME];

    for len in 0..=160usize {
        let mut f = vec![0xFFu8; len];
        if len >= 14 {
            f[12..14].copy_from_slice(&0x86DDu16.to_be_bytes());
        }
        if len >= 54 {
            f[14] = 0x60;
            f[18..20].copy_from_slice(&((len - 54) as u16).to_be_bytes());
            f[20] = match len % 4 {
                0 => 58,
                1 => 17,
                2 => 6,
                _ => 43,
            };
            f[21] = 255;
            f[22..38].copy_from_slice(&q_ip);
            f[38..54].copy_from_slice(&stack.host_ip());
        }
        stack.handle_frame_with(&f, len as u64, &mut scratch, |_| {}, |_| {});
    }

    // Specific malformed NDP/TCP/UDP cases (units=0 option loop, bad checksum, zero UDP csum,
    // invalid TCP hdr_len, DNS label compression loop).
    let mut bad_ns = [0u8; 40];
    bad_ns[0] = 135;
    bad_ns[8..24].copy_from_slice(&stack.host_ip());
    bad_ns[24] = 1;
    bad_ns[25] = 0; // zero units must break cleanly without infinite loop
    let csum = ipv6_upper_checksum(q_ip, stack.host_ip(), 58, &bad_ns);
    bad_ns[2..4].copy_from_slice(&csum.to_be_bytes());
    let bad_ns_frame = make_ipv6_frame(
        stack.host_mac(),
        q_mac,
        q_ip,
        stack.host_ip(),
        58,
        255,
        &bad_ns,
    );
    for step in 0..200u64 {
        let mut pkt = bad_ns_frame.clone();
        let idx = (step as usize) % pkt.len();
        pkt[idx] ^= (step as u8).wrapping_add(1);
        stack.handle_frame(&pkt, step);
        if step % 2 == 0 {
            let mut tcp = [0u8; 28];
            tcp[0..2].copy_from_slice(&50000u16.to_be_bytes());
            tcp[2..4].copy_from_slice(&9950u16.to_be_bytes());
            tcp[12] = ((step % 15) as u8) << 4;
            tcp[13] = (step & 0x3F) as u8;
            tcp[20] = 2;
            tcp[21] = 0; // malformed TCP option length = 0
            let tcsum = ipv6_upper_checksum(q_ip, stack.host_ip(), 6, &tcp);
            tcp[16..18].copy_from_slice(&tcsum.to_be_bytes());
            let tf = make_ipv6_frame(stack.host_mac(), q_mac, q_ip, stack.host_ip(), 6, 64, &tcp);
            stack.handle_frame(&tf, step);
        }
    }
    let oversize = [0u8; IPV6_UDP_MAX_PAYLOAD + 1];
    assert!(!stack.send_udp(q_ip, Some(q_mac), 9950, 40000, &oversize));
    assert!(!stack.encode_udp_frame_into(
        q_ip,
        Some(q_mac),
        9950,
        40000,
        &oversize,
        &mut Vec::new()
    ));
    assert!(
        stack
            .encode_udp_frame_slice(q_ip, Some(q_mac), 9950, 40000, &oversize, &mut [0u8; 64])
            .is_none()
    );

    // Malformed DNS & task queue edge cases
    for l in 0..=64usize {
        let mut dns = vec![0u8; l];
        if l >= 12 {
            dns[0..2].copy_from_slice(&0xABCDu16.to_be_bytes());
            dns[4..6].copy_from_slice(&1u16.to_be_bytes());
            dns[6..8].copy_from_slice(&2u16.to_be_bytes());
        }
        if l >= 14 {
            dns[12] = 0x40 | ((l & 0x3F) as u8);
            dns[13] = 0xC0;
        }
        let _ = parse_dns_a_record(0xABCD, &dns);
    }

    // Corrupt CRNNET01, invalid CIDR/MAC strings, broadcast dedup window edge
    assert_eq!(
        decode_profile_store(&[0u8; 4]),
        Err(ProfileStoreError::Truncated)
    );
    assert!(MacAddress::parse("invalid").is_none());
    assert!(Ipv4Addr::parse("999.0.0.1").is_none());
    let mut router = NetRouter::new();
    let e0 = router.register_interface("eth0".into(), LinkKind::Ethernet, [2, 0, 0, 0, 0, 1], None);
    let _sub = router.subscribe_udp(9950, true).unwrap();
    let _ = router.dispatch_udp(
        e0,
        [0; 6],
        [0; 4],
        [255; 4],
        &[0; 3],
        BROADCAST_DEDUP_WINDOW_NS,
    );

    // Join2 concurrency sanity
    let mut j = join2(async { 1u32 }, async { 2u32 });
    assert_eq!(poll_once(&mut j), Poll::Ready((1, 2)));
    let _ = (UsbIpv6Event::TcpClosed { conn_id: 0 }, IPV6_TCP_MSS);
}

#[test]
fn paired_abab_release_checksum_and_route_bench() {
    let iters = if cfg!(debug_assertions) { 200 } else { 20_000 };
    let payload = [0xA5u8; IPV6_UDP_MAX_PAYLOAD];
    let src_ip = eui64_link_local([0x02, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE]);
    let dst_ip = eui64_link_local([0x02, 0x11, 0x22, 0x33, 0x44, 0x55]);

    let mut base_ms = [0.0f64; 4];
    let mut opt_ms = [0.0f64; 4];
    let mut sink = 0u16;
    for r in 0..4 {
        if r % 2 == 0 {
            let t0 = Instant::now();
            for i in 0..iters {
                sink ^= ref_ipv6_upper_checksum(
                    src_ip,
                    dst_ip,
                    17,
                    std::hint::black_box(&payload[..(1400 + (i % 52))]),
                );
            }
            base_ms[r] = t0.elapsed().as_secs_f64() * 1e3;
            let t1 = Instant::now();
            for i in 0..iters {
                sink ^= ipv6_upper_checksum(
                    src_ip,
                    dst_ip,
                    17,
                    std::hint::black_box(&payload[..(1400 + (i % 52))]),
                );
            }
            opt_ms[r] = t1.elapsed().as_secs_f64() * 1e3;
        } else {
            let t1 = Instant::now();
            for i in 0..iters {
                sink ^= ipv6_upper_checksum(
                    src_ip,
                    dst_ip,
                    17,
                    std::hint::black_box(&payload[..(1400 + (i % 52))]),
                );
            }
            opt_ms[r] = t1.elapsed().as_secs_f64() * 1e3;
            let t0 = Instant::now();
            for i in 0..iters {
                sink ^= ref_ipv6_upper_checksum(
                    src_ip,
                    dst_ip,
                    17,
                    std::hint::black_box(&payload[..(1400 + (i % 52))]),
                );
            }
            base_ms[r] = t0.elapsed().as_secs_f64() * 1e3;
        }
    }
    std::hint::black_box(sink);
    base_ms.sort_by(f64::total_cmp);
    opt_ms.sort_by(f64::total_cmp);
    let b_med = (base_ms[1] + base_ms[2]) * 0.5;
    let o_med = (opt_ms[1] + opt_ms[2]) * 0.5;
    println!(
        "BENCH ipv6_upper_checksum_1452B iters={iters}: base={b_med:.3} ms -> opt={o_med:.3} ms ({:.2}x)",
        b_med / o_med
    );
}
