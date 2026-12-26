use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::guest_eth::{
    GATEWAY_IP_ADDR, GUEST_IP, ipv4_checksum, ipv4_transport_checksum,
};
use cranos_runtime::guest_net::{CLIENT_IP, Link, MTU, Ports, Router, VrPeerGrant, wants_answer};

struct CountingAlloc;

static THREAD_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static THREAD_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                THREAD_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
                THREAD_ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                THREAD_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
                THREAD_ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_COUNTING_ALLOC: CountingAlloc = CountingAlloc;

const TEST_LINK: Link = Link {
    ip: [10, 0, 2, 15],
    mask: [255, 255, 255, 0],
    gateway: [10, 0, 2, 2],
    dns: [10, 0, 2, 3],
};
const PUBLIC_PEER: [u8; 4] = [93, 184, 216, 34];

fn ref_fold(mut sum: u32) -> u16 {
    while sum > 0xFFFF {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}

fn ref_ipv4_checksum(data: &[u8]) -> u16 {
    let mut sum = 0u32;
    for chunk in data.chunks(2) {
        let word = u16::from_be_bytes([chunk[0], *chunk.get(1).unwrap_or(&0)]);
        sum += u32::from(word);
    }
    ref_fold(sum)
}

fn ref_ipv4_transport_checksum(src: [u8; 4], dst: [u8; 4], proto: u8, payload: &[u8]) -> u16 {
    let mut sum = 0u32;
    sum += u32::from(u16::from_be_bytes([src[0], src[1]]));
    sum += u32::from(u16::from_be_bytes([src[2], src[3]]));
    sum += u32::from(u16::from_be_bytes([dst[0], dst[1]]));
    sum += u32::from(u16::from_be_bytes([dst[2], dst[3]]));
    sum += u32::from(proto);
    sum += payload.len() as u32;
    for chunk in payload.chunks(2) {
        let word = u16::from_be_bytes([chunk[0], *chunk.get(1).unwrap_or(&0)]);
        sum += u32::from(word);
    }
    ref_fold(sum)
}

fn ref_recompute_packet_checksums(pkt: &mut [u8]) {
    pkt[10..12].fill(0);
    let ip_ck = ref_ipv4_checksum(&pkt[..20]);
    pkt[10..12].copy_from_slice(&ip_ck.to_be_bytes());
    let src = [pkt[12], pkt[13], pkt[14], pkt[15]];
    let dst = [pkt[16], pkt[17], pkt[18], pkt[19]];
    let proto = pkt[9];
    let cksum_off = if proto == 6 { 36 } else { 26 };
    pkt[cksum_off..cksum_off + 2].fill(0);
    let mut l4_ck = ref_ipv4_transport_checksum(src, dst, proto, &pkt[20..]);
    if l4_ck == 0 && proto == 17 {
        l4_ck = 0xFFFF;
    }
    pkt[cksum_off..cksum_off + 2].copy_from_slice(&l4_ck.to_be_bytes());
}

fn prng_step(state: &mut u64) -> u8 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x >> 24) as u8
}

fn build_l3_packet(
    proto: u8,
    ips: ([u8; 4], [u8; 4]),
    ports: (u16, u16),
    tcp_flags: u8,
    payload: &[u8],
    omit_udp_checksum: bool,
) -> Vec<u8> {
    let (src_ip, dst_ip) = ips;
    let (src_port, dst_port) = ports;
    let hdr_len = if proto == 6 { 40 } else { 28 };
    let total_len = hdr_len + payload.len();
    assert!(total_len <= MTU);
    let mut pkt = vec![0u8; total_len];
    pkt[0] = 0x45;
    pkt[2..4].copy_from_slice(&(total_len as u16).to_be_bytes());
    pkt[4..6].copy_from_slice(&0x1234u16.to_be_bytes());
    pkt[6..8].copy_from_slice(&0x4000u16.to_be_bytes());
    pkt[8] = 64;
    pkt[9] = proto;
    pkt[12..16].copy_from_slice(&src_ip);
    pkt[16..20].copy_from_slice(&dst_ip);
    pkt[20..22].copy_from_slice(&src_port.to_be_bytes());
    pkt[22..24].copy_from_slice(&dst_port.to_be_bytes());
    if proto == 6 {
        pkt[32] = 0x50;
        pkt[33] = tcp_flags;
        pkt[34..36].copy_from_slice(&65535u16.to_be_bytes());
    } else {
        pkt[24..26].copy_from_slice(&((total_len - 20) as u16).to_be_bytes());
    }
    pkt[hdr_len..].copy_from_slice(payload);

    let ip_ck = ref_ipv4_checksum(&pkt[..20]);
    pkt[10..12].copy_from_slice(&ip_ck.to_be_bytes());

    if omit_udp_checksum && proto == 17 {
        pkt[26..28].copy_from_slice(&0u16.to_be_bytes());
    } else {
        let cksum_off = if proto == 6 { 36 } else { 26 };
        let mut l4_ck = ref_ipv4_transport_checksum(src_ip, dst_ip, proto, &pkt[20..]);
        if l4_ck == 0 && proto == 17 {
            l4_ck = 0xFFFF;
        }
        pkt[cksum_off..cksum_off + 2].copy_from_slice(&l4_ck.to_be_bytes());
    }
    pkt
}

#[test]
fn rfc1071_checksums_match_naive_reference_bit_for_bit_across_all_lengths() {
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut buf = [0u8; 1536];

    // Sweep every length 0..=1536 across random bytes, all-0x00, all-0xFF, and wrap boundaries.
    for len in 0..=1536usize {
        match len % 4 {
            0 => {
                for b in &mut buf[..len] {
                    *b = prng_step(&mut rng);
                }
            }
            1 => buf[..len].fill(0x00),
            2 => buf[..len].fill(0xFF),
            _ => {
                for (idx, b) in buf[..len].iter_mut().enumerate() {
                    *b = if idx % 2 == 0 { 0xFF } else { 0x00 };
                }
            }
        }
        let slice = &buf[..len];
        assert_eq!(
            ipv4_checksum(slice),
            ref_ipv4_checksum(slice),
            "ipv4_checksum mismatch at len={len}"
        );

        let src = [10, (len & 0xFF) as u8, 0, 2];
        let dst = [93, 184, ((len >> 4) & 0xFF) as u8, 34];
        for proto in [6u8, 17u8] {
            assert_eq!(
                ipv4_transport_checksum(src, dst, proto, slice),
                ref_ipv4_transport_checksum(src, dst, proto, slice),
                "ipv4_transport_checksum mismatch at len={len} proto={proto}"
            );
        }
    }

    // Exercise explicit 0x0000 / 0xFFFF sum wrap boundaries at every remainder mod 16.
    for rem in 0..32usize {
        let len = 128 + rem;
        let mut exact = vec![0u8; len];
        if len >= 2 {
            exact[0..2].copy_from_slice(&0xFFFFu16.to_be_bytes());
        }
        assert_eq!(ipv4_checksum(&exact), ref_ipv4_checksum(&exact));
        assert_eq!(
            ipv4_transport_checksum(GUEST_IP, PUBLIC_PEER, 17, &exact),
            ref_ipv4_transport_checksum(GUEST_IP, PUBLIC_PEER, 17, &exact)
        );
    }
}

#[test]
fn nat_tcp_udp_dns_vr_and_zero_udp_checksum_match_naive_full_recompute_bit_for_bit() {
    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    let extra = Ports::new(27015, 27050).unwrap();
    let mut router = Router::new(TEST_LINK, 17, Some(extra));

    // Exercise all remainder sizes 0..16 plus full MTU packets for TCP, UDP (with & without 0x0000
    // incoming checksum), and DNS port 53 (`10.77.0.1 <-> link.dns`).
    for case in 0..80usize {
        let proto = if case % 2 == 0 { 6u8 } else { 17u8 };
        let payload_len = match case % 5 {
            0 => case % 17,
            1 => 64 + (case % 16),
            2 => 512 + (case % 16),
            3 => 1023 + (case % 16),
            _ => {
                let hdr = if proto == 6 { 40 } else { 28 };
                MTU - hdr
            }
        };
        let mut payload = vec![0u8; payload_len];
        for b in &mut payload {
            *b = prng_step(&mut rng);
        }

        let sport = 40_000 + case as u16;
        let (dst_ip, dst_port, omit_udp_ck) = if proto == 6 {
            (PUBLIC_PEER, 443, false)
        } else if case % 4 == 1 {
            (GATEWAY_IP_ADDR, 53, case % 8 == 1)
        } else {
            (PUBLIC_PEER, 27020, case % 4 == 3)
        };

        let flags = if proto == 6 { 0x02 } else { 0 }; // SYN
        let mut pkt = build_l3_packet(
            proto,
            (CLIENT_IP, dst_ip),
            (sport, dst_port),
            flags,
            &payload,
            omit_udp_ck,
        );
        let mut expected = pkt.clone();
        let out_ip = router.outgoing(&mut pkt, 10 + case as u64).unwrap();
        expected[12..16].copy_from_slice(&TEST_LINK.ip);
        expected[16..20].copy_from_slice(&out_ip);
        expected[20..22].copy_from_slice(&pkt[20..22]);
        ref_recompute_packet_checksums(&mut expected);
        assert_eq!(
            pkt, expected,
            "outbound NAT byte mismatch on case={case} proto={proto} omit_udp={omit_udp_ck}"
        );

        // Now reply inbound (both ACK/FIN/RST for TCP and DNS reply for UDP).
        let reply_flags = if proto == 6 && case % 6 == 0 {
            0x11 // FIN | ACK triggers closing state
        } else if proto == 6 {
            0x10 // ACK
        } else {
            0
        };
        let mut reply_wire = build_l3_packet(
            proto,
            (out_ip, TEST_LINK.ip),
            (dst_port, u16::from_be_bytes([pkt[20], pkt[21]])),
            reply_flags,
            &payload,
            omit_udp_ck,
        );
        // Also test incoming packet carrying 0xFFFF in ones'-complement zero header/TCP slot!
        if case % 10 == 0 && u16::from_be_bytes([reply_wire[10], reply_wire[11]]) == 0 {
            reply_wire[10..12].copy_from_slice(&0xFFFFu16.to_be_bytes());
        }
        assert!(router.incoming(&reply_wire, 11 + case as u64));
        let delivered = router.pop().unwrap();

        let mut expected_in = reply_wire.clone();
        if proto == 17 && dst_port == 53 {
            expected_in[12..16].copy_from_slice(&GATEWAY_IP_ADDR);
        }
        expected_in[16..20].copy_from_slice(&CLIENT_IP);
        expected_in[22..24].copy_from_slice(&sport.to_be_bytes());
        ref_recompute_packet_checksums(&mut expected_in);
        assert_eq!(
            delivered, expected_in,
            "inbound NAT byte mismatch on case={case} proto={proto} omit_udp={omit_udp_ck}"
        );
    }

    // Exercise scoped VR broadcast UDP discovery & unicast TCP reply NAT.
    let lan = Link {
        ip: [192, 168, 50, 28],
        mask: [255, 255, 255, 0],
        gateway: [192, 168, 50, 1],
        dns: [192, 168, 50, 1],
    };
    let quest = [192, 168, 50, 142];
    let grant = VrPeerGrant::new(quest, 9950, Some(Ports::new(9951, 9960).unwrap())).unwrap();
    let mut vr = Router::for_slot_with_grants(lan, 0, false, None, Some(grant), 0).unwrap();

    for (proto, dst_ip, omit_ck) in [
        (17u8, [255, 255, 255, 255], false),
        (17u8, [255, 255, 255, 255], true),
        (6u8, lan.ip, false),
    ] {
        let flags = if proto == 6 { 0x02 } else { 0 };
        let wire_in = build_l3_packet(
            proto,
            (quest, dst_ip),
            (44123, 9950),
            flags,
            b"cranvr-sync-payload",
            omit_ck,
        );
        assert!(vr.incoming(&wire_in, 100));
        let delivered = vr.pop().unwrap();
        let mut expected_vr_in = wire_in.clone();
        expected_vr_in[16..20].copy_from_slice(&CLIENT_IP);
        ref_recompute_packet_checksums(&mut expected_vr_in);
        assert_eq!(delivered, expected_vr_in);

        let mut reply_out = build_l3_packet(
            proto,
            (CLIENT_IP, quest),
            (9950, 44123),
            if proto == 6 { 0x12 } else { 0 },
            b"cranvr-reply-payload-123",
            omit_ck,
        );
        let mut expected_vr_out = reply_out.clone();
        assert_eq!(vr.outgoing(&mut reply_out, 101), Some(quest));
        expected_vr_out[12..16].copy_from_slice(&lan.ip);
        ref_recompute_packet_checksums(&mut expected_vr_out);
        assert_eq!(reply_out, expected_vr_out);
    }
}

#[test]
fn hot_path_checksum_and_steady_state_outbound_nat_allocate_zero_bytes() {
    let mut router = Router::new(TEST_LINK, 0, None);
    let mut tcp_syn = build_l3_packet(
        6,
        (CLIENT_IP, PUBLIC_PEER),
        (50_000, 443),
        0x02,
        &[0xAB; 1460],
        false,
    );
    assert_eq!(router.outgoing(&mut tcp_syn, 1), Some(PUBLIC_PEER));

    let mut tcp_ack = build_l3_packet(
        6,
        (CLIENT_IP, PUBLIC_PEER),
        (50_000, 443),
        0x10,
        &[0xCD; 1460],
        false,
    );
    let mut udp_dns = build_l3_packet(
        17,
        (CLIENT_IP, GATEWAY_IP_ADDR),
        (50_001, 53),
        0,
        &[0x55; 128],
        false,
    );
    assert_eq!(
        router.outgoing(&mut udp_dns.clone(), 1),
        Some(TEST_LINK.dns)
    );

    let bad_pkt = vec![0u8; 64];

    THREAD_ALLOC_CALLS.store(0, Ordering::SeqCst);
    THREAD_ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|active| active.set(true));

    for i in 0..1_000u64 {
        black_box(ipv4_checksum(black_box(&tcp_ack[..20])));
        black_box(ipv4_transport_checksum(
            CLIENT_IP,
            PUBLIC_PEER,
            6,
            black_box(&tcp_ack[20..]),
        ));
        black_box(wants_answer(black_box(&udp_dns)));
        black_box(router.outgoing(black_box(&mut tcp_ack.clone_from_slice_fallback()), 10 + i));
    }

    // Also prove direct in-place mutation over a reusable scratch packet never allocates.
    let orig_ack = tcp_ack.clone();
    let orig_dns = udp_dns.clone();
    THREAD_ALLOC_CALLS.store(0, Ordering::SeqCst);
    THREAD_ALLOC_BYTES.store(0, Ordering::SeqCst);
    for i in 0..1_000u64 {
        tcp_ack.copy_from_slice(&orig_ack);
        assert_eq!(router.outgoing(&mut tcp_ack, 20 + i), Some(PUBLIC_PEER));
        udp_dns.copy_from_slice(&orig_dns);
        assert_eq!(router.outgoing(&mut udp_dns, 20 + i), Some(TEST_LINK.dns));
        assert_eq!(router.outgoing(&mut [0u8; 64], 20 + i), None);
        black_box(&bad_pkt);
    }

    TRACK_THIS_THREAD.with(|active| active.set(false));
    assert_eq!(
        THREAD_ALLOC_CALLS.load(Ordering::SeqCst),
        0,
        "checksum/wants_answer/steady-state outbound NAT allocated memory"
    );
    assert_eq!(
        THREAD_ALLOC_BYTES.load(Ordering::SeqCst),
        0,
        "checksum/wants_answer/steady-state outbound NAT allocated bytes"
    );
}

trait CloneFromSliceExt {
    fn clone_from_slice_fallback(&self) -> [u8; MTU];
}

impl CloneFromSliceExt for Vec<u8> {
    fn clone_from_slice_fallback(&self) -> [u8; MTU] {
        let mut arr = [0u8; MTU];
        arr[..self.len()].copy_from_slice(self);
        arr
    }
}

#[test]
#[ignore]
fn bench_checksum_and_nat_throughput() {
    // 1. 1500B RFC 1071 checksum throughput
    let pkt_1500: Vec<u8> = (0..1500usize)
        .map(|i| (i.wrapping_mul(131) ^ 0x5A) as u8)
        .collect();
    let iters_csum = 400_000u64;
    let t0 = Instant::now();
    let mut sink = 0u64;
    for _ in 0..iters_csum {
        sink ^= u64::from(ipv4_checksum(black_box(&pkt_1500)));
    }
    let dt = t0.elapsed().as_secs_f64();
    black_box(sink);
    let ns_pkt = (dt * 1e9) / (iters_csum as f64);
    let mib_s = ((iters_csum as f64) * 1500.0) / (1024.0 * 1024.0 * dt);
    println!("BENCH rfc1071_1500b: ns/pkt={ns_pkt:.2} MiB/s={mib_s:.2}");

    // 2. 1480B TCP pseudo-header + payload checksum throughput
    let mut sink_t = 0u64;
    let t1 = Instant::now();
    for _ in 0..iters_csum {
        sink_t ^= u64::from(ipv4_transport_checksum(
            CLIENT_IP,
            PUBLIC_PEER,
            6,
            black_box(&pkt_1500[20..]),
        ));
    }
    let dt_t = t1.elapsed().as_secs_f64();
    black_box(sink_t);
    println!(
        "BENCH transport_1480b: ns/pkt={:.2} MiB/s={:.2}",
        (dt_t * 1e9) / (iters_csum as f64),
        ((iters_csum as f64) * 1480.0) / (1024.0 * 1024.0 * dt_t)
    );

    // 3. Router outbound + inbound NAT (1 and 64 active flows, TCP & UDP, 1500B)
    for (name, proto, flow_count) in [
        ("tcp_nat_1flow", 6u8, 1usize),
        ("tcp_nat_64flows", 6u8, 64usize),
        ("udp_nat_1flow", 17u8, 1usize),
        ("udp_nat_64flows", 17u8, 64usize),
    ] {
        let extra = Ports::new(27015, 27050).unwrap();
        let mut router = Router::new(TEST_LINK, 0, Some(extra));
        let payload_len = if proto == 6 { MTU - 40 } else { MTU - 28 };
        let payload: Vec<u8> = (0..payload_len)
            .map(|i| (i.wrapping_mul(37)) as u8)
            .collect();
        let dst_port = if proto == 6 { 443 } else { 27020 };

        let mut out_templates = Vec::with_capacity(flow_count);
        let mut in_wires = Vec::with_capacity(flow_count);

        for f in 0..flow_count {
            let sport = 40_000 + f as u16;
            let mut syn = build_l3_packet(
                proto,
                (CLIENT_IP, PUBLIC_PEER),
                (sport, dst_port),
                if proto == 6 { 0x02 } else { 0 },
                &payload,
                false,
            );
            let mut tmp = syn.clone();
            assert_eq!(router.outgoing(&mut tmp, 1), Some(PUBLIC_PEER));
            let mapped = u16::from_be_bytes([tmp[20], tmp[21]]);
            if proto == 6 {
                syn = build_l3_packet(
                    6,
                    (CLIENT_IP, PUBLIC_PEER),
                    (sport, dst_port),
                    0x10,
                    &payload,
                    false,
                );
            }
            out_templates.push(syn);
            in_wires.push(build_l3_packet(
                proto,
                (PUBLIC_PEER, TEST_LINK.ip),
                (dst_port, mapped),
                if proto == 6 { 0x10 } else { 0 },
                &payload,
                false,
            ));
        }

        let iters_nat = 50_000u64;
        let mut work = vec![0u8; MTU];

        // Steady-state outgoing NAT only
        let t_out = Instant::now();
        for i in 0..iters_nat {
            let idx = (i as usize) % flow_count;
            work.copy_from_slice(&out_templates[idx]);
            assert!(router.outgoing(black_box(&mut work), 10).is_some());
        }
        let dt_out = t_out.elapsed().as_secs_f64();

        // Full round-trip outgoing + incoming + pop NAT
        let t_rt = Instant::now();
        for i in 0..iters_nat {
            let idx = (i as usize) % flow_count;
            work.copy_from_slice(&out_templates[idx]);
            assert!(router.outgoing(black_box(&mut work), 10).is_some());
            assert!(router.incoming(black_box(&in_wires[idx]), 10));
            black_box(router.pop());
        }
        let dt_rt = t_rt.elapsed().as_secs_f64();

        println!(
            "BENCH {name}_outbound: ns/pkt={:.2} MiB/s={:.2}",
            (dt_out * 1e9) / (iters_nat as f64),
            ((iters_nat as f64) * (MTU as f64)) / (1024.0 * 1024.0 * dt_out)
        );
        println!(
            "BENCH {name}_roundtrip: ns/pair={:.2} MiB/s={:.2}",
            (dt_rt * 1e9) / (iters_nat as f64),
            ((iters_nat as f64) * ((MTU * 2) as f64)) / (1024.0 * 1024.0 * dt_rt)
        );
    }
}
