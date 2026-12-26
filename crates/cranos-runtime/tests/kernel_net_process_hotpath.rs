use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::http_wire::{
    ApiNetIrqSummary, ETH_TYPE_IPV4, IP_PROTO_ICMP, IP_PROTO_UDP, MAX_ETH_FRAME, StackStr,
    inet_checksum as wire_inet_checksum, l4_checksum as wire_l4_checksum,
    write_json_escaped as wire_write_json_escaped,
};
use cranos_runtime::kernel_net_process_hotpath::{
    ARP_ETH_FRAME_LEN, ArpFrameSpec, DhcpReplySpec, ETH_TYPE_ARP, ETH_TYPE_WOL, IP_PROTO_TCP,
    Ipv4RawFrameSpec, NicInfoBlock, PING_ICMP_LEN, ProcessRegionDesc, PteIndices, TcpEthFrameSpec,
    WOL_MAGIC_LEN, build_arp_eth_frame_into, build_eth_frame_into, build_http_get_request_into,
    build_icmp_echo_request_into, build_ipv4_raw_eth_frame_into, build_tcp_ipv4_eth_frame_into,
    build_wol_magic_into, check_dynamic_map_budget, compute_pte_indices, copy_frame_slice_into,
    extract_json_uint_ref, find_covering_region_index, inet_checksum, l4_checksum,
    parse_arp_packet, parse_boot_hex_u16, parse_dhcp_reply_frame, parse_http_get_url,
    parse_icmp_ipv4_frame, parse_ipv4_addr, parse_ipv4_packet, parse_mac_addr,
    parse_tcp_ipv4_frame, parse_tcp_mss_option, user_range_covered, validate_map_range,
    write_api_net_prefix_into, write_arp_scan_line_into, write_budget_fault_error_into,
    write_dhcp_audit_line_into, write_dir_list_entry_into, write_dir_list_header_into,
    write_disk_raw_headers_into, write_fs_range_headers_into, write_iface_name_into,
    write_json_error_into, write_json_ok_error_into, write_json_ok_error_squote_into,
    write_model_row_json_into, write_nic_info_block_into, write_serde_error_json_into,
    write_sniff_frame_desc_into, write_user_fault_error_into, write_vr_game_entry_json_into,
    write_wol_status_into,
};
use cranos_runtime::net_irq::IrqMode;
use cranos_runtime::openai_sse::push_json_escape_strict;
use cranos_runtime::process::BASE;

struct CountingAlloc;

thread_local! {
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
        let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
        let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = REALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
        let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(new_size)));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn reset_alloc_counters() {
    let _ = ALLOC_COUNT.try_with(|c| c.set(0));
    let _ = REALLOC_COUNT.try_with(|c| c.set(0));
    let _ = ALLOC_BYTES.try_with(|b| b.set(0));
}

fn alloc_snapshot() -> (usize, usize, usize) {
    (
        ALLOC_COUNT.try_with(Cell::get).unwrap_or(0),
        REALLOC_COUNT.try_with(Cell::get).unwrap_or(0),
        ALLOC_BYTES.try_with(Cell::get).unwrap_or(0),
    )
}

fn fnv1a_step(mut acc: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        acc ^= u64::from(b);
        acc = acc.wrapping_mul(0x0000_0100_0000_01B3);
    }
    acc
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let v = self.next().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
    }
}

fn legacy_inet_checksum(data: &[u8]) -> u16 {
    let mut sum = 0u64;
    let mut i = 0usize;
    while i + 1 < data.len() {
        sum += u16::from_be_bytes([data[i], data[i + 1]]) as u64;
        i += 2;
    }
    if i < data.len() {
        sum += (data[i] as u64) << 8;
    }
    while (sum >> 16) != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}

fn legacy_json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    let _ = wire_write_json_escaped(&mut out, s);
    out
}

fn legacy_format_ip(ip: [u8; 4]) -> String {
    format!("{}.{}.{}.{}", ip[0], ip[1], ip[2], ip[3])
}

fn legacy_format_mac(mac: [u8; 6]) -> String {
    format!(
        "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
        mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]
    )
}

#[test]
fn parity_checksums_all_lengths_and_alignments() {
    let mut rng = SplitMix64(0xCAFE_BABE_1234_5678);
    let mut raw = [0u8; MAX_ETH_FRAME + 16];
    rng.fill_bytes(&mut raw);
    for off in 0..16 {
        for len in 0..=MAX_ETH_FRAME {
            let slice = &raw[off..off + len];
            let expected = legacy_inet_checksum(slice);
            assert_eq!(inet_checksum(slice), expected, "len={len} off={off}");
            assert_eq!(wire_inet_checksum(slice), expected);
            let l4_got = l4_checksum([10, 0, 2, 15], [10, 0, 2, 2], IP_PROTO_TCP, slice);
            let l4_exp = wire_l4_checksum([10, 0, 2, 15], [10, 0, 2, 2], IP_PROTO_TCP, slice);
            assert_eq!(l4_got, l4_exp, "l4 len={len} off={off}");
        }
    }
    // RFC 1071 zero/carry corners
    assert_eq!(inet_checksum(&[]), 0xFFFF);
    assert_eq!(inet_checksum(&[0xFF, 0xFF]), 0x0000);
    assert_eq!(inet_checksum(&[0xFF, 0xFE, 0x00, 0x01]), 0x0000);
}

#[test]
fn parity_l2_arp_ipv4_tcp_icmp_wol_build_and_parse() {
    let src_mac = [0x02, 0x11, 0x22, 0x33, 0x44, 0x55];
    let dst_mac = [0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x01];
    let src_ip = [10, 0, 2, 15];
    let dst_ip = [10, 0, 2, 2];

    // Ethernet II frame
    let mut eth = [0u8; 64];
    let eth_len =
        build_eth_frame_into(dst_mac, src_mac, ETH_TYPE_ARP, b"payload", &mut eth).unwrap();
    assert_eq!(eth_len, 21);
    assert_eq!(&eth[0..6], &dst_mac);
    assert_eq!(&eth[6..12], &src_mac);
    assert_eq!(&eth[12..14], &ETH_TYPE_ARP.to_be_bytes());
    assert_eq!(&eth[14..21], b"payload");

    // ARP frame + parse roundtrip
    let mut arp_frame = [0u8; ARP_ETH_FRAME_LEN];
    let n = build_arp_eth_frame_into(
        ArpFrameSpec {
            eth_dst: dst_mac,
            src_mac,
            src_ip,
            target_mac: [0xFF; 6],
            target_ip: dst_ip,
            op: 1,
        },
        &mut arp_frame,
    );
    assert_eq!(n, 42);
    let arp = parse_arp_packet(&arp_frame[14..]).unwrap();
    assert_eq!(arp.op, 1);
    assert_eq!(arp.sender_mac, src_mac);
    assert_eq!(arp.sender_ip, src_ip);
    assert_eq!(arp.target_mac, [0xFF; 6]);
    assert_eq!(arp.target_ip, dst_ip);

    // Raw IPv4 + ICMP Echo Request
    let mut icmp = [0u8; PING_ICMP_LEN];
    assert_eq!(build_icmp_echo_request_into(0x434F, 7, &mut icmp), 40);
    assert_eq!(inet_checksum(&icmp), 0);

    let mut raw_frame = [0u8; MAX_ETH_FRAME];
    let raw_len = build_ipv4_raw_eth_frame_into(
        Ipv4RawFrameSpec {
            src_mac,
            dst_mac,
            src_ip,
            dst_ip,
            ip_id: 99,
            proto: IP_PROTO_ICMP,
        },
        &icmp,
        &mut raw_frame,
    )
    .unwrap();
    assert_eq!(raw_len, 14 + 20 + 40);
    assert_eq!(inet_checksum(&raw_frame[14..34]), 0);
    let parsed_ip = parse_ipv4_packet(&raw_frame[14..raw_len]).unwrap();
    assert_eq!(parsed_ip.ihl, 20);
    assert_eq!(parsed_ip.total_len, 60);
    assert_eq!(parsed_ip.proto, IP_PROTO_ICMP);
    let parsed_icmp = parse_icmp_ipv4_frame(&raw_frame[..raw_len]).unwrap();
    assert_eq!(parsed_icmp.icmp_type, 8);
    assert_eq!(parsed_icmp.ident, 0x434F);
    assert_eq!(parsed_icmp.seq, 7);
    assert_eq!(parsed_icmp.payload.len(), 32);

    // TCP-over-IPv4 with MSS option
    let syn_opts = [2u8, 4, 0x05, 0xB4]; // MSS 1460
    let mut tcp_frame = [0u8; MAX_ETH_FRAME];
    let tcp_len = build_tcp_ipv4_eth_frame_into(
        TcpEthFrameSpec {
            src_mac,
            dst_mac,
            local_ip: src_ip,
            peer_ip: dst_ip,
            ip_id: 512,
            local_port: 49152,
            peer_port: 8080,
            seq: 0x1122_3344,
            ack: 0x5566_7788,
            flags: 0x18,
        },
        &syn_opts,
        b"hello world",
        &mut tcp_frame,
    )
    .unwrap();
    assert_eq!(tcp_len, 14 + 20 + 24 + 11);
    assert_eq!(inet_checksum(&tcp_frame[14..34]), 0);
    assert_eq!(
        l4_checksum(src_ip, dst_ip, IP_PROTO_TCP, &tcp_frame[34..tcp_len]),
        0
    );
    let seg = parse_tcp_ipv4_frame(&tcp_frame[..tcp_len]).unwrap();
    assert_eq!(seg.src_ip, src_ip);
    assert_eq!(seg.dst_ip, dst_ip);
    assert_eq!(seg.src_port, 49152);
    assert_eq!(seg.dst_port, 8080);
    assert_eq!(seg.seq, 0x1122_3344);
    assert_eq!(seg.ack, 0x5566_7788);
    assert_eq!(seg.flags, 0x18);
    assert_eq!(seg.data_offset, 24);
    assert_eq!(seg.options, &syn_opts);
    assert_eq!(seg.payload, b"hello world");
    assert_eq!(parse_tcp_mss_option(seg.options, 1460), 1460);
    assert_eq!(parse_tcp_mss_option(&[1, 2, 4, 0x01, 0x00, 0], 1460), 536);
    assert_eq!(parse_tcp_mss_option(&[2, 4, 0x20, 0x00], 1460), 1460);

    // WoL 102-byte magic payload embedded in Ethernet 0x0842 frame
    let mut wol = [0u8; WOL_MAGIC_LEN];
    assert_eq!(build_wol_magic_into(dst_mac, &mut wol), 102);
    assert_eq!(&wol[..6], &[0xFF; 6]);
    for chunk in wol[6..].as_chunks::<6>().0 {
        assert_eq!(chunk, &dst_mac);
    }
    let mut wol_eth = [0u8; 14 + WOL_MAGIC_LEN];
    assert_eq!(
        build_eth_frame_into([0xFF; 6], src_mac, ETH_TYPE_WOL, &wol, &mut wol_eth),
        Some(116)
    );
}

fn build_test_dhcp_frame(
    src_ip: [u8; 4],
    siaddr: [u8; 4],
    yiaddr: [u8; 4],
    xid: u32,
    chaddr: [u8; 6],
    opts: &[u8],
) -> Vec<u8> {
    let mut dhcp = vec![0u8; 240 + opts.len()];
    dhcp[0] = 2; // BOOTREPLY
    dhcp[4..8].copy_from_slice(&xid.to_be_bytes());
    dhcp[16..20].copy_from_slice(&yiaddr);
    dhcp[20..24].copy_from_slice(&siaddr);
    dhcp[28..34].copy_from_slice(&chaddr);
    dhcp[236..240].copy_from_slice(&[99, 130, 83, 99]);
    dhcp[240..].copy_from_slice(opts);

    let udp_len = (8 + dhcp.len()) as u16;
    let ip_len = 20 + udp_len;
    let mut frame = vec![0u8; 14 + ip_len as usize];
    frame[12..14].copy_from_slice(&ETH_TYPE_IPV4.to_be_bytes());
    frame[14] = 0x45;
    frame[16..18].copy_from_slice(&ip_len.to_be_bytes());
    frame[23] = IP_PROTO_UDP;
    frame[26..30].copy_from_slice(&src_ip);
    frame[30..34].copy_from_slice(&[255; 4]);
    frame[34..36].copy_from_slice(&67u16.to_be_bytes());
    frame[36..38].copy_from_slice(&68u16.to_be_bytes());
    frame[38..40].copy_from_slice(&udp_len.to_be_bytes());
    frame[42..].copy_from_slice(&dhcp);
    frame
}

#[test]
fn parity_dhcp_parsing_and_addr_url_helpers() {
    let mac = [0x02, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE];
    let opts = [
        0, // pad
        53, 1, 5, // DHCPACK
        1, 4, 255, 255, 255, 0, // mask
        3, 4, 192, 168, 50, 1, // router
        6, 4, 1, 1, 1, 1, // dns
        42, 4, 192, 168, 50, 2, // ntp
        54, 4, 192, 168, 50, 99,  // server id
        255, // end
    ];
    let frame = build_test_dhcp_frame(
        [192, 168, 50, 1],
        [0, 0, 0, 0],
        [192, 168, 50, 42],
        0xDEAD_BEEF,
        mac,
        &opts,
    );
    let parsed = parse_dhcp_reply_frame(&frame, 0xDEAD_BEEF, Some(mac)).unwrap();
    assert_eq!(
        parsed,
        DhcpReplySpec {
            msg_type: 5,
            yiaddr: [192, 168, 50, 42],
            server_ip: [192, 168, 50, 99],
            mask: [255, 255, 255, 0],
            router: [192, 168, 50, 1],
            dns: [1, 1, 1, 1],
            ntp: [192, 168, 50, 2],
        }
    );

    assert_eq!(parse_ipv4_addr(" 192.168.50.15 "), Some([192, 168, 50, 15]));
    assert_eq!(
        parse_mac_addr("aa:bb-cc:Dd:Ee:0f"),
        Some([0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0x0F])
    );
    assert_eq!(parse_boot_hex_u16("Boot000A"), Some(0x000A));
    assert_eq!(parse_boot_hex_u16("0x1f"), Some(0x001F));
    assert_eq!(
        extract_json_uint_ref(
            "{\"foo\":\"bar\",\"max_promote\": 42, \"ctx\":4096}",
            "max_promote"
        ),
        Some(42)
    );
    let u = parse_http_get_url(" http://10.0.2.2:8080/health?verbose=1 ");
    assert_eq!(u.host, "10.0.2.2");
    assert_eq!(u.port, 8080);
    assert_eq!(u.path, "/health?verbose=1");
    let mut req = [0u8; 256];
    let n = build_http_get_request_into(u.path, u.host, &mut req).unwrap();
    assert_eq!(
        &req[..n],
        b"GET /health?verbose=1 HTTP/1.1\r\nHost: 10.0.2.2\r\nUser-Agent: CranOS/0.9\r\nConnection: close\r\n\r\n"
    );
}

#[test]
fn parity_json_http_and_diagnostic_formatters() {
    let mut s = String::new();
    write_iface_name_into(&mut s, "wlan", 12);
    assert_eq!(s, "wlan12");

    let tricky = "bad \"quote\" \\slash\nline\rret\ttab\x07bell";
    s.clear();
    write_json_ok_error_into(&mut s, tricky);
    assert_eq!(
        s,
        format!(
            "{{\"ok\":false,\"error\":\"{}\"}}\n",
            legacy_json_escape(tricky)
        )
    );

    s.clear();
    write_json_ok_error_squote_into(&mut s, "a \"b\" c");
    assert_eq!(
        s,
        format!(
            "{{\"ok\":false,\"error\":\"{}\"}}\n",
            "a \"b\" c".replace('"', "'")
        )
    );

    s.clear();
    write_json_error_into(&mut s, tricky);
    assert_eq!(
        s,
        format!("{{\"error\":\"{}\"}}\n", legacy_json_escape(tricky))
    );

    let mut strict_esc = String::new();
    push_json_escape_strict(&mut strict_esc, tricky);
    s.clear();
    write_serde_error_json_into(&mut s, false, tricky, false);
    assert_eq!(s, format!("{{\"error\":\"{strict_esc}\"}}"));
    s.clear();
    write_serde_error_json_into(&mut s, true, tricky, true);
    assert_eq!(s, format!("{{\"error\":\"{strict_esc}\",\"ok\":false}}\n"));

    let summary = ApiNetIrqSummary {
        mode: IrqMode::Msi,
        vector: 49,
        rx_irqs: 1024,
        arms: 64,
        wakes: 32,
        races_caught: 2,
        wifi_mode: IrqMode::None,
        wifi_vector: 0,
        wifi_rx_irqs: 0,
        wifi_arms: 0,
        wifi_wakes: 0,
        wifi_races_caught: 0,
    };
    s.clear();
    write_api_net_prefix_into(&mut s, &summary);
    let expected_prefix = format!(
        "{{\"irq_mode\":\"{}\",\"irq_vector\":{},\"rx_irqs\":{},\"irq_arms\":{},\"irq_wakes\":{},\"irq_races_caught\":{},\"wifi_irq_mode\":\"{}\",\"wifi_irq_vector\":{},\"wifi_rx_irqs\":{},\"wifi_irq_arms\":{},\"wifi_irq_wakes\":{},\"wifi_irq_races_caught\":{},\"interfaces\":",
        summary.mode.as_str(),
        summary.vector,
        summary.rx_irqs,
        summary.arms,
        summary.wakes,
        summary.races_caught,
        summary.wifi_mode.as_str(),
        summary.wifi_vector,
        summary.wifi_rx_irqs,
        summary.wifi_arms,
        summary.wifi_wakes,
        summary.wifi_races_caught,
    );
    assert_eq!(s, expected_prefix);

    s.clear();
    write_model_row_json_into(&mut s, 0, "Qwen3", "q.gguf", "/vol0/q.gguf", "qwen3", 2048);
    write_model_row_json_into(&mut s, 1, "B\"2", "b.gguf", "/vol0/b.gguf", "qwen4", 512);
    assert_eq!(
        s,
        format!(
            "{{\"index\":0,\"title\":\"Qwen3\",\"filename\":\"q.gguf\",\"path\":\"/vol0/q.gguf\",\"arch\":\"qwen3\",\"size_mib\":2048}},{{\"index\":1,\"title\":\"{}\",\"filename\":\"b.gguf\",\"path\":\"/vol0/b.gguf\",\"arch\":\"qwen4\",\"size_mib\":512}}",
            legacy_json_escape("B\"2")
        )
    );

    s.clear();
    write_dir_list_header_into(&mut s, "/esp/EFI");
    write_dir_list_entry_into(&mut s, 0, "cranos", true, 0);
    write_dir_list_entry_into(&mut s, 1, "BOOTX64.EFI", false, 65536);
    s.push_str("]}\n");
    assert_eq!(
        s,
        "{\"path\":\"/esp/EFI\",\"entries\":[{\"name\":\"cranos\",\"is_dir\":true,\"size\":0},{\"name\":\"BOOTX64.EFI\",\"is_dir\":false,\"size\":65536}]}\n"
    );

    let mut hdr = StackStr::<96>::new();
    write_fs_range_headers_into(&mut hdr, 123456, 4096);
    assert_eq!(
        hdr.as_str(),
        "X-File-Size: 123456\r\nX-Range-Offset: 4096\r\n"
    );

    let mut disk_hdr = StackStr::<96>::new();
    write_disk_raw_headers_into(&mut disk_hdr, 2048000, 512);
    assert_eq!(
        disk_hdr.as_str(),
        "X-Disk-Sectors: 2048000\r\nX-Sector-Size: 512\r\n"
    );

    s.clear();
    write_vr_game_entry_json_into(
        &mut s,
        0,
        "620980",
        "Beat Saber.exe",
        "Beat Saber",
        "/ntfs0/SteamLibrary",
        "Beat Saber",
    );
    assert_eq!(
        s,
        "{\"app_id\":\"620980\",\"exe\":\"Beat Saber.exe\",\"install_dir\":\"Beat Saber\",\"library_root\":\"/ntfs0/SteamLibrary\",\"name\":\"Beat Saber\"}"
    );

    // sniff_wire parity across ARP/TCP/UDP/ICMP/other-IPv4/ETH
    let mut tcp_frame = [0u8; 64];
    let tcp_len = build_tcp_ipv4_eth_frame_into(
        TcpEthFrameSpec {
            src_mac: [1; 6],
            dst_mac: [2; 6],
            local_ip: [10, 0, 2, 15],
            peer_ip: [10, 0, 2, 2],
            ip_id: 1,
            local_port: 8080,
            peer_port: 51234,
            seq: 1,
            ack: 1,
            flags: 0x02,
        },
        &[],
        b"hi",
        &mut tcp_frame,
    )
    .unwrap();
    s.clear();
    write_sniff_frame_desc_into(&mut s, &tcp_frame[..tcp_len]);
    assert_eq!(s, "TCP 10.0.2.15:8080 -> 10.0.2.2:51234 fl=0x02 (56B)");

    let mut eth_v6 = [0u8; 60];
    eth_v6[12..14].copy_from_slice(&0x86DDu16.to_be_bytes());
    s.clear();
    write_sniff_frame_desc_into(&mut s, &eth_v6);
    assert_eq!(s, format!("ETH type={:#06x} (60B)", 0x86DDu16));

    // arp_scan_lan + detect_dhcp_servers + send_wol + info_report block parity
    s.clear();
    write_arp_scan_line_into(
        &mut s,
        [10, 0, 2, 2],
        [0x52, 0x54, 0, 0x12, 0x34, 0x56],
        true,
    );
    assert_eq!(
        s,
        format!(
            "  {:15}  {} [GATEWAY]\n",
            legacy_format_ip([10, 0, 2, 2]),
            legacy_format_mac([0x52, 0x54, 0, 0x12, 0x34, 0x56])
        )
    );

    s.clear();
    write_dhcp_audit_line_into(
        &mut s,
        0,
        "OFFER",
        [10, 0, 2, 2],
        [0x52, 0x54, 0, 0, 0, 1],
        [10, 0, 2, 15],
        [10, 0, 2, 2],
        [10, 0, 2, 3],
    );
    assert_eq!(
        s,
        "  #1: [OFFER] server=10.0.2.2 mac=52:54:00:00:00:01 offered=10.0.2.15 router=10.0.2.2 dns=10.0.2.3\n"
    );

    s.clear();
    write_wol_status_into(&mut s, [0xAA, 0xBB, 0xCC, 0x11, 0x22, 0x33], true, false);
    assert_eq!(
        s,
        "WoL magic packet sent to aa:bb:cc:11:22:33 (L2 0x0842=true, UDP :9=false)"
    );

    let blk = NicInfoBlock {
        name: "eth0",
        driver: "e1000",
        kind: "eth",
        pci: (0, 3, 0),
        vendor: 0x8086,
        device: 0x100E,
        mmio_base: 0xFEB0_0000,
        mac: [0x52, 0x54, 0x00, 0x12, 0x34, 0x56],
        link_up: true,
        speed_mbps: 1000,
        full_duplex: true,
        ip: [10, 0, 2, 15],
        mask: [255, 255, 255, 0],
        gw: [10, 0, 2, 2],
        dns: [10, 0, 2, 3],
        tx: 11,
        rx: 22,
        arp_cache_len: 3,
    };
    s.clear();
    write_nic_info_block_into(&mut s, &blk);
    let expected_blk = format!(
        "NIC {}: {} [{}] ({:02x}:{:02x}.{} {:04x}:{:04x}) MMIO={:#x}\nMAC: {} | Link: {} ({} Mbps {})\nIPv4: {} | Mask: {} | Gateway: {} | DNS: {}\nCounters: TX={} RX={} ARP_cache={}",
        blk.name,
        blk.driver,
        blk.kind,
        blk.pci.0,
        blk.pci.1,
        blk.pci.2,
        blk.vendor,
        blk.device,
        blk.mmio_base,
        legacy_format_mac(blk.mac),
        "UP",
        blk.speed_mbps,
        "FD",
        legacy_format_ip(blk.ip),
        legacy_format_ip(blk.mask),
        legacy_format_ip(blk.gw),
        legacy_format_ip(blk.dns),
        blk.tx,
        blk.rx,
        blk.arp_cache_len,
    );
    assert_eq!(s, expected_blk);
}

#[test]
fn parity_process_helpers() {
    let va = BASE + (2 << 30) + (5 << 21) + (17 << 12);
    assert_eq!(
        compute_pte_indices(va),
        Some(PteIndices {
            pdpt_idx: 2,
            pd_idx: 5,
            pt_idx: 17,
        })
    );
    assert_eq!(validate_map_range(va, 5000, 4096), Some(8192));
    assert_eq!(check_dynamic_map_budget(4096, 2, 4096, 12288), Ok(8192));
    assert_eq!(
        check_dynamic_map_budget(4097, 2, 4096, 12288),
        Err("process memory limit exceeded")
    );

    let regions = [
        ProcessRegionDesc {
            va: 0x1000,
            len: 4096,
            writable: true,
        },
        ProcessRegionDesc {
            va: 0x2000,
            len: 4096,
            writable: true,
        },
        ProcessRegionDesc {
            va: 0x5000,
            len: 4096,
            writable: false,
        },
    ];
    assert_eq!(find_covering_region_index(&regions, 0x2100, true), Some(1));
    assert!(user_range_covered(&regions, 0x1800, 0x1800, true));
    assert!(!user_range_covered(&regions, 0x1800, 0x2000, true));
    assert!(user_range_covered(&regions, 0x5000, 4096, false));
    assert!(!user_range_covered(&regions, 0x5000, 4096, true));

    let mut frame_buf = Vec::with_capacity(64);
    copy_frame_slice_into(b"RGBA1234", &mut frame_buf);
    assert_eq!(frame_buf, b"RGBA1234");
    copy_frame_slice_into(b"XY", &mut frame_buf);
    assert_eq!(frame_buf, b"XY");

    let mut s = String::new();
    for rip in [0u64, 0x40_1234, u64::MAX] {
        s.clear();
        write_user_fault_error_into(&mut s, 14, rip);
        assert_eq!(s, format!("user fault 14 at {rip:#x}"));
        s.clear();
        write_budget_fault_error_into(&mut s, rip, 3, 9_000_000, 4_500_000);
        assert_eq!(
            s,
            format!("user fault 64 at {rip:#x} yields=3 charged_ns=9000000 longest_ns=4500000")
        );
    }
}

#[test]
fn adversarial_800_probes_fail_closed_zero_panics() {
    let mut rng = SplitMix64(0xBADC_0FFE_E0DD_F00D);
    let mut buf = [0u8; 256];
    let mut out_frame = [0u8; 1518];

    // 1. 450 randomized packet truncation / mutation probes (ARP / IPv4 / TCP / ICMP / DHCP)
    for iter in 0..450 {
        let len = (iter * 7) % 256;
        rng.fill_bytes(&mut buf[..len]);
        let slice = &buf[..len];
        let _ = parse_arp_packet(slice);
        let _ = parse_ipv4_packet(slice);
        let _ = parse_tcp_ipv4_frame(slice);
        let _ = parse_icmp_ipv4_frame(slice);
        let _ = parse_tcp_mss_option(slice, 1460);
        let _ = parse_dhcp_reply_frame(slice, iter as u32, None);
        let mut s = String::with_capacity(128);
        write_sniff_frame_desc_into(&mut s, slice);
        let _ = black_box(s);
    }

    // 2. 200 explicit malformed headers, string/JSON/URL edge cases, and oversized frame encodings
    for i in 0..200 {
        assert!(
            build_eth_frame_into([0; 6], [0; 6], 0x0800, &[0u8; 1505], &mut out_frame).is_none()
        );
        assert!(build_eth_frame_into([0; 6], [0; 6], 0x0800, &[0u8; 32], &mut [0u8; 20]).is_none());
        assert!(
            build_ipv4_raw_eth_frame_into(
                Ipv4RawFrameSpec {
                    src_mac: [0; 6],
                    dst_mac: [0; 6],
                    src_ip: [10, 0, 2, 15],
                    dst_ip: [10, 0, 2, 2],
                    ip_id: i as u16,
                    proto: 17,
                },
                &[0u8; 1481],
                &mut out_frame,
            )
            .is_none()
        );
        assert!(
            build_tcp_ipv4_eth_frame_into(
                TcpEthFrameSpec {
                    src_mac: [0; 6],
                    dst_mac: [0; 6],
                    local_ip: [10, 0, 2, 15],
                    peer_ip: [10, 0, 2, 2],
                    ip_id: 1,
                    local_port: 80,
                    peer_port: 80,
                    seq: 0,
                    ack: 0,
                    flags: 0x02,
                },
                &[1, 2, 3], // unaligned options
                &[],
                &mut out_frame,
            )
            .is_none()
        );
        assert!(
            build_tcp_ipv4_eth_frame_into(
                TcpEthFrameSpec {
                    src_mac: [0; 6],
                    dst_mac: [0; 6],
                    local_ip: [10, 0, 2, 15],
                    peer_ip: [10, 0, 2, 2],
                    ip_id: 1,
                    local_port: 80,
                    peer_port: 80,
                    seq: 0,
                    ack: 0,
                    flags: 0x02,
                },
                &[0u8; 44], // options > 40B
                &[],
                &mut out_frame,
            )
            .is_none()
        );

        assert!(parse_ipv4_addr("999.0.0.1").is_none());
        assert!(parse_ipv4_addr("1.2.3.4.5").is_none());
        assert!(parse_mac_addr("aa:bb:cc:dd:ee").is_none());
        assert!(parse_mac_addr("aa:bb:cc:dd:ee:gg").is_none());
        assert!(parse_boot_hex_u16("Boot12345").is_none());
        assert!(parse_boot_hex_u16("").is_none());
        assert!(extract_json_uint_ref("{\"k\":-5}", "k").is_none());
        assert!(build_http_get_request_into("/very/long", "host", &mut [0u8; 8]).is_none());

        // Malformed IPv4 version / IHL / total_len
        let mut bad_ip = [0u8; 40];
        bad_ip[0] = 0x65; // IPv6 version inside EtherType 0x0800
        assert!(parse_ipv4_packet(&bad_ip).is_none());
        bad_ip[0] = 0x43; // IHL = 12 < 20
        assert!(parse_ipv4_packet(&bad_ip).is_none());
        bad_ip[0] = 0x45;
        bad_ip[2..4].copy_from_slice(&10u16.to_be_bytes()); // total_len < IHL
        assert!(parse_ipv4_packet(&bad_ip).is_none());
    }

    // 3. 200 process VM boundary / integer-overflow probes (total 850 probes)
    let regions = [ProcessRegionDesc {
        va: BASE + 0x1000,
        len: 4096,
        writable: false,
    }];
    for k in 0..200u64 {
        assert!(compute_pte_indices(BASE.saturating_sub(1 + k)).is_none());
        assert!(compute_pte_indices(BASE + (512 << 30) + (k << 12)).is_none());
        assert!(validate_map_range(0x1001 + k * 4, 4096, 4096).is_none());
        assert!(validate_map_range(0x1000, 0, 4096).is_none());
        assert!(validate_map_range(u64::MAX - 4095, 8192, 4096).is_none());
        assert!(validate_map_range(0x1000, usize::MAX, 4096).is_none());
        assert!(validate_map_range(0x1000, 4096, 3).is_none());
        assert!(check_dynamic_map_budget(0, usize::MAX / 4096 + 1, 4096, usize::MAX).is_err());
        assert!(check_dynamic_map_budget(0, 0, 4096, 1 << 20).is_err());
        assert!(!user_range_covered(&regions, u64::MAX - 4, 16, false));
        assert!(!user_range_covered(&regions, BASE + 0x1000, 4096, true));
    }
}

#[test]
fn canary_zero_alloc_steady_state_over_10k_ops() {
    let mut frame = [0u8; MAX_ETH_FRAME];
    let mut arp_frame = [0u8; ARP_ETH_FRAME_LEN];
    let mut icmp = [0u8; PING_ICMP_LEN];
    let mut wol = [0u8; WOL_MAGIC_LEN];
    let mut http_req = [0u8; 256];
    let mut text_scratch = String::with_capacity(1024);
    let mut bytes_scratch = Vec::with_capacity(4096);
    let payload = [0x5Au8; 1400];
    let src_mac = [0x02, 0x11, 0x22, 0x33, 0x44, 0x55];
    let dst_mac = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
    let src_ip = [10, 0, 2, 15];
    let dst_ip = [10, 0, 2, 2];
    let opts = [
        53, 1, 5, 1, 4, 255, 255, 255, 0, 3, 4, 10, 0, 2, 2, 6, 4, 10, 0, 2, 3, 255,
    ];
    let dhcp_frame = build_test_dhcp_frame(dst_ip, dst_ip, src_ip, 0x1234_5678, src_mac, &opts);
    let regions = [
        ProcessRegionDesc {
            va: 0x1000,
            len: 4096,
            writable: true,
        },
        ProcessRegionDesc {
            va: 0x2000,
            len: 4096,
            writable: true,
        },
    ];
    let info = NicInfoBlock {
        name: "eth0",
        driver: "e1000",
        kind: "eth",
        pci: (0, 3, 0),
        vendor: 0x8086,
        device: 0x100E,
        mmio_base: 0xFEB0_0000,
        mac: src_mac,
        link_up: true,
        speed_mbps: 1000,
        full_duplex: true,
        ip: src_ip,
        mask: [255, 255, 255, 0],
        gw: dst_ip,
        dns: [10, 0, 2, 3],
        tx: 100,
        rx: 200,
        arp_cache_len: 4,
    };

    // Touch TLS and warm everything once outside measurement window.
    reset_alloc_counters();
    let mut guard = 0u64;
    for i in 0..10_000usize {
        guard ^= u64::from(inet_checksum(&payload));
        let flen = build_tcp_ipv4_eth_frame_into(
            TcpEthFrameSpec {
                src_mac,
                dst_mac,
                local_ip: src_ip,
                peer_ip: dst_ip,
                ip_id: i as u16,
                local_port: 49152,
                peer_port: 8080,
                seq: i as u32,
                ack: 1,
                flags: 0x18,
            },
            &[],
            &payload[..512],
            &mut frame,
        )
        .unwrap();
        let seg = parse_tcp_ipv4_frame(&frame[..flen]).unwrap();
        guard ^= u64::from(seg.src_port);

        let alen = build_arp_eth_frame_into(
            ArpFrameSpec {
                eth_dst: dst_mac,
                src_mac,
                src_ip,
                target_mac: [0; 6],
                target_ip: dst_ip,
                op: 1,
            },
            &mut arp_frame,
        );
        guard ^= u64::from(parse_arp_packet(&arp_frame[14..alen]).unwrap().op);
        guard ^= build_icmp_echo_request_into(0x434F, i as u16, &mut icmp) as u64;
        guard ^= build_wol_magic_into(dst_mac, &mut wol) as u64;
        guard ^= u64::from(
            parse_dhcp_reply_frame(&dhcp_frame, 0x1234_5678, Some(src_mac))
                .unwrap()
                .msg_type,
        );
        guard ^= extract_json_uint_ref("{\"ctx\":4096,\"max_promote\":8}", "ctx").unwrap() as u64;

        let u = parse_http_get_url("http://10.0.2.2:8080/health");
        guard ^= build_http_get_request_into(u.path, u.host, &mut http_req).unwrap() as u64;

        let mut hdr_stack = StackStr::<96>::new();
        write_fs_range_headers_into(&mut hdr_stack, 65536, 4096);
        guard ^= hdr_stack.len() as u64;

        text_scratch.clear();
        write_json_ok_error_into(&mut text_scratch, "timeout \"x\"");
        text_scratch.clear();
        write_serde_error_json_into(&mut text_scratch, true, "bad \"json\"", true);
        text_scratch.clear();
        write_vr_game_entry_json_into(
            &mut text_scratch,
            0,
            "620980",
            "Beat Saber.exe",
            "Beat Saber",
            "/ntfs0/SteamLibrary",
            "Beat Saber",
        );
        text_scratch.clear();
        write_sniff_frame_desc_into(&mut text_scratch, &frame[..flen]);
        text_scratch.clear();
        write_nic_info_block_into(&mut text_scratch, &info);
        text_scratch.clear();
        write_user_fault_error_into(&mut text_scratch, 14, 0x40_1234);
        text_scratch.clear();
        write_budget_fault_error_into(&mut text_scratch, 0x40_1234, 2, 1000, 500);
        guard ^= text_scratch.len() as u64;

        if user_range_covered(&regions, 0x1800, 0x1800, true) {
            copy_frame_slice_into(&payload[..512], &mut bytes_scratch);
            guard ^= bytes_scratch.len() as u64;
        }
    }
    let snap = alloc_snapshot();
    black_box(guard);
    assert_eq!(
        snap,
        (0, 0, 0),
        "expected zero steady-state allocations, got {snap:?}"
    );
}

fn bench_abab<F1, F2>(iters: usize, mut legacy_fn: F1, mut opt_fn: F2) -> (f64, f64, u64, u64)
where
    F1: FnMut(usize) -> u64,
    F2: FnMut(usize) -> u64,
{
    let mut t_a = 0f64;
    let mut t_b = 0f64;
    let mut hash_a = 0u64;
    let mut hash_b = 0u64;
    for pass in 0..4 {
        if pass % 2 == 0 {
            let t0 = Instant::now();
            hash_a = legacy_fn(iters);
            t_a += t0.elapsed().as_secs_f64();
        } else {
            let t0 = Instant::now();
            hash_b = opt_fn(iters);
            t_b += t0.elapsed().as_secs_f64();
        }
    }
    assert_ne!(hash_a, 0);
    assert_eq!(hash_a, hash_b);
    (t_a * 0.5, t_b * 0.5, hash_a, hash_b)
}

#[test]
fn paired_abab_hotpath_benchmarks() {
    // 1. inet_checksum 1500B payload (byte-pair loop vs u64-chunked fold)
    let mut rng = SplitMix64(0x1357_2468_9ABC_DEF0);
    let mut payload_init = [0u8; 1500];
    rng.fill_bytes(&mut payload_init);
    let mut payload_a = payload_init;
    let mut payload_b = payload_init;
    let (a1, b1, ha1, hb1) = bench_abab(
        40_000,
        |n| {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                payload_a[i % 1500] ^= (i & 1) as u8;
                let c = legacy_inet_checksum(black_box(&payload_a));
                h = fnv1a_step(h, &c.to_le_bytes());
            }
            h
        },
        |n| {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                payload_b[i % 1500] ^= (i & 1) as u8;
                let c = inet_checksum(black_box(&payload_b));
                h = fnv1a_step(h, &c.to_le_bytes());
            }
            h
        },
    );

    // 2. TCP+IPv4 frame assembly + parse (legacy multi-buffer copy+alloc vs single-pass zero-alloc)
    let tcp_data = [0xA5u8; 1280];
    let spec = TcpEthFrameSpec {
        src_mac: [0x02, 0x11, 0x22, 0x33, 0x44, 0x55],
        dst_mac: [0x52, 0x54, 0x00, 0x12, 0x34, 0x56],
        local_ip: [10, 0, 2, 15],
        peer_ip: [10, 0, 2, 2],
        ip_id: 42,
        local_port: 8080,
        peer_port: 51234,
        seq: 1000,
        ack: 2000,
        flags: 0x18,
    };
    let mut reusable_frame = [0u8; MAX_ETH_FRAME];
    let (a2, b2, ha2, hb2) = bench_abab(
        20_000,
        |n| {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let tcp_len = 20 + tcp_data.len();
                let mut l4 = vec![0u8; tcp_len];
                l4[0..2].copy_from_slice(&spec.local_port.to_be_bytes());
                l4[2..4].copy_from_slice(&spec.peer_port.to_be_bytes());
                l4[4..8].copy_from_slice(&(spec.seq + i as u32).to_be_bytes());
                l4[8..12].copy_from_slice(&spec.ack.to_be_bytes());
                l4[12] = 0x50;
                l4[13] = spec.flags;
                l4[14..16].copy_from_slice(&32768u16.to_be_bytes());
                l4[20..].copy_from_slice(&tcp_data);
                let tcp_c = l4_checksum(spec.local_ip, spec.peer_ip, IP_PROTO_TCP, &l4);
                l4[16..18].copy_from_slice(&tcp_c.to_be_bytes());

                let mut ip = vec![0u8; 20 + tcp_len];
                ip[0] = 0x45;
                ip[2..4].copy_from_slice(&((20 + tcp_len) as u16).to_be_bytes());
                ip[4..6].copy_from_slice(&(i as u16).to_be_bytes());
                ip[6..8].copy_from_slice(&0x4000u16.to_be_bytes());
                ip[8] = 64;
                ip[9] = IP_PROTO_TCP;
                ip[12..16].copy_from_slice(&spec.local_ip);
                ip[16..20].copy_from_slice(&spec.peer_ip);
                let ip_c = legacy_inet_checksum(&ip[..20]);
                ip[10..12].copy_from_slice(&ip_c.to_be_bytes());
                ip[20..].copy_from_slice(&l4);

                let mut eth = vec![0u8; 14 + ip.len()];
                eth[0..6].copy_from_slice(&spec.dst_mac);
                eth[6..12].copy_from_slice(&spec.src_mac);
                eth[12..14].copy_from_slice(&ETH_TYPE_IPV4.to_be_bytes());
                eth[14..].copy_from_slice(&ip);
                h = fnv1a_step(h, &eth[34..34 + 20]);
            }
            h
        },
        |n| {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let mut cur = spec;
                cur.ip_id = i as u16;
                cur.seq = spec.seq + i as u32;
                let len = build_tcp_ipv4_eth_frame_into(cur, &[], &tcp_data, &mut reusable_frame)
                    .unwrap();
                let seg = parse_tcp_ipv4_frame(&reusable_frame[..len]).unwrap();
                let _ = black_box(seg.payload.len());
                h = fnv1a_step(h, &reusable_frame[34..34 + 20]);
            }
            h
        },
    );

    // 3. VR games / apps JSON serialization (per-row String + Vec vs reusable scratch stream)
    let mut json_scratch = String::with_capacity(2048);
    let (a3, b3, ha3, hb3) = bench_abab(
        4_000,
        |n| {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let mut rows = Vec::new();
                for j in 0..8usize {
                    let mut esc_id = String::new();
                    push_json_escape_strict(&mut esc_id, &format!("app{}", i + j));
                    rows.push(format!(
                        "{{\"app_id\":\"{esc_id}\",\"exe\":\"Game.exe\",\"install_dir\":\"Dir\",\"library_root\":\"/ntfs0\",\"name\":\"Game {j}\"}}"
                    ));
                }
                let out = format!("{{\"games\":[{}],\"ok\":true}}", rows.join(","));
                h = fnv1a_step(h, out.as_bytes());
            }
            h
        },
        |n| {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                json_scratch.clear();
                json_scratch.push_str("{\"games\":[");
                for j in 0..8usize {
                    let mut aid = StackStr::<24>::new();
                    let _ = write!(aid, "app{}", i + j);
                    let mut nm = StackStr::<24>::new();
                    let _ = write!(nm, "Game {j}");
                    write_vr_game_entry_json_into(
                        &mut json_scratch,
                        j,
                        aid.as_str(),
                        "Game.exe",
                        "Dir",
                        "/ntfs0",
                        nm.as_str(),
                    );
                }
                json_scratch.push_str("],\"ok\":true}");
                h = fnv1a_step(h, json_scratch.as_bytes());
            }
            h
        },
    );

    // 4. Sniff capture formatting (24x format! + Vec<String> vs single reusable buffer)
    let mut sniff_buf = String::with_capacity(1536);
    let sample_len =
        build_tcp_ipv4_eth_frame_into(spec, &[], b"hello", &mut reusable_frame).unwrap();
    let sample_frame = &reusable_frame[..sample_len];
    let (a4, b4, ha4, hb4) = bench_abab(
        1_000,
        |n| {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for _ in 0..n {
                let mut lines = Vec::new();
                for _ in 0..24 {
                    let ip = &sample_frame[14..];
                    let ihl = ((ip[0] & 0x0F) as usize) * 4;
                    let sp = u16::from_be_bytes([ip[ihl], ip[ihl + 1]]);
                    let dp = u16::from_be_bytes([ip[ihl + 2], ip[ihl + 3]]);
                    let fl = ip[ihl + 13];
                    let src = legacy_format_ip([ip[12], ip[13], ip[14], ip[15]]);
                    let dst = legacy_format_ip([ip[16], ip[17], ip[18], ip[19]]);
                    lines.push(format!(
                        "TCP {src}:{sp} -> {dst}:{dp} fl={fl:#04x} ({sample_len}B)"
                    ));
                }
                for l in lines {
                    h = fnv1a_step(h, l.as_bytes());
                }
            }
            h
        },
        |n| {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for _ in 0..n {
                sniff_buf.clear();
                for _ in 0..24 {
                    write_sniff_frame_desc_into(&mut sniff_buf, sample_frame);
                }
                h = fnv1a_step(h, sniff_buf.as_bytes());
            }
            h
        },
    );

    // 5. Process frame copy + fault formatting (to_vec + format! vs reusable buffer + direct writers)
    let fake_fb = vec![0x77u8; 4096];
    let mut reusable_fb = Vec::with_capacity(4096);
    let mut fault_scratch = String::with_capacity(128);
    let (a5, b5, ha5, hb5) = bench_abab(
        10_000,
        |n| {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let copied = black_box(&fake_fb[..]).to_vec();
                let copied = black_box(copied);
                let err = format!("user fault 14 at {:#x}", 0x40_0000u64 + i as u64);
                h = fnv1a_step(h, &copied[..16]);
                h = fnv1a_step(h, &copied[4080..4096]);
                h = fnv1a_step(h, err.as_bytes());
            }
            h
        },
        |n| {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                copy_frame_slice_into(black_box(&fake_fb[..]), &mut reusable_fb);
                let slice = black_box(reusable_fb.as_slice());
                fault_scratch.clear();
                write_user_fault_error_into(&mut fault_scratch, 14, 0x40_0000u64 + i as u64);
                h = fnv1a_step(h, &slice[..16]);
                h = fnv1a_step(h, &slice[4080..4096]);
                h = fnv1a_step(h, fault_scratch.as_bytes());
            }
            h
        },
    );

    eprintln!(
        "ABAB inet_checksum_1500:   legacy={:.4}ms opt={:.4}ms speedup={:.2}x checksum={:#x}=={:#x}",
        a1 * 1e3,
        b1 * 1e3,
        a1 / b1,
        ha1,
        hb1
    );
    eprintln!(
        "ABAB tcp_frame_build_rx:   legacy={:.4}ms opt={:.4}ms speedup={:.2}x checksum={:#x}=={:#x}",
        a2 * 1e3,
        b2 * 1e3,
        a2 / b2,
        ha2,
        hb2
    );
    eprintln!(
        "ABAB vr_games_json_stream: legacy={:.4}ms opt={:.4}ms speedup={:.2}x checksum={:#x}=={:#x}",
        a3 * 1e3,
        b3 * 1e3,
        a3 / b3,
        ha3,
        hb3
    );
    eprintln!(
        "ABAB sniff_wire_desc:      legacy={:.4}ms opt={:.4}ms speedup={:.2}x checksum={:#x}=={:#x}",
        a4 * 1e3,
        b4 * 1e3,
        a4 / b4,
        ha4,
        hb4
    );
    eprintln!(
        "ABAB process_frame_fault:  legacy={:.4}ms opt={:.4}ms speedup={:.2}x checksum={:#x}=={:#x}",
        a5 * 1e3,
        b5 * 1e3,
        a5 / b5,
        ha5,
        hb5
    );
}
