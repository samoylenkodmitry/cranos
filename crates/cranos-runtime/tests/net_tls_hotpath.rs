#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::time::Instant;

use cranos_runtime::http_wire::{
    ApiNetIrqSummary, ETH_TYPE_IPV4, IP_PROTO_UDP, InterfaceJsonRow, MAX_ETH_FRAME,
    MAX_ICMP_PAYLOAD, MAX_UDP_PAYLOAD, TLS_MAX_PLAINTEXT_LEN, TLS_RECORD_HEADER_LEN,
    TLS13_MAX_CIPHERTEXT_LEN, TLS13_SERVER_CERT_VERIFY_CTX, TLS13_VERIFY_MSG_MAX, TlsContentType,
    TlsRecordError, UdpFrameSpec, append_chunked_frame, append_http_response_head,
    build_icmp_echo_reply_into, build_tls13_certificate_verify_msg, build_udp_ipv4_eth_frame_into,
    check_bearer_auth, extract_json_object_field_ref, format_ipv4_buf, format_mac_buf,
    frame_tls_record_into, inet_checksum, interface_attributed_rx_irqs, l4_checksum,
    parse_http_request_line, parse_tls_record, query_param_cow, url_decode_cow, write_api_net_json,
    write_interfaces_json, write_ipv4, write_json_escaped, write_mac,
};
use cranos_runtime::net_irq::{
    AX200_CSR_INT_BIT_FH_RX, AX200_CSR_INT_BIT_HW_ERR, AX200_CSR_INT_BIT_SW_RX, ArmOutcome,
    Ax200IrqGate, E1000_IMS_RXDMT0, E1000_IMS_RXO, E1000_IMS_RXT0, IrqMode, NicIrqOps, NicIrqState,
    PciMsiInfo, RTL8168_INTR_RDU, RTL8168_INTR_RER, RTL8168_INTR_ROK, ax200_status_has_rx_irq,
    e1000_status_has_rx_irq, rtl8168_status_has_rx_irq,
};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOCS.with(|c| c.set(0));
    BYTES.with(|b| b.set(0));
    COUNTING.with(|a| a.set(true));
    let out = f();
    COUNTING.with(|a| a.set(false));
    (out, ALLOCS.with(|c| c.get()), BYTES.with(|b| b.get()))
}

// ---- Legacy baseline implementations (verbatim from pre-optimization net.rs / tls.rs) ----

fn legacy_format_ip(ip: [u8; 4]) -> String {
    format!("{}.{}.{}.{}", ip[0], ip[1], ip[2], ip[3])
}

fn legacy_format_mac(mac: [u8; 6]) -> String {
    format!(
        "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
        mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]
    )
}

fn legacy_json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn legacy_url_decode(raw: &str) -> String {
    let b = raw.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let Ok(hs) = core::str::from_utf8(&b[i + 1..i + 3])
            && let Ok(v) = u8::from_str_radix(hs, 16)
        {
            out.push(v);
            i += 3;
            continue;
        }
        if b[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(b[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn legacy_query_param(path: &str, key: &str) -> Option<String> {
    let (_, query) = path.split_once('?')?;
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
        {
            return Some(legacy_url_decode(v));
        }
    }
    None
}

fn legacy_check_bearer_auth(req_headers: &str, path: &str, auth_token: &str) -> bool {
    if auth_token.is_empty() {
        return true;
    }
    for line in req_headers.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("authorization")
        {
            let v = v.trim();
            if let Some(tok) = v
                .strip_prefix("Bearer ")
                .or_else(|| v.strip_prefix("bearer "))
                && tok.trim() == auth_token
            {
                return true;
            }
        }
    }
    if let Some(tok) = legacy_query_param(path, "token")
        && tok == auth_token
    {
        return true;
    }
    false
}

fn legacy_extract_json_object_field(body: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\"", key);
    let pos = body.find(&pat)?;
    let tail = &body[pos + pat.len()..];
    let colon = tail.find(':')?;
    let rest = tail[colon + 1..].trim_start();
    if !rest.starts_with('{') {
        return None;
    }
    let bytes = rest.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(String::from(&rest[..=i]));
                }
            }
            _ => {}
        }
    }
    None
}

fn legacy_interfaces_json(rows: &[InterfaceJsonRow<'_>]) -> String {
    let mut out = String::from("[");
    for (idx, r) in rows.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let rx_irqs = interface_attributed_rx_irqs(r.irq);
        out.push_str(&format!(
            "{{\"id\":{},\"name\":\"{}\",\"kind\":\"{}\",\"driver\":\"{}\",\"link_up\":{},\"speed_mbps\":{},\"ip\":\"{}\",\"mask\":\"{}\",\"gw\":\"{}\",\"dns\":\"{}\",\"mac\":\"{}\",\"tx_packets\":{},\"rx_packets\":{},\"irq_mode\":\"{}\",\"irq_vector\":{},\"rx_irqs\":{},\"irq_arms\":{},\"irq_wakes\":{}}}",
            r.id,
            legacy_json_escape(r.name),
            r.kind,
            legacy_json_escape(r.driver),
            r.link_up,
            r.speed_mbps,
            legacy_format_ip(r.ip),
            legacy_format_ip(r.mask),
            legacy_format_ip(r.gw),
            legacy_format_ip(r.dns),
            legacy_format_mac(r.mac),
            r.tx_packets,
            r.rx_packets,
            r.irq.mode.as_str(),
            r.irq.vector,
            rx_irqs,
            r.irq.arms,
            r.irq.wakes,
        ));
    }
    out.push(']');
    out
}

fn legacy_api_net_json(summary: &ApiNetIrqSummary, rows: &[InterfaceJsonRow<'_>]) -> String {
    format!(
        "{{\"irq_mode\":\"{}\",\"irq_vector\":{},\"rx_irqs\":{},\"irq_arms\":{},\"irq_wakes\":{},\"irq_races_caught\":{},\"wifi_irq_mode\":\"{}\",\"wifi_irq_vector\":{},\"wifi_rx_irqs\":{},\"wifi_irq_arms\":{},\"wifi_irq_wakes\":{},\"wifi_irq_races_caught\":{},\"interfaces\":{}}}\n",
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
        legacy_interfaces_json(rows),
    )
}

fn legacy_http_response_head(
    out: &mut Vec<u8>,
    status: &str,
    content_type: &str,
    extra_hdrs: &str,
    body_len: usize,
    keep_alive: bool,
) {
    let conn_hdr = if keep_alive { "keep-alive" } else { "close" };
    let hdr = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nCache-Control: no-store\r\n{}Connection: {}\r\n\r\n",
        status, content_type, body_len, extra_hdrs, conn_hdr
    );
    out.reserve(hdr.len() + body_len);
    out.extend_from_slice(hdr.as_bytes());
}

fn legacy_chunked_frame(out: &mut Vec<u8>, data: &[u8]) {
    let prefix = format!("{:x}\r\n", data.len());
    out.reserve(prefix.len() + data.len() + 2);
    out.extend_from_slice(prefix.as_bytes());
    out.extend_from_slice(data);
    out.extend_from_slice(b"\r\n");
}

fn legacy_icmp_reply(l4: &[u8]) -> Vec<u8> {
    let mut reply = l4.to_vec();
    reply[0] = 0;
    reply[2] = 0;
    reply[3] = 0;
    let csum = inet_checksum(&reply);
    reply[2..4].copy_from_slice(&csum.to_be_bytes());
    reply
}

fn legacy_udp_frame(spec: UdpFrameSpec, data: &[u8]) -> Vec<u8> {
    let udp_len = 8 + data.len();
    let mut udp = [0u8; 1480];
    udp[0..2].copy_from_slice(&spec.src_port.to_be_bytes());
    udp[2..4].copy_from_slice(&spec.dst_port.to_be_bytes());
    udp[4..6].copy_from_slice(&(udp_len as u16).to_be_bytes());
    udp[8..udp_len].copy_from_slice(data);
    let csum = l4_checksum(spec.src_ip, spec.dst_ip, IP_PROTO_UDP, &udp[..udp_len]);
    udp[6..8].copy_from_slice(&if csum == 0 { 0xFFFF } else { csum }.to_be_bytes());

    let total_len = 20 + udp_len;
    let mut pkt = [0u8; 1500];
    pkt[0] = 0x45;
    pkt[2..4].copy_from_slice(&(total_len as u16).to_be_bytes());
    pkt[4..6].copy_from_slice(&spec.ip_id.to_be_bytes());
    pkt[6..8].copy_from_slice(&0x4000u16.to_be_bytes());
    pkt[8] = 64;
    pkt[9] = IP_PROTO_UDP;
    pkt[12..16].copy_from_slice(&spec.src_ip);
    pkt[16..20].copy_from_slice(&spec.dst_ip);
    let ip_csum = inet_checksum(&pkt[0..20]);
    pkt[10..12].copy_from_slice(&ip_csum.to_be_bytes());
    pkt[20..total_len].copy_from_slice(&udp[..udp_len]);

    let frame_len = 14 + total_len;
    let mut frame = vec![0u8; frame_len];
    frame[0..6].copy_from_slice(&spec.dst_mac);
    frame[6..12].copy_from_slice(&spec.src_mac);
    frame[12..14].copy_from_slice(&ETH_TYPE_IPV4.to_be_bytes());
    frame[14..frame_len].copy_from_slice(&pkt[..total_len]);
    frame
}

fn legacy_tls13_verify_msg(transcript_hash: &[u8]) -> Vec<u8> {
    let mut msg =
        Vec::with_capacity(64 + TLS13_SERVER_CERT_VERIFY_CTX.len() + 1 + transcript_hash.len());
    msg.resize(64, 0x20);
    msg.extend_from_slice(TLS13_SERVER_CERT_VERIFY_CTX);
    msg.push(0x00);
    msg.extend_from_slice(transcript_hash);
    msg
}

// ---- Simulated Dual-NIC Hardware (RTL8168 / E1000e + AX200 sharing MSI 0x43) ----

#[derive(Clone, Copy)]
enum WiredModel {
    Rtl8168,
    E1000e,
}

struct SimWiredNic {
    model: WiredModel,
    masked: Cell<bool>,
    status_reg: Cell<u32>,
    rx_desc_ready: Cell<bool>,
    inject_race_on_unmask: Cell<bool>,
}

impl SimWiredNic {
    fn new(model: WiredModel) -> Self {
        Self {
            model,
            masked: Cell::new(true),
            status_reg: Cell::new(0),
            rx_desc_ready: Cell::new(false),
            inject_race_on_unmask: Cell::new(false),
        }
    }
}

impl NicIrqOps for SimWiredNic {
    fn clear_hw_irq_status(&self) {
        self.status_reg.set(0);
    }

    fn mask_hw_rx_irq(&self) {
        self.masked.set(true);
    }

    fn unmask_hw_rx_irq_and_flush(&self) {
        self.masked.set(false);
        if self.inject_race_on_unmask.replace(false) {
            self.rx_desc_ready.set(true);
            match self.model {
                WiredModel::Rtl8168 => self.status_reg.set(RTL8168_INTR_ROK as u32),
                WiredModel::E1000e => self.status_reg.set(E1000_IMS_RXT0),
            }
        }
    }

    fn has_pending_rx_descriptor(&self) -> bool {
        self.rx_desc_ready.get()
    }

    fn mask_and_check_rx_irq_cause(&self) -> bool {
        self.masked.set(true);
        let raw = self.status_reg.replace(0);
        let hw_hit = match self.model {
            WiredModel::Rtl8168 => rtl8168_status_has_rx_irq(raw as u16),
            WiredModel::E1000e => e1000_status_has_rx_irq(raw),
        };
        hw_hit || self.has_pending_rx_descriptor()
    }
}

struct SimAx200Nic {
    masked: Cell<bool>,
    csr_int: Cell<u32>,
    fh_int: Cell<u32>,
    rx_desc_ready: Cell<bool>,
}

impl SimAx200Nic {
    fn new() -> Self {
        Self {
            masked: Cell::new(true),
            csr_int: Cell::new(0),
            fh_int: Cell::new(0),
            rx_desc_ready: Cell::new(false),
        }
    }

    fn disarm_shared(&self, gate: &mut Ax200IrqGate, vector_fired: bool) -> bool {
        let ax200_woke = if vector_fired && gate.is_armed() {
            ax200_status_has_rx_irq(self.csr_int.get(), self.fh_int.get())
                || self.has_pending_rx_descriptor()
        } else {
            false
        };
        gate.disarm_on_wake(self, ax200_woke)
    }
}

impl NicIrqOps for SimAx200Nic {
    fn clear_hw_irq_status(&self) {
        self.csr_int.set(0);
        self.fh_int.set(0);
    }

    fn mask_hw_rx_irq(&self) {
        self.masked.set(true);
    }

    fn unmask_hw_rx_irq_and_flush(&self) {
        self.masked.set(false);
    }

    fn has_pending_rx_descriptor(&self) -> bool {
        self.rx_desc_ready.get()
    }
}

fn msi_0x43() -> PciMsiInfo {
    PciMsiInfo {
        cap_offset: 0x50,
        is_64bit: true,
        per_vector_masking: true,
        vector: 0x43,
        dest_apic_id: 0,
    }
}

#[test]
fn dual_nic_shared_vector_msi_attribution_rtl8168_e1000e_and_ax200() {
    // Verify hardware RX status helpers ignore unplugged sentinels and non-RX status bits.
    assert!(rtl8168_status_has_rx_irq(RTL8168_INTR_ROK));
    assert!(rtl8168_status_has_rx_irq(RTL8168_INTR_RER));
    assert!(rtl8168_status_has_rx_irq(RTL8168_INTR_RDU));
    assert!(!rtl8168_status_has_rx_irq(0x0000));
    assert!(!rtl8168_status_has_rx_irq(0x0004)); // TOK (TX OK, not RX)
    assert!(!rtl8168_status_has_rx_irq(0x0020)); // LinkChg (not RX)
    assert!(!rtl8168_status_has_rx_irq(u16::MAX)); // unplugged PCI bus

    assert!(e1000_status_has_rx_irq(E1000_IMS_RXT0));
    assert!(e1000_status_has_rx_irq(E1000_IMS_RXDMT0));
    assert!(e1000_status_has_rx_irq(E1000_IMS_RXO));
    assert!(e1000_status_has_rx_irq(0x8000_0000 | E1000_IMS_RXT0));
    assert!(!e1000_status_has_rx_irq(0));
    assert!(!e1000_status_has_rx_irq(0x0001)); // TXDW
    assert!(!e1000_status_has_rx_irq(0x0004)); // LSC
    assert!(!e1000_status_has_rx_irq(u32::MAX)); // unplugged PCI bus

    for model in [WiredModel::Rtl8168, WiredModel::E1000e] {
        let eth_hw = SimWiredNic::new(model);
        let wifi_hw = SimAx200Nic::new();
        let mut eth_irq = NicIrqState::with_msi(msi_0x43());
        let mut wifi_irq = Ax200IrqGate::new();
        wifi_irq.on_firmware_ready(Some(msi_0x43()), &wifi_hw);

        // 1. 17 Wi-Fi-only RX wakes on shared MSI vector 0x43 while eth0 has only non-RX / idle bits.
        for i in 0..17u32 {
            assert_eq!(eth_irq.arm_for_idle(&eth_hw), ArmOutcome::ArmedForIdle);
            assert_eq!(wifi_irq.arm_for_idle(&wifi_hw), ArmOutcome::ArmedForIdle);

            // Inject non-RX noise on eth0 (TOK/LSC or 0 or unplugged sentinel) + real RX on wlan0.
            eth_hw.status_reg.set(match i % 3 {
                0 => 0,
                1 => 0x0004, // TOK / LSC
                _ => match model {
                    WiredModel::Rtl8168 => u16::MAX as u32,
                    WiredModel::E1000e => u32::MAX,
                },
            });
            wifi_hw.csr_int.set(if i & 1 == 0 {
                AX200_CSR_INT_BIT_FH_RX
            } else {
                AX200_CSR_INT_BIT_SW_RX
            });

            let eth_woke = eth_irq.disarm_on_shared_wake(&eth_hw, true);
            let wifi_woke = wifi_hw.disarm_shared(&mut wifi_irq, true);
            assert!(
                !eth_woke,
                "wlan0-only MSI must never attribute wake to eth0"
            );
            assert!(wifi_woke);
            assert!(eth_hw.masked.get() && wifi_hw.masked.get());
        }
        assert_eq!(interface_attributed_rx_irqs(eth_irq.stats()), 0);
        assert_eq!(interface_attributed_rx_irqs(wifi_irq.stats()), 17);

        // 2. 11 Wired-only RX wakes on shared vector 0x43 (including ring-descriptor fallback).
        for i in 0..11u32 {
            eth_hw.rx_desc_ready.set(false);
            assert_eq!(eth_irq.arm_for_idle(&eth_hw), ArmOutcome::ArmedForIdle);
            assert_eq!(wifi_irq.arm_for_idle(&wifi_hw), ArmOutcome::ArmedForIdle);

            if i == 10 {
                // Hardware auto-cleared status register, but completed RX descriptor is pending.
                eth_hw.status_reg.set(0);
                eth_hw.rx_desc_ready.set(true);
            } else {
                let bit = match (model, i % 3) {
                    (WiredModel::Rtl8168, 0) => RTL8168_INTR_ROK as u32,
                    (WiredModel::Rtl8168, 1) => RTL8168_INTR_RER as u32,
                    (WiredModel::Rtl8168, _) => RTL8168_INTR_RDU as u32,
                    (WiredModel::E1000e, 0) => E1000_IMS_RXT0,
                    (WiredModel::E1000e, 1) => E1000_IMS_RXDMT0,
                    (WiredModel::E1000e, _) => E1000_IMS_RXO,
                };
                eth_hw.status_reg.set(bit);
            }
            wifi_hw.csr_int.set(AX200_CSR_INT_BIT_HW_ERR); // non-RX bit on AX200

            let eth_woke = eth_irq.disarm_on_shared_wake(&eth_hw, true);
            let wifi_woke = wifi_hw.disarm_shared(&mut wifi_irq, true);
            assert!(eth_woke);
            assert!(
                !wifi_woke,
                "eth0-only MSI must never attribute wake to wlan0"
            );
        }
        eth_hw.rx_desc_ready.set(false);
        assert_eq!(interface_attributed_rx_irqs(eth_irq.stats()), 11);
        assert_eq!(interface_attributed_rx_irqs(wifi_irq.stats()), 17);

        // 3. Simultaneous RX on BOTH eth0 and wlan0 on one vector 0x43 fire.
        assert_eq!(eth_irq.arm_for_idle(&eth_hw), ArmOutcome::ArmedForIdle);
        assert_eq!(wifi_irq.arm_for_idle(&wifi_hw), ArmOutcome::ArmedForIdle);
        eth_hw.status_reg.set(match model {
            WiredModel::Rtl8168 => RTL8168_INTR_ROK as u32,
            WiredModel::E1000e => E1000_IMS_RXT0,
        });
        wifi_hw.csr_int.set(AX200_CSR_INT_BIT_FH_RX);
        assert!(eth_irq.disarm_on_shared_wake(&eth_hw, true));
        assert!(wifi_hw.disarm_shared(&mut wifi_irq, true));
        assert_eq!(interface_attributed_rx_irqs(eth_irq.stats()), 12);
        assert_eq!(interface_attributed_rx_irqs(wifi_irq.stats()), 18);

        // 4. Timer wakeup (vector_fired == false) must attribute neither interface.
        assert_eq!(eth_irq.arm_for_idle(&eth_hw), ArmOutcome::ArmedForIdle);
        assert_eq!(wifi_irq.arm_for_idle(&wifi_hw), ArmOutcome::ArmedForIdle);
        assert!(!eth_irq.disarm_on_shared_wake(&eth_hw, false));
        assert!(!wifi_hw.disarm_shared(&mut wifi_irq, false));
        assert_eq!(eth_irq.stats().wakes, 12);
        assert_eq!(wifi_irq.stats().wakes, 18);

        // 5. Post-unmask race caught on eth0 must NOT double-count as wake when vector_fired=true.
        eth_hw.inject_race_on_unmask.set(true);
        assert_eq!(eth_irq.arm_for_idle(&eth_hw), ArmOutcome::RxAlreadyPending);
        assert!(!eth_irq.is_armed());
        assert!(!eth_irq.disarm_on_shared_wake(&eth_hw, true));
        assert_eq!(eth_irq.stats().races_caught, 1);
        assert_eq!(eth_irq.stats().wakes, 12);

        // 6. Verify /api/net JSON attribution consistency across both interfaces.
        let mut summary = ApiNetIrqSummary::default();
        summary.record_interface(false, eth_irq.stats());
        summary.record_interface(true, wifi_irq.stats());
        assert_eq!(summary.rx_irqs, 30);
        assert_eq!(summary.wakes, 30);
        assert_eq!(summary.wifi_rx_irqs, 18);
        assert_eq!(summary.wifi_wakes, 18);
        assert_eq!(summary.races_caught, 1);
    }
}

#[test]
fn byte_exact_parity_across_all_http_json_packet_and_tls_wire_helpers() {
    // 1. IPv4 & MAC formatting parity.
    for ip in [
        [0, 0, 0, 0],
        [10, 0, 2, 15],
        [127, 0, 0, 1],
        [192, 168, 99, 100],
        [255, 255, 255, 255],
    ] {
        let mut s = String::new();
        write_ipv4(&mut s, ip).unwrap();
        assert_eq!(s, legacy_format_ip(ip));
        let mut b = [0u8; 15];
        let n = format_ipv4_buf(ip, &mut b);
        assert_eq!(&b[..n], legacy_format_ip(ip).as_bytes());
    }
    for mac in [
        [0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        [0x52, 0x54, 0x00, 0x12, 0x34, 0x56],
        [0x0a, 0xbc, 0xde, 0xf0, 0x01, 0xff],
    ] {
        let mut s = String::new();
        write_mac(&mut s, mac).unwrap();
        assert_eq!(s, legacy_format_mac(mac));
        let mut b = [0u8; 17];
        format_mac_buf(mac, &mut b);
        assert_eq!(&b, legacy_format_mac(mac).as_bytes());
    }

    // 2. JSON escape parity (including \r strip, control chars < 0x20 -> space, UTF-8).
    let escape_inputs = [
        "",
        "Realtek RTL8168",
        "quote\"slash\\nl\ncr\rtab\tctrl\x00\x07\x1fend",
        "multi-byte UTF-8: CranOS — π≈3.14 ✓",
        "\"\"\\\\\r\n\t\x01",
    ];
    for inp in escape_inputs {
        let mut opt = String::new();
        write_json_escaped(&mut opt, inp).unwrap();
        assert_eq!(opt, legacy_json_escape(inp), "mismatch for {inp:?}");
    }

    // 3. interfaces_json & api_net_json byte-exact parity.
    let eth_stats = cranos_runtime::net_irq::NicIrqStats {
        mode: IrqMode::Msi,
        vector: 0x43,
        arms: 140,
        wakes: 0,
        races_caught: 2,
    };
    let wifi_stats = cranos_runtime::net_irq::NicIrqStats {
        mode: IrqMode::Msi,
        vector: 0x43,
        arms: 140,
        wakes: 42,
        races_caught: 5,
    };
    let rows = [
        InterfaceJsonRow {
            id: 0,
            name: "eth0",
            kind: "ethernet",
            driver: "Realtek RTL8168",
            link_up: false,
            speed_mbps: 0,
            ip: [0, 0, 0, 0],
            mask: [0, 0, 0, 0],
            gw: [0, 0, 0, 0],
            dns: [0, 0, 0, 0],
            mac: [0x10, 0x20, 0x30, 0x40, 0x50, 0x60],
            tx_packets: 0,
            rx_packets: 0,
            irq: eth_stats,
        },
        InterfaceJsonRow {
            id: 1,
            name: "wlan0",
            kind: "wlan",
            driver: "Intel AX200 \"Wi-Fi 6\"",
            link_up: true,
            speed_mbps: 866,
            ip: [192, 168, 1, 77],
            mask: [255, 255, 255, 0],
            gw: [192, 168, 1, 1],
            dns: [1, 1, 1, 1],
            mac: [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0x01],
            tx_packets: 9876,
            rx_packets: 54321,
            irq: wifi_stats,
        },
    ];
    let mut summary = ApiNetIrqSummary::default();
    summary.record_interface(false, eth_stats);
    summary.record_interface(true, wifi_stats);

    let mut opt_ifaces = String::new();
    write_interfaces_json(&mut opt_ifaces, &rows).unwrap();
    assert_eq!(opt_ifaces, legacy_interfaces_json(&rows));
    assert!(opt_ifaces.contains("\"name\":\"eth0\""));
    assert!(opt_ifaces.contains("\"rx_irqs\":0,\"irq_arms\":140,\"irq_wakes\":0"));
    assert!(opt_ifaces.contains("\"rx_irqs\":42,\"irq_arms\":140,\"irq_wakes\":42"));

    let mut opt_api = String::new();
    write_api_net_json(&mut opt_api, &summary, &rows).unwrap();
    assert_eq!(opt_api, legacy_api_net_json(&summary, &rows));

    // 4. HTTP/1.1 response header & chunked SSE frame parity.
    for (status, ctype, extra, blen, ka) in [
        ("200 OK", "application/json", "", 1234, true),
        ("200 OK", "application/json", "", 0, false),
        (
            "401 Unauthorized",
            "application/json",
            "WWW-Authenticate: Bearer realm=\"CranOS\"\r\n",
            72,
            false,
        ),
    ] {
        let mut leg = Vec::new();
        let mut opt = Vec::new();
        legacy_http_response_head(&mut leg, status, ctype, extra, blen, ka);
        append_http_response_head(&mut opt, status, ctype, extra, blen, ka);
        assert_eq!(opt, leg);
    }
    for sz in [1usize, 15, 16, 255, 4096, 65536] {
        let payload = vec![b'x'; sz];
        let mut leg = Vec::new();
        let mut opt = Vec::new();
        legacy_chunked_frame(&mut leg, &payload);
        append_chunked_frame(&mut opt, &payload);
        assert_eq!(opt, leg);
    }

    // 5. Query param, URL decode, request line, Bearer auth, JSON object extract parity.
    let paths = [
        "/health",
        "/api/net?token=abc123&scope=core",
        "/fs/read?path=%2Fesp%2FEFI%2Fcranos%2FSLOTB.MET&offset=64&len=512",
        "/search?q=hello+world%21&bad=%2G&tail=%",
    ];
    for p in paths {
        for k in [
            "token", "scope", "path", "offset", "q", "bad", "tail", "missing",
        ] {
            assert_eq!(
                query_param_cow(p, k).as_deref(),
                legacy_query_param(p, k).as_deref(),
                "path={p} key={k}"
            );
        }
    }
    assert_eq!(
        parse_http_request_line("GET /api/net?a=1 HTTP/1.1\r\nHost: x\r\n"),
        ("GET", "/api/net?a=1", "/api/net")
    );
    let hdr =
        "GET /models HTTP/1.1\r\nHost: 10.0.2.15:8080\r\nAuthorization: Bearer secret-tok\r\n";
    assert_eq!(
        check_bearer_auth(hdr, "/models", "secret-tok"),
        legacy_check_bearer_auth(hdr, "/models", "secret-tok")
    );
    assert_eq!(
        check_bearer_auth(
            "GET /models HTTP/1.1\r\n",
            "/models?token=secret-tok",
            "secret-tok"
        ),
        legacy_check_bearer_auth(
            "GET /models HTTP/1.1\r\n",
            "/models?token=secret-tok",
            "secret-tok"
        )
    );
    assert!(!check_bearer_auth(hdr, "/models", "wrong"));

    let json_body =
        r#"{"name":"demo","nested":{"a":1,"s":"brace } inside \"str\"","inner":{"k":true}}}"#;
    assert_eq!(
        extract_json_object_field_ref(json_body, "nested"),
        legacy_extract_json_object_field(json_body, "nested").as_deref()
    );

    // 6. ICMP Echo Reply parity.
    let mut ping = vec![0u8; 64];
    ping[0] = 8;
    ping[1] = 0;
    ping[4..6].copy_from_slice(&0x1234u16.to_be_bytes());
    ping[6..8].copy_from_slice(&0x0007u16.to_be_bytes());
    for (i, b) in ping[8..].iter_mut().enumerate() {
        *b = i as u8;
    }
    let mut reply_buf = [0u8; MAX_ICMP_PAYLOAD];
    let rlen = build_icmp_echo_reply_into(&ping, &mut reply_buf).expect("valid ping");
    assert_eq!(&reply_buf[..rlen], legacy_icmp_reply(&ping).as_slice());

    // 7. Single-pass Ethernet + IPv4 + UDP frame parity across odd/even/max payload lengths.
    let spec = UdpFrameSpec {
        src_mac: [0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc],
        dst_mac: [0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54],
        src_ip: [192, 168, 1, 10],
        dst_ip: [192, 168, 1, 200],
        ip_id: 0x4242,
        src_port: 9950,
        dst_port: 9951,
    };
    let mut frame_buf = [0u8; MAX_ETH_FRAME];
    for len in [0usize, 1, 7, 18, 513, 1200, MAX_UDP_PAYLOAD] {
        let payload: Vec<u8> = (0..len)
            .map(|i| (i.wrapping_mul(37) ^ 0x5A) as u8)
            .collect();
        let n = build_udp_ipv4_eth_frame_into(spec, &payload, &mut frame_buf).expect("valid udp");
        assert_eq!(&frame_buf[..n], legacy_udp_frame(spec, &payload).as_slice());
    }

    // 8. TLS 1.3 RFC 8446 §4.4.3 CertificateVerify & record framing parity.
    for hlen in [32usize, 48] {
        let hash: Vec<u8> = (0..hlen).map(|i| (i as u8).wrapping_mul(11)).collect();
        let mut msg = [0u8; TLS13_VERIFY_MSG_MAX];
        let n = build_tls13_certificate_verify_msg(&hash, &mut msg).expect("valid hash");
        assert_eq!(&msg[..n], legacy_tls13_verify_msg(&hash).as_slice());
    }
    let mut rec_buf = [0u8; TLS_RECORD_HEADER_LEN + 256];
    for ctype in [
        TlsContentType::ChangeCipherSpec,
        TlsContentType::Alert,
        TlsContentType::Handshake,
        TlsContentType::ApplicationData,
    ] {
        let payload = b"tls-1.3-record-payload-check";
        let framed_len = frame_tls_record_into(ctype, payload, &mut rec_buf).expect("frame");
        let (hdr_dec, body_dec) = parse_tls_record(&rec_buf[..framed_len]).expect("parse");
        assert_eq!(hdr_dec.content_type, ctype);
        assert_eq!(hdr_dec.legacy_version, 0x0303);
        assert_eq!(hdr_dec.payload_len as usize, payload.len());
        assert_eq!(body_dec, payload);
    }
}

#[test]
fn zero_allocation_proof_over_10000_steady_state_cycles() {
    let eth_hw = SimWiredNic::new(WiredModel::Rtl8168);
    let wifi_hw = SimAx200Nic::new();
    let mut eth_irq = NicIrqState::with_msi(msi_0x43());
    let mut wifi_irq = Ax200IrqGate::new();
    wifi_irq.on_firmware_ready(Some(msi_0x43()), &wifi_hw);

    let rows = [
        InterfaceJsonRow {
            id: 0,
            name: "eth0",
            kind: "ethernet",
            driver: "Realtek RTL8168",
            link_up: true,
            speed_mbps: 1000,
            ip: [10, 0, 2, 15],
            mask: [255, 255, 255, 0],
            gw: [10, 0, 2, 2],
            dns: [10, 0, 2, 3],
            mac: [0x52, 0x54, 0x00, 0x12, 0x34, 0x56],
            tx_packets: 100,
            rx_packets: 200,
            irq: eth_irq.stats(),
        },
        InterfaceJsonRow {
            id: 1,
            name: "wlan0",
            kind: "wlan",
            driver: "Intel AX200",
            link_up: true,
            speed_mbps: 866,
            ip: [192, 168, 1, 50],
            mask: [255, 255, 255, 0],
            gw: [192, 168, 1, 1],
            dns: [1, 1, 1, 1],
            mac: [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0x01],
            tx_packets: 300,
            rx_packets: 400,
            irq: wifi_irq.stats(),
        },
    ];
    let mut summary = ApiNetIrqSummary::default();
    summary.record_interface(false, rows[0].irq);
    summary.record_interface(true, rows[1].irq);

    let mut json_buf = String::with_capacity(2048);
    let mut tx_buf = Vec::with_capacity(2048);
    let mut icmp_buf = [0u8; MAX_ICMP_PAYLOAD];
    let mut udp_frame = [0u8; MAX_ETH_FRAME];
    let mut tls_verify_buf = [0u8; TLS13_VERIFY_MSG_MAX];
    let mut tls_rec_buf = [0u8; TLS_RECORD_HEADER_LEN + 256];
    let mut ping = [0u8; 64];
    ping[0] = 8;
    let udp_payload = [0x42u8; 1200];
    let udp_spec = UdpFrameSpec {
        src_mac: [1, 2, 3, 4, 5, 6],
        dst_mac: [6, 5, 4, 3, 2, 1],
        src_ip: [10, 0, 2, 15],
        dst_ip: [10, 0, 2, 2],
        ip_id: 1,
        src_port: 9950,
        dst_port: 9951,
    };
    let hash32 = [0x5Au8; 32];
    let req_hdrs = "GET /api/net?token=steady-tok&scope=core HTTP/1.1\r\nHost: 10.0.2.15\r\n";
    let json_obj = r#"{"tool":"net","params":{"host":"10.0.2.2","count":4}}"#;
    let sse_tok = b"data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n";

    let (ok_count, allocs, bytes) = measure_allocs(|| {
        let mut count = 0usize;
        for i in 0..10_000usize {
            // 1. Dual-NIC MSI shared-vector arm + hardware-attributed disarm.
            let _ = eth_irq.arm_for_idle(&eth_hw);
            let _ = wifi_irq.arm_for_idle(&wifi_hw);
            if i & 1 == 0 {
                wifi_hw.csr_int.set(AX200_CSR_INT_BIT_FH_RX);
            } else {
                eth_hw.status_reg.set(RTL8168_INTR_ROK as u32);
            }
            let _ = eth_irq.disarm_on_shared_wake(&eth_hw, true);
            let _ = wifi_hw.disarm_shared(&mut wifi_irq, true);

            // 2. /api/net JSON streaming.
            json_buf.clear();
            write_api_net_json(&mut json_buf, &summary, &rows).unwrap();

            // 3. HTTP/1.1 response header + SSE chunked framing.
            tx_buf.clear();
            append_http_response_head(&mut tx_buf, "200 OK", "application/json", "", 128, true);
            append_chunked_frame(&mut tx_buf, sse_tok);

            // 4. Auth + unescaped query param + JSON object slice extraction.
            let (_, path, _) = parse_http_request_line(req_hdrs);
            assert!(check_bearer_auth(req_hdrs, path, "steady-tok"));
            assert_eq!(query_param_cow(path, "scope").as_deref(), Some("core"));
            assert!(extract_json_object_field_ref(json_obj, "params").is_some());

            // 5. ICMP Echo Reply + single-pass Ethernet/IPv4/UDP frame.
            assert_eq!(build_icmp_echo_reply_into(&ping, &mut icmp_buf), Some(64));
            assert_eq!(
                build_udp_ipv4_eth_frame_into(udp_spec, &udp_payload, &mut udp_frame),
                Some(14 + 20 + 8 + 1200)
            );

            // 6. TLS 1.3 CertificateVerify message + record frame/parse.
            assert_eq!(
                build_tls13_certificate_verify_msg(&hash32, &mut tls_verify_buf),
                Some(64 + 33 + 1 + 32)
            );
            let n =
                frame_tls_record_into(TlsContentType::ApplicationData, &hash32, &mut tls_rec_buf)
                    .unwrap();
            assert!(parse_tls_record(&tls_rec_buf[..n]).is_ok());
            count += 1;
        }
        count
    });

    assert_eq!(ok_count, 10_000);
    assert_eq!(eth_irq.stats().wakes, 5_000);
    assert_eq!(wifi_irq.stats().wakes, 5_000);
    assert_eq!(
        allocs, 0,
        "steady-state net+tls hot path allocated {allocs} times ({bytes}B)"
    );
    assert_eq!(bytes, 0);
}

#[test]
fn adversarial_malformed_http_query_packet_and_tls_record_probes_zero_panics() {
    // Explicit boundary TLS 1.3 record rejections.
    assert_eq!(parse_tls_record(&[]), Err(TlsRecordError::TruncatedHeader));
    assert_eq!(
        parse_tls_record(&[23, 3, 3, 0]),
        Err(TlsRecordError::TruncatedHeader)
    );
    assert_eq!(
        parse_tls_record(&[19, 3, 3, 0, 0]),
        Err(TlsRecordError::InvalidContentType)
    );
    assert_eq!(
        parse_tls_record(&[22, 3, 4, 0, 0]),
        Err(TlsRecordError::UnsupportedLegacyVersion)
    );
    let handshake_overflow = (TLS_MAX_PLAINTEXT_LEN + 1) as u16;
    assert_eq!(
        parse_tls_record(&[
            22,
            3,
            3,
            (handshake_overflow >> 8) as u8,
            handshake_overflow as u8
        ]),
        Err(TlsRecordError::RecordOverflow)
    );
    let app_overflow = (TLS13_MAX_CIPHERTEXT_LEN + 1) as u16;
    assert_eq!(
        parse_tls_record(&[23, 3, 3, (app_overflow >> 8) as u8, app_overflow as u8]),
        Err(TlsRecordError::RecordOverflow)
    );
    assert_eq!(
        parse_tls_record(&[23, 3, 3, 0, 10, 1, 2, 3]),
        Err(TlsRecordError::TruncatedPayload)
    );

    let mut verify_buf = [0u8; TLS13_VERIFY_MSG_MAX];
    assert_eq!(
        build_tls13_certificate_verify_msg(&[], &mut verify_buf),
        None
    );
    assert_eq!(
        build_tls13_certificate_verify_msg(&[0u8; 65], &mut verify_buf),
        None
    );

    let mut rec_small = [0u8; 4];
    assert_eq!(
        frame_tls_record_into(TlsContentType::Handshake, b"hi", &mut rec_small),
        Err(TlsRecordError::OutputTooSmall)
    );
    let big_payload = vec![0u8; TLS_MAX_PLAINTEXT_LEN + 1];
    assert_eq!(
        frame_tls_record_into(TlsContentType::Handshake, &big_payload, &mut rec_small),
        Err(TlsRecordError::RecordOverflow)
    );

    // Explicit ICMP & UDP bounds rejections.
    let mut icmp_out = [0u8; MAX_ICMP_PAYLOAD];
    assert_eq!(build_icmp_echo_reply_into(&[], &mut icmp_out), None);
    assert_eq!(
        build_icmp_echo_reply_into(&[8, 0, 0, 0, 0, 0, 0], &mut icmp_out),
        None
    );
    assert_eq!(
        build_icmp_echo_reply_into(&[0, 0, 0, 0, 0, 0, 0, 0], &mut icmp_out),
        None
    );
    assert_eq!(
        build_icmp_echo_reply_into(&[8, 1, 0, 0, 0, 0, 0, 0], &mut icmp_out),
        None
    );
    let icmp_oversized = vec![8u8; MAX_ICMP_PAYLOAD + 1];
    assert_eq!(
        build_icmp_echo_reply_into(&icmp_oversized, &mut icmp_out),
        None
    );

    let mut frame_out = [0u8; MAX_ETH_FRAME];
    let spec = UdpFrameSpec {
        src_mac: [0; 6],
        dst_mac: [0; 6],
        src_ip: [0; 4],
        dst_ip: [0; 4],
        ip_id: 0,
        src_port: 0,
        dst_port: 0,
    };
    let udp_oversized = vec![0u8; MAX_UDP_PAYLOAD + 1];
    assert_eq!(
        build_udp_ipv4_eth_frame_into(spec, &udp_oversized, &mut frame_out),
        None
    );
    assert_eq!(
        build_udp_ipv4_eth_frame_into(spec, b"hello", &mut frame_out[..20]),
        None
    );

    // 1,200 deterministic PRNG adversarial probes across every parser/validator (zero panics).
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut probe_count = 0usize;
    let mut esc_out = String::with_capacity(256);
    let mut raw = [0u8; 96];
    let mut ascii = String::with_capacity(96);

    for _ in 0..1_200 {
        let len = (next_u64() as usize) % raw.len();
        for b in &mut raw[..len] {
            *b = (next_u64() & 0xFF) as u8;
        }
        let _ = parse_tls_record(&raw[..len]);
        let _ = build_icmp_echo_reply_into(&raw[..len], &mut icmp_out);
        let _ = build_tls13_certificate_verify_msg(&raw[..len], &mut verify_buf);
        let _ = rtl8168_status_has_rx_irq((next_u64() & 0xFFFF) as u16);
        let _ = e1000_status_has_rx_irq((next_u64() & 0xFFFF_FFFF) as u32);
        let _ = ax200_status_has_rx_irq(
            (next_u64() & 0xFFFF_FFFF) as u32,
            (next_u64() & 0xFFFF_FFFF) as u32,
        );

        // Adversarial ASCII strings with quotes, braces, percent signs, control bytes, CR/LF.
        ascii.clear();
        const ALPHABET: &[u8] = b"a=b&token=%20%ZZ%FF+\\\"{}\r\n\t\x00\x01:? ";
        let slen = (next_u64() as usize) % 64;
        for _ in 0..slen {
            let ch = ALPHABET[(next_u64() as usize) % ALPHABET.len()] as char;
            ascii.push(ch);
        }
        esc_out.clear();
        let _ = write_json_escaped(&mut esc_out, &ascii);
        let _ = url_decode_cow(&ascii);
        let _ = parse_http_request_line(&ascii);
        let _ = check_bearer_auth(&ascii, &ascii, "secret");
        let _ = extract_json_object_field_ref(&ascii, "a");
        probe_count += 1;
    }
    assert_eq!(probe_count, 1_200);
}

#[test]
fn paired_abab_release_benchmarks() {
    let rows = [
        InterfaceJsonRow {
            id: 0,
            name: "eth0",
            kind: "ethernet",
            driver: "Realtek RTL8168",
            link_up: true,
            speed_mbps: 1000,
            ip: [10, 0, 2, 15],
            mask: [255, 255, 255, 0],
            gw: [10, 0, 2, 2],
            dns: [10, 0, 2, 3],
            mac: [0x52, 0x54, 0x00, 0x12, 0x34, 0x56],
            tx_packets: 12345,
            rx_packets: 67890,
            irq: cranos_runtime::net_irq::NicIrqStats {
                mode: IrqMode::Msi,
                vector: 0x43,
                arms: 400,
                wakes: 0,
                races_caught: 1,
            },
        },
        InterfaceJsonRow {
            id: 1,
            name: "wlan0",
            kind: "wlan",
            driver: "Intel AX200",
            link_up: true,
            speed_mbps: 866,
            ip: [192, 168, 1, 50],
            mask: [255, 255, 255, 0],
            gw: [192, 168, 1, 1],
            dns: [1, 1, 1, 1],
            mac: [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0x01],
            tx_packets: 54321,
            rx_packets: 98765,
            irq: cranos_runtime::net_irq::NicIrqStats {
                mode: IrqMode::Msi,
                vector: 0x43,
                arms: 400,
                wakes: 312,
                races_caught: 4,
            },
        },
    ];
    let mut summary = ApiNetIrqSummary::default();
    summary.record_interface(false, rows[0].irq);
    summary.record_interface(true, rows[1].irq);

    let sse_tok = b"data: {\"choices\":[{\"delta\":{\"content\":\"token\"}}]}\n\n";
    let mut ping = [0u8; 64];
    ping[0] = 8;
    let udp_payload = [0xABu8; 1200];
    let udp_spec = UdpFrameSpec {
        src_mac: [1, 2, 3, 4, 5, 6],
        dst_mac: [6, 5, 4, 3, 2, 1],
        src_ip: [10, 0, 2, 15],
        dst_ip: [10, 0, 2, 2],
        ip_id: 7,
        src_port: 9950,
        dst_port: 9951,
    };
    let hash48 = [0xCDu8; 48];
    let req_hdrs = "GET /api/net?token=bench-tok&scope=core HTTP/1.1\r\nHost: 10.0.2.15\r\n";

    // Bench 1: Dual-NIC /api/net JSON (5,000 iters, paired A1/B1/A2/B2).
    const NET_ITERS: usize = 5_000;
    let run_net_a = || {
        let t0 = Instant::now();
        let (acc, allocs, bytes) = measure_allocs(|| {
            let mut sum = 0usize;
            for _ in 0..NET_ITERS {
                let s = std::hint::black_box(legacy_api_net_json(&summary, &rows));
                sum += s.len();
            }
            sum
        });
        (t0.elapsed().as_micros(), acc, allocs, bytes)
    };
    let run_net_b = || {
        let mut buf = String::with_capacity(1024);
        let t0 = Instant::now();
        let (acc, allocs, bytes) = measure_allocs(|| {
            let mut sum = 0usize;
            for _ in 0..NET_ITERS {
                buf.clear();
                write_api_net_json(&mut buf, &summary, &rows).unwrap();
                sum += std::hint::black_box(buf.len());
            }
            sum
        });
        (t0.elapsed().as_micros(), acc, allocs, bytes)
    };
    let (na1, nsum_a1, nalloc_a, nbytes_a) = run_net_a();
    let (nb1, nsum_b1, nalloc_b, nbytes_b) = run_net_b();
    let (na2, _, _, _) = run_net_a();
    let (nb2, _, _, _) = run_net_b();
    assert_eq!(nsum_a1, nsum_b1);
    assert_eq!(nalloc_b, 0);

    // Bench 2: HTTP response head + 8 SSE chunks + Bearer auth (5,000 iters, A1/B1/A2/B2).
    const HTTP_ITERS: usize = 5_000;
    let run_http_a = || {
        let mut tx = Vec::with_capacity(2048);
        let t0 = Instant::now();
        let (acc, allocs, bytes) = measure_allocs(|| {
            let mut sum = 0usize;
            for _ in 0..HTTP_ITERS {
                tx.clear();
                assert!(legacy_check_bearer_auth(
                    req_hdrs,
                    "/api/net?token=bench-tok&scope=core",
                    "bench-tok"
                ));
                legacy_http_response_head(&mut tx, "200 OK", "application/json", "", 128, true);
                for _ in 0..8 {
                    legacy_chunked_frame(&mut tx, sse_tok);
                }
                sum += std::hint::black_box(tx.len());
            }
            sum
        });
        (t0.elapsed().as_micros(), acc, allocs, bytes)
    };
    let run_http_b = || {
        let mut tx = Vec::with_capacity(2048);
        let t0 = Instant::now();
        let (acc, allocs, bytes) = measure_allocs(|| {
            let mut sum = 0usize;
            for _ in 0..HTTP_ITERS {
                tx.clear();
                assert!(check_bearer_auth(
                    req_hdrs,
                    "/api/net?token=bench-tok&scope=core",
                    "bench-tok"
                ));
                append_http_response_head(&mut tx, "200 OK", "application/json", "", 128, true);
                for _ in 0..8 {
                    append_chunked_frame(&mut tx, sse_tok);
                }
                sum += std::hint::black_box(tx.len());
            }
            sum
        });
        (t0.elapsed().as_micros(), acc, allocs, bytes)
    };
    let (ha1, hsum_a, halloc_a, hbytes_a) = run_http_a();
    let (hb1, hsum_b, halloc_b, hbytes_b) = run_http_b();
    let (ha2, _, _, _) = run_http_a();
    let (hb2, _, _, _) = run_http_b();
    assert_eq!(hsum_a, hsum_b);
    assert_eq!(halloc_b, 0);

    // Bench 3: ICMP Echo Reply + Ethernet/IPv4/UDP 1200B frame + TLS 1.3 verify msg (5,000 iters).
    const PKT_ITERS: usize = 5_000;
    let run_pkt_a = || {
        let t0 = Instant::now();
        let (acc, allocs, bytes) = measure_allocs(|| {
            let mut sum = 0usize;
            for _ in 0..PKT_ITERS {
                let r = legacy_icmp_reply(&ping);
                let f = legacy_udp_frame(udp_spec, &udp_payload);
                let m = legacy_tls13_verify_msg(&hash48);
                sum += std::hint::black_box(r.len() + f.len() + m.len());
            }
            sum
        });
        (t0.elapsed().as_micros(), acc, allocs, bytes)
    };
    let run_pkt_b = || {
        let mut icmp_buf = [0u8; MAX_ICMP_PAYLOAD];
        let mut frame_buf = [0u8; MAX_ETH_FRAME];
        let mut msg_buf = [0u8; TLS13_VERIFY_MSG_MAX];
        let t0 = Instant::now();
        let (acc, allocs, bytes) = measure_allocs(|| {
            let mut sum = 0usize;
            for _ in 0..PKT_ITERS {
                let rl = build_icmp_echo_reply_into(&ping, &mut icmp_buf).unwrap();
                let fl =
                    build_udp_ipv4_eth_frame_into(udp_spec, &udp_payload, &mut frame_buf).unwrap();
                let ml = build_tls13_certificate_verify_msg(&hash48, &mut msg_buf).unwrap();
                sum += std::hint::black_box(rl + fl + ml);
            }
            sum
        });
        (t0.elapsed().as_micros(), acc, allocs, bytes)
    };
    let (pa1, psum_a, palloc_a, pbytes_a) = run_pkt_a();
    let (pb1, psum_b, palloc_b, pbytes_b) = run_pkt_b();
    let (pa2, _, _, _) = run_pkt_a();
    let (pb2, _, _, _) = run_pkt_b();
    assert_eq!(psum_a, psum_b);
    assert_eq!(palloc_b, 0);

    let mut report = String::new();
    let _ = writeln!(
        report,
        "ABAB api_net_json({NET_ITERS}): A=[{na1},{na2}]us ({nalloc_a} allocs/{nbytes_a}B) vs B=[{nb1},{nb2}]us ({nalloc_b} allocs/{nbytes_b}B) speedup={:.2}x",
        ((na1 + na2) as f64) / ((nb1 + nb2).max(1) as f64)
    );
    let _ = writeln!(
        report,
        "ABAB http_head+8x_sse+auth({HTTP_ITERS}): A=[{ha1},{ha2}]us ({halloc_a} allocs/{hbytes_a}B) vs B=[{hb1},{hb2}]us ({halloc_b} allocs/{hbytes_b}B) speedup={:.2}x",
        ((ha1 + ha2) as f64) / ((hb1 + hb2).max(1) as f64)
    );
    let _ = writeln!(
        report,
        "ABAB icmp+udp1200+tls13_verify({PKT_ITERS}): A=[{pa1},{pa2}]us ({palloc_a} allocs/{pbytes_a}B) vs B=[{pb1},{pb2}]us ({palloc_b} allocs/{pbytes_b}B) speedup={:.2}x",
        ((pa1 + pa2) as f64) / ((pb1 + pb2).max(1) as f64)
    );
    print!("{report}");
}
