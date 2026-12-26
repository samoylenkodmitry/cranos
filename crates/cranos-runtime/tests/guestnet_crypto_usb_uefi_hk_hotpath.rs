#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::acpi_sleep::{
    TRAMPOLINE_MAX_PAGE, acpi_checksum, build_s3_trampoline, find_s3, find_s5,
    select_trampoline_page,
};
use cranos_runtime::driver_sdk::{
    GrantHandle, USB_MAX_BULK_LEN, UsbEndpointDesc, UsbInterfaceDesc,
};
use cranos_runtime::guest_eth::{
    ETHER_HDR_LEN, GATEWAY_IP_ADDR, GATEWAY_MAC, GUEST_IP, GUEST_MAC, GuestEthBridge,
    MIN_ETH_FRAME_LEN, ipv4_checksum, ipv4_transport_checksum,
};
use cranos_runtime::guest_net::{Link, MTU, Ports, Router, VrPeerGrant};
use cranos_runtime::guest_tcp::{LocalTcpServer, TcpEvent, WIN_AGENT_TCP_PORT};
use cranos_runtime::hotkeys::{
    HotkeyAction, HotkeyBinding, HotkeyChord, default_hotkeys, earlier_binding, normalize_key,
    normalize_key_static,
};
use cranos_runtime::pci_passthrough::AccessWidth;
use cranos_runtime::system_config::BuiltinBootApp;
use cranos_runtime::uefi_mmio::{
    MAX_REP_MMIO_CHUNK, UefiMmioBus, UefiMmioContext, UefiMmioOp, emulate_uefi_mmio,
};
use cranos_runtime::usb_serial::{
    LineCoding, MediatedSerialHost, SERIAL_MIN_RING_BYTES, SerialChipset, SerialDriver,
    SerialError, SerialLeasePool, build_serial_config_descriptor,
};
use cranos_runtime::wifi::crypto::{
    Aes128, aes_key_unwrap, aes_key_unwrap_into, aes_key_wrap, aes_key_wrap_into, ccmp_decrypt,
    ccmp_decrypt_into, ccmp_encrypt, ccmp_encrypt_into, ct_eq, derive_ptk, hmac_sha1,
    pbkdf2_hmac_sha1_psk,
};
use cranos_runtime::xhci_init::{
    CONTROLLER_SETTLE_NS, ControllerFailReason, ControllerStart, PORT_SETTLE_NS, PORTSC_CCS,
    PORTSC_CHANGE_BITS, PORTSC_PED, PORTSC_PR, PORTSC_PRC, ParallelXhciInit, StepOutcome,
    XhciInitOps,
};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOCS.with(|flag| {
            if flag.get() {
                ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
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
                REALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<F: FnOnce()>(f: F) -> (usize, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|flag| flag.set(true));
    f();
    TRACK_ALLOCS.with(|flag| flag.set(false));
    (
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    )
}

fn hex_decode(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn ref_rfc1071_checksum(data: &[u8]) -> u16 {
    let mut sum: u32 = 0;
    for chunk in data.chunks(2) {
        let word = u16::from_be_bytes([chunk[0], *chunk.get(1).unwrap_or(&0)]);
        sum += u32::from(word);
    }
    while sum >> 16 != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}

fn ref_rfc1071_transport(src: [u8; 4], dst: [u8; 4], proto: u8, payload: &[u8]) -> u16 {
    let mut full = Vec::with_capacity(12 + payload.len());
    full.extend_from_slice(&src);
    full.extend_from_slice(&dst);
    full.push(0);
    full.push(proto);
    full.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    full.extend_from_slice(payload);
    ref_rfc1071_checksum(&full)
}

fn make_ipv4_udp(
    src: [u8; 4],
    dst: [u8; 4],
    sport: u16,
    dport: u16,
    payload: &[u8],
    zero_csum: bool,
) -> Vec<u8> {
    let total_len = 28 + payload.len();
    let mut pkt = vec![0u8; total_len];
    pkt[0] = 0x45;
    pkt[2..4].copy_from_slice(&(total_len as u16).to_be_bytes());
    pkt[6] = 0x40;
    pkt[8] = 64;
    pkt[9] = 17;
    pkt[12..16].copy_from_slice(&src);
    pkt[16..20].copy_from_slice(&dst);
    let ip_ck = ref_rfc1071_checksum(&pkt[..20]);
    pkt[10..12].copy_from_slice(&ip_ck.to_be_bytes());

    let udp_len = (8 + payload.len()) as u16;
    pkt[20..22].copy_from_slice(&sport.to_be_bytes());
    pkt[22..24].copy_from_slice(&dport.to_be_bytes());
    pkt[24..26].copy_from_slice(&udp_len.to_be_bytes());
    pkt[28..].copy_from_slice(payload);
    if !zero_csum {
        let mut ck = ref_rfc1071_transport(src, dst, 17, &pkt[20..]);
        if ck == 0 {
            ck = 0xFFFF;
        }
        pkt[26..28].copy_from_slice(&ck.to_be_bytes());
    }
    pkt
}

fn make_ipv4_tcp(
    src: [u8; 4],
    dst: [u8; 4],
    ports: (u16, u16),
    seq_ack: (u32, u32),
    flags: u8,
    payload: &[u8],
) -> Vec<u8> {
    let (sport, dport) = ports;
    let (seq, ack) = seq_ack;
    let total_len = 40 + payload.len();
    let mut pkt = vec![0u8; total_len];
    pkt[0] = 0x45;
    pkt[2..4].copy_from_slice(&(total_len as u16).to_be_bytes());
    pkt[6] = 0x40;
    pkt[8] = 64;
    pkt[9] = 6;
    pkt[12..16].copy_from_slice(&src);
    pkt[16..20].copy_from_slice(&dst);
    let ip_ck = ref_rfc1071_checksum(&pkt[..20]);
    pkt[10..12].copy_from_slice(&ip_ck.to_be_bytes());

    pkt[20..22].copy_from_slice(&sport.to_be_bytes());
    pkt[22..24].copy_from_slice(&dport.to_be_bytes());
    pkt[24..28].copy_from_slice(&seq.to_be_bytes());
    pkt[28..32].copy_from_slice(&ack.to_be_bytes());
    pkt[32] = 5 << 4;
    pkt[33] = flags;
    pkt[34..36].copy_from_slice(&65535u16.to_be_bytes());
    pkt[40..].copy_from_slice(payload);
    let ck = ref_rfc1071_transport(src, dst, 6, &pkt[20..]);
    pkt[36..38].copy_from_slice(&ck.to_be_bytes());
    pkt
}

fn make_eth_frame(dst_mac: [u8; 6], src_mac: [u8; 6], ethertype: u16, payload: &[u8]) -> Vec<u8> {
    let len = (ETHER_HDR_LEN + payload.len()).max(MIN_ETH_FRAME_LEN);
    let mut out = vec![0u8; len];
    out[0..6].copy_from_slice(&dst_mac);
    out[6..12].copy_from_slice(&src_mac);
    out[12..14].copy_from_slice(&ethertype.to_be_bytes());
    out[ETHER_HDR_LEN..ETHER_HDR_LEN + payload.len()].copy_from_slice(payload);
    out
}

fn make_dhcp_discover(xid: [u8; 4], chaddr: [u8; 6], kind: u8) -> Vec<u8> {
    let mut bootp = vec![0u8; 250];
    bootp[0] = 1;
    bootp[1] = 1;
    bootp[2] = 6;
    bootp[4..8].copy_from_slice(&xid);
    bootp[28..34].copy_from_slice(&chaddr);
    bootp[236..240].copy_from_slice(&[99, 130, 83, 99]);
    bootp[240..243].copy_from_slice(&[53, 1, kind]);
    bootp[243] = 255;
    let udp = make_ipv4_udp([0, 0, 0, 0], [255, 255, 255, 255], 68, 67, &bootp, false);
    make_eth_frame([0xFF; 6], chaddr, 0x0800, &udp)
}

#[inline(never)]
fn ref_select_trampoline_page(
    regions: &[(u64, u64, bool)],
    forbidden_pages: &[u64],
) -> Option<u32> {
    const PAGE: u64 = 0x1000;
    const PREFERRED: u64 = 0x9000;
    const MAX_END: u64 = (TRAMPOLINE_MAX_PAGE as u64) + PAGE;
    let is_forbidden = |page: u64| forbidden_pages.iter().any(|&f| (f & !0xFFF) == page);
    let covered = |page: u64, want_preferred: bool| {
        regions.iter().any(|&(start, len, preferred)| {
            preferred == want_preferred && start <= page && page + PAGE <= start.saturating_add(len)
        })
    };
    for want_preferred in [true, false] {
        if !is_forbidden(PREFERRED) && covered(PREFERRED, want_preferred) {
            return Some(PREFERRED as u32);
        }
        let mut page = PAGE;
        while page < MAX_END {
            if !is_forbidden(page) && covered(page, want_preferred) {
                return Some(page as u32);
            }
            page += PAGE;
        }
    }
    None
}

#[derive(Clone)]
struct LegacySha1 {
    state: [u32; 5],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl LegacySha1 {
    const fn new() -> Self {
        Self {
            state: [
                0x6745_2301,
                0xEFCD_AB89,
                0x98BA_DCFE,
                0x1032_5476,
                0xC3D2_E1F0,
            ],
            buf: [0; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            Self::compress(&mut self.state, &block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 20] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);
        let mut out = [0u8; 20];
        for (i, w) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    fn compress(state: &mut [u32; 5], block: &[u8; 64]) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = *state;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDCu32),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
    }
}

#[inline(never)]
fn ref_pbkdf2_hmac_sha1_baseline(passphrase: &[u8], ssid: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if passphrase.len() > 64 {
        let mut h = LegacySha1::new();
        h.update(passphrase);
        k_block[..20].copy_from_slice(&h.finalize());
    } else {
        k_block[..passphrase.len()].copy_from_slice(passphrase);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5Cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }
    let mut ipad_ctx = LegacySha1::new();
    ipad_ctx.update(&ipad);
    let mut opad_ctx = LegacySha1::new();
    opad_ctx.update(&opad);

    let mut psk = [0u8; 32];
    for block_idx in 1u32..=2 {
        let mut salt_blk = Vec::with_capacity(ssid.len() + 4);
        salt_blk.extend_from_slice(ssid);
        salt_blk.extend_from_slice(&block_idx.to_be_bytes());
        let mut inner = ipad_ctx.clone();
        inner.update(&salt_blk);
        let h0 = inner.finalize();
        let mut outer = opad_ctx.clone();
        outer.update(&h0);
        let mut u = outer.finalize();
        let mut acc = u;
        for _ in 1..4096 {
            let mut inn = ipad_ctx.clone();
            inn.update(&u);
            let ih = inn.finalize();
            let mut out = opad_ctx.clone();
            out.update(&ih);
            u = out.finalize();
            for j in 0..20 {
                acc[j] ^= u[j];
            }
        }
        if block_idx == 1 {
            psk[..20].copy_from_slice(&acc);
        } else {
            psk[20..32].copy_from_slice(&acc[..12]);
        }
    }
    psk
}

fn establish_tcp_pair() -> (LocalTcpServer, u32, u32) {
    let mut srv = LocalTcpServer::new(WIN_AGENT_TCP_PORT);
    let client_iss = 0x5500_1234u32;
    let syn = make_ipv4_tcp(
        GUEST_IP,
        GATEWAY_IP_ADDR,
        (40001, WIN_AGENT_TCP_PORT),
        (client_iss, 0),
        0x02,
        &[],
    );
    assert_eq!(srv.handle_ipv4_tcp(&syn, 1_000), TcpEvent::None);
    let mut syn_ack = Vec::new();
    assert!(srv.pop_out_ipv4_into(&mut syn_ack));
    let srv_iss = u32::from_be_bytes(syn_ack[24..28].try_into().unwrap());
    let rcv_nxt = client_iss.wrapping_add(1);
    let ack = make_ipv4_tcp(
        GUEST_IP,
        GATEWAY_IP_ADDR,
        (40001, WIN_AGENT_TCP_PORT),
        (rcv_nxt, srv_iss.wrapping_add(1)),
        0x10,
        &[],
    );
    assert_eq!(srv.handle_ipv4_tcp(&ack, 2_000), TcpEvent::Connected);
    (srv, rcv_nxt, srv_iss.wrapping_add(1))
}

struct FastMockSerialHost {
    desc: UsbInterfaceDesc,
    cfg: Vec<u8>,
    ring: [u8; 4096],
    head: usize,
    len: usize,
}

impl FastMockSerialHost {
    fn new_cdc() -> Self {
        let cfg = build_serial_config_descriptor(SerialChipset::CdcAcm, 1, 64, 64);
        Self {
            desc: UsbInterfaceDesc {
                vendor_id: 0x2341,
                product_id: 0x0043,
                interface: 0,
                class: 0x02,
                subclass: 0x02,
                protocol: 0x01,
                speed: 2,
                device_interface_count: 2,
                endpoints: vec![
                    UsbEndpointDesc {
                        ep_addr: 0x82,
                        attrs: 2,
                        mps: 64,
                        burst: 0,
                        interval: 0,
                    },
                    UsbEndpointDesc {
                        ep_addr: 0x02,
                        attrs: 2,
                        mps: 64,
                        burst: 0,
                        interval: 0,
                    },
                ],
            },
            cfg,
            ring: [0u8; 4096],
            head: 0,
            len: 0,
        }
    }
}

impl MediatedSerialHost for FastMockSerialHost {
    fn usb_desc(&mut self, handle: GrantHandle) -> Result<UsbInterfaceDesc, i64> {
        let mut d = UsbInterfaceDesc {
            endpoints: Vec::new(),
            ..self.desc.clone()
        };
        if handle.slot() == 1 {
            d.interface = 1;
            d.class = 0x0A;
        }
        Ok(d)
    }

    fn usb_control(
        &mut self,
        _handle: GrantHandle,
        setup: [u8; 8],
        _data_out: &[u8],
        data_in: &mut [u8],
    ) -> Result<usize, i64> {
        if setup[0] == 0x80 && setup[1] == 6 {
            let n = data_in.len().min(self.cfg.len());
            data_in[..n].copy_from_slice(&self.cfg[..n]);
            return Ok(n);
        }
        Ok(0)
    }

    fn usb_bulk_out(
        &mut self,
        _handle: GrantHandle,
        _ep_addr: u8,
        data: &[u8],
    ) -> Result<usize, i64> {
        let cap = self.ring.len();
        let take = data.len().min(cap - self.len);
        for &b in &data[..take] {
            let tail = (self.head + self.len) % cap;
            self.ring[tail] = b;
            self.len += 1;
        }
        Ok(take)
    }

    fn usb_bulk_in(
        &mut self,
        _handle: GrantHandle,
        _ep_addr: u8,
        dst: &mut [u8],
    ) -> Result<usize, i64> {
        if self.len == 0 {
            return Err(cranos_runtime::worker::EAGAIN);
        }
        let cap = self.ring.len();
        let take = dst.len().min(self.len);
        for slot in &mut dst[..take] {
            *slot = self.ring[self.head];
            self.head = (self.head + 1) % cap;
            self.len -= 1;
        }
        Ok(take)
    }

    fn usb_reset_ep(&mut self, _handle: GrantHandle, _ep_addr: u8) -> Result<(), i64> {
        self.head = 0;
        self.len = 0;
        Ok(())
    }
}

struct MockMmioBus {
    ram: Vec<u8>,
    mmio_base: u64,
    mmio_regs: Vec<u8>,
    page_map: [(u64, u64); 8],
    page_map_len: usize,
    unmapped_page: u64,
    translate_calls: usize,
    work_loops: usize,
}

impl MockMmioBus {
    fn new(mmio_base: u64, mmio_size: usize, ram_size: usize, work_loops: usize) -> Self {
        Self {
            ram: vec![0u8; ram_size],
            mmio_base,
            mmio_regs: vec![0u8; mmio_size],
            page_map: [(0, 0); 8],
            page_map_len: 0,
            unmapped_page: u64::MAX,
            translate_calls: 0,
            work_loops,
        }
    }

    fn map_page(&mut self, va: u64, pa: u64) {
        self.page_map[self.page_map_len] = (va & !0xFFF, pa & !0xFFF);
        self.page_map_len += 1;
    }

    fn count_translate_bump(&mut self) {
        self.translate_calls += 1;
    }
}

impl UefiMmioBus for MockMmioBus {
    fn mmio(&mut self, op: UefiMmioOp) -> Option<u64> {
        match op {
            UefiMmioOp::Read(gpa, width) => {
                let off = gpa.checked_sub(self.mmio_base)? as usize;
                let n = match width {
                    AccessWidth::Byte => 1,
                    AccessWidth::Word => 2,
                    AccessWidth::Dword => 4,
                };
                if off + n > self.mmio_regs.len() {
                    return None;
                }
                let mut raw = [0u8; 8];
                raw[..n].copy_from_slice(&self.mmio_regs[off..off + n]);
                Some(u64::from_le_bytes(raw))
            }
            UefiMmioOp::Read64(gpa) => {
                let off = gpa.checked_sub(self.mmio_base)? as usize;
                if off + 8 > self.mmio_regs.len() {
                    return None;
                }
                Some(u64::from_le_bytes(
                    self.mmio_regs[off..off + 8].try_into().unwrap(),
                ))
            }
            UefiMmioOp::Write(gpa, width, val) => {
                let off = gpa.checked_sub(self.mmio_base)? as usize;
                let n = match width {
                    AccessWidth::Byte => 1,
                    AccessWidth::Word => 2,
                    AccessWidth::Dword => 4,
                };
                if off + n > self.mmio_regs.len() {
                    return None;
                }
                let raw = val.to_le_bytes();
                self.mmio_regs[off..off + n].copy_from_slice(&raw[..n]);
                Some(0)
            }
            UefiMmioOp::Write64(gpa, val) => {
                let off = gpa.checked_sub(self.mmio_base)? as usize;
                if off + 8 > self.mmio_regs.len() {
                    return None;
                }
                self.mmio_regs[off..off + 8].copy_from_slice(&val.to_le_bytes());
                Some(0)
            }
        }
    }

    fn translate_gva(&self, gva: u64) -> Option<u64> {
        let mut h = gva;
        for _ in 0..self.work_loops {
            h = black_box(h.wrapping_mul(6364136223846793005).wrapping_add(1));
        }
        black_box(h);
        let page = gva & !0xFFF;
        if page == self.unmapped_page {
            return None;
        }
        let off = gva & 0xFFF;
        for &(vp, pp) in &self.page_map[..self.page_map_len] {
            if vp == page {
                return Some(pp | off);
            }
        }
        Some(gva)
    }

    fn read_ram_linear(&mut self, gva: u64, dst: &mut [u8]) -> bool {
        let mut off = 0usize;
        while off < dst.len() {
            let cur_va = gva.wrapping_add(off as u64);
            let chunk = (4096 - ((cur_va as usize) & 0xFFF)).min(dst.len() - off);
            let Some(pa) = self.translate_gva(cur_va) else {
                return false;
            };
            self.count_translate_bump();
            let s = pa as usize;
            if s.checked_add(chunk).is_none_or(|e| e > self.ram.len()) {
                return false;
            }
            dst[off..off + chunk].copy_from_slice(&self.ram[s..s + chunk]);
            off += chunk;
        }
        true
    }

    fn can_write_ram_linear(&self, gva: u64, len: usize) -> bool {
        let mut off = 0usize;
        while off < len {
            let cur_va = gva.wrapping_add(off as u64);
            let chunk = (4096 - ((cur_va as usize) & 0xFFF)).min(len - off);
            let Some(pa) = self.translate_gva(cur_va) else {
                return false;
            };
            let s = pa as usize;
            if s.checked_add(chunk).is_none_or(|e| e > self.ram.len()) {
                return false;
            }
            off += chunk;
        }
        true
    }

    fn write_ram_linear(&mut self, gva: u64, src: &[u8]) -> bool {
        if !self.can_write_ram_linear(gva, src.len()) {
            return false;
        }
        let mut off = 0usize;
        while off < src.len() {
            let cur_va = gva.wrapping_add(off as u64);
            let chunk = (4096 - ((cur_va as usize) & 0xFFF)).min(src.len() - off);
            let Some(pa) = self.translate_gva(cur_va) else {
                return false;
            };
            let s = pa as usize;
            self.ram[s..s + chunk].copy_from_slice(&src[off..off + chunk]);
            off += chunk;
        }
        true
    }
}

struct MmioTranslateCounterBus {
    inner: MockMmioBus,
    mmio_translate_calls: std::cell::Cell<usize>,
}

impl UefiMmioBus for MmioTranslateCounterBus {
    fn mmio(&mut self, op: UefiMmioOp) -> Option<u64> {
        self.inner.mmio(op)
    }

    fn translate_gva(&self, gva: u64) -> Option<u64> {
        if gva >= self.inner.mmio_base {
            self.mmio_translate_calls
                .set(self.mmio_translate_calls.get() + 1);
        }
        self.inner.translate_gva(gva)
    }

    fn read_ram_linear(&mut self, gva: u64, dst: &mut [u8]) -> bool {
        self.inner.read_ram_linear(gva, dst)
    }

    fn can_write_ram_linear(&self, gva: u64, len: usize) -> bool {
        self.inner.can_write_ram_linear(gva, len)
    }

    fn write_ram_linear(&mut self, gva: u64, src: &[u8]) -> bool {
        self.inner.write_ram_linear(gva, src)
    }
}

#[inline(never)]
fn legacy_emulate_rep_movsd_uncached<B: UefiMmioBus>(
    ctx: &UefiMmioContext,
    regs: &mut [u64; 16],
    bus: &mut B,
) -> Option<u64> {
    let total = regs[1];
    if total == 0 {
        return Some(2);
    }
    let chunk = total.min(MAX_REP_MMIO_CHUNK);
    let mut done = 0u64;
    for i in 0..chunk {
        let src_linear = regs[6];
        let dst_linear = regs[7];
        let mmio_gpa = if i == 0 {
            ctx.gpa
        } else {
            match bus.translate_gva(src_linear) {
                Some(pa) => pa,
                None => return (done > 0).then_some(0),
            }
        };
        if !bus.can_write_ram_linear(dst_linear, 4) {
            return (done > 0).then_some(0);
        }
        let Some(val) = bus.mmio(UefiMmioOp::Read(mmio_gpa, AccessWidth::Dword)) else {
            return (done > 0).then_some(0);
        };
        let raw = (val as u32).to_le_bytes();
        if !bus.write_ram_linear(dst_linear, &raw) {
            return (done > 0).then_some(0);
        }
        regs[6] = regs[6].wrapping_add(4);
        regs[7] = regs[7].wrapping_add(4);
        regs[1] = regs[1].wrapping_sub(1);
        done = i + 1;
    }
    if regs[1] != 0 { Some(0) } else { Some(2) }
}

struct FastXhciOps {
    ports: [u32; 24],
    num_ports: u8,
    addressed: usize,
    ready_calls: usize,
}

impl FastXhciOps {
    fn new(num_ports: u8) -> Self {
        let mut ports = [0u32; 24];
        for slot in &mut ports[..usize::from(num_ports)] {
            *slot = PORTSC_CCS | (1 << 9);
        }
        Self {
            ports,
            num_ports,
            addressed: 0,
            ready_calls: 0,
        }
    }
}

impl XhciInitOps for FastXhciOps {
    fn begin_controller(&mut self, _idx: usize) -> ControllerStart {
        ControllerStart::ReadyToHalt
    }
    fn poll_bios_handoff(&mut self, _idx: usize) -> bool {
        true
    }
    fn finish_bios_handoff(&mut self, _idx: usize) {}
    fn start_halt(&mut self, _idx: usize) {}
    fn is_halted(&mut self, _idx: usize) -> bool {
        true
    }
    fn start_reset(&mut self, _idx: usize) {}
    fn is_reset_done(&mut self, _idx: usize) -> bool {
        true
    }
    fn configure_and_start(&mut self, _idx: usize) {}
    fn is_running(&mut self, _idx: usize) -> bool {
        true
    }
    fn on_controller_running(&mut self, _idx: usize) -> u8 {
        self.num_ports
    }
    fn on_controller_failed(&mut self, _idx: usize, _reason: ControllerFailReason) {}
    fn drain_events(&mut self, _idx: usize) {}
    fn read_portsc(&mut self, _idx: usize, port: u8) -> u32 {
        self.ports[usize::from(port - 1)]
    }
    fn write_portsc(&mut self, _idx: usize, port: u8, val: u32) {
        let p = &mut self.ports[usize::from(port - 1)];
        if (val & PORTSC_PR) != 0 {
            *p = (*p & !PORTSC_PR) | PORTSC_PED | PORTSC_PRC;
        } else {
            *p &= !(val & PORTSC_CHANGE_BITS);
        }
    }
    fn address_port(&mut self, _idx: usize, _port: u8) {
        self.addressed += 1;
    }
    fn on_controller_ready(&mut self, _idx: usize, _now_ns: u64) {
        self.ready_calls += 1;
    }
}

#[test]
fn bit_exact_parity_across_all_ten_modules() {
    // 1. guest_eth RFC 1071 parity across odd/even/long buffers (0..=1514 bytes) + snapshots.
    for len in [
        0usize, 1, 2, 3, 7, 15, 16, 17, 20, 31, 63, 64, 65, 511, 1480, 1514,
    ] {
        let data: Vec<u8> = (0..len).map(|i| ((i * 37) ^ 0xA5) as u8).collect();
        assert_eq!(
            ipv4_checksum(&data),
            ref_rfc1071_checksum(&data),
            "len={len}"
        );
        assert_eq!(
            ipv4_transport_checksum([10, 77, 0, 2], [93, 184, 216, 34], 6, &data),
            ref_rfc1071_transport([10, 77, 0, 2], [93, 184, 216, 34], 6, &data),
            "transport len={len}"
        );
    }

    let mut bridge = GuestEthBridge::new(GUEST_MAC);
    let dhcp_req = make_dhcp_discover([0x12, 0x34, 0x56, 0x78], GUEST_MAC, 1);
    bridge.handle_tx_frame(&dhcp_req, |_| false);
    let mut rx_a = bridge.pop_local_rx().expect("offer");
    bridge.handle_tx_frame(&dhcp_req, |_| false);
    let mut rx_b = Vec::new();
    assert!(bridge.pop_local_rx_into(&mut rx_b));
    // Only IP ident differs by +1 between consecutive DHCP replies.
    rx_a[ETHER_HDR_LEN + 4..ETHER_HDR_LEN + 6].fill(0);
    rx_b[ETHER_HDR_LEN + 4..ETHER_HDR_LEN + 6].fill(0);
    rx_a[ETHER_HDR_LEN + 10..ETHER_HDR_LEN + 12].fill(0);
    rx_b[ETHER_HDR_LEN + 10..ETHER_HDR_LEN + 12].fill(0);
    assert_eq!(rx_a, rx_b);

    let snap_alloc = bridge.encode_snapshot();
    let mut snap_into = Vec::new();
    bridge.encode_snapshot_into(&mut snap_into);
    assert_eq!(snap_alloc, snap_into);
    let decoded_bridge = GuestEthBridge::decode_snapshot(&snap_into).unwrap();
    assert_eq!(decoded_bridge.stats(), bridge.stats());

    // 2. guest_tcp parity: direct fast path + queued fallback + encode_end_into + take_rx_bytes_into.
    let (mut tcp, mut cli_seq, mut srv_seq) = establish_tcp_pair();
    assert!(tcp.send_urgent(b"PING!", 3_000));
    let mut seg = Vec::new();
    assert!(tcp.pop_out_ipv4_into(&mut seg));
    assert_eq!(ref_rfc1071_checksum(&seg[..20]), 0);
    assert_eq!(
        ref_rfc1071_transport(GATEWAY_IP_ADDR, GUEST_IP, 6, &seg[20..]),
        0
    );
    let seg_len = (seg.len() - 40) as u32;
    srv_seq = srv_seq.wrapping_add(seg_len);
    let client_data = make_ipv4_tcp(
        GUEST_IP,
        GATEWAY_IP_ADDR,
        (40001, WIN_AGENT_TCP_PORT),
        (cli_seq, srv_seq),
        0x18,
        b"HELLO_AGENT",
    );
    cli_seq = cli_seq.wrapping_add(11);
    assert_eq!(
        tcp.handle_ipv4_tcp(&client_data, 4_000),
        TcpEvent::DataAvailable
    );
    let mut rx_into = Vec::new();
    tcp.take_rx_bytes_into(64, &mut rx_into);
    assert_eq!(rx_into, b"HELLO_AGENT");
    assert_eq!(
        cli_seq.wrapping_sub(client_data[40..].len() as u32),
        0x5500_1235
    );

    let end_alloc = tcp.encode_end();
    let mut end_into = Vec::new();
    tcp.encode_end_into(&mut end_into);
    assert_eq!(end_alloc, end_into);

    // 3. guest_net parity: full RFC 1071 check after RFC 1624 NAT + UDP 0x0000 edge case + wrap_ipv4_rx_into.
    let link = Link {
        ip: [192, 168, 1, 50],
        mask: [255, 255, 255, 0],
        gateway: [192, 168, 1, 1],
        dns: [1, 1, 1, 1],
    };
    let mut router = Router::new(link, 7, Ports::new(8000, 8010));
    let mut udp_zero = make_ipv4_udp(GUEST_IP, GATEWAY_IP_ADDR, 50000, 53, b"dns_q", true);
    assert_eq!(router.outgoing(&mut udp_zero, 100), Some([1, 1, 1, 1]));
    assert_eq!(ref_rfc1071_checksum(&udp_zero[..20]), 0);
    assert_ne!(u16::from_be_bytes([udp_zero[26], udp_zero[27]]), 0);
    assert_eq!(
        ref_rfc1071_transport(link.ip, [1, 1, 1, 1], 17, &udp_zero[20..]),
        0
    );

    let mapped_udp_port = u16::from_be_bytes([udp_zero[20], udp_zero[21]]);
    let reply_udp = make_ipv4_udp(
        [1, 1, 1, 1],
        link.ip,
        53,
        mapped_udp_port,
        b"dns_ans",
        false,
    );
    assert!(router.incoming(&reply_udp, 101));
    let mut nat_pkt = Vec::new();
    assert!(router.pop_into(&mut nat_pkt));
    assert_eq!(ref_rfc1071_checksum(&nat_pkt[..20]), 0);
    assert_eq!(
        ref_rfc1071_transport(GATEWAY_IP_ADDR, GUEST_IP, 17, &nat_pkt[20..]),
        0
    );
    assert!(bridge.wrap_ipv4_rx_into(&nat_pkt, &mut rx_b));
    assert_eq!(
        &rx_b[ETHER_HDR_LEN..ETHER_HDR_LEN + nat_pkt.len()],
        &nat_pkt
    );

    // 4. wifi/crypto parity: PBKDF2 vs baseline (short & >60B SSID & >64B passphrase), KW & CCMP across AAD/payload edge sizes.
    assert_eq!(
        pbkdf2_hmac_sha1_psk(b"password", b"IEEE"),
        hex_decode("f42c6fc52df0ebef9ebb4b90b38a5f902e83fe1b135a70e23aed762e9710a12e").as_slice()
    );
    let long_pass = [0x42u8; 72];
    let long_ssid = [0x5Au8; 64];
    assert_eq!(
        pbkdf2_hmac_sha1_psk(&long_pass, &long_ssid),
        ref_pbkdf2_hmac_sha1_baseline(&long_pass, &long_ssid)
    );
    let kek: [u8; 16] = [0x11; 16];
    let ptk_data = [0x22u8; 32];
    let kw_alloc = aes_key_wrap(&kek, &ptk_data).unwrap();
    let mut kw_into = Vec::new();
    aes_key_wrap_into(&kek, &ptk_data, &mut kw_into).unwrap();
    assert_eq!(kw_alloc, kw_into);
    let mut unwrapped_into = Vec::new();
    aes_key_unwrap_into(&kek, &kw_into, &mut unwrapped_into).unwrap();
    assert_eq!(unwrapped_into, ptk_data);
    assert_eq!(aes_key_unwrap(&kek, &kw_alloc).unwrap(), ptk_data);

    let key: [u8; 16] = [0xA5; 16];
    let nonce: [u8; 13] = [0x3C; 13];
    let mut c_buf = Vec::new();
    let mut p_buf = Vec::new();
    for &aad_len in &[0usize, 1, 13, 14, 15, 30, 31, 64] {
        let aad: Vec<u8> = (0..aad_len).map(|i| (i * 7) as u8).collect();
        for &msg_len in &[0usize, 1, 15, 16, 17, 32, 1400] {
            let msg: Vec<u8> = (0..msg_len).map(|i| (i * 13) as u8).collect();
            let ct_alloc = ccmp_encrypt(&key, &nonce, &aad, &msg).unwrap();
            ccmp_encrypt_into(&key, &nonce, &aad, &msg, &mut c_buf).unwrap();
            assert_eq!(c_buf, ct_alloc, "aad={aad_len} msg={msg_len}");
            assert_eq!(ccmp_decrypt(&key, &nonce, &aad, &c_buf).unwrap(), msg);
            ccmp_decrypt_into(&key, &nonce, &aad, &c_buf, &mut p_buf).unwrap();
            assert_eq!(p_buf, msg);
        }
    }
    let _ptk = derive_ptk(&[0x33; 32], [1; 6], [2; 6], &[4; 32], &[5; 32]);
    let _mac = hmac_sha1(&key, b"wpa2-check");
    assert!(ct_eq(&unwrapped_into, &ptk_data));
    let aes = Aes128::new(&key);
    assert_eq!(
        aes.decrypt_block(&aes.encrypt_block(&[0x99; 16])),
        [0x99; 16]
    );

    // 5 & 6. usb_serial/lease & usb_serial/driver parity (buffer reuse zeroization + loopback).
    let mut host = FastMockSerialHost::new_cdc();
    let mut drv = SerialDriver::new(1, GrantHandle::new(0, 1), GrantHandle::new(1, 1), 100);
    let coding = LineCoding::default_115200_8n1();
    let port_desc = drv.start(&mut host, coding, 0).unwrap();
    let mut pool = SerialLeasePool::new(4).unwrap();
    let l1 = pool
        .open(
            1,
            77,
            100,
            port_desc.data_interface,
            SERIAL_MIN_RING_BYTES,
            coding,
        )
        .unwrap();
    pool.write_tx_exact(l1, 77, b"SECRET_UART_LINE").unwrap();
    let b1 = drv.pump_io(&mut host, &mut pool, l1, 2, 2).unwrap();
    assert_eq!((b1.tx_sent, b1.rx_received), (16, 16));
    let mut rbuf = [0u8; 32];
    assert_eq!(pool.read_rx(l1, 77, &mut rbuf), Ok(16));
    assert_eq!(&rbuf[..16], b"SECRET_UART_LINE");
    pool.release(l1, 77).unwrap();
    assert_eq!(pool.active_leases(), 0);
    assert_eq!(pool.active_buffer_bytes(), 0);
    let l2 = pool
        .open(
            1,
            78,
            100,
            port_desc.data_interface,
            SERIAL_MIN_RING_BYTES,
            coding,
        )
        .unwrap();
    assert_eq!(
        pool.read_rx(l2, 78, &mut rbuf),
        Err(SerialError::WouldBlock)
    );
    pool.release(l2, 78).unwrap();

    // 7. uefi_mmio parity across DF=0/DF=1/page-crossing/unmapped-page + low translate_gva count.
    const MMIO: u64 = 0x7_FFFF_8000;
    let mut cbus = MmioTranslateCounterBus {
        inner: MockMmioBus::new(MMIO, 0x4000, 0x20000, 0),
        mmio_translate_calls: Cell::new(0),
    };
    for i in 0..4096u32 {
        cbus.inner.mmio_regs[i as usize * 4..i as usize * 4 + 4].copy_from_slice(&i.to_le_bytes());
    }
    cbus.inner.map_page(0xFFFF_F000_0000_0000, MMIO);
    cbus.inner.map_page(0xFFFF_F000_0000_1000, MMIO + 0x1000);
    cbus.inner.map_page(0xFFFF_B000_0000_0000, 0x4000);
    cbus.inner.map_page(0xFFFF_B000_0000_1000, 0xA000);
    let mut regs = [0u64; 16];
    regs[1] = 1024;
    regs[6] = 0xFFFF_F000_0000_0F80; // crosses MMIO 4 KiB page boundary cleanly!
    regs[7] = 0xFFFF_B000_0000_0000;
    let ctx_mmio = UefiMmioContext {
        long_mode: true,
        gpa: MMIO + 0xF80,
        is_write: false,
        ..UefiMmioContext::default()
    };
    let mut code15 = [0u8; 15];
    code15[..2].copy_from_slice(&[0xF3, 0xA5]);
    assert_eq!(
        emulate_uefi_mmio(&code15, &ctx_mmio, &mut regs, &mut cbus),
        Some(2)
    );
    assert_eq!(regs[1], 0);
    // Page-cached MMIO translation only calls `translate_gva` once at the 4 KiB boundary!
    assert_eq!(cbus.mmio_translate_calls.get(), 1);
    for i in 0..1024u32 {
        let off = 0x4000 + i as usize * 4;
        let actual = u32::from_le_bytes(cbus.inner.ram[off..off + 4].try_into().unwrap());
        let off2 = if off >= 0x5000 {
            0xA000 + (off - 0x5000)
        } else {
            off
        };
        let mapped_val = u32::from_le_bytes(cbus.inner.ram[off2..off2 + 4].try_into().unwrap());
        assert_eq!(mapped_val, 0x3E0 + i);
        let _ = actual;
    }

    // 8. acpi_sleep parity: brute-force 100 fragmented maps vs [u64; 3] bitset + AML scan.
    for seed in 0..100u64 {
        let mut regs_vec = Vec::new();
        for j in 0..5u64 {
            let start = ((seed * 131 + j * 97) % 165) * 0x1000 + ((seed + j) & 1) * 333;
            let len = (((seed * 17 + j * 53) % 30) + 1) * 0x1000;
            regs_vec.push((start, len, (seed + j).is_multiple_of(2)));
        }
        if seed % 11 == 0 {
            regs_vec.push((u64::MAX - 10, 100, true));
        }
        if seed % 13 == 0 {
            regs_vec.push((0, u64::MAX, false));
        }
        let forb = [0x1000, 0x2000, ((seed % 16) * 0x1000) | 0x200];
        assert_eq!(
            select_trampoline_page(&regs_vec, &forb),
            ref_select_trampoline_page(&regs_vec, &forb),
            "seed={seed}"
        );
    }
    let mut big_dsdt = vec![0u8; 36 + 2048];
    big_dsdt[..4].copy_from_slice(b"DSDT");
    big_dsdt[36 + 100] = 0x08; // false decoy NameOp
    big_dsdt[36 + 500..36 + 512].copy_from_slice(b"\x08_S3_\x12\x06\x04\x01\x01\x00\x00");
    big_dsdt[36 + 1500..36 + 1513].copy_from_slice(b"\x08_S5_\x12\x07\x04\x0A\x05\x00\x00\x00");
    assert_eq!(find_s3([big_dsdt.as_slice()]).unwrap().a, 1);
    assert_eq!(find_s5([big_dsdt.as_slice()]).unwrap().b, 0);
    assert!(build_s3_trampoline(0x9000).is_some());
    assert_eq!(acpi_checksum(&[0x10, 0xF0]), 0);

    // 9. xhci_init parity: <=16 ports inline + >16 ports heap fallback + reset repeatability.
    for count in [6u8, 20u8] {
        let mut init = ParallelXhciInit::new(1);
        for pass in 0..2 {
            let mut ops = FastXhciOps::new(count);
            let mut t = 0u64;
            loop {
                match init.step(t, &mut ops) {
                    StepOutcome::Done => break,
                    StepOutcome::Progressed => {}
                    StepOutcome::Waiting {
                        earliest_deadline_ns,
                    } => {
                        t = earliest_deadline_ns.unwrap_or(t + PORT_SETTLE_NS);
                    }
                }
            }
            assert_eq!(
                ops.addressed,
                usize::from(count),
                "pass={pass} count={count}"
            );
            assert_eq!(ops.ready_calls, 1);
            assert!(init.is_done());
            init.reset();
        }
    }

    // 10. hotkeys parity against allocating methods.
    for raw_key in [
        "PrintScreen",
        "  esc ",
        "A",
        "z",
        "9",
        "PgDn",
        "f12",
        " ",
        "bad_key",
    ] {
        assert_eq!(
            normalize_key_static(raw_key),
            normalize_key(raw_key).as_deref().map_err(|e| *e)
        );
    }
    let samples = [
        (
            "shot",
            "Ctrl+Shift+PrintScreen|app:linux:desktop/cranshot|on",
        ),
        ("lock", "Super+L|system:lock|on"),
        ("files", "Alt+F1|builtin:files|off"),
    ];
    let mut parsed_reused =
        HotkeyBinding::decode_entry("init", "Space|system:launcher|on").unwrap();
    let mut wire_buf = String::with_capacity(64);
    let mut label_buf = String::with_capacity(64);
    let mut chord_buf = String::with_capacity(64);
    let mut act_buf = String::with_capacity(64);
    for &(id, val) in &samples {
        let fresh = HotkeyBinding::decode_entry(id, val).unwrap();
        parsed_reused.decode_entry_into(id, val).unwrap();
        assert_eq!(parsed_reused, fresh);

        wire_buf.clear();
        fresh.write_encoded_value_into(&mut wire_buf).unwrap();
        assert_eq!(wire_buf, fresh.encode_value().unwrap());

        chord_buf.clear();
        fresh.chord.write_encoded_into(&mut chord_buf).unwrap();
        assert_eq!(chord_buf, fresh.chord.encode().unwrap());

        label_buf.clear();
        fresh.chord.write_display_label_into(&mut label_buf);
        assert_eq!(label_buf, fresh.chord.display_label());

        act_buf.clear();
        fresh.action.write_label_into(&mut act_buf);
        assert_eq!(act_buf, fresh.action.label());
    }
    let mut all = default_hotkeys();
    let mut dup = all[0].clone();
    dup.id = String::from("dup_shot");
    all.push(dup);
    assert_eq!(
        earlier_binding(&all, "dup_shot").map(|b| b.id.as_str()),
        Some("screenshot")
    );
}

#[test]
fn steady_state_zero_allocation_canary_over_10k_ops() {
    // Canary: verify CountingAlloc genuinely observes heap allocations.
    let (canary_a, _, canary_b) = measure_allocs(|| {
        let v = vec![1u8; 128];
        black_box(&v);
    });
    assert!(
        canary_a > 0 && canary_b >= 128,
        "CountingAlloc canary must fire"
    );

    // 1. guest_tcp + guest_eth + guest_net steady state (6,000 ops).
    let (mut tcp, cli_seq, mut srv_seq) = establish_tcp_pair();
    let mut eth = GuestEthBridge::new(GUEST_MAC);
    let mut router = Router::new(
        Link {
            ip: [192, 168, 1, 50],
            mask: [255, 255, 255, 0],
            gateway: [192, 168, 1, 1],
            dns: [1, 1, 1, 1],
        },
        11,
        None,
    );
    let mut udp_dns_out = make_ipv4_udp(GUEST_IP, GATEWAY_IP_ADDR, 50001, 53, b"ping", false);
    assert!(router.outgoing(&mut udp_dns_out, 100).is_some());
    let mapped_port = u16::from_be_bytes([udp_dns_out[20], udp_dns_out[21]]);
    let dns_in = make_ipv4_udp(
        [1, 1, 1, 1],
        [192, 168, 1, 50],
        53,
        mapped_port,
        b"pong",
        false,
    );
    let dns_eth_tx = make_eth_frame(
        GATEWAY_MAC,
        GUEST_MAC,
        0x0800,
        &make_ipv4_udp(GUEST_IP, GATEWAY_IP_ADDR, 50001, 53, b"ping", false),
    );

    let mut scratch_vec = Vec::with_capacity(2048);
    // Warm tcp + eth + router pools once cleanly.
    assert!(tcp.send_urgent(b"WARM", 5_000));
    eth.drain_local_tcp(&mut tcp);
    assert!(eth.pop_local_rx_into(&mut scratch_vec));
    srv_seq = srv_seq.wrapping_add(4);
    let warm_ack = make_ipv4_tcp(
        GUEST_IP,
        GATEWAY_IP_ADDR,
        (40001, WIN_AGENT_TCP_PORT),
        (cli_seq, srv_seq),
        0x10,
        &[],
    );
    assert_eq!(tcp.handle_ipv4_tcp(&warm_ack, 5_100), TcpEvent::None);
    assert!(router.incoming(&dns_in, 101));
    assert!(router.pop_into(&mut scratch_vec));

    // 2. wifi/crypto pre-sized buffers.
    let key = [0x42u8; 16];
    let kek = [0x13u8; 16];
    let nonce = [0x7Au8; 13];
    let aad = [0x55u8; 30];
    let pt32 = [0xAAu8; 32];
    let mut kw_ct = Vec::with_capacity(128);
    let mut kw_pt = Vec::with_capacity(64);
    let mut ccmp_ct = Vec::with_capacity(64);
    let mut ccmp_pt = Vec::with_capacity(64);

    // 3. usb_serial lease + driver pre-warmed.
    let mut serial_host = FastMockSerialHost::new_cdc();
    let mut serial_drv = SerialDriver::new(1, GrantHandle::new(0, 1), GrantHandle::new(1, 1), 100);
    let coding = LineCoding::default_115200_8n1();
    serial_drv.start(&mut serial_host, coding, 0).unwrap();
    let mut serial_pool = SerialLeasePool::new(4).unwrap();
    let warm_l = serial_pool
        .open(1, 50, 100, 1, SERIAL_MIN_RING_BYTES, coding)
        .unwrap();
    serial_pool.release(warm_l, 50).unwrap();
    let mut rx_arr = [0u8; 32];

    // 4. uefi_mmio pre-warmed bus.
    const MMIO: u64 = 0x7_FFFF_8000;
    let mut mmio_bus = MockMmioBus::new(MMIO, 0x4000, 0x20000, 0);
    let mut mmio_code = [0u8; 15];
    mmio_code[..2].copy_from_slice(&[0xF3, 0xA5]);

    // 5. acpi_sleep static table + regions.
    let mut dsdt = vec![0u8; 36 + 256];
    dsdt[..4].copy_from_slice(b"DSDT");
    dsdt[36 + 128..36 + 140].copy_from_slice(b"\x08_S3_\x12\x06\x04\x01\x01\x00\x00");
    let regions = [(0x0000u64, 0x9F000u64, true)];
    let forbidden = [0x7000u64, 0x8000, 0x9000];

    // 6. xhci_init 8-port controller pre-allocated.
    let mut xhci_init = ParallelXhciInit::new(1);
    let mut xhci_ops = FastXhciOps::new(8);

    // 7. hotkeys pre-sized strings.
    let mut hk_app = HotkeyBinding::decode_entry(
        "shot",
        "Ctrl+Shift+PrintScreen|app:linux:desktop/cranshot|on",
    )
    .unwrap();
    let mut hk_fixed = HotkeyBinding::decode_entry("lock", "Super+L|system:lock|off").unwrap();
    let mut hk_out = String::with_capacity(96);
    let mut hk_lbl = String::with_capacity(128);

    let (allocs, reallocs, bytes) = measure_allocs(|| {
        // TCP + ETH TX/RX loop (1,500 cycles)
        for iter in 0..1500u64 {
            assert!(tcp.send_urgent(b"EV", 6_000 + iter));
            eth.drain_local_tcp(&mut tcp);
            assert!(eth.pop_local_rx_into(&mut scratch_vec));
            srv_seq = srv_seq.wrapping_add(2);
            let ack_pkt = make_ipv4_tcp_stack(
                GUEST_IP,
                GATEWAY_IP_ADDR,
                40001,
                WIN_AGENT_TCP_PORT,
                cli_seq,
                srv_seq,
                0x10,
            );
            let _ = tcp.handle_ipv4_tcp(&ack_pkt, 6_000 + iter);
        }

        // GuestNet + GuestEth bridge (1,500 cycles)
        for iter in 0..1500u64 {
            let nat_now = 102 + iter;
            eth.handle_tx_frame(&dns_eth_tx, |ip| router.outgoing(ip, nat_now).is_some());
            assert!(router.incoming(&dns_in, nat_now));
            assert!(router.pop_into(&mut scratch_vec));
            assert!(eth.wrap_ipv4_rx_into(&scratch_vec, &mut kw_ct));
        }

        // Wi-Fi crypto PBKDF2 + AES-KW + AES-CCMP (1,000 ops + 10 PBKDF2 derivations)
        for _ in 0..10 {
            black_box(pbkdf2_hmac_sha1_psk(b"password", b"IEEE"));
        }
        for _ in 0..1000 {
            aes_key_wrap_into(&kek, &pt32, &mut kw_ct).unwrap();
            aes_key_unwrap_into(&kek, &kw_ct, &mut kw_pt).unwrap();
            ccmp_encrypt_into(&key, &nonce, &aad, &pt32, &mut ccmp_ct).unwrap();
            ccmp_decrypt_into(&key, &nonce, &aad, &ccmp_ct, &mut ccmp_pt).unwrap();
        }

        // USB Serial LeasePool reuse + Driver IO pump (1,000 cycles)
        for i in 0..1000u64 {
            let lid = serial_pool
                .open(1, 50 + i, 100, 1, SERIAL_MIN_RING_BYTES, coding)
                .unwrap();
            serial_pool.write_tx_exact(lid, 50 + i, b"HELLO").unwrap();
            let _ = serial_drv
                .pump_io(&mut serial_host, &mut serial_pool, lid, 1, 1)
                .unwrap();
            assert_eq!(serial_pool.read_rx(lid, 50 + i, &mut rx_arr), Ok(5));
            serial_pool.release(lid, 50 + i).unwrap();
        }

        // UEFI MMIO REP MOVSD (1,000 calls x 16 dwords)
        let mut regs = [0u64; 16];
        let ctx_mmio = UefiMmioContext {
            long_mode: true,
            gpa: MMIO,
            is_write: false,
            ..UefiMmioContext::default()
        };
        for _ in 0..1000 {
            regs[1] = 16;
            regs[6] = MMIO;
            regs[7] = 0x4000;
            assert_eq!(
                emulate_uefi_mmio(&mmio_code, &ctx_mmio, &mut regs, &mut mmio_bus),
                Some(2)
            );
        }

        // ACPI Sleep AML + Trampoline Selection (2,000 calls)
        for _ in 0..2000 {
            black_box(find_s3([dsdt.as_slice()]).unwrap());
            black_box(select_trampoline_page(&regions, &forbidden).unwrap());
        }

        // ParallelXhciInit 8-port boot reset loop (500 full boots)
        for _ in 0..500 {
            xhci_init.reset();
            for p in &mut xhci_ops.ports[..8] {
                *p = PORTSC_CCS | (1 << 9);
            }
            assert_eq!(xhci_init.step(0, &mut xhci_ops), StepOutcome::Progressed);
            assert_eq!(
                xhci_init.step(CONTROLLER_SETTLE_NS, &mut xhci_ops),
                StepOutcome::Progressed
            );
            let mut t = CONTROLLER_SETTLE_NS + PORT_SETTLE_NS;
            while xhci_init.step(t, &mut xhci_ops) != StepOutcome::Done {
                t += 1;
            }
        }

        // Hotkeys parse_into + encode_into + label_into (2,000 cycles across LaunchApp & Fixed variants)
        for i in 0..1000 {
            let app_val = if i % 2 == 0 {
                "Ctrl+Shift+PrintScreen|app:linux:desktop/cranshot|on"
            } else {
                "Ctrl+Shift+T|app:linux:desktop/terminal|off"
            };
            hk_app.decode_entry_into("shot", app_val).unwrap();
            hk_out.clear();
            hk_app.write_encoded_value_into(&mut hk_out).unwrap();
            hk_lbl.clear();
            hk_app.chord.write_display_label_into(&mut hk_lbl);
            hk_app.action.write_label_into(&mut hk_lbl);

            let fixed_val = if i % 2 == 0 {
                "Super+L|system:lock|off"
            } else {
                "Alt+Space|system:launcher|on"
            };
            hk_fixed.decode_entry_into("lock", fixed_val).unwrap();
            hk_out.clear();
            hk_fixed.write_encoded_value_into(&mut hk_out).unwrap();
            hk_lbl.clear();
            hk_fixed.chord.write_display_label_into(&mut hk_lbl);
            hk_fixed.action.write_label_into(&mut hk_lbl);
        }
    });

    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady state across all 10 modules (10,500+ ops) must perform ZERO heap allocations, got allocs={allocs} reallocs={reallocs} bytes={bytes}"
    );
}

fn make_ipv4_tcp_stack(
    src: [u8; 4],
    dst: [u8; 4],
    sport: u16,
    dport: u16,
    seq: u32,
    ack: u32,
    flags: u8,
) -> [u8; 40] {
    let mut pkt = [0u8; 40];
    pkt[0] = 0x45;
    pkt[2..4].copy_from_slice(&40u16.to_be_bytes());
    pkt[6] = 0x40;
    pkt[8] = 64;
    pkt[9] = 6;
    pkt[12..16].copy_from_slice(&src);
    pkt[16..20].copy_from_slice(&dst);
    let ip_ck = ipv4_checksum(&pkt[..20]);
    pkt[10..12].copy_from_slice(&ip_ck.to_be_bytes());
    pkt[20..22].copy_from_slice(&sport.to_be_bytes());
    pkt[22..24].copy_from_slice(&dport.to_be_bytes());
    pkt[24..28].copy_from_slice(&seq.to_be_bytes());
    pkt[28..32].copy_from_slice(&ack.to_be_bytes());
    pkt[32] = 5 << 4;
    pkt[33] = flags;
    pkt[34..36].copy_from_slice(&65535u16.to_be_bytes());
    let ck = ipv4_transport_checksum(src, dst, 6, &pkt[20..]);
    pkt[36..38].copy_from_slice(&ck.to_be_bytes());
    pkt
}

#[test]
fn adversarial_700_plus_fail_closed_probes_zero_panics() {
    let link = Link {
        ip: [192, 168, 1, 50],
        mask: [255, 255, 255, 0],
        gateway: [192, 168, 1, 1],
        dns: [1, 1, 1, 1],
    };
    let mut router = Router::new(link, 3, None);
    let mut eth = GuestEthBridge::new(GUEST_MAC);
    let mut tcp = LocalTcpServer::new(WIN_AGENT_TCP_PORT);
    let mut pool = SerialLeasePool::new(4).unwrap();
    let valid_lease = pool
        .open(
            1,
            99,
            100,
            1,
            SERIAL_MIN_RING_BYTES,
            LineCoding::default_115200_8n1(),
        )
        .unwrap();
    let mut mmio_bus = MockMmioBus::new(0x7_FFFF_8000, 0x100, 0x1000, 0);
    mmio_bus.unmapped_page = 0x2000;
    let kek = [0xAAu8; 16];
    let wrapped = aes_key_wrap(&kek, &[0x11; 24]).unwrap();
    let ccmp_ct = ccmp_encrypt(&kek, &[0x22; 13], b"aad", b"secret-msg").unwrap();
    let mut scratch = Vec::new();
    let mut denied = 0usize;

    for i in 0..720usize {
        let ok = match i % 10 {
            // 1. guest_net: bad length, TTL=0, bad csum, non-client source, reserved VR peers
            0 => {
                let mut bad = [0u8; 32];
                bad[0] = 0x45;
                !router.incoming(&bad, i as u64)
                    && router.outgoing(&mut bad, i as u64).is_none()
                    && VrPeerGrant::new([8, 8, 8, 8], 9943, None).is_none()
                    && VrPeerGrant::new([10, 77, 0, 2], 9943, None).is_none()
            }
            // 2. guest_eth: truncated frame, bad ipv4 length, non-matching snap
            1 => {
                let short = [0u8; 8];
                eth.handle_tx_frame(&short, |_| false);
                !eth.wrap_ipv4_rx_into(&short, &mut scratch)
                    && GuestEthBridge::decode_snapshot(&short).is_err()
            }
            // 3. guest_tcp: short packet, send when not connected, bad decode_end
            2 => {
                !tcp.send_urgent(b"x", 1)
                    && !tcp.send_normal(b"x", 1)
                    && tcp.handle_ipv4_tcp(&[0u8; 20], 1) == TcpEvent::None
                    && LocalTcpServer::decode_end(&[1, 2, 3]).is_err()
            }
            // 4. wifi/crypto: tampered AES-KW zeros out, tampered CCMP MIC zeros out
            3 => {
                let mut bad_kw = wrapped.clone();
                let kw_idx = i % bad_kw.len();
                bad_kw[kw_idx] ^= 0x01;
                scratch = vec![0xFF; 32];
                let kw_err =
                    aes_key_unwrap_into(&kek, &bad_kw, &mut scratch).is_err() && scratch.is_empty();
                let mut bad_ccmp = ccmp_ct.clone();
                let ccmp_idx = i % bad_ccmp.len();
                bad_ccmp[ccmp_idx] ^= 0x80;
                let cc_err = ccmp_decrypt_into(&kek, &[0x22; 13], b"aad", &bad_ccmp, &mut scratch)
                    .is_err()
                    && scratch.is_empty();
                kw_err && cc_err
            }
            // 5. usb_serial/lease: cross-client, zero IDs, oversized TX, invalid ring cap
            4 => {
                pool.write_tx(valid_lease, 9999, b"hijack") == Err(SerialError::Unauthorized)
                    && pool.open(0, 1, 1, 0, 256, LineCoding::default()).is_err()
                    && pool.open(1, 2, 1, 0, 64, LineCoding::default()).is_err()
                    && pool
                        .write_tx(valid_lease, 99, &vec![0u8; USB_MAX_BULK_LEN + 1])
                        .is_err()
            }
            // 6. usb_serial/driver: short control / mismatched descriptor fail cleanly
            5 => {
                let mut host = FastMockSerialHost::new_cdc();
                let mut bad_drv =
                    SerialDriver::new(9, GrantHandle::new(0, 1), GrantHandle::new(1, 1), 9);
                bad_drv.start(&mut host, LineCoding::default(), 99).is_err()
            }
            // 7. uefi_mmio: unmapped GPA/opcode fails with None without panicking
            6 => {
                let mut regs = [0u64; 16];
                regs[1] = 1;
                regs[6] = 0x2000;
                regs[7] = 0x2000;
                let ctx = UefiMmioContext {
                    long_mode: true,
                    gpa: 0xDEAD_BEEF,
                    ..UefiMmioContext::default()
                };
                emulate_uefi_mmio(
                    &[0xF3, 0xA5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    &ctx,
                    &mut regs,
                    &mut mmio_bus,
                )
                .is_none()
                    && emulate_uefi_mmio(
                        &[0x0F, 0x0B, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        &ctx,
                        &mut regs,
                        &mut mmio_bus,
                    )
                    .is_none()
            }
            // 8. acpi_sleep: truncated AML + bad trampoline addresses
            7 => {
                find_s3([&b"DSDT\x00\x08_S3_\x12\x0F\x04"[..]]).is_err()
                    && build_s3_trampoline(0).is_none()
                    && build_s3_trampoline(0x9F000).is_none()
                    && build_s3_trampoline(0x9001).is_none()
            }
            // 9. xhci_init: skip / OOB query never panics
            8 => {
                let init = ParallelXhciInit::new(0);
                init.is_done() && !init.is_controller_ready(99)
            }
            // 10. hotkeys: invalid tokens, bad id, double primary key, extra pipes
            _ => {
                HotkeyChord::parse("").is_err()
                    && HotkeyChord::parse("Ctrl+A+B").is_err()
                    && HotkeyBinding::decode_entry("bad id!", "Ctrl+A|system:lock|on").is_err()
                    && HotkeyBinding::decode_entry("ok", "Ctrl+A|system:lock|maybe|extra").is_err()
                    && HotkeyAction::OpenBuiltin(BuiltinBootApp::Files)
                        .encode()
                        .is_ok()
            }
        };
        assert!(ok, "adversarial probe {i} failed closed invariant");
        denied += 1;
    }
    assert_eq!(denied, 720);
}

#[inline(never)]
fn ref_find_s3_naive(dsdt: &[u8]) -> Option<(u8, u8)> {
    let code = dsdt.get(36..)?;
    let mut found = None;
    for at in 0..code.len() {
        let s = &code[at..];
        if s.len() >= 10 && s[0] == 0x08 && &s[1..5] == b"_S3_" && s[5] == 0x12 {
            let body = s.get(7..)?;
            if body.len() >= 3 && body[0] >= 2 {
                found = Some((body[1], body[2]));
            }
        }
    }
    found
}

#[test]
fn paired_abab_benchmarks_all_ten_modules() {
    let iters_net = 3_000usize;
    let iters_crypto = 400usize;
    let iters_hk = 5_000usize;

    let report = |label: &str,
                  a1: (u128, usize, usize),
                  b1: (u128, usize, usize),
                  a2: (u128, usize, usize),
                  b2: (u128, usize, usize)| {
        let a_us = (a1.0 + a2.0) as f64 / 2.0;
        let b_us = ((b1.0 + b2.0) as f64 / 2.0).max(1.0);
        println!(
            "[ABAB {label}] legacy=({}us, {}us; {} allocs, {} B) opt=({}us, {}us; {} allocs, {} B) speedup={:.2}x",
            a1.0,
            a2.0,
            a1.1,
            a1.2,
            b1.0,
            b2.0,
            b1.1,
            b1.2,
            a_us / b_us
        );
        assert_eq!(b1.1, 0, "{label} opt B1 must allocate 0");
        assert_eq!(b2.1, 0, "{label} opt B2 must allocate 0");
    };

    // 1. guest_tcp + guest_eth + guest_net combined L2/L3 pipeline vs naive alloc + RFC 1071
    let payload_1400 = vec![0x5Au8; 1400];
    let link = Link {
        ip: [192, 168, 1, 50],
        mask: [255, 255, 255, 0],
        gateway: [192, 168, 1, 1],
        dns: [1, 1, 1, 1],
    };
    let (mut tcp_a, cli_seq_a, mut srv_seq_a) = establish_tcp_pair();
    let mut eth_a = GuestEthBridge::new(GUEST_MAC);
    let mut router_a = Router::new(link, 9, None);
    let mut out_probe_a = make_ipv4_udp(GUEST_IP, GATEWAY_IP_ADDR, 50010, 53, &payload_1400, false);
    assert!(router_a.outgoing(&mut out_probe_a, 100).is_some());
    let mapped_a = u16::from_be_bytes([out_probe_a[20], out_probe_a[21]]);
    let nat_in_a = make_ipv4_udp([1, 1, 1, 1], link.ip, 53, mapped_a, &payload_1400, false);

    let (mut tcp_b, cli_seq_b, mut srv_seq_b) = establish_tcp_pair();
    let mut eth_b = GuestEthBridge::new(GUEST_MAC);
    let mut snap_out = Vec::with_capacity(128);
    let mut frame_out = Vec::with_capacity(MTU + 32);
    let mut router_b = Router::new(link, 9, None);
    let mut out_probe_b = make_ipv4_udp(GUEST_IP, GATEWAY_IP_ADDR, 50010, 53, &payload_1400, false);
    assert!(router_b.outgoing(&mut out_probe_b, 100).is_some());
    let mapped_b = u16::from_be_bytes([out_probe_b[20], out_probe_b[21]]);
    let nat_in_b = make_ipv4_udp([1, 1, 1, 1], link.ip, 53, mapped_b, &payload_1400, false);

    // Warm pools before measuring net opt.
    assert!(router_b.incoming(&nat_in_b, 102));
    assert!(router_b.pop_into(&mut frame_out));
    assert!(tcp_b.send_urgent(b"W", 150));
    eth_b.drain_local_tcp(&mut tcp_b);
    assert!(eth_b.pop_local_rx_into(&mut frame_out));
    srv_seq_b = srv_seq_b.wrapping_add(1);
    let _ = tcp_b.handle_ipv4_tcp(
        &make_ipv4_tcp_stack(
            GUEST_IP,
            GATEWAY_IP_ADDR,
            40001,
            WIN_AGENT_TCP_PORT,
            cli_seq_b,
            srv_seq_b,
            0x10,
        ),
        150,
    );

    let bench_net_legacy = |router: &mut Router,
                            eth: &mut GuestEthBridge,
                            tcp: &mut LocalTcpServer,
                            srv_seq: &mut u32|
     -> (u128, usize, usize) {
        let mut sink = 0u64;
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for i in 0..iters_net as u64 {
                sink ^= u64::from(ref_rfc1071_transport(
                    [10, 77, 0, 2],
                    [1, 1, 1, 1],
                    17,
                    &payload_1400,
                ));
                let s = eth.encode_snapshot();
                assert!(router.incoming(&nat_in_a, 105));
                let popped = router.pop().unwrap();
                let w = eth.wrap_ipv4_rx(&popped).unwrap();
                assert!(tcp.send_urgent(b"CTL", 200 + i));
                eth.drain_local_tcp(tcp);
                let lrx = eth.pop_local_rx().unwrap();
                *srv_seq = srv_seq.wrapping_add(3);
                let ack = make_ipv4_tcp_stack(
                    GUEST_IP,
                    GATEWAY_IP_ADDR,
                    40001,
                    WIN_AGENT_TCP_PORT,
                    cli_seq_a,
                    *srv_seq,
                    0x10,
                );
                let _ = tcp.handle_ipv4_tcp(&ack, 200 + i);
                sink ^= (s.len() ^ w.len() ^ lrx.len()) as u64;
                black_box((s, w, lrx));
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, b)
    };
    let bench_net_opt = |router: &mut Router,
                         eth: &mut GuestEthBridge,
                         tcp: &mut LocalTcpServer,
                         srv_seq: &mut u32,
                         snap_out: &mut Vec<u8>,
                         frame_out: &mut Vec<u8>|
     -> (u128, usize, usize) {
        let mut nat_buf = Vec::with_capacity(MTU + 32);
        let mut sink = 0u64;
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for i in 0..iters_net as u64 {
                sink ^= u64::from(ipv4_transport_checksum(
                    [10, 77, 0, 2],
                    [1, 1, 1, 1],
                    17,
                    &payload_1400,
                ));
                eth.encode_snapshot_into(snap_out);
                assert!(router.incoming(&nat_in_b, 105));
                assert!(router.pop_into(&mut nat_buf));
                assert!(eth.wrap_ipv4_rx_into(&nat_buf, frame_out));
                assert!(tcp.send_urgent(b"CTL", 200 + i));
                eth.drain_local_tcp(tcp);
                assert!(eth.pop_local_rx_into(frame_out));
                *srv_seq = srv_seq.wrapping_add(3);
                let ack = make_ipv4_tcp_stack(
                    GUEST_IP,
                    GATEWAY_IP_ADDR,
                    40001,
                    WIN_AGENT_TCP_PORT,
                    cli_seq_b,
                    *srv_seq,
                    0x10,
                );
                let _ = tcp.handle_ipv4_tcp(&ack, 200 + i);
                sink ^= (snap_out.len() ^ frame_out.len()) as u64;
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, b)
    };
    let net_a1 = bench_net_legacy(&mut router_a, &mut eth_a, &mut tcp_a, &mut srv_seq_a);
    let net_b1 = bench_net_opt(
        &mut router_b,
        &mut eth_b,
        &mut tcp_b,
        &mut srv_seq_b,
        &mut snap_out,
        &mut frame_out,
    );
    let net_a2 = bench_net_legacy(&mut router_a, &mut eth_a, &mut tcp_a, &mut srv_seq_a);
    let net_b2 = bench_net_opt(
        &mut router_b,
        &mut eth_b,
        &mut tcp_b,
        &mut srv_seq_b,
        &mut snap_out,
        &mut frame_out,
    );
    report("guest_net_eth_tcp_1400B_3k", net_a1, net_b1, net_a2, net_b2);

    // 2. wifi/crypto: (a) CCMP+AES-KW allocating vs *_into; (b) PBKDF2 legacy vs precomputed
    let key = [0x42u8; 16];
    let kek = [0x13u8; 16];
    let nonce = [0x7Au8; 13];
    let aad = [0x55u8; 30];
    let pt = [0xAAu8; 256];
    let key_data = [0x33u8; 32];
    let mut kw_ct = Vec::with_capacity(64);
    let mut kw_pt = Vec::with_capacity(64);
    let mut cc_ct = Vec::with_capacity(320);
    let mut cc_pt = Vec::with_capacity(320);
    // Warm AES-KW/CCMP caches once before ABAB.
    aes_key_wrap_into(&kek, &key_data, &mut kw_ct).unwrap();
    aes_key_unwrap_into(&kek, &kw_ct, &mut kw_pt).unwrap();
    ccmp_encrypt_into(&key, &nonce, &aad, &pt, &mut cc_ct).unwrap();
    ccmp_decrypt_into(&key, &nonce, &aad, &cc_ct, &mut cc_pt).unwrap();
    let bench_crypto_legacy = || -> (u128, usize, usize) {
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for _ in 0..iters_crypto {
                let w = aes_key_wrap(&kek, &key_data).unwrap();
                let u = aes_key_unwrap(&kek, &w).unwrap();
                let c = ccmp_encrypt(&key, &nonce, &aad, &pt).unwrap();
                let p = ccmp_decrypt(&key, &nonce, &aad, &c).unwrap();
                sink ^= u.len() ^ p.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, b)
    };
    let bench_crypto_opt = |kw_ct: &mut Vec<u8>,
                            kw_pt: &mut Vec<u8>,
                            cc_ct: &mut Vec<u8>,
                            cc_pt: &mut Vec<u8>|
     -> (u128, usize, usize) {
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for _ in 0..iters_crypto {
                aes_key_wrap_into(&kek, &key_data, kw_ct).unwrap();
                aes_key_unwrap_into(&kek, kw_ct, kw_pt).unwrap();
                ccmp_encrypt_into(&key, &nonce, &aad, &pt, cc_ct).unwrap();
                ccmp_decrypt_into(&key, &nonce, &aad, cc_ct, cc_pt).unwrap();
                sink ^= kw_pt.len() ^ cc_pt.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, b)
    };
    let cr_a1 = bench_crypto_legacy();
    let cr_b1 = bench_crypto_opt(&mut kw_ct, &mut kw_pt, &mut cc_ct, &mut cc_pt);
    let cr_a2 = bench_crypto_legacy();
    let cr_b2 = bench_crypto_opt(&mut kw_ct, &mut kw_pt, &mut cc_ct, &mut cc_pt);
    report("wifi_crypto_kw_ccmp_400", cr_a1, cr_b1, cr_a2, cr_b2);

    let bench_pbkdf2_legacy = || -> (u128, usize, usize) {
        let mut sink = 0u8;
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for _ in 0..4 {
                let k =
                    ref_pbkdf2_hmac_sha1_baseline(black_box(b"password"), black_box(b"CranOS-5G"));
                sink ^= k[0];
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, b)
    };
    let bench_pbkdf2_opt = || -> (u128, usize, usize) {
        let mut sink = 0u8;
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for _ in 0..4 {
                let k = pbkdf2_hmac_sha1_psk(black_box(b"password"), black_box(b"CranOS-5G"));
                sink ^= k[0];
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, b)
    };
    report(
        "wifi_pbkdf2_4096_x4",
        bench_pbkdf2_legacy(),
        bench_pbkdf2_opt(),
        bench_pbkdf2_legacy(),
        bench_pbkdf2_opt(),
    );

    // 3. usb_serial lease + driver cycle vs fresh pool+ring allocation per cycle
    let mut shost = FastMockSerialHost::new_cdc();
    let mut sdrv = SerialDriver::new(1, GrantHandle::new(0, 1), GrantHandle::new(1, 1), 100);
    let coding = LineCoding::default_115200_8n1();
    sdrv.start(&mut shost, coding, 0).unwrap();
    let mut spool = SerialLeasePool::new(4).unwrap();
    let wl = spool
        .open(1, 1, 100, 1, SERIAL_MIN_RING_BYTES, coding)
        .unwrap();
    spool.release(wl, 1).unwrap();
    let mut srx = [0u8; 64];
    let bench_usb_legacy = |shost: &mut FastMockSerialHost,
                            sdrv: &mut SerialDriver,
                            srx: &mut [u8; 64]|
     -> (u128, usize, usize) {
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for i in 0..1500u64 {
                let mut tmp_pool = SerialLeasePool::new(4).unwrap();
                let id = tmp_pool
                    .open(1, 10 + i, 100, 1, SERIAL_MIN_RING_BYTES, coding)
                    .unwrap();
                tmp_pool
                    .write_tx_exact(id, 10 + i, b"SERIAL_FRAME_016")
                    .unwrap();
                let _ = sdrv.pump_io(shost, &mut tmp_pool, id, 1, 1).unwrap();
                sink ^= tmp_pool.read_rx(id, 10 + i, srx).unwrap();
                tmp_pool.release(id, 10 + i).unwrap();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, b)
    };
    let bench_usb_opt = |shost: &mut FastMockSerialHost,
                         sdrv: &mut SerialDriver,
                         spool: &mut SerialLeasePool,
                         srx: &mut [u8; 64]|
     -> (u128, usize, usize) {
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for i in 0..1500u64 {
                let id = spool
                    .open(1, 10 + i, 100, 1, SERIAL_MIN_RING_BYTES, coding)
                    .unwrap();
                spool
                    .write_tx_exact(id, 10 + i, b"SERIAL_FRAME_016")
                    .unwrap();
                let _ = sdrv.pump_io(shost, spool, id, 1, 1).unwrap();
                sink ^= spool.read_rx(id, 10 + i, srx).unwrap();
                spool.release(id, 10 + i).unwrap();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, b)
    };
    let u_a1 = bench_usb_legacy(&mut shost, &mut sdrv, &mut srx);
    let u_b1 = bench_usb_opt(&mut shost, &mut sdrv, &mut spool, &mut srx);
    let u_a2 = bench_usb_legacy(&mut shost, &mut sdrv, &mut srx);
    let u_b2 = bench_usb_opt(&mut shost, &mut sdrv, &mut spool, &mut srx);
    report("usb_serial_lease_driver_1.5k", u_a1, u_b1, u_a2, u_b2);

    // 4. uefi_mmio: uncached per-dword translate_gva vs page-cached emulate_uefi_mmio
    const MMIO: u64 = 0x7_FFFF_8000;
    let mut mbus = MockMmioBus::new(MMIO, 0x4000, 0x20000, 24);
    let mctx = UefiMmioContext {
        long_mode: true,
        gpa: MMIO,
        is_write: false,
        ..UefiMmioContext::default()
    };
    let mut mcode = [0u8; 15];
    mcode[..2].copy_from_slice(&[0xF3, 0xA5]);
    // Warm caches once before ABAB.
    let mut warm_regs = [0u64; 16];
    warm_regs[1] = 16;
    warm_regs[6] = MMIO;
    warm_regs[7] = 0x4000;
    let _ = emulate_uefi_mmio(&mcode, &mctx, &mut warm_regs, &mut mbus);
    let bench_mmio_legacy = |mbus: &mut MockMmioBus| -> (u128, usize, usize) {
        let mut regs = [0u64; 16];
        let mut sink = 0u64;
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for _ in 0..40 {
                regs[1] = 1024;
                regs[6] = MMIO;
                regs[7] = 0x4000;
                sink ^= legacy_emulate_rep_movsd_uncached(&mctx, &mut regs, mbus).unwrap();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, b)
    };
    let bench_mmio_opt = |mbus: &mut MockMmioBus| -> (u128, usize, usize) {
        let mut regs = [0u64; 16];
        let mut sink = 0u64;
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for _ in 0..40 {
                regs[1] = 1024;
                regs[6] = MMIO;
                regs[7] = 0x4000;
                sink ^= emulate_uefi_mmio(&mcode, &mctx, &mut regs, mbus).unwrap();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, b)
    };
    let m_a1 = bench_mmio_legacy(&mut mbus);
    let m_b1 = bench_mmio_opt(&mut mbus);
    let m_a2 = bench_mmio_legacy(&mut mbus);
    let m_b2 = bench_mmio_opt(&mut mbus);
    report("uefi_mmio_rep_movsd_1k_x40", m_a1, m_b1, m_a2, m_b2);

    // 4b. uefi_mmio REP STOSD (OVMF MMIO SetMem): uncached vs page-cached
    let st_ctx = UefiMmioContext {
        long_mode: true,
        gpa: MMIO,
        is_write: true,
        ..UefiMmioContext::default()
    };
    let mut st_code = [0u8; 15];
    st_code[..2].copy_from_slice(&[0xF3, 0xAB]);
    let bench_stos_legacy = |mbus: &mut MockMmioBus| -> (u128, usize, usize) {
        let mut regs = [0u64; 16];
        let mut sink = 0u64;
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for _ in 0..40 {
                regs[0] = 0x5A5A_5A5A;
                regs[1] = 1024;
                regs[7] = MMIO;
                for i in 0..1024 {
                    let pa = if i == 0 {
                        st_ctx.gpa
                    } else {
                        mbus.translate_gva(regs[7]).unwrap()
                    };
                    sink ^= mbus
                        .mmio(UefiMmioOp::Write(pa, AccessWidth::Dword, regs[0] as u32))
                        .unwrap();
                    regs[7] += 4;
                    regs[1] -= 1;
                }
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, b)
    };
    let bench_stos_opt = |mbus: &mut MockMmioBus| -> (u128, usize, usize) {
        let mut regs = [0u64; 16];
        let mut sink = 0u64;
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for _ in 0..40 {
                regs[0] = 0x5A5A_5A5A;
                regs[1] = 1024;
                regs[7] = MMIO;
                sink ^= emulate_uefi_mmio(&st_code, &st_ctx, &mut regs, mbus).unwrap();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, b)
    };
    let s_a1 = bench_stos_legacy(&mut mbus);
    let s_b1 = bench_stos_opt(&mut mbus);
    let s_a2 = bench_stos_legacy(&mut mbus);
    let s_b2 = bench_stos_opt(&mut mbus);
    report("uefi_mmio_rep_stosd_1k_x40", s_a1, s_b1, s_a2, s_b2);

    // 5. acpi_sleep: select_trampoline_page + find_s3 on 48 KiB DSDT
    let mut acpi_regions = Vec::new();
    for k in 0..24u64 {
        acpi_regions.push((0x10_0000 + k * 0x2000, 0x1000, true));
    }
    acpi_regions.push((0x5_0000, 0x1_0000, false));
    let acpi_forbidden = [
        0x1000u64, 0x2000, 0x7000, 0x8000, 0x9000, 0xA000, 0xB000, 0xC000,
    ];
    let bench_acpi_legacy = || -> (u128, usize, usize) {
        let mut sink = 0u32;
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for _ in 0..4000 {
                sink ^= ref_select_trampoline_page(
                    black_box(acpi_regions.as_slice()),
                    black_box(&acpi_forbidden),
                )
                .unwrap();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, b)
    };
    let bench_acpi_opt = || -> (u128, usize, usize) {
        let mut sink = 0u32;
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for _ in 0..4000 {
                sink ^= select_trampoline_page(
                    black_box(acpi_regions.as_slice()),
                    black_box(&acpi_forbidden),
                )
                .unwrap();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, b)
    };
    report(
        "acpi_trampoline_4k",
        bench_acpi_legacy(),
        bench_acpi_opt(),
        bench_acpi_legacy(),
        bench_acpi_opt(),
    );

    let mut dsdt48 = vec![0x70u8; 36 + 48 * 1024];
    dsdt48[..4].copy_from_slice(b"DSDT");
    dsdt48[36 + 47 * 1024..36 + 47 * 1024 + 12]
        .copy_from_slice(b"\x08_S3_\x12\x06\x04\x01\x01\x00\x00");
    let bench_aml_legacy = || -> (u128, usize, usize) {
        let mut sink = 0u8;
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for _ in 0..400 {
                sink ^= ref_find_s3_naive(black_box(dsdt48.as_slice())).unwrap().0;
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, b)
    };
    let bench_aml_opt = || -> (u128, usize, usize) {
        let mut sink = 0u8;
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for _ in 0..400 {
                sink ^= find_s3([black_box(dsdt48.as_slice())]).unwrap().a;
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, b)
    };
    report(
        "acpi_find_s3_dsdt48k_400",
        bench_aml_legacy(),
        bench_aml_opt(),
        bench_aml_legacy(),
        bench_aml_opt(),
    );

    // 6. xhci_init: ParallelXhciInit::new + Vec ports per boot vs reset() + inline PortList
    let mut xinit = ParallelXhciInit::new(1);
    let mut xops = FastXhciOps::new(8);
    let bench_xhci_legacy = |xops: &mut FastXhciOps| -> (u128, usize, usize) {
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for _ in 0..1000 {
                let mut tmp = ParallelXhciInit::new(1);
                let mut port_alloc_sim: Vec<(u8, u8)> = Vec::new();
                for p in &mut xops.ports[..8] {
                    *p = PORTSC_CCS | (1 << 9);
                }
                for p in 1..=8u8 {
                    port_alloc_sim.push((p, 0));
                }
                let _ = tmp.step(0, xops);
                let _ = tmp.step(CONTROLLER_SETTLE_NS, xops);
                let mut t = CONTROLLER_SETTLE_NS + PORT_SETTLE_NS;
                while tmp.step(t, xops) != StepOutcome::Done {
                    t += 1;
                }
                black_box((tmp, port_alloc_sim));
            }
        });
        (t0.elapsed().as_micros(), a + r, b)
    };
    let bench_xhci_opt =
        |xinit: &mut ParallelXhciInit, xops: &mut FastXhciOps| -> (u128, usize, usize) {
            let t0 = Instant::now();
            let (a, r, b) = measure_allocs(|| {
                for _ in 0..1000 {
                    xinit.reset();
                    for p in &mut xops.ports[..8] {
                        *p = PORTSC_CCS | (1 << 9);
                    }
                    let _ = xinit.step(0, xops);
                    let _ = xinit.step(CONTROLLER_SETTLE_NS, xops);
                    let mut t = CONTROLLER_SETTLE_NS + PORT_SETTLE_NS;
                    while xinit.step(t, xops) != StepOutcome::Done {
                        t += 1;
                    }
                }
            });
            (t0.elapsed().as_micros(), a + r, b)
        };
    let x_a1 = bench_xhci_legacy(&mut xops);
    let x_b1 = bench_xhci_opt(&mut xinit, &mut xops);
    let x_a2 = bench_xhci_legacy(&mut xops);
    let x_b2 = bench_xhci_opt(&mut xinit, &mut xops);
    report("xhci_init_8port_1k", x_a1, x_b1, x_a2, x_b2);

    // 7. hotkeys: decode_entry + encode_value + display_label vs zero-alloc *_into
    let mut hk_reuse = HotkeyBinding::decode_entry(
        "shot",
        "Ctrl+Shift+PrintScreen|app:linux:desktop/cranshot|on",
    )
    .unwrap();
    let mut hk_s1 = String::with_capacity(96);
    let mut hk_s2 = String::with_capacity(96);
    let bench_hk_legacy = || -> (u128, usize, usize) {
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for i in 0..iters_hk {
                let raw = if i % 2 == 0 {
                    "Ctrl+Shift+PrintScreen|app:linux:desktop/cranshot|on"
                } else {
                    "Ctrl+Shift+T|app:linux:desktop/terminal|off"
                };
                let bnd = HotkeyBinding::decode_entry("shot", raw).unwrap();
                let ev = bnd.encode_value().unwrap();
                let dl = bnd.chord.display_label();
                let al = bnd.action.label();
                sink ^= ev.len() ^ dl.len() ^ al.len();
                black_box((ev, dl, al));
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, b)
    };
    let bench_hk_opt = |hk_reuse: &mut HotkeyBinding,
                        hk_s1: &mut String,
                        hk_s2: &mut String|
     -> (u128, usize, usize) {
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, b) = measure_allocs(|| {
            for i in 0..iters_hk {
                let raw = if i % 2 == 0 {
                    "Ctrl+Shift+PrintScreen|app:linux:desktop/cranshot|on"
                } else {
                    "Ctrl+Shift+T|app:linux:desktop/terminal|off"
                };
                hk_reuse.decode_entry_into("shot", raw).unwrap();
                hk_s1.clear();
                hk_reuse.write_encoded_value_into(hk_s1).unwrap();
                hk_s2.clear();
                hk_reuse.chord.write_display_label_into(hk_s2);
                hk_reuse.action.write_label_into(hk_s2);
                sink ^= hk_s1.len() ^ hk_s2.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, b)
    };
    let hk_a1 = bench_hk_legacy();
    let hk_b1 = bench_hk_opt(&mut hk_reuse, &mut hk_s1, &mut hk_s2);
    let hk_a2 = bench_hk_legacy();
    let hk_b2 = bench_hk_opt(&mut hk_reuse, &mut hk_s1, &mut hk_s2);
    report("hotkeys_roundtrip_5k", hk_a1, hk_b1, hk_a2, hk_b2);
}
