use cranos_runtime::guest_eth::{
    DEFAULT_NET_RECOVERY_INTERVAL_NS, ETHER_HDR_LEN, GATEWAY_IP_ADDR, GATEWAY_MAC, GUEST_IP,
    GUEST_MAC, GuestEthBridge, GuestNetRecovery, MIN_ETH_FRAME_LEN, SUBNET_MASK, ipv4_checksum,
    ipv4_transport_checksum,
};
use cranos_runtime::guest_net::{Link, MTU, Router};
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::virtual_e1000::{
    E1000_EEPROM_CHECKSUM, ICR_INT_ASSERTED, ICR_LSC, ICR_RXT0, ICR_TXDW, VIRTUAL_E1000_GSI,
    VirtualE1000, ethernet_crc32,
};
use cranos_runtime::virtual_nvme::NvmeGuestMem;
use cranos_runtime::virtual_pci::{PCI_CMD_BUS_MASTER, VirtualPciBus};
use cranos_runtime::vlapic::{VcpuEntryAction, VcpuHltController, VirtualLapic};

struct FlatMem(Vec<u8>);

impl FlatMem {
    fn new(size: usize) -> Self {
        Self(vec![0u8; size])
    }
}

impl NvmeGuestMem for FlatMem {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let start = gpa as usize;
        let end = start.saturating_add(dst.len());
        if end > self.0.len() {
            return false;
        }
        dst.copy_from_slice(&self.0[start..end]);
        true
    }

    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
        let start = gpa as usize;
        let end = start.saturating_add(src.len());
        if end > self.0.len() {
            return false;
        }
        self.0[start..end].copy_from_slice(src);
        true
    }
}

const HOST_LINK: Link = Link {
    ip: [192, 168, 50, 28],
    mask: [255, 255, 255, 0],
    gateway: [192, 168, 50, 1],
    dns: [1, 1, 1, 1],
};
const PUBLIC_PEER: [u8; 4] = [93, 184, 216, 34];

fn set_irr_bit(irr: &mut [u64; 4], vec: u8) {
    let idx = (vec >> 6) as usize;
    let bit = vec & 63;
    irr[idx] |= 1u64 << bit;
}

fn setup_rings(nic: &mut VirtualE1000, mem: &mut FlatMem, rx_descs: u32, rctl_extra: u32) {
    // TX ring at 0x1000 (16 descriptors = 256 B)
    nic.write32(0x3800, 0x1000, mem, |_| {});
    nic.write32(0x3804, 0, mem, |_| {});
    nic.write32(0x3808, 16 * 16, mem, |_| {});
    nic.write32(0x3810, 0, mem, |_| {});
    nic.write32(0x3818, 0, mem, |_| {});
    nic.write32(0x0400, (1 << 1) | (1 << 3), mem, |_| {}); // TCTL.EN | TCTL.PSP

    // RX ring at 0x2000, buffers starting at 0x1_0000 (2 KiB stride)
    nic.write32(0x2800, 0x2000, mem, |_| {});
    nic.write32(0x2804, 0, mem, |_| {});
    nic.write32(0x2808, rx_descs * 16, mem, |_| {});
    nic.write32(0x2810, 0, mem, |_| {});
    for i in 0..rx_descs {
        let desc_gpa = 0x2000 + u64::from(i) * 16;
        let buf_gpa = 0x1_0000 + u64::from(i) * 2048;
        let mut desc = [0u8; 16];
        desc[0..8].copy_from_slice(&buf_gpa.to_le_bytes());
        assert!(mem.write_gpa(desc_gpa, &desc));
    }
    nic.write32(0x2818, rx_descs - 1, mem, |_| {});
    // RCTL.EN | RCTL.BAM | extra
    nic.write32(0x0100, (1 << 1) | (1 << 15) | rctl_extra, mem, |_| {});
}

fn read_eeprom_microwire(nic: &mut VirtualE1000, mem: &mut FlatMem, addr: u8) -> u16 {
    const SK: u32 = 1 << 0;
    const CS: u32 = 1 << 1;
    const DI: u32 = 1 << 2;
    const DO: u32 = 1 << 3;
    const REQ: u32 = 1 << 6;
    const GNT: u32 = 1 << 7;

    nic.write32(0x0010, REQ, mem, |_| {});
    assert_ne!(nic.read32(0x0010) & GNT, 0);
    nic.write32(0x0010, REQ | CS, mem, |_| {});

    // 9-bit command: start(1) + READ(10) + 6-bit addr (MSB first)
    let cmd: u16 = (0b110 << 6) | u16::from(addr & 0x3F);
    for bit in (0..9).rev() {
        let di = if ((cmd >> bit) & 1) != 0 { DI } else { 0 };
        nic.write32(0x0010, REQ | CS | di, mem, |_| {});
        nic.write32(0x0010, REQ | CS | di | SK, mem, |_| {});
        nic.write32(0x0010, REQ | CS | di, mem, |_| {});
    }

    let mut word = 0u16;
    for _ in 0..16 {
        nic.write32(0x0010, REQ | CS | SK, mem, |_| {});
        let do_bit = u16::from((nic.read32(0x0010) & DO) != 0);
        word = (word << 1) | do_bit;
        nic.write32(0x0010, REQ | CS, mem, |_| {});
    }
    nic.write32(0x0010, 0, mem, |_| {});
    word
}

fn build_ipv4_tcp_frame(
    (src_ip, src_port): ([u8; 4], u16),
    (dst_ip, dst_port): ([u8; 4], u16),
    tcp_flags: u8,
    seq: u32,
    payload: &[u8],
    compute_cksums: bool,
) -> Vec<u8> {
    let ip_len = 20 + 20 + payload.len();
    let mut frame = vec![0u8; ETHER_HDR_LEN + ip_len];
    frame[0..6].copy_from_slice(&GATEWAY_MAC);
    frame[6..12].copy_from_slice(&GUEST_MAC);
    frame[12..14].copy_from_slice(&0x0800u16.to_be_bytes());
    let ip = &mut frame[ETHER_HDR_LEN..];
    ip[0] = 0x45;
    ip[2..4].copy_from_slice(&(ip_len as u16).to_be_bytes());
    ip[4..6].copy_from_slice(&0x1234u16.to_be_bytes());
    ip[6..8].copy_from_slice(&0x4000u16.to_be_bytes());
    ip[8] = 64;
    ip[9] = 6; // TCP
    ip[12..16].copy_from_slice(&src_ip);
    ip[16..20].copy_from_slice(&dst_ip);
    let tcp = &mut ip[20..];
    tcp[0..2].copy_from_slice(&src_port.to_be_bytes());
    tcp[2..4].copy_from_slice(&dst_port.to_be_bytes());
    tcp[4..8].copy_from_slice(&seq.to_be_bytes());
    tcp[12] = 0x50; // data offset = 5 (20 bytes)
    tcp[13] = tcp_flags;
    tcp[14..16].copy_from_slice(&65535u16.to_be_bytes());
    tcp[20..].copy_from_slice(payload);
    if compute_cksums {
        let ip_ck = ipv4_checksum(&ip[..20]);
        ip[10..12].copy_from_slice(&ip_ck.to_be_bytes());
        let tcp_ck = ipv4_transport_checksum(src_ip, dst_ip, 6, &ip[20..]);
        ip[36..38].copy_from_slice(&tcp_ck.to_be_bytes());
    }
    frame
}

fn build_dhcp_frame(msg_type: u8, flags: u16, req_ip: Option<[u8; 4]>) -> Vec<u8> {
    let mut dhcp = vec![0u8; 240];
    dhcp[0] = 1; // BOOTREQUEST
    dhcp[1] = 1;
    dhcp[2] = 6;
    dhcp[4..8].copy_from_slice(&0xDEAD_BEEFu32.to_be_bytes());
    dhcp[10..12].copy_from_slice(&flags.to_be_bytes());
    dhcp[28..34].copy_from_slice(&GUEST_MAC);
    dhcp[236..240].copy_from_slice(&[99, 130, 83, 99]);
    dhcp.extend_from_slice(&[53, 1, msg_type]);
    if let Some(ip) = req_ip {
        dhcp.extend_from_slice(&[50, 4, ip[0], ip[1], ip[2], ip[3]]);
    }
    dhcp.push(255);

    let udp_len = 8 + dhcp.len();
    let ip_len = 20 + udp_len;
    let mut frame = vec![0u8; ETHER_HDR_LEN + ip_len];
    frame[0..6].copy_from_slice(&[0xFF; 6]);
    frame[6..12].copy_from_slice(&GUEST_MAC);
    frame[12..14].copy_from_slice(&0x0800u16.to_be_bytes());
    let ip = &mut frame[ETHER_HDR_LEN..];
    ip[0] = 0x45;
    ip[2..4].copy_from_slice(&(ip_len as u16).to_be_bytes());
    ip[8] = 64;
    ip[9] = 17;
    ip[12..16].copy_from_slice(&if msg_type == 8 { GUEST_IP } else { [0; 4] });
    ip[16..20].copy_from_slice(&[255, 255, 255, 255]);
    let hdr_ck = ipv4_checksum(&ip[..20]);
    ip[10..12].copy_from_slice(&hdr_ck.to_be_bytes());
    let udp = &mut ip[20..];
    udp[0..2].copy_from_slice(&68u16.to_be_bytes());
    udp[2..4].copy_from_slice(&67u16.to_be_bytes());
    udp[4..6].copy_from_slice(&(udp_len as u16).to_be_bytes());
    udp[8..].copy_from_slice(&dhcp);
    frame
}

fn parse_dhcp_options(bootp: &[u8]) -> (u8, Vec<(u8, Vec<u8>)>) {
    assert_eq!(&bootp[236..240], &[99, 130, 83, 99]);
    let mut msg = 0u8;
    let mut opts = Vec::new();
    let mut i = 240;
    while i < bootp.len() {
        let code = bootp[i];
        if code == 0 {
            i += 1;
            continue;
        }
        if code == 255 {
            break;
        }
        let len = usize::from(bootp[i + 1]);
        let val = bootp[i + 2..i + 2 + len].to_vec();
        if code == 53 && len == 1 {
            msg = val[0];
        }
        opts.push((code, val));
        i += 2 + len;
    }
    (msg, opts)
}

#[test]
fn e1000_eeprom_both_paths_phy_mdic_link_transitions_and_bar2_io_forwarding() {
    let mut nic = VirtualE1000::new(true);
    let mut mem = FlatMem::new(128 * 1024);

    // 1. Verify full 64-word EEPROM via EERD AND Microwire EECD bit-bang, checksum == 0xBABA.
    let mut sum_eerd = 0u16;
    let mut sum_eecd = 0u16;
    for addr in 0..64u8 {
        nic.write32(0x0014, (u32::from(addr) << 8) | 1, &mut mem, |_| {});
        let reg = nic.read32(0x0014);
        assert_ne!(reg & (1 << 4), 0, "EERD DONE bit must assert immediately");
        let w_eerd = (reg >> 16) as u16;
        let w_eecd = read_eeprom_microwire(&mut nic, &mut mem, addr);
        assert_eq!(
            w_eerd, w_eecd,
            "EECD bit-bang must match EERD at word {addr:#x}"
        );
        sum_eerd = sum_eerd.wrapping_add(w_eerd);
        sum_eecd = sum_eecd.wrapping_add(w_eecd);
    }
    assert_eq!(sum_eerd, E1000_EEPROM_CHECKSUM);
    assert_eq!(sum_eecd, E1000_EEPROM_CHECKSUM);

    // MAC preloaded into RAL0/RAH0 with AV bit set.
    let ral0 = nic.read32(0x5400).to_le_bytes();
    let rah0 = nic.read32(0x5404);
    assert_ne!(rah0 & (1 << 31), 0);
    let rah0_b = rah0.to_le_bytes();
    assert_eq!(
        [ral0[0], ral0[1], ral0[2], ral0[3], rah0_b[0], rah0_b[1]],
        GUEST_MAC
    );

    // 2. BAR2 IOADDR/IODATA indirect access mirrors MMIO registers (e.g. STATUS, IMS).
    nic.io_write32(0, 0x0008, &mut mem, |_| {});
    let status_io = nic.io_read32(4);
    assert_eq!(status_io, nic.read32(0x0008));
    assert_ne!(
        status_io & (1 << 1),
        0,
        "STATUS.LU must reflect link_up=true"
    );
    nic.io_write32(0, 0x00D0, &mut mem, |_| {});
    nic.io_write32(4, ICR_LSC, &mut mem, |_| {});
    assert_eq!(nic.read32(0x00D0), ICR_LSC);

    // 3. MII PHY MDIC: Marvell 88E1011S IDs + link state transitions raise ICR_LSC.
    let read_phy = |nic: &mut VirtualE1000, mem: &mut FlatMem, phy: u32, reg: u32| -> u32 {
        nic.write32(0x0020, (2 << 26) | (phy << 21) | (reg << 16), mem, |_| {});
        nic.read32(0x0020)
    };
    assert_eq!(read_phy(&mut nic, &mut mem, 1, 2) & 0xFFFF, 0x0141);
    assert_eq!(read_phy(&mut nic, &mut mem, 1, 3) & 0xFFFF, 0x0C20);
    assert_eq!(read_phy(&mut nic, &mut mem, 1, 17) & 0xFFFF, 0xAC00);
    assert_ne!(
        read_phy(&mut nic, &mut mem, 2, 2) & (1 << 30),
        0,
        "wrong PHY addr must error"
    );

    nic.set_link_up(false);
    assert_eq!(nic.read32(0x0008) & (1 << 1), 0);
    assert_eq!(read_phy(&mut nic, &mut mem, 1, 1) & (1 << 2), 0);
    assert_eq!(read_phy(&mut nic, &mut mem, 1, 17) & 0xFFFF, 0);
    assert!(nic.irq_asserted());
    let icr = nic.read32(0x00C0);
    assert_eq!(icr, ICR_INT_ASSERTED | ICR_LSC);
    assert!(!nic.irq_asserted());
}

#[test]
fn e1000_tx_legacy_extended_checksum_offload_tso_and_rx_secrc_scatter() {
    let mut nic = VirtualE1000::new(true);
    let mut mem = FlatMem::new(256 * 1024);
    // Use 256-byte RX buffers with SECRC=0 first to test multi-descriptor scatter + CRC32 FCS.
    setup_rings(&mut nic, &mut mem, 16, 3 << 16); // BSIZE=256, SECRC=0
    nic.write32(0x5000, (1 << 8) | (1 << 9), &mut mem, |_| {}); // RXCSUM IPOFLD | TUOFLD

    // 1. Legacy short TX frame (< 60 B) padded to 60 B by TCTL.PSP and DD written back.
    let short_tx = [0xAAu8; 42];
    assert!(mem.write_gpa(0x3_0000, &short_tx));
    let mut d0 = [0u8; 16];
    d0[0..8].copy_from_slice(&0x3_0000u64.to_le_bytes());
    d0[8..10].copy_from_slice(&42u16.to_le_bytes());
    d0[11] = (1 << 0) | (1 << 3); // EOP | RS
    assert!(mem.write_gpa(0x1000, &d0));
    let mut sent = Vec::new();
    nic.write32(0x3818, 1, &mut mem, |f| sent.push(f.to_vec()));
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].len(), 60);
    let mut d0_after = [0u8; 16];
    assert!(mem.read_gpa(0x1000, &mut d0_after));
    assert_ne!(d0_after[12] & 1, 0, "TX descriptor DD must be set");

    // 2. Extended Context + Data TX with TSO (MSS=1460, 3000B payload -> 3 segments: 1460+1460+80).
    let payload: Vec<u8> = (0..3000usize).map(|i| (i & 0xFF) as u8).collect();
    let mut tso_pkt = build_ipv4_tcp_frame(
        (GUEST_IP, 49152),
        (PUBLIC_PEER, 443),
        0x19, // ACK | PSH | FIN
        1000,
        &payload,
        false,
    );
    // Pre-populate IPv4 pseudo-header sum (without TCP length) in TCP checksum slot (offset 50),
    // matching Windows NDIS LSOv1 / Intel 82540EM TSO contract.
    let mut ph_sum = 0u32;
    for pair in [
        [GUEST_IP[0], GUEST_IP[1]],
        [GUEST_IP[2], GUEST_IP[3]],
        [PUBLIC_PEER[0], PUBLIC_PEER[1]],
        [PUBLIC_PEER[2], PUBLIC_PEER[3]],
        [0, 6],
    ] {
        ph_sum += u32::from(u16::from_be_bytes(pair));
    }
    while ph_sum > 0xFFFF {
        ph_sum = (ph_sum & 0xFFFF) + (ph_sum >> 16);
    }
    tso_pkt[50..52].copy_from_slice(&(ph_sum as u16).to_be_bytes());
    assert!(mem.write_gpa(0x3_2000, &tso_pkt));

    // Context descriptor at ring idx 1
    let mut ctx = [0u8; 16];
    ctx[0] = 14; // IPCSS
    ctx[1] = 24; // IPCSO
    ctx[2..4].copy_from_slice(&33u16.to_le_bytes()); // IPCSE
    ctx[4] = 34; // TUCSS
    ctx[5] = 50; // TUCSO
    ctx[6..8].copy_from_slice(&0u16.to_le_bytes()); // TUCSE=0 (end of packet)
    let paylen = 3000u32;
    ctx[8] = (paylen & 0xFF) as u8;
    ctx[9] = ((paylen >> 8) & 0xFF) as u8;
    ctx[10] = ((paylen >> 16) & 0x0F) as u8; // DTYP=0
    ctx[11] = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 5); // TCP|IP|TSE|RS|DEXT
    ctx[13] = 54; // HDRLEN (14 + 20 + 20)
    ctx[14..16].copy_from_slice(&1460u16.to_le_bytes()); // MSS
    assert!(mem.write_gpa(0x1000 + 16, &ctx));

    // Extended Data descriptor at ring idx 2
    let mut data_d = [0u8; 16];
    let dtalen = tso_pkt.len() as u32;
    data_d[0..8].copy_from_slice(&0x3_2000u64.to_le_bytes());
    data_d[8] = (dtalen & 0xFF) as u8;
    data_d[9] = ((dtalen >> 8) & 0xFF) as u8;
    data_d[10] = (((dtalen >> 16) & 0x0F) as u8) | (1 << 4); // DTYP=1
    data_d[11] = (1 << 0) | (1 << 2) | (1 << 3) | (1 << 5); // EOP|TSE|RS|DEXT
    data_d[13] = (1 << 0) | (1 << 1); // POPTS: IXSM | TXSM
    assert!(mem.write_gpa(0x1000 + 32, &data_d));

    sent.clear();
    nic.write32(0x3818, 3, &mut mem, |f| sent.push(f.to_vec()));
    assert_eq!(
        sent.len(),
        3,
        "3000B payload with MSS=1460 must produce 3 TSO segments"
    );

    let mut router = Router::for_slot(HOST_LINK, 1, None, 0).unwrap();
    // Open TCP flow with a SYN first so Router accepts the ACK/PSH/FIN segments cleanly!
    let mut syn = build_ipv4_tcp_frame((GUEST_IP, 49152), (PUBLIC_PEER, 443), 0x02, 999, &[], true);
    assert_eq!(
        router.outgoing(&mut syn[ETHER_HDR_LEN..], 1),
        Some(PUBLIC_PEER)
    );

    let expected_lens = [1460usize, 1460, 80];
    let expected_seqs = [1000u32, 2460, 3920];
    for (idx, seg) in sent.iter().enumerate() {
        assert_eq!(seg.len(), 54 + expected_lens[idx]);
        let ip = &seg[ETHER_HDR_LEN..];
        assert_eq!(
            ipv4_checksum(&ip[..20]),
            0,
            "segment {idx} IPv4 checksum must verify"
        );
        assert_eq!(
            ipv4_transport_checksum(GUEST_IP, PUBLIC_PEER, 6, &ip[20..]),
            0,
            "segment {idx} TCP checksum must verify"
        );
        let seq = u32::from_be_bytes(ip[24..28].try_into().unwrap());
        assert_eq!(seq, expected_seqs[idx]);
        let flags = ip[33];
        if idx < 2 {
            assert_eq!(flags & 0x09, 0, "non-final TSO segment must clear FIN/PSH");
        } else {
            assert_eq!(flags & 0x09, 0x09, "final TSO segment must retain FIN/PSH");
        }
        // Every TSO segment must pass `guest_net::Router::outgoing` verbatim!
        let mut ip_copy = ip.to_vec();
        assert_eq!(router.outgoing(&mut ip_copy, 2), Some(PUBLIC_PEER));
    }

    // 3. Multi-descriptor RX scatter (BSIZE=256) with SECRC=0 (appends valid IEEE 802.3 CRC32).
    let mut rx_frame = build_ipv4_tcp_frame(
        (PUBLIC_PEER, 443),
        (GUEST_IP, 49152),
        0x10,
        500,
        &[0x5Au8; 300],
        true,
    );
    rx_frame[0..6].copy_from_slice(&GUEST_MAC);
    rx_frame[6..12].copy_from_slice(&GATEWAY_MAC);
    assert_eq!(rx_frame.len(), 354);
    assert!(nic.receive_frame(&rx_frame, &mut mem));
    assert_eq!(
        nic.read32(0x2810),
        2,
        "354 + 4 FCS = 358 B across 256 B buffers uses 2 descs"
    );

    let mut r0 = [0u8; 16];
    let mut r1 = [0u8; 16];
    assert!(mem.read_gpa(0x2000, &mut r0));
    assert!(mem.read_gpa(0x2010, &mut r1));
    assert_eq!(u16::from_le_bytes([r0[8], r0[9]]), 256);
    assert_eq!(r0[12], 1, "first scatter desc has DD only");
    assert_eq!(u16::from_le_bytes([r1[8], r1[9]]), 102);
    assert_ne!(r1[12] & 0x03, 0, "final scatter desc has DD|EOP");
    assert_ne!(
        r1[12] & ((1 << 5) | (1 << 6)),
        0,
        "RXCSUM IPCS|TCPCS must assert"
    );

    let mut wire = vec![0u8; 358];
    assert!(mem.read_gpa(0x1_0000, &mut wire[..256]));
    assert!(mem.read_gpa(0x1_0000 + 2048, &mut wire[256..]));
    assert_eq!(&wire[..354], rx_frame.as_slice());
    let expected_fcs = ethernet_crc32(&rx_frame).to_le_bytes();
    assert_eq!(&wire[354..358], &expected_fcs);

    // Enable SECRC=1 and verify FCS is stripped cleanly on next RX.
    nic.write32(0x0100, (1 << 1) | (1 << 15) | (1 << 26), &mut mem, |_| {}); // BSIZE=2048, SECRC=1
    assert!(nic.receive_frame(&rx_frame, &mut mem));
    let mut r2 = [0u8; 16];
    assert!(mem.read_gpa(0x2020, &mut r2));
    assert_eq!(u16::from_le_bytes([r2[8], r2[9]]), 354);
}

#[test]
fn guest_eth_arp_dhcp_icmp_padding_strip_and_pending_tx_retry() {
    let mut bridge = GuestEthBridge::new(GUEST_MAC);

    // 1. ARP request for 10.77.0.1 -> local reply with GATEWAY_MAC; DAD probe for 10.77.0.2 ignored.
    let mut arp_req = vec![0u8; MIN_ETH_FRAME_LEN];
    arp_req[0..6].copy_from_slice(&[0xFF; 6]);
    arp_req[6..12].copy_from_slice(&GUEST_MAC);
    arp_req[12..14].copy_from_slice(&0x0806u16.to_be_bytes());
    let a = &mut arp_req[ETHER_HDR_LEN..ETHER_HDR_LEN + 28];
    a[0..2].copy_from_slice(&1u16.to_be_bytes());
    a[2..4].copy_from_slice(&0x0800u16.to_be_bytes());
    a[4] = 6;
    a[5] = 4;
    a[6..8].copy_from_slice(&1u16.to_be_bytes());
    a[8..14].copy_from_slice(&GUEST_MAC);
    a[14..18].copy_from_slice(&GUEST_IP);
    a[24..28].copy_from_slice(&GATEWAY_IP_ADDR);
    bridge.handle_tx_frame(&arp_req, |_| panic!("ARP must not forward to L3"));
    let arp_rep = bridge.pop_local_rx().expect("expected local ARP reply");
    assert_eq!(&arp_rep[0..6], &GUEST_MAC);
    assert_eq!(&arp_rep[6..12], &GATEWAY_MAC);
    assert_eq!(u16::from_be_bytes([arp_rep[20], arp_rep[21]]), 2);
    assert_eq!(&arp_rep[22..28], &GATEWAY_MAC);
    assert_eq!(&arp_rep[28..32], &GATEWAY_IP_ADDR);

    // DAD probe (tpa == GUEST_IP) produces no reply.
    arp_req[ETHER_HDR_LEN + 14..ETHER_HDR_LEN + 18].copy_from_slice(&[0; 4]);
    arp_req[ETHER_HDR_LEN + 24..ETHER_HDR_LEN + 28].copy_from_slice(&GUEST_IP);
    bridge.handle_tx_frame(&arp_req, |_| panic!("DAD probe must not forward to L3"));
    assert!(bridge.pop_local_rx().is_none());

    // 2. DHCP DISCOVER (unicast) -> OFFER; REQUEST -> ACK; wrong-IP REQUEST -> NAK; INFORM -> ACK (no lease).
    let disc = build_dhcp_frame(1, 0, None);
    bridge.handle_tx_frame(&disc, |_| panic!("DHCP must stay local"));
    let offer = bridge.pop_local_rx().expect("expected DHCPOFFER");
    assert_eq!(&offer[0..6], &GUEST_MAC);
    let (msg, opts) = parse_dhcp_options(&offer[ETHER_HDR_LEN + 28..]);
    assert_eq!(msg, 2);
    assert_eq!(
        &offer[ETHER_HDR_LEN + 28 + 16..ETHER_HDR_LEN + 28 + 20],
        &GUEST_IP
    );
    assert!(
        opts.iter()
            .any(|(c, v)| *c == 1 && v.as_slice() == SUBNET_MASK)
    );
    assert!(
        opts.iter()
            .any(|(c, v)| *c == 3 && v.as_slice() == GATEWAY_IP_ADDR)
    );
    assert!(
        opts.iter()
            .any(|(c, v)| *c == 6 && v.as_slice() == GATEWAY_IP_ADDR)
    );
    assert!(
        opts.iter()
            .any(|(c, v)| *c == 26 && v.as_slice() == (MTU as u16).to_be_bytes())
    );

    let req_ok = build_dhcp_frame(3, 0x8000, Some(GUEST_IP)); // broadcast flag
    bridge.handle_tx_frame(&req_ok, |_| panic!("DHCP must stay local"));
    let ack = bridge.pop_local_rx().expect("expected DHCPACK");
    assert_eq!(&ack[0..6], &[0xFF; 6]);
    let (msg, _) = parse_dhcp_options(&ack[ETHER_HDR_LEN + 28..]);
    assert_eq!(msg, 5);

    let req_bad = build_dhcp_frame(3, 0, Some([10, 77, 0, 99]));
    bridge.handle_tx_frame(&req_bad, |_| panic!("DHCP must stay local"));
    let nak = bridge.pop_local_rx().expect("expected DHCPNAK");
    let (msg, _) = parse_dhcp_options(&nak[ETHER_HDR_LEN + 28..]);
    assert_eq!(msg, 6);

    let inform = build_dhcp_frame(8, 0, None);
    bridge.handle_tx_frame(&inform, |_| panic!("DHCP must stay local"));
    let inf_ack = bridge.pop_local_rx().expect("expected DHCPINFORM ACK");
    let (msg, opts) = parse_dhcp_options(&inf_ack[ETHER_HDR_LEN + 28..]);
    assert_eq!(msg, 5);
    assert!(
        !opts.iter().any(|(c, _)| *c == 51),
        "DHCPINFORM ACK must omit Option 51"
    );

    // 3. ICMP Echo Request to 10.77.0.1 -> Echo Reply.
    let mut ping = vec![0u8; 60];
    ping[0..6].copy_from_slice(&GATEWAY_MAC);
    ping[6..12].copy_from_slice(&GUEST_MAC);
    ping[12..14].copy_from_slice(&0x0800u16.to_be_bytes());
    let ip = &mut ping[ETHER_HDR_LEN..ETHER_HDR_LEN + 32];
    ip[0] = 0x45;
    ip[2..4].copy_from_slice(&32u16.to_be_bytes());
    ip[8] = 64;
    ip[9] = 1;
    ip[12..16].copy_from_slice(&GUEST_IP);
    ip[16..20].copy_from_slice(&GATEWAY_IP_ADDR);
    let ip_ck = ipv4_checksum(&ip[..20]);
    ip[10..12].copy_from_slice(&ip_ck.to_be_bytes());
    ip[20] = 8; // Echo Request
    ip[24..32].copy_from_slice(b"CRANOS!!");
    let icmp_ck = ipv4_checksum(&ip[20..]);
    ip[22..24].copy_from_slice(&icmp_ck.to_be_bytes());
    bridge.handle_tx_frame(&ping, |_| panic!("gateway ping must stay local"));
    let pong = bridge.pop_local_rx().expect("expected ICMP Echo Reply");
    assert_eq!(pong[ETHER_HDR_LEN + 20], 0);
    assert_eq!(&pong[ETHER_HDR_LEN + 24..ETHER_HDR_LEN + 32], b"CRANOS!!");

    // 4. Trailing Ethernet padding stripped cleanly to IPv4 Total Length before Router.
    let mut padded_syn =
        build_ipv4_tcp_frame((GUEST_IP, 50000), (PUBLIC_PEER, 443), 0x02, 1, &[], true);
    assert_eq!(padded_syn.len(), 54);
    padded_syn.resize(64, 0xEE); // 10 bytes of Ethernet trailer padding
    let mut forwarded_len = 0usize;
    let mut router = Router::for_slot(HOST_LINK, 7, None, 0).unwrap();
    bridge.handle_tx_frame(&padded_syn, |ip_pkt| {
        forwarded_len = ip_pkt.len();
        router.outgoing(ip_pkt, 10).is_some()
    });
    assert_eq!(
        forwarded_len, 40,
        "trailing Ethernet padding must be stripped to IPv4 Total Length"
    );
    assert_eq!(router.sent, 1);

    // 5. Pending lease (`Some(0)` -> callback returns `false`) still completes e1000 TX descriptor!
    let mut nic = VirtualE1000::new(true);
    let mut mem = FlatMem::new(256 * 1024);
    setup_rings(&mut nic, &mut mem, 8, 1 << 26);
    assert!(mem.write_gpa(0x2_0000, &padded_syn));
    let mut tx_d = [0u8; 16];
    tx_d[0..8].copy_from_slice(&0x2_0000u64.to_le_bytes());
    tx_d[8..10].copy_from_slice(&(padded_syn.len() as u16).to_le_bytes());
    tx_d[11] = (1 << 0) | (1 << 3); // EOP | RS
    assert!(mem.write_gpa(0x1000, &tx_d));
    nic.write32(0x3818, 1, &mut mem, |frame| {
        bridge.handle_tx_frame(frame, |_ip| false); // simulates `net::guest::transfer` Some(0)
    });
    let mut tx_after = [0u8; 16];
    assert!(mem.read_gpa(0x1000, &mut tx_after));
    assert_ne!(
        tx_after[12] & 1,
        0,
        "Pending/Some(0) TX must still complete descriptor DD"
    );
    assert_eq!(nic.read32(0x3810), 1);
    assert_eq!(bridge.stats().l3_dropped, 1);
}

#[test]
fn warm_reset_drains_pre_reset_router_replies_without_disturbing_sibling_guest() {
    let mut win_router = Router::for_slot(HOST_LINK, 11, None, 0).unwrap();
    let mut linux_router = Router::for_slot(HOST_LINK, 22, None, 1).unwrap();
    let mut win_bridge = GuestEthBridge::new(GUEST_MAC);

    // Both guests open HTTPS flows to the exact same public peer and source port!
    let win_syn = build_ipv4_tcp_frame((GUEST_IP, 51000), (PUBLIC_PEER, 443), 0x02, 100, &[], true);
    let lin_syn = build_ipv4_tcp_frame((GUEST_IP, 51000), (PUBLIC_PEER, 443), 0x02, 200, &[], true);
    let mut win_wan = win_syn[ETHER_HDR_LEN..].to_vec();
    let mut lin_wan = lin_syn[ETHER_HDR_LEN..].to_vec();
    assert_eq!(win_router.outgoing(&mut win_wan, 1), Some(PUBLIC_PEER));
    assert_eq!(linux_router.outgoing(&mut lin_wan, 1), Some(PUBLIC_PEER));
    let win_mapped = u16::from_be_bytes([win_wan[20], win_wan[21]]);
    let lin_mapped = u16::from_be_bytes([lin_wan[20], lin_wan[21]]);
    assert_ne!(
        win_mapped, lin_mapped,
        "concurrent slots must have disjoint NAT port ranges"
    );

    // Queue one reply on EACH guest router BEFORE Win11 warm-resets.
    let make_wan_reply = |mapped_port: u16, seq: u32| -> Vec<u8> {
        let f = build_ipv4_tcp_frame(
            (PUBLIC_PEER, 443),
            (HOST_LINK.ip, mapped_port),
            0x12,
            seq,
            b"OK",
            true,
        );
        f[ETHER_HDR_LEN..].to_vec()
    };
    assert!(win_router.incoming(&make_wan_reply(win_mapped, 1), 2));
    assert!(linux_router.incoming(&make_wan_reply(lin_mapped, 2), 2));
    assert!(win_router.readable());
    assert!(linux_router.readable());

    // Simulate Win11 warm reset: `lease.reset_session()` + fresh e1000/bridge.
    win_router.reset_session();
    win_bridge.reset();

    // Post-reset Win11 MUST NOT receive the pre-reset queued reply OR a late reply to the old flow!
    assert!(!win_router.readable());
    assert!(win_router.pop().is_none());
    assert!(
        !win_router.incoming(&make_wan_reply(win_mapped, 3), 3),
        "late WAN packet for a pre-reset flow must not match after reset_session"
    );
    assert!(win_router.pop().is_none());

    // Sibling Linux guest MUST STILL receive its queued reply AND continue receiving new replies!
    assert!(linux_router.readable());
    let lin_rx1 = linux_router
        .pop()
        .expect("sibling reply must survive Win11 warm reset");
    assert_eq!(&lin_rx1[40..], b"OK");
    assert!(linux_router.incoming(&make_wan_reply(lin_mapped, 4), 4));
    assert!(linux_router.pop().is_some());

    // Dropping Win11's router (VM stop during traffic) leaves sibling Linux undisturbed.
    drop(win_router);
    assert!(linux_router.incoming(&make_wan_reply(lin_mapped, 5), 5));
    let lin_rx3 = linux_router
        .pop()
        .expect("sibling must stay online after Win11 stop");
    assert_eq!(&lin_rx3[40..], b"OK");
}

#[test]
fn e1000_masked_irq_unmask_icr_clear_and_halted_rx_wakeup_without_tx_or_input() {
    let mut pci = VirtualPciBus::new();
    let mut nic = VirtualE1000::new(true);
    let mut bridge = GuestEthBridge::new(GUEST_MAC);
    let mut ioapic = VirtualIoapic::new(0);
    let mut lapic = VirtualLapic::new(0, 3_000_000_000);
    let _ = lapic.write32(0xF0, 0x1FF, 0); // Enable LAPIC via Spurious Vector Register
    let mut lapic_irr = [0u64; 4];
    let mut hlt = VcpuHltController::new();
    let mut mem = FlatMem::new(128 * 1024);
    setup_rings(&mut nic, &mut mem, 8, 1 << 26); // SECRC=1

    // Configure IOAPIC GSI 16 -> level-triggered vector 0x52.
    let reg_lo = 0x10u32 + u32::from(VIRTUAL_E1000_GSI) * 2;
    ioapic.write32(0x00, reg_lo + 1);
    ioapic.write32(0x10, 0);
    ioapic.write32(0x00, reg_lo);
    let _ = ioapic.write32(0x10, (1 << 15) | 0x52);

    let sync_irq = |pci: &mut VirtualPciBus,
                    nic: &VirtualE1000,
                    ioapic: &mut VirtualIoapic,
                    irr: &mut [u64; 4]| {
        let level = pci.recompute_e1000_irq(nic.irq_asserted());
        if let Some(deliv) = ioapic.set_irq(VIRTUAL_E1000_GSI, level) {
            set_irr_bit(irr, deliv.vector);
        }
    };

    let sample_ip = build_ipv4_tcp_frame(
        (PUBLIC_PEER, 443),
        (GUEST_IP, 52000),
        0x18,
        1,
        b"hello",
        true,
    );
    let rx1 = bridge.wrap_ipv4_rx(&sample_ip[ETHER_HDR_LEN..]).unwrap();
    let rx2 = bridge.wrap_ipv4_rx(&sample_ip[ETHER_HDR_LEN..]).unwrap();

    // 1. Masked interrupt (`IMS == 0`): RX #1 latches ICR_RXT0 WITHOUT asserting IRQ!
    assert_eq!(nic.read32(0x00D0), 0);
    assert!(nic.receive_frame(&rx1, &mut mem));
    assert!(!nic.irq_asserted());
    sync_irq(&mut pci, &nic, &mut ioapic, &mut lapic_irr);
    assert_eq!(lapic_irr, [0; 4]);

    // 2. Unmask `IMS = ICR_RXT0`: immediately asserts GSI 16 -> vector 0x52!
    nic.write32(0x00D0, ICR_RXT0, &mut mem, |_| {});
    assert!(nic.irq_asserted());
    sync_irq(&mut pci, &nic, &mut ioapic, &mut lapic_irr);
    assert_ne!(lapic_irr[1] & (1u64 << (0x52 - 64)), 0);

    // Deliver vector 0x52 to guest, guest reads ICR (clears cause -> deasserts GSI 16), then EOI!
    let act = hlt.prepare_entry(&mut lapic, &mut lapic_irr, 0x200, 0, false);
    assert_eq!(
        act,
        VcpuEntryAction::Run {
            inject_vector: Some(0x52),
            arm_vintr: None,
        }
    );
    let icr = nic.read32(0x00C0);
    assert_eq!(
        icr & (ICR_INT_ASSERTED | ICR_RXT0),
        ICR_INT_ASSERTED | ICR_RXT0
    );
    assert!(!nic.irq_asserted());
    sync_irq(&mut pci, &nic, &mut ioapic, &mut lapic_irr);
    // EOI must NOT retrigger since GSI 16 is now deasserted!
    assert!(ioapic.eoi(0x52).is_none());
    let _ = lapic.write32(0xB0, 0, 100);
    assert_eq!(lapic_irr, [0; 4]);

    // 3. Guest executes HLT (idle, zero guest TX, zero pointer events).
    hlt.on_vmexit_hlt();
    assert_eq!(
        hlt.prepare_entry(&mut lapic, &mut lapic_irr, 0x200, 0, false),
        VcpuEntryAction::StayHalted
    );

    // 4. RX #2 arrives while guest is halted -> MUST assert GSI 16 and wake HLT immediately!
    assert!(nic.receive_frame(&rx2, &mut mem));
    assert!(nic.irq_asserted());
    sync_irq(&mut pci, &nic, &mut ioapic, &mut lapic_irr);
    assert_eq!(
        hlt.prepare_entry(&mut lapic, &mut lapic_irr, 0x200, 0, false),
        VcpuEntryAction::Run {
            inject_vector: Some(0x52),
            arm_vintr: None,
        }
    );
    assert_eq!(
        nic.read32(0x2810),
        2,
        "both RX frames must have advanced RDH"
    );
    let _ = ICR_TXDW; // keep import exercised
}

#[test]
fn e1000_bus_master_gates_tx_rx_dma_independently_of_mmio_io_and_completes_once_on_enable() {
    let mut pci = VirtualPciBus::new();
    let mut nic = VirtualE1000::new(true);
    let mut bridge = GuestEthBridge::new(GUEST_MAC);
    let mut mem = FlatMem::new(256 * 1024);
    setup_rings(&mut nic, &mut mem, 8, 1 << 26);

    // Disable PCI Bus Master Enable (bit 2) while leaving MEM_ENABLE and IO_ENABLE active.
    let cmd = pci.read_ecam((5u64 << 15) | 0x04, 2) as u16;
    pci.write_ecam((5u64 << 15) | 0x04, 2, u32::from(cmd & !PCI_CMD_BUS_MASTER));
    assert!(!pci.e1000_bus_master());
    assert_ne!(
        pci.e1000_bar(),
        0,
        "MMIO BAR0 stays active while bus mastering is off"
    );
    assert_ne!(
        pci.e1000_io_bar(),
        0,
        "I/O BAR2 stays active while bus mastering is off"
    );

    let mut sent = Vec::new();
    nic.set_bus_master(false, &mut mem, |f| sent.push(f.to_vec()));
    assert!(!nic.bus_master_enabled());

    // MMIO and BAR2 I/O register accesses still function normally while bus mastering is off.
    nic.io_write32(0, 0x00D0, &mut mem, |_| {});
    nic.io_write32(4, ICR_TXDW | ICR_RXT0, &mut mem, |_| {});
    assert_eq!(nic.read32(0x00D0), ICR_TXDW | ICR_RXT0);

    // Post one TX descriptor (`TDT = 1`) and attempt one RX delivery while bus mastering is off.
    let tx_pkt = build_ipv4_tcp_frame((GUEST_IP, 54000), (PUBLIC_PEER, 443), 0x02, 1, &[], true);
    assert!(mem.write_gpa(0x3_0000, &tx_pkt));
    let mut tx_d = [0u8; 16];
    tx_d[0..8].copy_from_slice(&0x3_0000u64.to_le_bytes());
    tx_d[8..10].copy_from_slice(&(tx_pkt.len() as u16).to_le_bytes());
    tx_d[11] = (1 << 0) | (1 << 3); // EOP | RS
    assert!(mem.write_gpa(0x1000, &tx_d));
    nic.write32(0x3818, 1, &mut mem, |f| sent.push(f.to_vec()));

    let rx_src = build_ipv4_tcp_frame((PUBLIC_PEER, 443), (GUEST_IP, 54000), 0x12, 1, b"hi", true);
    let rx_frame = bridge.wrap_ipv4_rx(&rx_src[ETHER_HDR_LEN..]).unwrap();
    assert!(
        !nic.can_receive_frame(),
        "RX pump must stall while bus mastering is off"
    );
    assert!(!nic.receive_frame(&rx_frame, &mut mem));

    // Zero DMA progress occurred while bus mastering was disabled.
    assert!(sent.is_empty());
    assert_eq!(
        nic.read32(0x3810),
        0,
        "TDH must stay 0 while bus mastering is off"
    );
    assert_eq!(
        nic.read32(0x2810),
        0,
        "RDH must stay 0 while bus mastering is off"
    );
    let mut tx_check = [0u8; 16];
    assert!(mem.read_gpa(0x1000, &mut tx_check));
    assert_eq!(
        tx_check[12] & 1,
        0,
        "DD must stay 0 while bus mastering is off"
    );
    assert_eq!(
        nic.read32(0x00C0),
        0,
        "no spurious TX/RX/RXO causes while bus mastering is off"
    );

    // Re-enable PCI Bus Master Enable WITHOUT another TDT or RDT write -> completes ONCE!
    pci.write_ecam((5u64 << 15) | 0x04, 2, u32::from(cmd | PCI_CMD_BUS_MASTER));
    assert!(pci.e1000_bus_master());
    nic.set_bus_master(true, &mut mem, |f| sent.push(f.to_vec()));
    assert_eq!(
        sent.len(),
        1,
        "posted TX must complete once when bus mastering enables"
    );
    assert_eq!(nic.read32(0x3810), 1);
    assert!(mem.read_gpa(0x1000, &mut tx_check));
    assert_ne!(tx_check[12] & 1, 0);
    assert!(
        nic.take_rx_refilled(),
        "enabling bus mastering with posted RX ring flags RX refill"
    );
    assert!(nic.can_receive_frame());
    assert!(nic.receive_frame(&rx_frame, &mut mem));
    assert_eq!(nic.read32(0x2810), 1);

    // Redundant `set_bus_master(true)` must NOT duplicate TX completion or RX refill.
    nic.set_bus_master(true, &mut mem, |f| sent.push(f.to_vec()));
    assert_eq!(sent.len(), 1);
    assert!(!nic.take_rx_refilled());
}

#[test]
fn guest_net_recovery_bounds_retries_and_raises_lsc_on_link_return() {
    let mut nic = VirtualE1000::new(false);
    let mut mem = FlatMem::new(64 * 1024);
    nic.write32(0x00D0, ICR_LSC, &mut mem, |_| {});
    assert!(!nic.link_up());
    assert_eq!(nic.read32(0x0008) & (1 << 1), 0);

    // 1. Offline initial boot: backs off for the full 1 s interval before probing again.
    let mut rec = GuestNetRecovery::new(DEFAULT_NET_RECOVERY_INTERVAL_NS);
    let t0 = 10_000_000_000u64;
    rec.note_initial(t0, false);
    assert_eq!(rec.recoveries(), 0);
    assert_eq!(rec.next_retry_ns(), t0 + DEFAULT_NET_RECOVERY_INTERVAL_NS);
    assert!(!rec.should_retry(t0 + 500_000_000, false));
    assert!(rec.should_retry(t0 + DEFAULT_NET_RECOVERY_INTERVAL_NS, false));
    // Immediately after a probe attempt, wait another interval before probing again.
    assert!(!rec.should_retry(t0 + DEFAULT_NET_RECOVERY_INTERVAL_NS + 1, false));
    assert_eq!(
        rec.next_retry_ns(),
        t0 + 2 * DEFAULT_NET_RECOVERY_INTERVAL_NS,
        "a try moves the next one"
    );

    // Late host network startup succeeds -> recovers lease and raises ICR_LSC!
    rec.note_recovered();
    nic.set_link_up(true);
    assert_eq!(rec.recoveries(), 1);
    assert!(nic.link_up());
    assert_ne!(nic.read32(0x0008) & (1 << 1), 0);
    assert!(nic.irq_asserted());
    assert_eq!(nic.read32(0x00C0), ICR_INT_ASSERTED | ICR_LSC);
    assert!(!rec.should_retry(t0 + 10 * DEFAULT_NET_RECOVERY_INTERVAL_NS, true));

    // 2. Mid-session cable unplug / lease loss -> link down + ICR_LSC, bounded backoff, recovery #2.
    let t1 = t0 + 5 * DEFAULT_NET_RECOVERY_INTERVAL_NS;
    rec.note_lost(t1);
    nic.set_link_up(false);
    assert_eq!(nic.read32(0x00C0), ICR_INT_ASSERTED | ICR_LSC);
    assert!(!rec.should_retry(t1 + 999_999_999, false));
    assert!(rec.should_retry(t1 + DEFAULT_NET_RECOVERY_INTERVAL_NS, false));
    rec.note_recovered();
    nic.set_link_up(true);
    assert_eq!(rec.recoveries(), 2);
    assert_eq!(nic.read32(0x00C0), ICR_INT_ASSERTED | ICR_LSC);
}

fn paused_driver(itr: u32, access_ns: u64) -> (u64, u64) {
    let mut mem = FlatMem::new(128 * 1024);
    let mut nic = VirtualE1000::with_mac(GUEST_MAC, true);
    nic.write32(0x00C4, itr, &mut mem, |_| {});
    nic.write32(0x00D0, ICR_RXT0, &mut mem, |_| {});
    nic.write32(0x00C8, ICR_RXT0, &mut mem, |_| {});
    let (mut now, mut rest) = (0, 0);
    let end = 1_000_000_000;
    while now < end {
        if !nic.irq_line(now) {
            // The thread that ends the pause works until the next interrupt.
            let next = nic.irq_due_ns().expect("the driver asked for an interrupt");
            assert!(
                next > now,
                "an interrupt that waits has a time in the future"
            );
            rest += next - now;
            now = next;
            continue;
        }
        let mut step = |nic: &mut VirtualE1000, write: Option<(u64, u32)>| {
            now += access_ns;
            match write {
                Some((register, value)) => nic.write32(register, value, &mut mem, |_| {}),
                None => assert!(nic.read32(0x00C0) <= ICR_INT_ASSERTED | ICR_RXT0),
            }
            nic.irq_line(now);
        };
        step(&mut nic, None);
        step(&mut nic, Some((0x00D8, u32::MAX)));
        step(&mut nic, None);
        step(&mut nic, Some((0x00C8, ICR_RXT0)));
        step(&mut nic, Some((0x00D0, ICR_RXT0)));
    }
    (rest, nic.total_irqs())
}

#[test]
fn a_paused_driver_leaves_time_for_the_rest_of_windows() {
    // 2 us for one use of a register as on the hardware, 14 us as in a guest inside a guest.
    let (rest, irqs) = paused_driver(0, 2_000);
    assert!(rest > 900_000_000, "{rest} ns");
    assert!(
        (7_000..=7_813).contains(&irqs),
        "{irqs} interrupts in one second"
    );
    let (rest, _) = paused_driver(0, 14_000);
    assert!(rest > 400_000_000, "{rest} ns");
    // The driver wants at most 2000 interrupts each second.
    let (_, irqs) = paused_driver(1953, 2_000);
    assert!(
        (1_900..=2_001).contains(&irqs),
        "{irqs} interrupts in one second"
    );
}

#[test]
fn an_interrupt_after_a_quiet_time_comes_at_once_and_no_one_is_lost() {
    let mut mem = FlatMem::new(128 * 1024);
    let mut nic = VirtualE1000::with_mac(GUEST_MAC, true);
    nic.write32(0x00D0, ICR_RXT0, &mut mem, |_| {});
    assert!(!nic.irq_line(5));
    assert_eq!(nic.irq_due_ns(), None);
    nic.write32(0x00C8, ICR_RXT0, &mut mem, |_| {});
    assert!(nic.irq_line(10), "the first one waits for nothing");
    // The line stays high until the guest takes the interrupt.
    assert!(nic.irq_line(1_000_000));
    let _ = nic.read32(0x00C0);
    assert!(!nic.irq_line(1_000_100));
    // The next one waits, and its cause stays.
    nic.write32(0x00C8, ICR_RXT0, &mut mem, |_| {});
    assert!(!nic.irq_line(1_000_200));
    assert_eq!(nic.irq_due_ns(), Some(1_128_100));
    assert!(!nic.irq_line(1_128_099));
    assert!(nic.irq_line(1_128_100));
    assert_eq!(nic.irq_due_ns(), None);
    assert_eq!(nic.read32(0x00C0) & ICR_RXT0, ICR_RXT0);
    // A guest that forbids interrupts gets none of the waiting ones.
    assert!(!nic.irq_line(1_128_200));
    nic.write32(0x00C8, ICR_RXT0, &mut mem, |_| {});
    nic.write32(0x00D8, u32::MAX, &mut mem, |_| {});
    assert_eq!(nic.irq_due_ns(), None);
    assert!(!nic.irq_line(9_000_000));
    // A copy of the card starts with a free line and gives the interrupt that waits.
    nic.write32(0x00D0, ICR_RXT0, &mut mem, |_| {});
    let mut copy = VirtualE1000::decode_snapshot(&nic.encode_snapshot()).unwrap();
    assert!(copy.irq_line(1));
}
