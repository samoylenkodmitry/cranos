//! Pure bare-metal Gigabit Ethernet driver & raw network stack for CranOS.
//!
//! Hardware drivers (zero Linux, polling DMA rings in PAT-UC MMIO):
//! - Realtek `RTL8111/8168/8211/8411` (`10ec:8168` / `8169` / `8136`, BAR2 64-bit MMIO)
//! - Intel `e1000` (`8086:100E` / `100F` / `1004` / `10D3`, BAR0 MMIO; works in QEMU & bare metal)
//!
//! Raw protocol suite:
//! - Ethernet II, ARP responder + `/24` LAN ARP scanner
//! - IPv4 + ICMP Echo responder + microsecond TSC ping
//! - UDP + automatic DHCPv4 client + DNS A-record resolver
//! - Raw TCP SYN port scanner, HTTP/1.1 GET client, raw wire packet sniffer
//! - Always-on bare-metal HTTP/1.1 + OpenAI-compatible LAN API server on port `8080`
//!   (`/health`, `/sys`, `/v1/models`, `POST /v1/chat/completions`).

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write as _;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, fence};

use cranos_runtime::http_wire::{
    ApiNetIrqSummary, InterfaceJsonRow, MAX_ETH_FRAME, MAX_ICMP_PAYLOAD, StackStr, UdpFrameSpec,
    append_chunked_frame, append_http_response_head, build_icmp_echo_reply_into,
    build_udp_ipv4_eth_frame_into, check_bearer_auth as wire_check_bearer_auth,
    extract_json_object_field_ref, format_ipv4_buf, format_mac_buf, parse_http_request_line,
    query_param_cow, url_decode_cow, write_interface_json, write_ipv4, write_json_escaped,
    write_mac,
};
use cranos_runtime::kernel_net_process_hotpath::{
    ARP_ETH_FRAME_LEN, ArpFrameSpec, DhcpReplySpec, ETH_TYPE_WOL, Ipv4RawFrameSpec, NicInfoBlock,
    PING_ICMP_LEN, TcpEthFrameSpec, WOL_MAGIC_LEN, build_arp_eth_frame_into, build_eth_frame_into,
    build_http_get_request_into, build_icmp_echo_request_into, build_ipv4_raw_eth_frame_into,
    build_tcp_ipv4_eth_frame_into, build_wol_magic_into, extract_json_uint_ref, parse_arp_packet,
    parse_boot_hex_u16, parse_dhcp_reply_frame, parse_http_get_url, parse_icmp_ipv4_frame,
    parse_ipv4_addr, parse_ipv4_packet, parse_mac_addr, parse_tcp_ipv4_frame, parse_tcp_mss_option,
    write_api_net_prefix_into, write_arp_scan_line_into, write_dhcp_audit_line_into,
    write_dir_list_entry_into, write_dir_list_header_into, write_disk_raw_headers_into,
    write_fs_range_headers_into, write_iface_name_into, write_json_error_into,
    write_json_ok_error_into, write_json_ok_error_squote_into, write_model_row_json_into,
    write_nic_info_block_into, write_serde_error_json_into, write_sniff_frame_desc_into,
    write_vr_game_entry_json_into, write_wol_status_into,
};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    NetRoutableSummary, write_net_arp_resolve_err_into, write_net_boot_disk_err_json_into,
    write_net_clipboard_approve_json_into, write_net_clipboard_gen_json_into,
    write_net_clipboard_policy_json_into, write_net_http_get_fallback_into,
    write_net_ping_summary_into, write_net_summary_routable_into,
    write_net_summary_unroutable_into, write_net_tcp_refused_err_into,
    write_net_tcp_scan_summary_into, write_net_tcp_timeout_err_into,
};
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::{
    parse_net_clipboard_req, parse_net_opt_bool_field, parse_net_opt_str_field,
    parse_net_snapshot_app_req, parse_net_storage_vfs_req, parse_net_uefi_launch_app_req,
    parse_net_vulkan_venus_req, parse_net_zygote_kill_req, parse_net_zygote_spawn_req,
    parse_net_zygote_stop_req, parse_net_zygote_warm_req,
};
use cranos_runtime::net_irq::{
    ArmOutcome, E1000_IMS_MASK_RX, E1000_ITR_250US, E1000_REG_ICR, E1000_REG_IMC, E1000_REG_IMS,
    E1000_REG_ITR, E1000_REG_RADV, E1000_REG_RDTR, IrqMode, NicIrqOps, NicIrqState, NicIrqStats,
    RTL8168_INTR_MASK_RX, RTL8168_INTR_MITIGATE_IMMEDIATE, RTL8168_REG_INTR_MASK,
    RTL8168_REG_INTR_MITIGATE, RTL8168_REG_INTR_STATUS, e1000_status_has_rx_irq,
    rtl8168_status_has_rx_irq,
};
use cranos_runtime::openai_sse::{push_json_escape_strict, push_u64_dec};
use cranos_runtime::process::is_device_range;
use cranos_runtime::session_end::Goal;

use crate::cpu;
use crate::fb;
use crate::kprintln;
use crate::mem;
use crate::nvme;
use crate::pci::{self, pci_read32, pci_write32};
use crate::power;
use crate::sync::SpinMutex;
pub use cranos_runtime::net_iface::{
    EgressRoute, IfaceId, Ipv4Lease, LinkKind, NetRouter, UdpDatagram, UdpSubId,
};

const RING_SIZE: usize = 256;
const BUF_SIZE: usize = 2048;
const RTL_RX_BUF_STRIDE: usize = 16384;
const RTL_RX_BUF_LIMIT: u32 = 0x3FFF; // Exact Linux r8169 R8169_RX_BUF_SIZE (SZ_16K - 1)
const API_PORT: u16 = 8080;
const VNC_PORT: u16 = 5900;
pub const CRANVR_PORT: u16 = 9950;
pub const CRANVR_MEDIA_PORT: u16 = 9951;

static LISTENERS_ENABLED: AtomicBool = AtomicBool::new(false);

/// Enables incoming HTTP API, VNC, and CranVR TCP listeners once deferred storage and
/// interface discovery has finished, while allowing early DHCP and guest egress immediately.
pub fn enable_listeners() {
    LISTENERS_ENABLED.store(true, Ordering::Release);
}
const TCP_MSS: usize = 1460;
const MAX_TCP_CONNS: usize = 24;
const TX_DOORBELL_BATCH: usize = 16;
const MAX_VR_EVENTS: usize = 1024;
const MAX_UDP_SUB_QUEUE: usize = 512;
const VR_TCP_MAX_TX_BUF: usize = 4 * 1024 * 1024;

/// Inbound IPv4 TCP control events delivered to CranOS's bare-metal CranVR host (`vr_host.rs`).
/// UDP discovery and media datagrams are delivered via the generic `subscribe_udp` / `drain_udp`
/// API instead of hardcoded service hooks in the L2/L3 receive path.
#[allow(clippy::enum_variant_names)]
pub enum VrNetEvent {
    TcpAccepted {
        iface: IfaceId,
        link_kind: LinkKind,
        conn_id: u32,
        peer_ip: [u8; 4],
        peer_mac: [u8; 6],
    },
    TcpData {
        conn_id: u32,
        data: Vec<u8>,
    },
    TcpClosed {
        conn_id: u32,
    },
}

const ETH_TYPE_IPV4: u16 = 0x0800;
const ETH_TYPE_ARP: u16 = 0x0806;
const IP_PROTO_ICMP: u8 = 1;
const IP_PROTO_TCP: u8 = 6;
const IP_PROTO_UDP: u8 = 17;

const TCP_FIN: u8 = 0x01;
const TCP_SYN: u8 = 0x02;
const TCP_RST: u8 = 0x04;
const TCP_PSH: u8 = 0x08;
const TCP_ACK: u8 = 0x10;

// ============================================================================
// PCI & MMIO Low-Level Helpers
// ============================================================================

fn read_mmio_bar(bus: u8, dev: u8, func: u8, reg: u8) -> u64 {
    let lo = pci_read32(bus, dev, func, reg);
    if lo == 0 || lo == 0xFFFF_FFFF || (lo & 1) != 0 {
        return 0;
    }
    let is_64 = ((lo >> 1) & 0x3) == 2;
    let hi = if is_64 && reg <= 0x20 {
        pci_read32(bus, dev, func, reg + 4) as u64
    } else {
        0
    };
    (hi << 32) | ((lo & !0xF) as u64)
}

#[inline]
fn r8(base: u64, off: usize) -> u8 {
    unsafe { ((base as usize + off) as *const u8).read_volatile() }
}
#[inline]
fn w8(base: u64, off: usize, v: u8) {
    unsafe { ((base as usize + off) as *mut u8).write_volatile(v) }
}
#[inline]
fn r16(base: u64, off: usize) -> u16 {
    unsafe { ((base as usize + off) as *const u16).read_volatile() }
}
#[inline]
fn w16(base: u64, off: usize, v: u16) {
    unsafe { ((base as usize + off) as *mut u16).write_volatile(v) }
}
#[inline]
fn r32(base: u64, off: usize) -> u32 {
    unsafe { ((base as usize + off) as *const u32).read_volatile() }
}
#[inline]
fn w32(base: u64, off: usize, v: u32) {
    unsafe { ((base as usize + off) as *mut u32).write_volatile(v) }
}

// ============================================================================
// NIC Drivers: Realtek RTL8168 & Intel e1000
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
struct RtlDesc {
    opts1: u32,
    opts2: u32,
    addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct E1000RxDesc {
    addr: u64,
    length: u16,
    checksum: u16,
    status: u8,
    errors: u8,
    special: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct E1000TxDesc {
    addr: u64,
    length: u16,
    cso: u8,
    cmd: u8,
    status: u8,
    css: u8,
    special: u16,
}

pub(crate) trait NetDevice: Send {
    fn driver_name(&self) -> &'static str;
    fn link_kind(&self) -> LinkKind;
    fn pci_loc(&self) -> (u8, u8, u8);
    fn pci_ids(&self) -> (u16, u16);
    fn mmio_base(&self) -> u64;
    fn mac(&self) -> [u8; 6];
    fn link_status(&self) -> (bool, u32, bool);
    fn link_epoch(&self) -> u64 {
        0
    }
    fn set_promisc(&self, enable: bool);
    fn send_frame(&mut self, frame: &[u8]) -> bool;
    fn send_frame_queued(&mut self, frame: &[u8]) -> bool {
        self.send_frame(frame)
    }
    fn flush_tx(&mut self) {}
    fn recv_frame(&mut self, out: &mut [u8]) -> Option<usize>;
    fn counters(&self) -> (u64, u64);
    fn irq_stats(&self) -> NicIrqStats {
        NicIrqStats::default()
    }
    fn arm_rx_irq_for_idle(&mut self) -> ArmOutcome {
        ArmOutcome::NotCapable
    }
    fn disarm_rx_irq_on_wake(&mut self, _irq_fired: bool) -> bool {
        false
    }
    fn suspend_rx_irq(&mut self) {}
    fn shutdown_dma(&self);
    fn resume_dma(&mut self, _pml4_phys: u64) -> bool {
        false
    }
}

#[derive(Clone, Copy)]
enum NicKind {
    Rtl8168,
    E1000,
}

#[derive(Clone, Copy)]
struct NicHwRegView {
    kind: NicKind,
    mmio: u64,
    rx_ring: u64,
    rx_cur: usize,
}

impl NicIrqOps for NicHwRegView {
    fn clear_hw_irq_status(&self) {
        match self.kind {
            NicKind::Rtl8168 => w16(self.mmio, RTL8168_REG_INTR_STATUS, 0xFFFF),
            NicKind::E1000 => {
                let _ = r32(self.mmio, E1000_REG_ICR);
            }
        }
    }

    fn mask_hw_rx_irq(&self) {
        match self.kind {
            NicKind::Rtl8168 => {
                w16(self.mmio, RTL8168_REG_INTR_MASK, 0x0000);
                let _ = r16(self.mmio, RTL8168_REG_INTR_MASK);
            }
            NicKind::E1000 => {
                w32(self.mmio, E1000_REG_IMC, u32::MAX);
                let _ = r32(self.mmio, E1000_REG_IMS);
            }
        }
    }

    fn unmask_hw_rx_irq_and_flush(&self) {
        match self.kind {
            NicKind::Rtl8168 => {
                w16(self.mmio, RTL8168_REG_INTR_MASK, RTL8168_INTR_MASK_RX);
                let _ = r16(self.mmio, RTL8168_REG_INTR_MASK);
            }
            NicKind::E1000 => {
                w32(self.mmio, E1000_REG_IMS, E1000_IMS_MASK_RX);
                let _ = r32(self.mmio, E1000_REG_IMS);
            }
        }
        fence(Ordering::SeqCst);
    }

    fn has_pending_rx_descriptor(&self) -> bool {
        match self.kind {
            NicKind::Rtl8168 => {
                let desc = unsafe { (self.rx_ring as *const RtlDesc).add(self.rx_cur) };
                let opts1 = unsafe { core::ptr::read_volatile(&(*desc).opts1) };
                (opts1 & (1u32 << 31)) == 0
            }
            NicKind::E1000 => {
                let desc = unsafe { (self.rx_ring as *const E1000RxDesc).add(self.rx_cur) };
                let status = unsafe { core::ptr::read_volatile(&(*desc).status) };
                (status & 0x01) != 0
            }
        }
    }

    fn mask_and_check_rx_irq_cause(&self) -> bool {
        match self.kind {
            NicKind::Rtl8168 => {
                w16(self.mmio, RTL8168_REG_INTR_MASK, 0x0000);
                let _ = r16(self.mmio, RTL8168_REG_INTR_MASK);
                let isr = r16(self.mmio, RTL8168_REG_INTR_STATUS);
                w16(self.mmio, RTL8168_REG_INTR_STATUS, 0xFFFF);
                rtl8168_status_has_rx_irq(isr) || self.has_pending_rx_descriptor()
            }
            NicKind::E1000 => {
                w32(self.mmio, E1000_REG_IMC, u32::MAX);
                let _ = r32(self.mmio, E1000_REG_IMS);
                let icr = r32(self.mmio, E1000_REG_ICR);
                e1000_status_has_rx_irq(icr) || self.has_pending_rx_descriptor()
            }
        }
    }
}

struct NicHw {
    kind: NicKind,
    name: &'static str,
    pci_loc: (u8, u8, u8),
    pci_bars: [u32; 6],
    vendor: u16,
    device: u16,
    mmio: u64,
    mac: [u8; 6],
    rx_ring: u64,
    tx_ring: u64,
    rx_bufs: u64,
    tx_bufs: u64,
    rx_buf_stride: usize,
    rx_cur: usize,
    tx_cur: usize,
    tx_pending: usize,
    tx_packets: u64,
    rx_packets: u64,
    irq: NicIrqState,
}

fn read_pci_bars(bus: u8, dev: u8, func: u8) -> [u32; 6] {
    let mut bars = [0u32; 6];
    for (i, slot) in bars.iter_mut().enumerate() {
        *slot = pci_read32(bus, dev, func, 0x10 + (i as u8) * 4);
    }
    bars
}

fn restore_pci_bars_and_enable(bus: u8, dev: u8, func: u8, bars: &[u32; 6]) {
    for (i, &saved) in bars.iter().enumerate() {
        if saved == 0 || saved == 0xFFFF_FFFF {
            continue;
        }
        let reg = 0x10 + (i as u8) * 4;
        let cur = pci_read32(bus, dev, func, reg);
        if (cur & !0xF) == 0 {
            pci_write32(bus, dev, func, reg, saved);
        }
    }
    let cmd = pci_read32(bus, dev, func, 0x04) & 0xFFFF;
    pci_write32(bus, dev, func, 0x04, (cmd | 0x06) | (1 << 10));
}

impl NicHw {
    fn link_status(&self) -> (bool, u32, bool) {
        match self.kind {
            NicKind::Rtl8168 => {
                let st = r8(self.mmio, 0x6C);
                let up = (st & 0x02) != 0;
                let mbps = if (st & 0x10) != 0 {
                    1000
                } else if (st & 0x08) != 0 {
                    100
                } else if (st & 0x04) != 0 {
                    10
                } else {
                    0
                };
                let full = (st & 0x01) != 0;
                (up, mbps, full)
            }
            NicKind::E1000 => {
                let st = r32(self.mmio, 0x0008);
                let up = (st & 0x02) != 0;
                let mbps = match (st >> 6) & 0x3 {
                    2 | 3 => 1000,
                    1 => 100,
                    _ => 10,
                };
                let full = (st & 0x01) != 0;
                (up, mbps, full)
            }
        }
    }

    fn set_promisc(&self, enable: bool) {
        match self.kind {
            NicKind::Rtl8168 => {
                let mut rcr = r32(self.mmio, 0x44);
                if enable {
                    rcr |= 0x01;
                } else {
                    rcr &= !0x01;
                }
                w32(self.mmio, 0x44, rcr);
            }
            NicKind::E1000 => {
                let mut rctl = r32(self.mmio, 0x0100);
                if enable {
                    rctl |= (1 << 3) | (1 << 4); // UPE | MPE
                } else {
                    rctl &= !((1 << 3) | (1 << 4));
                }
                w32(self.mmio, 0x0100, rctl);
            }
        }
    }

    fn flush_tx(&mut self) {
        if self.tx_pending == 0 {
            return;
        }
        fence(Ordering::SeqCst);
        match self.kind {
            NicKind::Rtl8168 => w8(self.mmio, 0x38, 0x40), // NPQ TX doorbell
            NicKind::E1000 => w32(self.mmio, 0x3818, self.tx_cur as u32), // TDT
        }
        self.tx_pending = 0;
    }

    fn send_frame_queued(&mut self, frame: &[u8]) -> bool {
        if frame.len() < 14 || frame.len() > 1518 {
            return false;
        }
        let send_len = frame.len().max(60);
        match self.kind {
            NicKind::Rtl8168 => {
                let desc = unsafe { (self.tx_ring as *mut RtlDesc).add(self.tx_cur) };
                if (unsafe { core::ptr::read_volatile(&(*desc).opts1) } & (1u32 << 31)) != 0 {
                    // Never spin-wait on Core 0 when the TX ring is full; flush pending frames
                    // and let `send_queued` resume on the next poll without stalling the desktop.
                    self.flush_tx();
                    return false;
                }
                let buf = (self.tx_bufs as usize + self.tx_cur * BUF_SIZE) as *mut u8;
                unsafe {
                    core::ptr::copy_nonoverlapping(frame.as_ptr(), buf, frame.len());
                    if send_len > frame.len() {
                        core::ptr::write_bytes(buf.add(frame.len()), 0, send_len - frame.len());
                    }
                    let eor = if self.tx_cur + 1 == RING_SIZE {
                        1u32 << 30
                    } else {
                        0
                    };
                    core::ptr::write_volatile(&mut (*desc).opts2, 0);
                    core::ptr::write_volatile(&mut (*desc).addr, buf as u64);
                    fence(Ordering::Release);
                    // OWN (31) | EOR (30) | FS (29) | LS (28) | len
                    core::ptr::write_volatile(
                        &mut (*desc).opts1,
                        (1u32 << 31) | eor | (1u32 << 29) | (1u32 << 28) | (send_len as u32),
                    );
                }
                self.tx_cur = (self.tx_cur + 1) % RING_SIZE;
                self.tx_packets += 1;
                self.tx_pending += 1;
                if self.tx_pending >= TX_DOORBELL_BATCH {
                    self.flush_tx();
                }
                true
            }
            NicKind::E1000 => {
                let next_cur = (self.tx_cur + 1) % RING_SIZE;
                let desc = unsafe { (self.tx_ring as *mut E1000TxDesc).add(self.tx_cur) };
                let next_desc = unsafe { (self.tx_ring as *mut E1000TxDesc).add(next_cur) };
                // Leave one sentinel descriptor free so TDT never wraps onto TDH.
                if (unsafe { core::ptr::read_volatile(&(*desc).status) } & 0x01) == 0
                    || (unsafe { core::ptr::read_volatile(&(*next_desc).status) } & 0x01) == 0
                {
                    self.flush_tx();
                    return false;
                }
                let buf = (self.tx_bufs as usize + self.tx_cur * BUF_SIZE) as *mut u8;
                unsafe {
                    core::ptr::copy_nonoverlapping(frame.as_ptr(), buf, frame.len());
                    if send_len > frame.len() {
                        core::ptr::write_bytes(buf.add(frame.len()), 0, send_len - frame.len());
                    }
                    desc.write_volatile(E1000TxDesc {
                        addr: buf as u64,
                        length: send_len as u16,
                        cso: 0,
                        cmd: 0x0B, // EOP | IFCS | RS
                        status: 0,
                        css: 0,
                        special: 0,
                    });
                }
                self.tx_cur = next_cur;
                self.tx_packets += 1;
                self.tx_pending += 1;
                if self.tx_pending >= TX_DOORBELL_BATCH {
                    self.flush_tx();
                }
                true
            }
        }
    }

    fn send_frame(&mut self, frame: &[u8]) -> bool {
        if !self.send_frame_queued(frame) {
            return false;
        }
        self.flush_tx();
        true
    }

    fn recv_frame(&mut self, out: &mut [u8]) -> Option<usize> {
        match self.kind {
            NicKind::Rtl8168 => {
                // Check descriptor ownership in host RAM first to avoid non-posted PCIe MMIO reads
                // on every idle RX poll.
                let desc = unsafe { (self.rx_ring as *mut RtlDesc).add(self.rx_cur) };
                let opts1 = unsafe { core::ptr::read_volatile(&(*desc).opts1) };
                if (opts1 & (1u32 << 31)) != 0 {
                    return None; // Still owned by NIC
                }
                let isr = r16(self.mmio, 0x3E);
                if isr != 0 {
                    w16(self.mmio, 0x3E, isr);
                }
                let has_err = (opts1 & (1u32 << 21)) != 0;
                let raw_len = (opts1 & 0x3FFF) as usize;
                let copy_len = if !has_err && raw_len >= 18 {
                    (raw_len - 4).min(out.len())
                } else {
                    0
                };
                if copy_len > 0 {
                    let buf =
                        (self.rx_bufs as usize + self.rx_cur * self.rx_buf_stride) as *const u8;
                    fence(Ordering::SeqCst);
                    unsafe { core::ptr::copy_nonoverlapping(buf, out.as_mut_ptr(), copy_len) };
                    self.rx_packets += 1;
                }
                let eor = if self.rx_cur + 1 == RING_SIZE {
                    1u32 << 30
                } else {
                    0
                };
                let buf_addr = self.rx_bufs + (self.rx_cur * self.rx_buf_stride) as u64;
                unsafe {
                    core::ptr::write_volatile(&mut (*desc).opts2, 0);
                    core::ptr::write_volatile(&mut (*desc).addr, buf_addr);
                    fence(Ordering::SeqCst);
                    core::ptr::write_volatile(
                        &mut (*desc).opts1,
                        (1u32 << 31) | eor | RTL_RX_BUF_LIMIT,
                    );
                }
                self.rx_cur = (self.rx_cur + 1) % RING_SIZE;
                if copy_len > 0 { Some(copy_len) } else { None }
            }
            NicKind::E1000 => {
                let desc = unsafe { (self.rx_ring as *mut E1000RxDesc).add(self.rx_cur) };
                let status = unsafe { core::ptr::read_volatile(&(*desc).status) };
                if (status & 0x01) == 0 {
                    return None;
                }
                let raw_len = unsafe { core::ptr::read_volatile(&(*desc).length) } as usize;
                let copy_len = if (14..=BUF_SIZE).contains(&raw_len) {
                    raw_len.min(out.len())
                } else {
                    0
                };
                if copy_len > 0 {
                    let buf = (self.rx_bufs as usize + self.rx_cur * BUF_SIZE) as *const u8;
                    fence(Ordering::SeqCst);
                    unsafe { core::ptr::copy_nonoverlapping(buf, out.as_mut_ptr(), copy_len) };
                    self.rx_packets += 1;
                }
                let old_cur = self.rx_cur;
                unsafe {
                    core::ptr::write_volatile(&mut (*desc).status, 0);
                }
                fence(Ordering::SeqCst);
                w32(self.mmio, 0x2818, old_cur as u32); // RDT
                self.rx_cur = (self.rx_cur + 1) % RING_SIZE;
                if copy_len > 0 { Some(copy_len) } else { None }
            }
        }
    }

    fn irq_reg_view(&self) -> NicHwRegView {
        NicHwRegView {
            kind: self.kind,
            mmio: self.mmio,
            rx_ring: self.rx_ring,
            rx_cur: self.rx_cur,
        }
    }

    fn shutdown_dma(&self) {
        match self.kind {
            NicKind::Rtl8168 => {
                w16(self.mmio, RTL8168_REG_INTR_MASK, 0);
                w16(self.mmio, RTL8168_REG_INTR_STATUS, 0xFFFF);
                w8(self.mmio, 0x37, 0); // ChipCmd = 0 (disable RX/TX DMA)
            }
            NicKind::E1000 => {
                w32(self.mmio, E1000_REG_IMC, u32::MAX);
                let _ = r32(self.mmio, E1000_REG_ICR);
                w32(self.mmio, 0x0100, 0); // RCTL
                w32(self.mmio, 0x0400, 0); // TCTL
            }
        }
        pci::disable_msi(self.pci_loc.0, self.pci_loc.1, self.pci_loc.2);
        cpu::busy_wait_us(2_000);
        pci::pci_disable_bus_master(self.pci_loc.0, self.pci_loc.1, self.pci_loc.2);
    }
}

impl NetDevice for NicHw {
    fn driver_name(&self) -> &'static str {
        self.name
    }

    fn link_kind(&self) -> LinkKind {
        LinkKind::Ethernet
    }

    fn pci_loc(&self) -> (u8, u8, u8) {
        self.pci_loc
    }

    fn pci_ids(&self) -> (u16, u16) {
        (self.vendor, self.device)
    }

    fn mmio_base(&self) -> u64 {
        self.mmio
    }

    fn mac(&self) -> [u8; 6] {
        self.mac
    }

    fn link_status(&self) -> (bool, u32, bool) {
        NicHw::link_status(self)
    }

    fn set_promisc(&self, enable: bool) {
        NicHw::set_promisc(self, enable);
    }

    fn send_frame(&mut self, frame: &[u8]) -> bool {
        NicHw::send_frame(self, frame)
    }

    fn send_frame_queued(&mut self, frame: &[u8]) -> bool {
        NicHw::send_frame_queued(self, frame)
    }

    fn flush_tx(&mut self) {
        NicHw::flush_tx(self);
    }

    fn recv_frame(&mut self, out: &mut [u8]) -> Option<usize> {
        NicHw::recv_frame(self, out)
    }

    fn counters(&self) -> (u64, u64) {
        (self.tx_packets, self.rx_packets)
    }

    fn irq_stats(&self) -> NicIrqStats {
        self.irq.stats()
    }

    fn arm_rx_irq_for_idle(&mut self) -> ArmOutcome {
        let view = self.irq_reg_view();
        self.irq.arm_for_idle(&view)
    }

    fn disarm_rx_irq_on_wake(&mut self, irq_fired: bool) -> bool {
        let view = self.irq_reg_view();
        self.irq.disarm_on_shared_wake(&view, irq_fired)
    }

    fn suspend_rx_irq(&mut self) {
        let view = self.irq_reg_view();
        self.irq.on_suspend(&view);
    }

    fn shutdown_dma(&self) {
        NicHw::shutdown_dma(self);
    }

    fn resume_dma(&mut self, pml4_phys: u64) -> bool {
        let (bus, dev, func) = self.pci_loc;
        if pci_read32(bus, dev, func, 0) as u16 != self.vendor {
            return false;
        }
        match self.kind {
            NicKind::Rtl8168 => {
                rtl_ensure_pci_d0(bus, dev, func);
                restore_pci_bars_and_enable(bus, dev, func, &self.pci_bars);
                cpu::set_identity_range_cache_attr(
                    pml4_phys,
                    self.mmio,
                    16 * 1024,
                    cpu::PAT_UC_BITS,
                );
                if !configure_rtl8168_hw(
                    self.mmio,
                    self.rx_ring,
                    self.tx_ring,
                    self.rx_bufs,
                    self.tx_bufs,
                ) {
                    return false;
                }
            }
            NicKind::E1000 => {
                restore_pci_bars_and_enable(bus, dev, func, &self.pci_bars);
                cpu::set_identity_range_cache_attr(
                    pml4_phys,
                    self.mmio,
                    128 * 1024,
                    cpu::PAT_UC_BITS,
                );
                configure_e1000_hw(
                    self.mmio,
                    &self.mac,
                    self.rx_ring,
                    self.tx_ring,
                    self.rx_bufs,
                    self.tx_bufs,
                );
            }
        }
        self.rx_cur = 0;
        self.tx_cur = 0;
        self.tx_pending = 0;
        let restored_msi = pci::enable_msi(
            bus,
            dev,
            func,
            crate::idt::NET_RX_IRQ_VECTOR,
            crate::smp::bsp_apic_id(),
        );
        let view = self.irq_reg_view();
        self.irq.on_resume(restored_msi, &view);
        if let Some(info) = restored_msi {
            kprintln!(
                "[net] {} S3 resume MSI restored (cap={:#x} 64bit={} vec={:#x} apic={})",
                self.name,
                info.cap_offset,
                info.is_64bit,
                info.vector,
                info.dest_apic_id,
            );
        }
        true
    }
}

fn rtl_phy_read(mmio: u64, reg: u8) -> Option<u16> {
    w32(mmio, 0x60, ((reg as u32) & 0x1F) << 16);
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        let v = r32(mmio, 0x60);
        if (v & 0x8000_0000) != 0 {
            return Some((v & 0xFFFF) as u16);
        }
        core::hint::spin_loop();
    }
    None
}

fn rtl_phy_write(mmio: u64, reg: u8, val: u16) {
    w32(
        mmio,
        0x60,
        0x8000_0000 | (((reg as u32) & 0x1F) << 16) | (val as u32),
    );
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        if (r32(mmio, 0x60) & 0x8000_0000) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
}

fn rtl_gphy_ocp_read(mmio: u64, reg: u32) -> Option<u16> {
    w32(mmio, 0xB8, reg << 15);
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        let v = r32(mmio, 0xB8);
        if (v & 0x8000_0000) != 0 {
            return Some((v & 0xFFFF) as u16);
        }
        core::hint::spin_loop();
    }
    None
}

fn rtl_gphy_ocp_write(mmio: u64, reg: u32, data: u16) {
    w32(mmio, 0xB8, 0x8000_0000 | (reg << 15) | (data as u32));
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        if (r32(mmio, 0xB8) & 0x8000_0000) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
}

fn rtl_mac_ocp_read(mmio: u64, reg: u32) -> u16 {
    w32(mmio, 0xB0, reg << 15);
    (r32(mmio, 0xB0) & 0xFFFF) as u16
}

fn rtl_mac_ocp_write(mmio: u64, reg: u32, data: u16) {
    w32(mmio, 0xB0, 0x8000_0000 | (reg << 15) | (data as u32));
}

fn rtl_mac_ocp_modify(mmio: u64, reg: u32, clear: u16, set: u16) {
    let cur = rtl_mac_ocp_read(mmio, reg);
    rtl_mac_ocp_write(mmio, reg, (cur & !clear) | set);
}

fn rtl_eri_read(mmio: u64, addr: u32) -> u32 {
    w32(mmio, 0x74, (0xF << 12) | (addr & 0x0FFF));
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        if (r32(mmio, 0x74) & 0x8000_0000) != 0 {
            return r32(mmio, 0x70);
        }
        core::hint::spin_loop();
    }
    0
}

fn rtl_eri_write(mmio: u64, addr: u32, byte_mask: u32, val: u32) {
    w32(mmio, 0x70, val);
    w32(
        mmio,
        0x74,
        0x8000_0000 | ((byte_mask & 0xF) << 12) | (addr & 0x0FFF),
    );
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        if (r32(mmio, 0x74) & 0x8000_0000) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
}

fn rtl_wait_ll_share_fifo_ready(mmio: u64) {
    let dl = cpu::now_nanos() + 10_000_000;
    while cpu::now_nanos() < dl {
        if (r8(mmio, 0xD3) & 0x02) != 0 {
            break;
        }
        cpu::busy_wait_us(100);
    }
}

fn rtl_ensure_pci_d0(bus: u8, dev: u8, func: u8) {
    let status = (pci_read32(bus, dev, func, 0x04) >> 16) as u16;
    if (status & (1 << 4)) == 0 {
        return;
    }
    let mut cap = (pci_read32(bus, dev, func, 0x34) & 0xFC) as u8;
    for _ in 0..16 {
        if cap < 0x40 {
            break;
        }
        let hdr = pci_read32(bus, dev, func, cap);
        if (hdr & 0xFF) == 0x01 {
            let pmcsr = pci_read32(bus, dev, func, cap + 4);
            if (pmcsr & 0x03) != 0 {
                pci_write32(bus, dev, func, cap + 4, (pmcsr & !0x03) | (1 << 15));
                cpu::busy_wait_us(12_000);
            }
            break;
        }
        cap = ((hdr >> 8) & 0xFC) as u8;
    }
}

fn rtl_ephy_read(mmio: u64, reg: u8) -> u16 {
    w32(mmio, 0x80, ((reg as u32) & 0x1F) << 16);
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        let v = r32(mmio, 0x80);
        if (v & 0x8000_0000) != 0 {
            return (v & 0xFFFF) as u16;
        }
        core::hint::spin_loop();
    }
    0xFFFF
}

fn rtl_ephy_write(mmio: u64, reg: u8, val: u16) {
    w32(
        mmio,
        0x80,
        0x8000_0000 | (((reg as u32) & 0x1F) << 16) | (val as u32),
    );
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        if (r32(mmio, 0x80) & 0x8000_0000) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
    cpu::busy_wait_us(10);
}

fn rtl8411b_fix_phy_down(mmio: u64) {
    const FIX_DATA: &[u16] = &[
        0xe008, 0xe00a, 0xe00c, 0xe00e, 0xe027, 0xe04f, 0xe05e, 0xe065, 0xc602, 0xbe00, 0x0000,
        0xc502, 0xbd00, 0x074c, 0xc302, 0xbb00, 0x080a, 0x6420, 0x48c2, 0x8c20, 0xc516, 0x64a4,
        0x49c0, 0xf009, 0x74a2, 0x8ca5, 0x74a0, 0xc50e, 0x9ca2, 0x1c11, 0x9ca0, 0xe006, 0x74f8,
        0x48c4, 0x8cf8, 0xc404, 0xbc00, 0xc403, 0xbc00, 0x0bf2, 0x0c0a, 0xe434, 0xd3c0, 0x49d9,
        0xf01f, 0xc526, 0x64a5, 0x1400, 0xf007, 0x0c01, 0x8ca5, 0x1c15, 0xc51b, 0x9ca0, 0xe013,
        0xc519, 0x74a0, 0x48c4, 0x8ca0, 0xc516, 0x74a4, 0x48c8, 0x48ca, 0x9ca4, 0xc512, 0x1b00,
        0x9ba0, 0x1b1c, 0x483f, 0x9ba2, 0x1b04, 0xc508, 0x9ba0, 0xc505, 0xbd00, 0xc502, 0xbd00,
        0x0300, 0x051e, 0xe434, 0xe018, 0xe092, 0xde20, 0xd3c0, 0xc50f, 0x76a4, 0x49e3, 0xf007,
        0x49c0, 0xf103, 0xc607, 0xbe00, 0xc606, 0xbe00, 0xc602, 0xbe00, 0x0c4c, 0x0c28, 0x0c2c,
        0xdc00, 0xc707, 0x1d00, 0x8de2, 0x48c1, 0xc502, 0xbd00, 0x00aa, 0xe0c0, 0xc502, 0xbd00,
        0x0132,
    ];
    for reg in (0xFC28u32..=0xFC36).step_by(2) {
        rtl_mac_ocp_write(mmio, reg, 0x0000);
    }
    cpu::busy_wait_us(3_000);
    rtl_mac_ocp_write(mmio, 0xFC26, 0x0000);
    for (i, &w) in FIX_DATA.iter().enumerate() {
        rtl_mac_ocp_write(mmio, 0xF800 + (i as u32) * 2, w);
    }
    rtl_mac_ocp_write(mmio, 0xFC26, 0x8000);
    rtl_mac_ocp_write(mmio, 0xFC2A, 0x0743);
    rtl_mac_ocp_write(mmio, 0xFC2C, 0x0801);
    rtl_mac_ocp_write(mmio, 0xFC2E, 0x0BE9);
    rtl_mac_ocp_write(mmio, 0xFC30, 0x02FD);
    rtl_mac_ocp_write(mmio, 0xFC32, 0x0C25);
    rtl_mac_ocp_write(mmio, 0xFC34, 0x00A9);
    rtl_mac_ocp_write(mmio, 0xFC36, 0x012D);
}

fn configure_rtl8168_hw(mmio: u64, rx_ring: u64, tx_ring: u64, rx_bufs: u64, tx_bufs: u64) -> bool {
    let xid = (r32(mmio, 0x40) >> 20) & 0xFCF;
    let is_8168g_plus = matches!(xid, 0x4C0 | 0x500 | 0x508 | 0x540 | 0x548 | 0x5C8);

    // RTL8168G / RTL8411B: exit OOB MCU mode & hand share FIFO over to host PCIe DMA
    if is_8168g_plus {
        w32(mmio, 0xF0, r32(mmio, 0xF0) | (1u32 << 19)); // enable rxdvgate during OOB exit
        w8(mmio, 0x37, r8(mmio, 0x37) & !0x0C);
        cpu::busy_wait_us(1_000);
        w8(mmio, 0xD3, r8(mmio, 0xD3) & !(1 << 7)); // clear MCU.NOW_IS_OOB
        rtl_mac_ocp_modify(mmio, 0xE8DE, 1 << 14, 0);
        rtl_wait_ll_share_fifo_ready(mmio);
        rtl_mac_ocp_modify(mmio, 0xE8DE, 0, 1 << 15);
        rtl_wait_ll_share_fifo_ready(mmio);
    }

    // Wake Gigabit PHY BEFORE reset & rtl_hw_start_8411_2
    if (r8(mmio, 0x6C) & 0x02) == 0 {
        if is_8168g_plus {
            if let Some(bmcr) = rtl_gphy_ocp_read(mmio, 0xA400) {
                rtl_gphy_ocp_write(mmio, 0xA400, (bmcr & !(1 << 11)) | (1 << 12) | (1 << 9));
            }
        } else if let Some(bmcr) = rtl_phy_read(mmio, 0x00)
            && ((bmcr & (1 << 11)) != 0 || (bmcr & (1 << 12)) == 0)
        {
            rtl_phy_write(mmio, 0x00, (bmcr & !(1 << 11)) | (1 << 12) | (1 << 9));
        }
    }

    // Soft reset
    w8(mmio, 0x37, 0x10);
    let d0 = cpu::now_nanos() + 50_000_000;
    while (r8(mmio, 0x37) & 0x10) != 0 {
        if cpu::now_nanos() >= d0 {
            return false;
        }
        core::hint::spin_loop();
    }

    for i in 0..RING_SIZE {
        let eor = if i + 1 == RING_SIZE { 1u32 << 30 } else { 0 };
        unsafe {
            (rx_ring as *mut RtlDesc).add(i).write_volatile(RtlDesc {
                opts1: (1u32 << 31) | eor | RTL_RX_BUF_LIMIT,
                opts2: 0,
                addr: rx_bufs + (i * RTL_RX_BUF_STRIDE) as u64,
            });
            (tx_ring as *mut RtlDesc).add(i).write_volatile(RtlDesc {
                opts1: eor,
                opts2: 0,
                addr: tx_bufs + (i * BUF_SIZE) as u64,
            });
        }
    }
    fence(Ordering::SeqCst);

    w8(mmio, 0x50, 0xC0); // Unlock Cfg9346
    w8(mmio, 0x53, r8(mmio, 0x53) & !0x80); // Config2 &= ~ClkReqEn
    w8(mmio, 0x56, r8(mmio, 0x56) & !0x01); // Config5 &= ~ASPM_en
    let cplus = (r16(mmio, 0xE0) & !0x0060) | if is_8168g_plus { 0x2001 } else { 0x0008 };
    w16(mmio, 0xE0, cplus);
    w8(mmio, 0xEC, 0x27); // MaxTxPacketSize

    if is_8168g_plus {
        rtl_eri_write(mmio, 0xC8, 0xF, (0x08 << 16) | 0x02);
        rtl_eri_write(mmio, 0xE8, 0xF, (0x10 << 16) | 0x06);
        rtl_eri_write(mmio, 0xCC, 0x1, 0x38);
        rtl_eri_write(mmio, 0xD0, 0x1, 0x48);
        let dc = rtl_eri_read(mmio, 0xDC);
        rtl_eri_write(mmio, 0xDC, 0xF, dc & !1);
        rtl_eri_write(mmio, 0xDC, 0xF, dc | 1);
        rtl_eri_write(mmio, 0x2F8, 0x3, 0x1D8F);
        w32(mmio, 0xF0, r32(mmio, 0xF0) & !(1u32 << 19));
        rtl_eri_write(mmio, 0xC0, 0x3, 0x0000);
        rtl_eri_write(mmio, 0xB8, 0x3, 0x0000);
        let e2fc = rtl_eri_read(mmio, 0x2FC);
        rtl_eri_write(mmio, 0x2FC, 0xF, (e2fc & !0x06) | 0x01);
        let e1b0 = rtl_eri_read(mmio, 0x1B0);
        rtl_eri_write(mmio, 0x1B0, 0xF, e1b0 & !(1 << 12));
        w8(mmio, 0x54, r8(mmio, 0x54) & !(1 << 1));
        if xid == 0x5C8 {
            const E_INFO_8411_2: &[(u8, u16, u16)] = &[
                (0x00, 0x0008, 0x0000),
                (0x0c, 0x37d0, 0x0820),
                (0x1e, 0x0000, 0x0001),
                (0x19, 0x8021, 0x0000),
                (0x1e, 0x0000, 0x2000),
                (0x0d, 0x0100, 0x0200),
                (0x00, 0x0000, 0x0080),
                (0x06, 0x0000, 0x0010),
                (0x04, 0x0000, 0x0010),
                (0x1d, 0x0000, 0x4000),
            ];
            for &(reg, mask, bits) in E_INFO_8411_2 {
                let w = (rtl_ephy_read(mmio, reg) & !mask) | bits;
                rtl_ephy_write(mmio, reg, w);
            }
            rtl8411b_fix_phy_down(mmio);
        }
        w16(
            mmio,
            RTL8168_REG_INTR_MITIGATE,
            RTL8168_INTR_MITIGATE_IMMEDIATE,
        );
        rtl_mac_ocp_modify(mmio, 0xC0AC, 0, 0x1F80);
    } else {
        w16(
            mmio,
            RTL8168_REG_INTR_MITIGATE,
            RTL8168_INTR_MITIGATE_IMMEDIATE,
        );
        w32(mmio, 0xF0, r32(mmio, 0xF0) & !(1u32 << 19));
    }

    w16(mmio, 0xDA, (RTL_RX_BUF_LIMIT + 1) as u16);
    w32(mmio, 0x24, (tx_ring >> 32) as u32);
    w32(mmio, 0x20, tx_ring as u32);
    w32(mmio, 0x2C, 0);
    w32(mmio, 0x28, 0);
    w32(mmio, 0xE8, (rx_ring >> 32) as u32);
    w32(mmio, 0xE4, rx_ring as u32);
    w32(mmio, 0x4C, 0);
    w16(mmio, 0x3C, 0x0000);
    w16(mmio, 0x3E, 0xFFFF);
    w8(mmio, 0x50, 0x00);
    let _ = r8(mmio, 0x50);
    fence(Ordering::SeqCst);

    w8(mmio, 0x37, 0x0C);
    w32(mmio, 0x44, 0x0000_0F00);
    w32(mmio, 0x40, 0x0300_0780);
    w32(mmio, 0x0C, 0xFFFF_FFFF);
    w32(mmio, 0x08, 0xFFFF_FFFF);
    w32(mmio, 0x44, 0x0000_0F0E);
    true
}

fn init_rtl8168(pml4_phys: u64, d: &pci::Device) -> Option<NicHw> {
    rtl_ensure_pci_d0(d.bus, d.dev, d.func);

    // Realtek RTL8168 puts I/O in BAR0 (0x10) and 4 KiB MMIO registers in BAR2 (0x18).
    let mut mmio = 0u64;
    for reg in [0x18u8, 0x14, 0x10, 0x20] {
        let cand = read_mmio_bar(d.bus, d.dev, d.func, reg);
        if is_device_range(cand, 16 * 1024) {
            mmio = cand;
            break;
        }
    }
    if mmio == 0 {
        return None;
    }
    let pci_bars = read_pci_bars(d.bus, d.dev, d.func);
    let cmd = pci_read32(d.bus, d.dev, d.func, 0x04);
    pci_write32(d.bus, d.dev, d.func, 0x04, (cmd | 0x06) | (1 << 10));
    cpu::set_identity_range_cache_attr(pml4_phys, mmio, 16 * 1024, cpu::PAT_UC_BITS);

    let xid = (r32(mmio, 0x40) >> 20) & 0xFCF;
    kprintln!(
        "[net] Probing Realtek RTL8168 {:02x}:{:02x}.{} BAR={:#x} XID={:#x}",
        d.bus,
        d.dev,
        d.func,
        mmio,
        xid
    );

    let mut mac = [0u8; 6];
    for (i, byte) in mac.iter_mut().enumerate() {
        *byte = r8(mmio, i);
    }

    let rx_ring = mem::alloc_dma_zeroed(4096, 4096)?;
    let tx_ring = mem::alloc_dma_zeroed(4096, 4096)?;
    let rx_bufs = mem::alloc_dma_zeroed(RING_SIZE * RTL_RX_BUF_STRIDE, 4096)?;
    let tx_bufs = mem::alloc_dma_zeroed(RING_SIZE * BUF_SIZE, 4096)?;

    if !configure_rtl8168_hw(mmio, rx_ring, tx_ring, rx_bufs, tx_bufs) {
        return None;
    }

    let irq = match pci::enable_msi(
        d.bus,
        d.dev,
        d.func,
        crate::idt::NET_RX_IRQ_VECTOR,
        crate::smp::bsp_apic_id(),
    ) {
        Some(info) => {
            kprintln!(
                "[net] Realtek RTL8168 MSI enabled (cap={:#x} 64bit={} pvm={} vec={:#x} apic={})",
                info.cap_offset,
                info.is_64bit,
                info.per_vector_masking,
                info.vector,
                info.dest_apic_id,
            );
            NicIrqState::with_msi(info)
        }
        None => {
            kprintln!("[net] Realtek RTL8168: no PCI MSI capability (polling fallback)");
            NicIrqState::disabled()
        }
    };

    Some(NicHw {
        kind: NicKind::Rtl8168,
        name: "Realtek RTL8168",
        pci_loc: (d.bus, d.dev, d.func),
        pci_bars,
        vendor: d.vendor,
        device: d.device,
        mmio,
        mac,
        rx_ring,
        tx_ring,
        rx_bufs,
        tx_bufs,
        rx_buf_stride: RTL_RX_BUF_STRIDE,
        rx_cur: 0,
        tx_cur: 0,
        tx_pending: 0,
        tx_packets: 0,
        rx_packets: 0,
        irq,
    })
}

fn e1000_read_eeprom(mmio: u64, addr: u8) -> Option<u16> {
    w32(mmio, 0x0014, ((addr as u32) << 8) | 1);
    let d = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < d {
        let v = r32(mmio, 0x0014);
        if (v & (1 << 4)) != 0 {
            return Some((v >> 16) as u16);
        }
        core::hint::spin_loop();
    }
    None
}

fn configure_e1000_hw(
    mmio: u64,
    mac: &[u8; 6],
    rx_ring: u64,
    tx_ring: u64,
    rx_bufs: u64,
    tx_bufs: u64,
) {
    // Mask interrupts & reset NIC
    w32(mmio, 0x00D8, 0xFFFF_FFFF);
    let ctrl = r32(mmio, 0x0000);
    w32(mmio, 0x0000, ctrl | (1 << 26));
    cpu::busy_wait_us(12_000);
    w32(mmio, 0x00D8, 0xFFFF_FFFF);
    let _ = r32(mmio, 0x00C0);

    // Set Link Up + Auto-Speed Detection
    let ctrl2 = r32(mmio, 0x0000);
    w32(mmio, 0x0000, (ctrl2 | (1 << 6) | (1 << 5)) & !(1 << 31));

    w32(
        mmio,
        0x5400,
        u32::from_le_bytes([mac[0], mac[1], mac[2], mac[3]]),
    );
    w32(
        mmio,
        0x5404,
        (u16::from_le_bytes([mac[4], mac[5]]) as u32) | (1 << 31),
    );

    for i in 0..128 {
        w32(mmio, 0x5200 + i * 4, 0);
    }

    for i in 0..RING_SIZE {
        unsafe {
            (rx_ring as *mut E1000RxDesc)
                .add(i)
                .write_volatile(E1000RxDesc {
                    addr: rx_bufs + (i * BUF_SIZE) as u64,
                    length: 0,
                    checksum: 0,
                    status: 0,
                    errors: 0,
                    special: 0,
                });
            (tx_ring as *mut E1000TxDesc)
                .add(i)
                .write_volatile(E1000TxDesc {
                    addr: tx_bufs + (i * BUF_SIZE) as u64,
                    length: 0,
                    cso: 0,
                    cmd: 0,
                    status: 0x01,
                    css: 0,
                    special: 0,
                });
        }
    }
    fence(Ordering::SeqCst);

    w32(mmio, 0x2800, rx_ring as u32);
    w32(mmio, 0x2804, (rx_ring >> 32) as u32);
    w32(mmio, 0x2808, (RING_SIZE * 16) as u32);
    w32(mmio, 0x2810, 0);
    w32(mmio, 0x2818, (RING_SIZE - 1) as u32);
    // RCTL: EN (1) | BAM (15) | SECRC (26) | BSIZE=2048 (0)
    w32(mmio, 0x0100, (1 << 1) | (1 << 15) | (1 << 26));

    w32(mmio, 0x3800, tx_ring as u32);
    w32(mmio, 0x3804, (tx_ring >> 32) as u32);
    w32(mmio, 0x3808, (RING_SIZE * 16) as u32);
    w32(mmio, 0x3810, 0);
    w32(mmio, 0x3818, 0);
    // TCTL: EN (1) | PSP (3) | CT=0x10 (4..11) | COLD=0x40 (12..21)
    w32(
        mmio,
        0x0400,
        (1 << 1) | (1 << 3) | (0x10 << 4) | (0x40 << 12),
    );
    w32(mmio, 0x0410, 0x0060_200A); // TIPG

    // Zero RX delay timers so the first idle packet wakes immediately; cap burst MSI rate at ~4 kHz.
    w32(mmio, E1000_REG_RDTR, 0);
    w32(mmio, E1000_REG_RADV, 0);
    w32(mmio, E1000_REG_ITR, E1000_ITR_250US);
    w32(mmio, E1000_REG_IMC, u32::MAX);
    let _ = r32(mmio, E1000_REG_ICR);
}

fn init_e1000(pml4_phys: u64, d: &pci::Device) -> Option<NicHw> {
    let mmio = read_mmio_bar(d.bus, d.dev, d.func, 0x10);
    if !is_device_range(mmio, 128 * 1024) {
        return None;
    }
    let pci_bars = read_pci_bars(d.bus, d.dev, d.func);
    let cmd = pci_read32(d.bus, d.dev, d.func, 0x04);
    pci_write32(d.bus, d.dev, d.func, 0x04, (cmd | 0x06) | (1 << 10));
    cpu::set_identity_range_cache_attr(pml4_phys, mmio, 128 * 1024, cpu::PAT_UC_BITS);

    // Mask interrupts & reset NIC before reading MAC from RAL/RAH or EEPROM.
    w32(mmio, 0x00D8, 0xFFFF_FFFF);
    let ctrl = r32(mmio, 0x0000);
    w32(mmio, 0x0000, ctrl | (1 << 26));
    cpu::busy_wait_us(12_000);
    w32(mmio, 0x00D8, 0xFFFF_FFFF);
    let _ = r32(mmio, 0x00C0);

    let mut mac = [0u8; 6];
    let ral = r32(mmio, 0x5400);
    let rah = r32(mmio, 0x5404);
    if ral != 0 || (rah & 0xFFFF) != 0 {
        mac[0] = (ral & 0xFF) as u8;
        mac[1] = ((ral >> 8) & 0xFF) as u8;
        mac[2] = ((ral >> 16) & 0xFF) as u8;
        mac[3] = ((ral >> 24) & 0xFF) as u8;
        mac[4] = (rah & 0xFF) as u8;
        mac[5] = ((rah >> 8) & 0xFF) as u8;
    } else if let (Some(w0), Some(w1), Some(w2)) = (
        e1000_read_eeprom(mmio, 0),
        e1000_read_eeprom(mmio, 1),
        e1000_read_eeprom(mmio, 2),
    ) {
        mac = [
            (w0 & 0xFF) as u8,
            (w0 >> 8) as u8,
            (w1 & 0xFF) as u8,
            (w1 >> 8) as u8,
            (w2 & 0xFF) as u8,
            (w2 >> 8) as u8,
        ];
    }

    let rx_ring = mem::alloc_dma_zeroed(4096, 4096)?;
    let tx_ring = mem::alloc_dma_zeroed(4096, 4096)?;
    let rx_bufs = mem::alloc_dma_zeroed(RING_SIZE * BUF_SIZE, 4096)?;
    let tx_bufs = mem::alloc_dma_zeroed(RING_SIZE * BUF_SIZE, 4096)?;

    configure_e1000_hw(mmio, &mac, rx_ring, tx_ring, rx_bufs, tx_bufs);

    let irq = match pci::enable_msi(
        d.bus,
        d.dev,
        d.func,
        crate::idt::NET_RX_IRQ_VECTOR,
        crate::smp::bsp_apic_id(),
    ) {
        Some(info) => {
            kprintln!(
                "[net] Intel e1000 {:04x}:{:04x} MSI enabled (cap={:#x} 64bit={} pvm={} vec={:#x} apic={})",
                d.vendor,
                d.device,
                info.cap_offset,
                info.is_64bit,
                info.per_vector_masking,
                info.vector,
                info.dest_apic_id,
            );
            NicIrqState::with_msi(info)
        }
        None => {
            kprintln!(
                "[net] Intel e1000 {:04x}:{:04x}: no PCI MSI capability (polling fallback)",
                d.vendor,
                d.device,
            );
            NicIrqState::disabled()
        }
    };

    Some(NicHw {
        kind: NicKind::E1000,
        name: "Intel e1000",
        pci_loc: (d.bus, d.dev, d.func),
        pci_bars,
        vendor: d.vendor,
        device: d.device,
        mmio,
        mac,
        rx_ring,
        tx_ring,
        rx_bufs,
        tx_bufs,
        rx_buf_stride: BUF_SIZE,
        rx_cur: 0,
        tx_cur: 0,
        tx_pending: 0,
        tx_packets: 0,
        rx_packets: 0,
        irq,
    })
}

// ============================================================================
// Pure Ring-0 IPv4 / ARP / ICMP / UDP / DHCP / DNS / TCP / HTTP Stack
// ============================================================================

/// See [`crate::session_end::remote`].
pub enum RemoteEnd {
    Begin(Goal),
    /// A restart with the test of the graphics card as its last step.
    TestCard(crate::card_test::Request),
    Cancel,
}

pub enum PendingHttpAction {
    EndSession {
        conn_idx: usize,
        request: RemoteEnd,
    },
    Tool {
        conn_idx: usize,
        name: String,
        payload: String,
        as_llm: bool,
    },
    Script {
        conn_idx: usize,
        code: String,
        arg: Option<String>,
    },
    Sandbox {
        conn_idx: usize,
        code: String,
        a0: u64,
        a1: u64,
        a2: u64,
        a3: u64,
        timeout_ms: u64,
    },
    Pcap {
        conn_idx: usize,
        duration_ms: u64,
    },
    Triage {
        conn_idx: usize,
    },
    Bundle {
        conn_idx: usize,
    },
    BootSlots {
        conn_idx: usize,
        op: crate::boot_slots::HttpOp,
    },
    WarmReboot {
        conn_idx: usize,
        req: crate::warm_handoff::WarmRebootRequest,
    },
    DevKernelOp {
        conn_idx: usize,
        caller: cranos_runtime::dev_loop::DevCaller,
        body: String,
    },
    LoadModel {
        conn_idx: usize,
        selector: String,
        backend: Option<String>,
        fallback: Option<String>,
        open_chat: bool,
    },
    UnloadModel {
        conn_idx: usize,
    },
    DemoMode {
        conn_idx: usize,
        open: bool,
        tab: Option<String>,
        gpu: bool,
    },
    RemoteWindow {
        conn_idx: usize,
        cmd: crate::remote_window::RemoteWindowCmd,
    },
    WebSearch {
        conn_idx: usize,
        query: String,
        limit: usize,
        engine: Option<String>,
    },
    WebFetch {
        conn_idx: usize,
        url: String,
        max_chars: usize,
    },
    SearchIndex {
        conn_idx: usize,
        path: String,
        max_files: usize,
        max_mb: usize,
    },
    SaveCaptures {
        conn_idx: usize,
    },
    StopStorageService {
        conn_idx: usize,
    },
    WriteText {
        conn_idx: usize,
        path: String,
        text: String,
    },
    Files {
        conn_idx: usize,
        action: String,
        path: String,
        dst: Option<String>,
    },
    ZimList {
        conn_idx: usize,
        rescan: bool,
    },
    ListModels {
        conn_idx: usize,
        rescan: bool,
    },
    ZimSearch {
        conn_idx: usize,
        query: String,
        archive: Option<String>,
        mode: Option<String>,
        limit: usize,
    },
    ZimRead {
        conn_idx: usize,
        archive: String,
        path: String,
        max_chars: usize,
        offset: usize,
        raw: bool,
    },
    Desktop {
        conn_idx: usize,
        payload: String,
    },
    DesktopControls {
        conn_idx: usize,
    },
    VrPairApprove {
        conn_idx: usize,
        code: Option<u32>,
    },
    VrPairDeny {
        conn_idx: usize,
    },
    VrSetStream {
        conn_idx: usize,
        payload: String,
    },
    VmSnapshotCapture {
        conn_idx: usize,
        payload: String,
    },
    VmSnapshotRestore {
        conn_idx: usize,
        payload: String,
    },
    VmUefiBoot {
        conn_idx: usize,
        payload: String,
    },
    ConfigStatus {
        conn_idx: usize,
    },
    SystemConfig {
        conn_idx: usize,
        payload: String,
    },
    ContainersConfig {
        conn_idx: usize,
        payload: String,
    },
    IntentsDefault {
        conn_idx: usize,
        payload: String,
    },
    FilesOpen {
        conn_idx: usize,
        payload: String,
    },
    AppSearch {
        conn_idx: usize,
        query: String,
    },
    AppInstall {
        conn_idx: usize,
        payload: String,
    },
    AppInstallStatus {
        conn_idx: usize,
    },
    AppInstallCancel {
        conn_idx: usize,
        payload: String,
    },
    DisplaySetMode {
        conn_idx: usize,
        payload: String,
    },
    VrLaunchGame {
        conn_idx: usize,
        payload: String,
    },
    VrMenu {
        conn_idx: usize,
    },
    VrMenuRequest {
        conn_idx: usize,
        payload: String,
    },
}

mod client;
mod dhcp;
pub mod guest;
mod listener;
mod transmit;
use listener::{ApiConn, ApiConnState, ConnKind, TcpTuple};
pub mod usb;

pub use client::{
    AsyncTcpStream, TcpNonblockErr, block_on_net, dns_resolve_async, sntp_query_async,
};

const DEFERRED_HOST_RX_CAP: usize = 64;

struct DeferredHostRx {
    frames: Box<[[u8; BUF_SIZE]]>,
    lens: [u16; DEFERRED_HOST_RX_CAP],
    ifaces: [IfaceId; DEFERRED_HOST_RX_CAP],
    head: usize,
    tail: usize,
    count: usize,
}

impl DeferredHostRx {
    fn new() -> Self {
        Self {
            frames: vec![[0u8; BUF_SIZE]; DEFERRED_HOST_RX_CAP].into_boxed_slice(),
            lens: [0; DEFERRED_HOST_RX_CAP],
            ifaces: [IfaceId(0); DEFERRED_HOST_RX_CAP],
            head: 0,
            tail: 0,
            count: 0,
        }
    }

    fn is_full(&self) -> bool {
        self.count >= DEFERRED_HOST_RX_CAP
    }

    fn push(&mut self, iface: IfaceId, frame: &[u8]) -> bool {
        if self.count >= DEFERRED_HOST_RX_CAP || frame.len() > BUF_SIZE {
            return false;
        }
        self.frames[self.tail][..frame.len()].copy_from_slice(frame);
        self.lens[self.tail] = frame.len() as u16;
        self.ifaces[self.tail] = iface;
        self.tail = (self.tail + 1) % DEFERRED_HOST_RX_CAP;
        self.count += 1;
        true
    }

    fn pop_into(&mut self, out: &mut [u8]) -> Option<(IfaceId, usize)> {
        if self.count == 0 {
            return None;
        }
        let iface = self.ifaces[self.head];
        let len = (self.lens[self.head] as usize).min(out.len());
        out[..len].copy_from_slice(&self.frames[self.head][..len]);
        self.head = (self.head + 1) % DEFERRED_HOST_RX_CAP;
        self.count -= 1;
        Some((iface, len))
    }
}

struct KernelIface {
    id: IfaceId,
    hw: Box<dyn NetDevice>,
    link_deadline: u64,
    next_link_check: u64,
    next_probe: u64,
    acquiring: Option<dhcp::Client>,
    dhcp_ntp: [u8; 4],
    last_beacon_ns: u64,
    last_link_epoch: u64,
}

struct NetStack {
    router: NetRouter,
    ifaces: Vec<KernelIface>,
    rx_rr: usize,
    static_fallback: Option<dhcp::Lease>,
    udp_queues: Vec<(UdpSubId, VecDeque<UdpDatagram>)>,
    auth_token: String,
    vnc_disabled: bool,
    ip_id: u16,
    ephemeral_port: u16,
    api_conns: [ApiConn; MAX_TCP_CONNS],
    pending_api_prompt: Option<(usize, crate::openai::OpenAiChatRequest)>,
    pending_http_actions: Vec<PendingHttpAction>,
    active_model_name: String,
    inference: Option<crate::llm_session::InferenceInfo>,
    api_requests_served: u64,
    receive: listener::ReceiveStats,
    pending_end: Option<(u64, Goal)>,
    pending_sleep: Option<u64>,
    deferred_host_rx: DeferredHostRx,
    client: client::ClientPool,
    next_vr_conn_id: u32,
    vr_events: VecDeque<VrNetEvent>,
    api_req_scratch: String,
    api_body_scratch: String,
    api_json_scratch: String,
}

static NET_READY: AtomicBool = AtomicBool::new(false);
static NET_IRQ_CAPABLE: AtomicBool = AtomicBool::new(false);
static NET_IRQ_ARMED: AtomicBool = AtomicBool::new(false);
static AIRGAP_MODE: AtomicBool = AtomicBool::new(false);
static LAST_REMOTE_ACTIVITY_NS: AtomicU64 = AtomicU64::new(0);
static WATCHDOG_LEFT_S: AtomicU32 = AtomicU32::new(0);
static CLAIMED_NIC_BDFS: [AtomicU32; 8] = [
    AtomicU32::new(0),
    AtomicU32::new(0),
    AtomicU32::new(0),
    AtomicU32::new(0),
    AtomicU32::new(0),
    AtomicU32::new(0),
    AtomicU32::new(0),
    AtomicU32::new(0),
];
static NET_STATE: SpinMutex<Option<NetStack>> = SpinMutex::new(None);

fn record_claimed_nic_bdf(loc: (u8, u8, u8)) {
    if loc == (0, 0, 0) {
        return;
    }
    let encoded = 0x8000_0000u32
        | (u32::from(loc.0) << 8)
        | (u32::from(loc.1 & 0x1F) << 3)
        | u32::from(loc.2 & 0x07);
    for slot in &CLAIMED_NIC_BDFS {
        let cur = slot.load(Ordering::Acquire);
        if cur == encoded {
            return;
        }
        if cur == 0
            && slot
                .compare_exchange(0, encoded, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            return;
        }
    }
}

pub fn is_airgap() -> bool {
    AIRGAP_MODE.load(Ordering::Acquire)
}

pub fn last_remote_activity_ns() -> u64 {
    LAST_REMOTE_ACTIVITY_NS.load(Ordering::Acquire)
}

pub fn set_watchdog_left_s(secs: u32) {
    WATCHDOG_LEFT_S.store(secs, Ordering::Release);
}

pub fn format_ip(ip: [u8; 4]) -> String {
    let mut buf = [0u8; 15];
    let n = format_ipv4_buf(ip, &mut buf);
    String::from(core::str::from_utf8(&buf[..n]).unwrap_or("0.0.0.0"))
}

pub fn format_mac(mac: [u8; 6]) -> String {
    let mut buf = [0u8; 17];
    format_mac_buf(mac, &mut buf);
    String::from(core::str::from_utf8(&buf).unwrap_or("00:00:00:00:00:00"))
}

pub fn parse_ipv4(s: &str) -> Option<[u8; 4]> {
    parse_ipv4_addr(s)
}

pub fn parse_mac(s: &str) -> Option<[u8; 6]> {
    parse_mac_addr(s)
}

pub(crate) fn dev_http_status(code: u16) -> &'static str {
    match code {
        400 => "400 Bad Request",
        403 => "403 Forbidden",
        404 => "404 Not Found",
        409 => "409 Conflict",
        500 => "500 Internal Server Error",
        501 => "501 Not Implemented",
        503 => "503 Service Unavailable",
        _ => "422 Unprocessable Entity",
    }
}

fn url_decode(raw: &str) -> String {
    url_decode_cow(raw).into_owned()
}

fn query_param(path: &str, key: &str) -> Option<String> {
    query_param_cow(path, key).map(Cow::into_owned)
}

fn parse_param_u64(path: &str, body_part: &str, key: &str) -> u64 {
    query_param(path, key)
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| {
            crate::tools::extract_json_str(body_part, key).and_then(|s| s.parse::<u64>().ok())
        })
        .or_else(|| crate::tools::extract_json_u64(body_part, key))
        .unwrap_or(0)
}

fn parse_param_str(path: &str, body_part: &str, key: &str) -> String {
    query_param(path, key)
        .or_else(|| crate::tools::extract_json_str(body_part, key))
        .unwrap_or_default()
}

fn parse_personal_auth(path: &str, body_part: &str) -> (String, String, u64, u64) {
    let ns = query_param(path, "ns")
        .or_else(|| crate::tools::extract_json_str(body_part, "ns"))
        .unwrap_or_default();
    let handle_ns = query_param(path, "handle_ns")
        .or_else(|| crate::tools::extract_json_str(body_part, "handle_ns"))
        .unwrap_or_else(|| ns.clone());
    let token = query_param(path, "token")
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| {
            crate::tools::extract_json_str(body_part, "token").and_then(|s| s.parse::<u64>().ok())
        })
        .or_else(|| crate::tools::extract_json_u64(body_part, "token"))
        .unwrap_or(0);
    let generation = query_param(path, "generation")
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| crate::tools::extract_json_u64(body_part, "generation"))
        .unwrap_or(1);
    (ns, handle_ns, token, generation)
}

fn extract_json_object_field(body: &str, key: &str) -> Option<String> {
    extract_json_object_field_ref(body, key).map(String::from)
}

impl NetStack {
    fn register_device(&mut self, hw: Box<dyn NetDevice>, now: u64) -> Option<IfaceId> {
        let kind = hw.link_kind();
        let ordinal = self
            .router
            .interfaces()
            .iter()
            .filter(|i| i.kind == kind)
            .count();
        let prefix = match kind {
            LinkKind::Ethernet => "eth",
            LinkKind::Wifi => "wlan",
        };
        let mut name = String::with_capacity(prefix.len() + 4);
        write_iface_name_into(&mut name, prefix, ordinal);
        let mac = hw.mac();
        let id = self
            .router
            .try_register_interface(name, kind, mac, None)
            .ok()?;
        let (up, mbps, full) = hw.link_status();
        let epoch = hw.link_epoch();
        self.router.set_link(id, up, mbps, full);
        record_claimed_nic_bdf(hw.pci_loc());
        self.ifaces.push(KernelIface {
            id,
            hw,
            link_deadline: now.saturating_add(4_200_000_000),
            next_link_check: 0,
            next_probe: 0,
            acquiring: None,
            dhcp_ntp: [0; 4],
            last_beacon_ns: 0,
            last_link_epoch: epoch,
        });
        NET_IFACE_REV.fetch_add(1, Ordering::Release);
        Some(id)
    }

    fn log_interface_ready(&self, id: IfaceId) {
        let Some(ki) = self.iface_by_id(id) else {
            return;
        };
        let Some(iface) = self.router.interface(id) else {
            return;
        };
        let pci = ki.hw.pci_loc();
        let ip = iface.ip();
        let gw = iface.ipv4.map_or([0; 4], |l| l.gw);
        let mut mac_buf = [0u8; 17];
        format_mac_buf(iface.mac, &mut mac_buf);
        let mac_s = core::str::from_utf8(&mac_buf).unwrap_or("00:00:00:00:00:00");
        let mut ip_buf = [0u8; 15];
        let ip_s = if ip != [0; 4] {
            let n = format_ipv4_buf(ip, &mut ip_buf);
            core::str::from_utf8(&ip_buf[..n]).unwrap_or("unassigned")
        } else {
            "unassigned"
        };
        let mut gw_buf = [0u8; 15];
        let gw_s = if gw != [0; 4] {
            let n = format_ipv4_buf(gw, &mut gw_buf);
            core::str::from_utf8(&gw_buf[..n]).unwrap_or("-")
        } else {
            "-"
        };
        kprintln!(
            "[net] Ready {} ({}) {:02x}:{:02x}.{} MAC={} link={} ({}Mbps {}) IP={} GW={} auth={} API=:{}(http) VNC=:{}(rfb)",
            ki.hw.driver_name(),
            iface.name,
            pci.0,
            pci.1,
            pci.2,
            mac_s,
            if iface.link_up { "UP" } else { "DOWN" },
            iface.speed_mbps,
            if iface.full_duplex { "FD" } else { "HD" },
            ip_s,
            gw_s,
            if self.auth_token.is_empty() {
                "open"
            } else {
                "bearer"
            },
            API_PORT,
            self.vnc_port()
        );
    }

    fn iface_idx(&self, id: IfaceId) -> Option<usize> {
        self.ifaces.iter().position(|k| k.id == id)
    }

    fn iface_by_id(&self, id: IfaceId) -> Option<&KernelIface> {
        self.ifaces.iter().find(|k| k.id == id)
    }

    fn has_static_assigned(&self) -> bool {
        self.router
            .interfaces()
            .iter()
            .any(|i| i.ipv4.is_some_and(|l| !l.from_dhcp && l.is_configured()))
    }

    fn send_eth_on(
        &mut self,
        iface: IfaceId,
        dst_mac: [u8; 6],
        eth_type: u16,
        payload: &[u8],
    ) -> bool {
        let Some(idx) = self.iface_idx(iface) else {
            return false;
        };
        let src_mac = self.ifaces[idx].hw.mac();
        let mut frame = [0u8; MAX_ETH_FRAME];
        let Some(len) = build_eth_frame_into(dst_mac, src_mac, eth_type, payload, &mut frame)
        else {
            return false;
        };
        self.ifaces[idx].hw.send_frame(&frame[..len])
    }

    fn send_arp_on(
        &mut self,
        iface: IfaceId,
        op: u16,
        target_mac: [u8; 6],
        target_ip: [u8; 4],
        eth_dst: [u8; 6],
    ) {
        let Some(idx) = self.iface_idx(iface) else {
            return;
        };
        let Some(state) = self.router.interface(iface) else {
            return;
        };
        let mut frame = [0u8; ARP_ETH_FRAME_LEN];
        let len = build_arp_eth_frame_into(
            ArpFrameSpec {
                eth_dst,
                src_mac: state.mac,
                src_ip: state.ip(),
                target_mac,
                target_ip,
                op,
            },
            &mut frame,
        );
        self.ifaces[idx].hw.send_frame(&frame[..len]);
    }

    fn send_ipv4_raw_on(
        &mut self,
        iface: IfaceId,
        dst_mac: [u8; 6],
        src_ip: [u8; 4],
        dst_ip: [u8; 4],
        proto: u8,
        l4: &[u8],
    ) -> bool {
        if 20 + l4.len() > 1500 {
            return false;
        }
        let Some(idx) = self.iface_idx(iface) else {
            return false;
        };
        let src_mac = self.ifaces[idx].hw.mac();
        self.ip_id = self.ip_id.wrapping_add(1);
        let mut frame = [0u8; MAX_ETH_FRAME];
        let Some(frame_len) = build_ipv4_raw_eth_frame_into(
            Ipv4RawFrameSpec {
                src_mac,
                dst_mac,
                src_ip,
                dst_ip,
                ip_id: self.ip_id,
                proto,
            },
            l4,
            &mut frame,
        ) else {
            return false;
        };
        self.ifaces[idx].hw.send_frame(&frame[..frame_len])
    }

    #[allow(clippy::too_many_arguments)]
    fn send_udp_on(
        &mut self,
        iface: IfaceId,
        dst_mac: [u8; 6],
        src_ip: [u8; 4],
        dst_ip: [u8; 4],
        src_port: u16,
        dst_port: u16,
        data: &[u8],
    ) -> bool {
        let Some(idx) = self.iface_idx(iface) else {
            return false;
        };
        let src_mac = self.ifaces[idx].hw.mac();
        self.ip_id = self.ip_id.wrapping_add(1);
        let mut frame = [0u8; MAX_ETH_FRAME];
        let Some(frame_len) = build_udp_ipv4_eth_frame_into(
            UdpFrameSpec {
                src_mac,
                dst_mac,
                src_ip,
                dst_ip,
                ip_id: self.ip_id,
                src_port,
                dst_port,
            },
            data,
            &mut frame,
        ) else {
            return false;
        };
        self.ifaces[idx].hw.send_frame(&frame[..frame_len])
    }

    fn flush_tx_on(&mut self, iface: IfaceId) {
        if let Some(idx) = self.iface_idx(iface) {
            self.ifaces[idx].hw.flush_tx();
        }
    }

    fn send_tcp_on(&mut self, tuple: TcpTuple, seq: u32, ack: u32, flags: u8, data: &[u8]) -> bool {
        self.send_tcp_frame_on(tuple, seq, ack, flags, &[], data, false)
    }

    fn send_tcp_queued_on(
        &mut self,
        tuple: TcpTuple,
        seq: u32,
        ack: u32,
        flags: u8,
        data: &[u8],
    ) -> bool {
        self.send_tcp_frame_on(tuple, seq, ack, flags, &[], data, true)
    }

    fn send_tcp_opts_on(
        &mut self,
        tuple: TcpTuple,
        seq: u32,
        ack: u32,
        flags: u8,
        opts: &[u8],
        data: &[u8],
    ) -> bool {
        self.send_tcp_frame_on(tuple, seq, ack, flags, opts, data, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn send_tcp_frame_on(
        &mut self,
        tuple: TcpTuple,
        seq: u32,
        ack: u32,
        flags: u8,
        opts: &[u8],
        data: &[u8],
        queued: bool,
    ) -> bool {
        let Some(idx) = self.iface_idx(tuple.iface) else {
            return false;
        };
        let src_mac = self.ifaces[idx].hw.mac();
        self.ip_id = self.ip_id.wrapping_add(1);
        let mut frame = [0u8; MAX_ETH_FRAME];
        let Some(frame_len) = build_tcp_ipv4_eth_frame_into(
            TcpEthFrameSpec {
                src_mac,
                dst_mac: tuple.peer_mac,
                local_ip: tuple.local_ip,
                peer_ip: tuple.peer_ip,
                ip_id: self.ip_id,
                local_port: tuple.local_port,
                peer_port: tuple.peer_port,
                seq,
                ack,
                flags,
            },
            opts,
            data,
            &mut frame,
        ) else {
            return false;
        };
        if queued {
            self.ifaces[idx].hw.send_frame_queued(&frame[..frame_len])
        } else {
            self.ifaces[idx].hw.send_frame(&frame[..frame_len])
        }
    }

    fn recv_frame_any(&mut self, out: &mut [u8]) -> Option<(IfaceId, usize)> {
        let count = self.ifaces.len();
        if count == 0 {
            return None;
        }
        let start = self.rx_rr % count;
        for step in 0..count {
            let idx = (start + step) % count;
            if let Some(n) = self.ifaces[idx].hw.recv_frame(out) {
                self.rx_rr = (idx + 1) % count;
                return Some((self.ifaces[idx].id, n));
            }
        }
        None
    }

    fn resolve_route_and_mac(
        &mut self,
        pinned_iface: Option<IfaceId>,
        dst_ip: [u8; 4],
        timeout_ms: u64,
    ) -> Option<(EgressRoute, [u8; 6])> {
        let route = self.router.select_egress(pinned_iface, dst_ip)?;
        if let Some(mac) = route.next_hop_mac {
            return Some((route, mac));
        }
        let mut buf = [0u8; BUF_SIZE];
        for attempt in 0..3 {
            self.send_arp_on(route.iface, 1, [0; 6], route.next_hop, [0xFF; 6]);
            let wait = (timeout_ms / 3).max(80);
            let deadline = cpu::now_nanos() + wait * 1_000_000;
            while cpu::now_nanos() < deadline {
                if let Some((rx_iface, n)) = self.recv_frame_any(&mut buf) {
                    self.handle_background_frame(rx_iface, &buf[..n]);
                    if let Some(mac) = self
                        .router
                        .interface(route.iface)
                        .and_then(|i| i.neighbors.lookup(route.next_hop))
                    {
                        return Some((route, mac));
                    }
                }
                core::hint::spin_loop();
            }
            if attempt == 2 {
                break;
            }
        }
        None
    }

    fn dispatch_udp_subs(
        &mut self,
        iface: IfaceId,
        src_mac: [u8; 6],
        src_ip: [u8; 4],
        dst_ip: [u8; 4],
        udp: &[u8],
        now_ns: u64,
    ) {
        let delivered = self
            .router
            .dispatch_udp(iface, src_mac, src_ip, dst_ip, udp, now_ns);
        for (sub_id, dgram) in delivered {
            if let Some((_, queue)) = self.udp_queues.iter_mut().find(|(id, _)| *id == sub_id)
                && queue.len() < MAX_UDP_SUB_QUEUE
            {
                queue.push_back(dgram);
            }
        }
    }

    fn write_interfaces_json_into(&self, out: &mut String) {
        out.push('[');
        for (idx, iface) in self.router.interfaces().iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let (driver, tx_packets, rx_packets, irq) =
                self.iface_by_id(iface.id)
                    .map_or(("none", 0, 0, NicIrqStats::default()), |k| {
                        let (t, r) = k.hw.counters();
                        (k.hw.driver_name(), t, r, k.hw.irq_stats())
                    });
            let lease = iface.ipv4;
            let row = InterfaceJsonRow {
                id: iface.id.0,
                name: &iface.name,
                kind: iface.kind.as_str(),
                driver,
                link_up: iface.link_up,
                speed_mbps: iface.speed_mbps,
                ip: lease.map_or([0; 4], |l| l.ip),
                mask: lease.map_or([0; 4], |l| l.mask),
                gw: lease.map_or([0; 4], |l| l.gw),
                dns: lease.map_or([0; 4], |l| l.dns),
                mac: iface.mac,
                tx_packets,
                rx_packets,
                irq,
            };
            let _ = write_interface_json(out, &row);
        }
        out.push(']');
    }

    fn write_api_net_json_into(&self, out: &mut String) {
        let mut summary = ApiNetIrqSummary::default();
        for ki in &self.ifaces {
            summary.record_interface(ki.hw.link_kind() == LinkKind::Wifi, ki.hw.irq_stats());
        }
        let vector_rx_irqs = crate::idt::net_rx_irq_total();
        if summary.mode == IrqMode::Msi {
            summary.rx_irqs = summary.wakes.max(vector_rx_irqs);
        }
        out.reserve(280 + self.router.interfaces().len() * 256);
        write_api_net_prefix_into(out, &summary);
        self.write_interfaces_json_into(out);
        out.push_str("}\n");
    }

    fn take_api_json_scratch(&mut self) -> String {
        let mut s = core::mem::take(&mut self.api_json_scratch);
        s.clear();
        s
    }

    fn return_api_json_scratch(&mut self, mut scratch: String) {
        if scratch.capacity() <= 65_536 {
            scratch.clear();
            self.api_json_scratch = scratch;
        }
    }

    fn finish_api_scratch(
        &mut self,
        conn_idx: usize,
        status: &str,
        content_type: &str,
        scratch: String,
    ) {
        self.send_api_http_response(conn_idx, status, content_type, &scratch);
        if scratch.capacity() <= 65_536 {
            self.api_body_scratch = scratch;
        }
    }

    fn send_api_json_ok_err(&mut self, conn_idx: usize, status: &str, err: &str) {
        let mut scratch = core::mem::take(&mut self.api_body_scratch);
        scratch.clear();
        write_json_ok_error_into(&mut scratch, err);
        self.finish_api_scratch(conn_idx, status, "application/json", scratch);
    }

    fn send_api_json_ok_err_squote(&mut self, conn_idx: usize, status: &str, err: &str) {
        let mut scratch = core::mem::take(&mut self.api_body_scratch);
        scratch.clear();
        write_json_ok_error_squote_into(&mut scratch, err);
        self.finish_api_scratch(conn_idx, status, "application/json", scratch);
    }

    fn send_api_json_err(&mut self, conn_idx: usize, status: &str, err: &str) {
        let mut scratch = core::mem::take(&mut self.api_body_scratch);
        scratch.clear();
        write_json_error_into(&mut scratch, err);
        self.finish_api_scratch(conn_idx, status, "application/json", scratch);
    }

    fn send_api_serde_err(
        &mut self,
        conn_idx: usize,
        status: &str,
        ok_false: bool,
        err: &str,
        trailing_newline: bool,
    ) {
        let mut scratch = core::mem::take(&mut self.api_body_scratch);
        scratch.clear();
        write_serde_error_json_into(&mut scratch, ok_false, err, trailing_newline);
        self.finish_api_scratch(conn_idx, status, "application/json", scratch);
    }

    fn send_api_debug_ok_err(&mut self, conn_idx: usize, status: &str, err: &str) {
        let mut scratch = core::mem::take(&mut self.api_body_scratch);
        scratch.clear();
        scratch.reserve(err.len() + 28);
        let _ = writeln!(scratch, "{{\"ok\":false,\"error\":{err:?}}}");
        self.finish_api_scratch(conn_idx, status, "application/json", scratch);
    }

    fn send_api_json_line(&mut self, conn_idx: usize, status: &str, json: &str) {
        let mut scratch = core::mem::take(&mut self.api_body_scratch);
        scratch.clear();
        scratch.reserve(json.len() + 1);
        scratch.push_str(json);
        scratch.push('\n');
        self.finish_api_scratch(conn_idx, status, "application/json", scratch);
    }

    fn end_session(&mut self, conn_idx: usize, request: RemoteEnd) {
        self.api_conns[conn_idx].keep_alive = false;
        self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
        self.pending_http_actions
            .push(PendingHttpAction::EndSession { conn_idx, request });
    }

    fn send_api_http_response(
        &mut self,
        conn_idx: usize,
        status: &str,
        content_type: &str,
        body: &str,
    ) {
        self.send_api_http_bytes_extra(conn_idx, status, content_type, "", body.as_bytes());
    }

    fn send_api_http_bytes(
        &mut self,
        conn_idx: usize,
        status: &str,
        content_type: &str,
        body: &[u8],
    ) {
        self.send_api_http_bytes_extra(conn_idx, status, content_type, "", body);
    }

    fn http_response_keep_alive(conn: &ApiConn, status: &str) -> bool {
        conn.keep_alive
            && !conn.peer_fin_recvd
            && !status.starts_with("400")
            && !status.starts_with("401")
    }

    fn send_api_http_bytes_extra(
        &mut self,
        conn_idx: usize,
        status: &str,
        content_type: &str,
        extra_hdrs: &str,
        body: &[u8],
    ) {
        let keep_alive = Self::http_response_keep_alive(&self.api_conns[conn_idx], status);
        let c = &mut self.api_conns[conn_idx];
        c.state = ApiConnState::Established;
        append_http_response_head(
            &mut c.tx_buf,
            status,
            content_type,
            extra_hdrs,
            body.len(),
            keep_alive,
        );
        c.tx_buf.extend_from_slice(body);
        c.close_after_tx = !keep_alive;
        if !keep_alive {
            c.rx_buf.clear();
        }
        let newest = crate::fat32::number();
        c.waits_for_change = (newest > c.changes_before).then_some(newest);
        self.api_requests_served += 1;
        self.pump_tx(conn_idx);
    }

    // RFB has no bearer authentication. The boot setting controls both
    // the TCP listener and its advertised port independently of HTTP.
    fn vnc_port(&self) -> u16 {
        if self.vnc_disabled { 0 } else { VNC_PORT }
    }

    #[inline]
    fn listeners_enabled(&self) -> bool {
        LISTENERS_ENABLED.load(Ordering::Acquire)
    }

    fn push_vr_event(&mut self, ev: VrNetEvent) {
        if self.vr_events.len() < MAX_VR_EVENTS {
            self.vr_events.push_back(ev);
        }
    }

    fn on_vr_accept(&mut self, idx: usize) {
        let id = self.next_vr_conn_id;
        self.next_vr_conn_id = self.next_vr_conn_id.wrapping_add(1).max(1);
        let iface = self.api_conns[idx].tuple.iface;
        let link_kind = self
            .router
            .interface(iface)
            .map_or(LinkKind::Ethernet, |i| i.kind);
        let c = &mut self.api_conns[idx];
        c.vr_conn_id = id;
        let ev = VrNetEvent::TcpAccepted {
            iface,
            link_kind,
            conn_id: id,
            peer_ip: c.tuple.peer_ip,
            peer_mac: c.tuple.peer_mac,
        };
        self.push_vr_event(ev);
    }

    fn on_vr_rx(&mut self, idx: usize) {
        let c = &mut self.api_conns[idx];
        if c.vr_conn_id == 0 || c.rx_buf.is_empty() {
            return;
        }
        let conn_id = c.vr_conn_id;
        let data = core::mem::take(&mut c.rx_buf);
        self.push_vr_event(VrNetEvent::TcpData { conn_id, data });
    }

    fn on_vr_close(&mut self, idx: usize) {
        let c = &mut self.api_conns[idx];
        if c.kind == ConnKind::CranVr && c.vr_conn_id != 0 {
            let conn_id = core::mem::replace(&mut c.vr_conn_id, 0);
            self.push_vr_event(VrNetEvent::TcpClosed { conn_id });
        }
    }

    fn check_bearer_auth(&self, req_headers: &str, path: &str) -> bool {
        wire_check_bearer_auth(req_headers, path, &self.auth_token)
    }

    fn pump_tx(&mut self, conn_idx: usize) {
        let now = cpu::now_nanos();
        // Flush deferred VNC incremental updates when the shadow framebuffer changes
        if self.api_conns[conn_idx].kind == ConnKind::Vnc
            && self.api_conns[conn_idx].state == ApiConnState::Established
        {
            let c = &mut self.api_conns[conn_idx];
            if let Some(mut vnc) = c.vnc.take() {
                vnc.maybe_flush_fbu(&mut c.tx_buf);
                c.vnc = Some(vnc);
            }
        }

        if !matches!(
            self.api_conns[conn_idx].state,
            ApiConnState::Established | ApiConnState::Streaming
        ) {
            return;
        }

        // A remote caller can cut the power after the answer, so the change is on the disk before it.
        if let Some(number) = self.api_conns[conn_idx].waits_for_change {
            let c = &mut self.api_conns[conn_idx];
            c.last_ns = now;
            let Some(result) = crate::fat32::result(number) else {
                return;
            };
            c.waits_for_change = None;
            if let Err(why) = result {
                c.tx_buf.clear();
                c.changes_before = number;
                if let Some(body) = c.without_disk.take() {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                } else {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    write_net_boot_disk_err_json_into(why, &mut body);
                    self.finish_api_scratch(conn_idx, "400 Bad Request", "application/json", body);
                }
                return;
            }
        }

        self.send_queued(conn_idx, now);

        // Send FIN once all queued bytes have been sent AND acknowledged on close_after_tx connections
        let ready_to_fin = {
            let c = &self.api_conns[conn_idx];
            c.close_after_tx && c.tx_acked >= c.tx_buf.len() && c.tx_sent >= c.tx_buf.len()
        };
        if ready_to_fin {
            let (tuple, fin_seq, peer_seq) = {
                let c = &self.api_conns[conn_idx];
                (c.tuple, c.our_una, c.peer_seq)
            };
            self.send_tcp_on(tuple, fin_seq, peer_seq, TCP_ACK | TCP_FIN, &[]);
            let c = &mut self.api_conns[conn_idx];
            c.our_una = fin_seq.wrapping_add(1);
            c.tx_buf.clear();
            c.tx_acked = 0;
            c.tx_sent = 0;
            c.state = ApiConnState::FinWait;
            c.last_ns = now;
            c.last_tx_ns = now;
        }
    }

    fn handle_api_http_request(&mut self, conn_idx: usize) {
        let Some(req_len) = self.api_conns[conn_idx].complete_http_request_len() else {
            return;
        };
        let mut req_buf = core::mem::take(&mut self.api_req_scratch);
        req_buf.clear();
        let valid_utf8 = match core::str::from_utf8(&self.api_conns[conn_idx].rx_buf[..req_len]) {
            Ok(s) => {
                req_buf.push_str(s);
                self.api_conns[conn_idx].rx_buf.drain(..req_len);
                true
            }
            Err(_) => false,
        };
        if !valid_utf8 {
            if req_buf.capacity() <= 65_536 {
                self.api_req_scratch = req_buf;
            }
            self.api_conns[conn_idx].keep_alive = false;
            self.api_conns[conn_idx].rx_buf.clear();
            self.send_api_http_response(conn_idx, "400 Bad Request", "text/plain", "invalid utf8");
            return;
        }
        self.dispatch_api_http_request(conn_idx, &req_buf);
        if req_buf.capacity() <= 65_536 {
            self.api_req_scratch = req_buf;
        }
    }

    fn dispatch_api_http_request(&mut self, conn_idx: usize, req: &str) {
        let (hdr_part, body_part) = req.split_once("\r\n\r\n").unwrap_or((req, ""));
        self.api_conns[conn_idx].keep_alive = !self.api_conns[conn_idx].peer_fin_recvd
            && listener::http_request_wants_keep_alive(hdr_part);
        let (method, path, path_base) =
            match crate::ring3_core_services::parse_http_request_ring3(hdr_part) {
                Ok(Some(b)) => (
                    &hdr_part[..b.method_len],
                    &hdr_part[b.path_off..b.path_off + b.path_len],
                    &hdr_part[b.path_off..b.path_off + b.path_base_len],
                ),
                Ok(None) => parse_http_request_line(hdr_part),
                Err(
                    crate::ring3_core_services::Ring3HttpParseErr::MalformedRequest
                    | crate::ring3_core_services::Ring3HttpParseErr::TraversalRejected,
                ) => {
                    self.api_conns[conn_idx].keep_alive = false;
                    self.send_api_http_response(
                        conn_idx,
                        "400 Bad Request",
                        "application/json",
                        "{\"ok\":false,\"error\":\"rejected by Ring-3 HTTP parser\"}\n",
                    );
                    return;
                }
                Err(crate::ring3_core_services::Ring3HttpParseErr::ServiceFaulted) => {
                    self.api_conns[conn_idx].keep_alive = false;
                    self.send_api_http_response(
                        conn_idx,
                        "503 Service Unavailable",
                        "application/json",
                        "{\"ok\":false,\"error\":\"Ring-3 HTTP service faulted and restarted\"}\n",
                    );
                    return;
                }
            };
        // A question changes nothing. Its answer waits for no disk.
        let is_question = matches!(method, "GET" | "HEAD" | "OPTIONS");
        self.api_conns[conn_idx].changes_before = if is_question {
            u64::MAX
        } else {
            crate::fat32::number()
        };

        if method == "OPTIONS" {
            self.send_api_http_response(conn_idx, "204 No Content", "text/plain", "");
            return;
        }
        if path_base != "/health" && !self.check_bearer_auth(hdr_part, path) {
            self.send_api_http_bytes_extra(
                conn_idx,
                "401 Unauthorized",
                "application/json",
                "WWW-Authenticate: Bearer realm=\"CranOS\"\r\n",
                b"{\"error\":\"unauthorized (supply Authorization: Bearer <token> or ?token=...)\"}\n",
            );
            return;
        }
        if !is_question {
            crate::prepare::note_request();
        }
        // The check above passes every caller when the computer has no token.
        if crate::lock_screen::is_locked()
            && !cranos_runtime::lock::remote_allowed(method, path_base, !self.auth_token.is_empty())
        {
            self.send_api_http_response(
                conn_idx,
                "423 Locked",
                "application/json",
                "{\"error\":\"The desktop is locked. Only a caller with the token of this computer has access.\"}\n",
            );
            return;
        }

        if method == "GET" && (path_base == "/health" || path_base == "/") {
            let pwr = power::snapshot();
            let mst = mem::stats();
            let (nic_name, up, mbps, ip, mac) = match self.router.primary_interface() {
                Some(iface) => {
                    let drv = self
                        .iface_by_id(iface.id)
                        .map_or("none", |k| k.hw.driver_name());
                    (drv, iface.link_up, iface.speed_mbps, iface.ip(), iface.mac)
                }
                None => ("none", false, 0, [0; 4], [0; 6]),
            };
            let (sw, sh) = fb::screen_dims();
            let esp_info = crate::fat32::summary_line();
            let ntfs_info = crate::ntfs::summary_line();
            let exfat_info = crate::exfat::summary_line();
            let ventoy_info = crate::iso9660::ventoy_status();
            let fan_cpu_pct = pwr.fan_duty.map_or(0, |d| (d as u32 * 100) / 255);
            let fan_gpu_pct = pwr.gpu_fan_duty.map_or(0, |d| (d as u32 * 100) / 255);
            let loading = MODEL_LOADING_ACTIVE.load(Ordering::Acquire);
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            body.reserve(1536 + self.router.interfaces().len() * 256);
            let _ = write!(
                body,
                "{{\"status\":\"ok\",\"os\":\"{}\",\"nic\":\"{}\",\"link_up\":{},\"speed_mbps\":{},\"ip\":\"",
                crate::RELEASE,
                nic_name,
                up,
                mbps,
            );
            let _ = write_ipv4(&mut body, ip);
            body.push_str("\",\"mac\":\"");
            let _ = write_mac(&mut body, mac);
            body.push_str("\",\"interfaces\":");
            self.write_interfaces_json_into(&mut body);
            let _ = write!(
                body,
                ",\"cpu_c\":{},\"gpu_c\":{},\"cpu_mhz\":{},\"cpu_w\":",
                pwr.temp_c.unwrap_or(0),
                pwr.gpu_temp_c.unwrap_or(0),
                pwr.pstate_mhz,
            );
            match pwr.cpu_w {
                Some(watts) => {
                    let _ = write!(body, "{watts}");
                }
                None => body.push_str("null"),
            }
            if let Some(c) = crate::nvgpu::sensor_c() {
                let _ = write!(body, ",\"gpu_sensor_c\":{c:.1}");
            }
            let (share, rests_ms) = crate::power::model_pace();
            let _ = write!(
                body,
                ",\"model_share_percent\":{share},\"model_rests_ms\":{rests_ms}"
            );
            let _ = write!(
                body,
                ",\"pstate\":{},\"boost\":{},\"thermal_tier\":{},\"fan_cpu_pct\":{},\"fan_gpu_pct\":{},\"supply\":",
                pwr.pstate,
                pwr.boost_enabled,
                power::thermal_tier(),
                fan_cpu_pct,
                fan_gpu_pct,
            );
            match crate::battery::supply() {
                Some(s) => body.push_str(&cranos_runtime::battery::json(s)),
                None => body.push_str("null"),
            }
            let _ = write!(
                body,
                ",\"ram_mib\":{},\"screen\":\"{}x{}\",\"vnc_port\":{},\"model\":\"",
                mst.total_bytes / (1024 * 1024),
                sw,
                sh,
                self.vnc_port(),
            );
            let _ = write_json_escaped(&mut body, &self.active_model_name);
            let _ = write!(body, "\",\"loading\":{},\"inference\":", loading);
            write_inference_json_into(&mut body, self.inference);
            body.push_str(",\"milestones\":");
            write_milestones_json_into(&mut body, self.pending_api_prompt.is_some());
            let _ = write!(
                body,
                ",\"clock\":{},\"gpu\":{},\"gpu_llm\":{},\"sata_disks\":{},\"usb_disks\":{},\"exfat_vols\":{},\"iso_vols\":{},\"zim_archives\":{},\"esp\":\"",
                cpu::clock_json(),
                crate::nvgpu::is_ready(),
                crate::nvgpu_llm::is_active(),
                crate::ahci::disk_count(),
                crate::xhci::attached_count(),
                crate::exfat::volume_count(),
                crate::iso9660::volume_count(),
                crate::zim::archive_count(),
            );
            let _ = write_json_escaped(&mut body, &esp_info);
            body.push_str("\",\"ntfs\":\"");
            let _ = write_json_escaped(&mut body, &ntfs_info);
            body.push_str("\",\"exfat\":\"");
            let _ = write_json_escaped(&mut body, &exfat_info);
            body.push_str("\",\"ventoy\":\"");
            let _ = write_json_escaped(&mut body, &ventoy_info);
            let _ = writeln!(
                body,
                "\",\"sandbox\":{},\"auth_required\":{},\"airgap\":{},\"uptime_s\":{},\"watchdog_left_s\":{},\"api_served\":{},\"tcp_rx\":{{\"syn_retries\":{},\"late_syns\":{},\"overlaps\":{},\"gaps\":{},\"full\":{}}},\"memory_check\":{}}}",
                crate::sandbox::is_ready(),
                !self.auth_token.is_empty(),
                is_airgap(),
                cpu::now_nanos() / 1_000_000_000,
                WATCHDOG_LEFT_S.load(Ordering::Acquire),
                self.api_requests_served,
                self.receive.syn_retries,
                self.receive.late_syns,
                self.receive.overlaps,
                self.receive.gaps,
                self.receive.full,
                crate::memory_check::report().json()
            );
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "GET" && (path_base == "/kvm" || path_base == "/ui") {
            self.send_api_http_response(
                conn_idx,
                "200 OK",
                "text/html; charset=utf-8",
                crate::kvm::kvm_html_page(),
            );
        } else if method == "GET" && path_base == "/screen.bmp" {
            let scale = crate::kvm::parse_scale_param(path);
            if let Some(bmp) = fb::encode_screen_bmp(scale) {
                self.send_api_http_bytes(conn_idx, "200 OK", "image/bmp", &bmp);
            } else {
                self.send_api_http_response(
                    conn_idx,
                    "503 Service Unavailable",
                    "text/plain",
                    "framebuffer unavailable\n",
                );
            }
        } else if method == "GET" && path_base == "/logs" {
            let logs = crate::serial::recent_logs(49152);
            self.send_api_http_response(conn_idx, "200 OK", "text/plain; charset=utf-8", &logs);
        } else if method == "GET" && path_base == "/tools" {
            let tools_json = if query_param(path, "scope").as_deref() == Some("core") {
                crate::tools::build_core_tools_declare_json()
            } else {
                crate::tools::build_tools_declare_json()
            };
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &tools_json);
        } else if method == "POST" && path_base == "/tool" {
            let name = crate::tools::extract_json_str(body_part, "name")
                .or_else(|| crate::tools::extract_json_str(body_part, "tool"))
                .unwrap_or_default();
            if name.trim().is_empty() {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"missing tool 'name'\"}\n",
                );
                return;
            }
            let payload = extract_json_object_field(body_part, "args")
                .unwrap_or_else(|| String::from(body_part));
            let as_llm = parse_net_opt_bool_field(body_part, "as_llm", false);
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions.push(PendingHttpAction::Tool {
                conn_idx,
                name,
                payload,
                as_llm,
            });
        } else if method == "POST" && path_base == "/script" {
            let trimmed = body_part.trim();
            let (code, arg) = if trimmed.starts_with('{') {
                let c = crate::tools::extract_json_str(trimmed, "code").unwrap_or_default();
                let a = crate::tools::extract_json_str(trimmed, "arg");
                (c, a)
            } else {
                (String::from(body_part), query_param(path, "arg"))
            };
            if code.trim().is_empty() {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"missing CranScript 'code'\"}\n",
                );
                return;
            }
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions.push(PendingHttpAction::Script {
                conn_idx,
                code,
                arg,
            });
        } else if method == "POST" && path_base == "/sandbox" {
            let trimmed = body_part.trim();
            let (code, a0, a1, a2, a3, timeout_ms) = if trimmed.starts_with('{') {
                let c = crate::tools::extract_json_str(trimmed, "code")
                    .or_else(|| crate::tools::extract_json_str(trimmed, "asm"))
                    .unwrap_or_default();
                let a0 = crate::tools::extract_json_u64(trimmed, "a0").unwrap_or(0);
                let a1 = crate::tools::extract_json_u64(trimmed, "a1").unwrap_or(0);
                let a2 = crate::tools::extract_json_u64(trimmed, "a2").unwrap_or(0);
                let a3 = crate::tools::extract_json_u64(trimmed, "a3").unwrap_or(0);
                let timeout_ms = crate::tools::extract_json_u64(trimmed, "timeout_ms")
                    .unwrap_or(crate::sandbox::DEFAULT_TIMEOUT_MS);
                (c, a0, a1, a2, a3, timeout_ms)
            } else {
                (
                    String::from(body_part),
                    0,
                    0,
                    0,
                    0,
                    crate::sandbox::DEFAULT_TIMEOUT_MS,
                )
            };
            if code.trim().is_empty() {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"missing x86_64 assembly or hex 'code'\"}\n",
                );
                return;
            }
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions.push(PendingHttpAction::Sandbox {
                conn_idx,
                code,
                a0,
                a1,
                a2,
                a3,
                timeout_ms,
            });
        } else if method == "GET" && path_base == "/triage" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::Triage { conn_idx });
        } else if method == "GET" && path_base == "/bundle.json" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::Bundle { conn_idx });
        } else if method == "GET" && path_base == "/diagnostics/flight-recorder/status" {
            let body = crate::flight_recorder::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/diagnostics/flight-recorder/selftest" {
            match crate::flight_recorder::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/diagnostics/profiler/status" {
            let body = crate::perf_profiler_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/diagnostics/profiler/selftest" {
            match crate::perf_profiler_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/capture.pcap" {
            let ms = query_param(path, "ms")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(2000)
                .clamp(100, 5000);
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions.push(PendingHttpAction::Pcap {
                conn_idx,
                duration_ms: ms,
            });
        } else if method == "GET" && path_base == "/boot/entries" {
            let body = crate::forensics::uefi_boot_entries_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/boot/trace" {
            let body = crate::boot_trace::trace_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/boot/budget" {
            let profile = query_param_cow(path, "profile");
            let persist = query_param_cow(path, "persist")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            match crate::boot_budget::budget_json(profile.as_deref(), persist) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(error) => {
                    self.send_api_serde_err(conn_idx, "400 Bad Request", false, &error, false)
                }
            }
        } else if method == "POST" && path_base == "/boot/budget/compare" {
            let profile = query_param_cow(path, "profile");
            let pct = query_param_cow(path, "max_regression_pct");
            let us = query_param_cow(path, "max_regression_us");
            match crate::boot_budget::compare_json(
                body_part,
                profile.as_deref(),
                pct.as_deref(),
                us.as_deref(),
            ) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(error) => {
                    self.send_api_serde_err(conn_idx, "400 Bad Request", false, &error, false)
                }
            }
        } else if matches!(
            (method, path_base),
            (
                "POST",
                "/build/toolchain/verify" | "/build/toolchain/cancel"
            ) | ("GET", "/build/toolchain/status")
        ) {
            let result = if path_base == "/build/toolchain/verify" {
                crate::toolchain::start(body_part)
            } else {
                let id = query_param_cow(path, "id")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                crate::toolchain::status(id, method == "POST")
            };
            match result {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(error) => self.send_api_serde_err(
                    conn_idx,
                    "422 Unprocessable Entity",
                    false,
                    error,
                    false,
                ),
            }
        } else if method == "GET" && path_base == "/build/status" {
            let body = crate::build_service::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/build/graph/status" {
            let body = crate::build_graph::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/build/graph/selftest" {
            match crate::build_graph::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/build/backends/capabilities" {
            let body = crate::build_service::backend_capabilities_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/build/llvm_lld_shader/verify" {
            match crate::build_service::run_llvm_lld_shader_provenance_verify_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/build/stage3/verify" {
            match crate::build_service::run_stage3_frozen_verify_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST"
            && matches!(
                path_base,
                "/build/cargo_pipeline/probe" | "/api/build/cargo_pipeline_probe"
            )
        {
            match crate::build_service::run_native_cargo_pipeline_probe_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/build/bootstrap/status" {
            let body = crate::toolchain_bootstrap::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/build/ddc/status" {
            let body = crate::ddc_bootstrap::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/build/ddc/selftest" {
            let body = crate::ddc_bootstrap::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if matches!(
            (method, path_base),
            (
                "POST",
                "/build/bootstrap/verify"
                    | "/build/bootstrap/promote"
                    | "/build/bootstrap/rollback"
            )
        ) {
            let result = match path_base {
                "/build/bootstrap/verify" => crate::toolchain_bootstrap::verify_json(body_part),
                "/build/bootstrap/promote" => crate::toolchain_bootstrap::promote_json(body_part),
                _ => crate::toolchain_bootstrap::rollback_json(body_part),
            };
            match result {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err((code, body)) => {
                    self.send_api_http_response(
                        conn_idx,
                        dev_http_status(code),
                        "application/json",
                        &body,
                    );
                }
            }
        } else if method == "GET" && path_base == "/models" {
            let rescan = query_param(path, "rescan")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::ListModels { conn_idx, rescan });
        } else if method == "GET" && path_base == "/boot/zero_block" {
            let body = zero_block_boot_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/models/load" {
            let selector = query_param(path, "index")
                .or_else(|| query_param(path, "name"))
                .or_else(|| crate::tools::extract_json_str(body_part, "index"))
                .or_else(|| crate::tools::extract_json_str(body_part, "name"))
                .unwrap_or_else(|| String::from("0"));
            let backend = query_param(path, "backend")
                .or_else(|| crate::tools::extract_json_str(body_part, "backend"));
            let fallback = query_param(path, "fallback")
                .or_else(|| crate::tools::extract_json_str(body_part, "fallback"));
            let open_chat = query_param_cow(path, "open_chat")
                .is_some_and(|v| matches!(v.as_ref(), "1" | "true" | "on"))
                || crate::tools::extract_json_bool(body_part, "open_chat").unwrap_or(false);
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::LoadModel {
                    conn_idx,
                    selector,
                    backend,
                    fallback,
                    open_chat,
                });
        } else if method == "POST" && path_base == "/models/cancel" {
            let loading = MODEL_LOADING_ACTIVE.load(Ordering::Acquire);
            if loading {
                crate::input::request_live_cancel();
            }
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            let _ = writeln!(
                body,
                "{{\"ok\":true,\"cancel_requested\":{loading},\"loading\":{loading}}}"
            );
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "POST" && path_base == "/models/unload" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::UnloadModel { conn_idx });
        } else if method == "GET" && path_base == "/llm/policy/status" {
            let body = crate::llm_runtime_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/llm/policy/selftest" {
            match crate::llm_runtime_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/llm/sandbox/policy" {
            let body = crate::llm_agent_sandbox::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/llm/sandbox/selftest" {
            let body = crate::llm_agent_sandbox::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/fs" {
            let Some(fpath) = query_param_cow(path, "path") else {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"error\":\"missing ?path=...\"}\n",
                );
                return;
            };
            let offset = query_param_cow(path, "offset")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let len = query_param_cow(path, "len")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(262_144)
                .clamp(1, 2 * 1024 * 1024);
            let res: Result<(Vec<u8>, u64), &'static str> = if fpath.starts_with("/ram/") {
                match crate::cranscript::ram_read(&fpath) {
                    Some(text) => {
                        let b = text.as_bytes();
                        let tot = b.len() as u64;
                        let st = (offset as usize).min(b.len());
                        let en = st.saturating_add(len).min(b.len());
                        Ok((b[st..en].to_vec(), tot))
                    }
                    None => Err("file not found in /ram"),
                }
            } else if fpath.starts_with("/esp/") {
                if crate::wifi::is_restricted_secret_path(&fpath) {
                    self.send_api_http_response(
                        conn_idx,
                        "403 Forbidden",
                        "application/json",
                        "{\"error\":\"access denied: reserved credential file\"}\n",
                    );
                    return;
                }
                crate::fat32::read_file(&fpath, 4 * 1024 * 1024).map(|b| {
                    let tot = b.len() as u64;
                    let st = (offset as usize).min(b.len());
                    let en = st.saturating_add(len).min(b.len());
                    (b[st..en].to_vec(), tot)
                })
            } else if fpath.starts_with("/ntfs") || fpath.starts_with("ntfs") {
                crate::ntfs::read_file_range(&fpath, offset, len)
            } else {
                crate::ext4::read_file_range(&fpath, offset, len)
            };
            match res {
                Ok((data, total)) => {
                    let mut extra = StackStr::<96>::new();
                    write_fs_range_headers_into(&mut extra, total, offset);
                    self.send_api_http_bytes_extra(
                        conn_idx,
                        "200 OK",
                        "application/octet-stream",
                        extra.as_str(),
                        &data,
                    );
                }
                Err(e) => self.send_api_json_err(conn_idx, "404 Not Found", e),
            }
        } else if method == "GET" && path_base == "/disk/raw" {
            let disk = query_param_cow(path, "disk")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
            let lba = query_param_cow(path, "lba")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let count = query_param_cow(path, "count")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(64)
                .clamp(1, 4096);
            match crate::block::read_raw_sectors(disk, lba, count) {
                Ok(data) => {
                    let mut extra = StackStr::<96>::new();
                    if let Some(info) = crate::block::disk_info(disk) {
                        write_disk_raw_headers_into(
                            &mut extra,
                            info.total_sectors,
                            u32::try_from(info.sector_size).unwrap_or(u32::MAX),
                        );
                    }
                    self.send_api_http_bytes_extra(
                        conn_idx,
                        "200 OK",
                        "application/octet-stream",
                        extra.as_str(),
                        &data,
                    );
                }
                Err(e) => self.send_api_json_err(conn_idx, "400 Bad Request", e),
            }
        } else if method == "GET" && path_base == "/ntfs/list" {
            let p = query_param_cow(path, "path").unwrap_or(Cow::Borrowed("/ntfs"));
            match crate::ntfs::list_dir(&p) {
                Ok(items) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(64 + p.len() + items.len() * 64);
                    write_dir_list_header_into(&mut body, &p);
                    for (i, e) in items.iter().enumerate() {
                        write_dir_list_entry_into(&mut body, i, &e.name, e.is_dir, e.size);
                    }
                    body.push_str("]}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_err(conn_idx, "404 Not Found", e),
            }
        } else if method == "GET" && path_base == "/esp/list" {
            let p = query_param_cow(path, "path").unwrap_or(Cow::Borrowed("/"));
            match crate::fat32::list_dir(&p) {
                Ok(items) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(64 + p.len() + items.len() * 64);
                    write_dir_list_header_into(&mut body, &p);
                    let mut emitted = 0usize;
                    for (name, is_dir, size) in items.iter() {
                        if crate::wifi::is_restricted_secret_path(name) {
                            continue;
                        }
                        write_dir_list_entry_into(
                            &mut body,
                            emitted,
                            name,
                            *is_dir,
                            u64::from(*size),
                        );
                        emitted += 1;
                    }
                    body.push_str("]}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_err(conn_idx, "404 Not Found", e),
            }
        } else if method == "GET" && path_base == "/esp/read" {
            let Some(p) = query_param_cow(path, "path") else {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"error\":\"missing ?path=...\"}\n",
                );
                return;
            };
            if crate::wifi::is_restricted_secret_path(&p) {
                self.send_api_http_response(
                    conn_idx,
                    "403 Forbidden",
                    "application/json",
                    "{\"error\":\"access denied: reserved credential file\"}\n",
                );
                return;
            }
            match crate::fat32::read_file(&p, 512 * 1024) {
                Ok(data) => {
                    self.send_api_http_bytes(conn_idx, "200 OK", "application/octet-stream", &data);
                }
                Err(e) => self.send_api_json_err(conn_idx, "404 Not Found", e),
            }
        } else if method == "POST" && path_base == "/esp/write" {
            let confirm = crate::tools::extract_json_bool(body_part, "confirm").unwrap_or(false);
            if !confirm {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"ESP write requires confirm:true\"}\n",
                );
                return;
            }
            let p = crate::tools::extract_json_str(body_part, "path").unwrap_or_default();
            if crate::wifi::is_restricted_secret_write_path(&p) {
                self.send_api_http_response(
                    conn_idx,
                    "403 Forbidden",
                    "application/json",
                    "{\"ok\":false,\"error\":\"access denied: reserved credential file\"}\n",
                );
                return;
            }
            let content = crate::tools::extract_json_str(body_part, "content").unwrap_or_default();
            // The answer leaves after the file is on the disk. See `waits_for_change`.
            match crate::fat32::save(&p, content.as_bytes()) {
                Ok(()) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.push_str("{\"ok\":true,\"message\":\"wrote ");
                    push_u64_dec(&mut body, content.len() as u64);
                    body.push_str(" bytes to '");
                    let _ = write_json_escaped(&mut body, &p);
                    body.push_str("' with readback verified\"}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_ok_err(conn_idx, "400 Bad Request", e),
            }
        } else if method == "GET" && path_base == "/api/net" {
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            self.write_api_net_json_into(&mut body);
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "GET" && path_base == "/net/routes/policy" {
            let body = crate::net_route_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/net/routes/policy/selftest" {
            let body = crate::net_route_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/net/firewall/policy" {
            let body = crate::container_net_firewall::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/net/firewall/selftest" {
            let body = crate::container_net_firewall::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/net/discovery/policy" {
            let body = crate::lan_discovery_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/net/discovery/selftest" {
            let (ok, body) = crate::lan_discovery_policy::selftest_json();
            let code = if ok {
                "200 OK"
            } else {
                "500 Internal Server Error"
            };
            self.send_api_http_response(conn_idx, code, "application/json", &body);
        } else if method == "GET" && path_base == "/bluetooth/policy/status" {
            let body = crate::bluetooth_device_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/bluetooth/policy/selftest" {
            match crate::bluetooth_device_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/wifi/status" {
            let status = crate::wifi::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/wifi/scan" {
            match crate::wifi::request_scan() {
                Ok(()) => {
                    let wifi = crate::wifi::status_json();
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(wifi.len() + 20);
                    let _ = writeln!(body, "{{\"ok\":true,\"wifi\":{wifi}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_ok_err(conn_idx, "503 Service Unavailable", &e),
            }
        } else if method == "POST" && path_base == "/wifi/connect" {
            let ssid = crate::tools::extract_json_str(body_part, "ssid").unwrap_or_default();
            let saved = crate::tools::extract_json_bool(body_part, "saved").unwrap_or(false);
            let open = crate::tools::extract_json_bool(body_part, "open").unwrap_or(false);
            let save = crate::tools::extract_json_bool(body_part, "save").unwrap_or(false);
            let auto_connect =
                crate::tools::extract_json_bool(body_part, "auto_connect").unwrap_or(false);
            let op = if saved {
                crate::wifi::connect_saved(&ssid)
            } else if open {
                crate::wifi::connect_open(&ssid, save, auto_connect)
            } else if let Some(passphrase) = crate::tools::extract_json_str(body_part, "passphrase")
            {
                crate::wifi::connect_wpa2(&ssid, &passphrase, save, auto_connect)
            } else {
                Err(String::from("specify passphrase, open:true, or saved:true"))
            };
            match op {
                Ok(()) => {
                    let wifi = crate::wifi::status_json();
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(wifi.len() + 20);
                    let _ = writeln!(body, "{{\"ok\":true,\"wifi\":{wifi}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_ok_err(conn_idx, "400 Bad Request", &e),
            }
        } else if method == "POST" && path_base == "/wifi/disconnect" {
            match crate::wifi::disconnect() {
                Ok(()) => {
                    let wifi = crate::wifi::status_json();
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(wifi.len() + 20);
                    let _ = writeln!(body, "{{\"ok\":true,\"wifi\":{wifi}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_ok_err(conn_idx, "503 Service Unavailable", &e),
            }
        } else if method == "POST" && path_base == "/wifi/forget" {
            let ssid = crate::tools::extract_json_str(body_part, "ssid").unwrap_or_default();
            match crate::wifi::forget_profile(&ssid) {
                Ok(removed) => {
                    let wifi = crate::wifi::status_json();
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(wifi.len() + 36);
                    let _ = writeln!(
                        body,
                        "{{\"ok\":true,\"removed\":{removed},\"wifi\":{wifi}}}"
                    );
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_ok_err(conn_idx, "400 Bad Request", &e),
            }
        } else if method == "GET" && path_base == "/bench.bin" {
            let mb = query_param_cow(path, "mb")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(2)
                .clamp(1, 8);
            let total = mb * 1024 * 1024;
            let keep_alive = Self::http_response_keep_alive(&self.api_conns[conn_idx], "200 OK");
            let mut pattern = [0u8; 256];
            for (i, b) in pattern.iter_mut().enumerate() {
                *b = ((i as u32).wrapping_mul(31) ^ 0xA5) as u8;
            }
            let c = &mut self.api_conns[conn_idx];
            c.state = ApiConnState::Established;
            append_http_response_head(
                &mut c.tx_buf,
                "200 OK",
                "application/octet-stream",
                "",
                total,
                keep_alive,
            );
            let body_start = c.tx_buf.len();
            c.tx_buf.resize(body_start + total, 0);
            let (chunks, _) = c.tx_buf[body_start..].as_chunks_mut::<256>();
            for chunk in chunks {
                chunk.copy_from_slice(&pattern);
            }
            c.close_after_tx = !keep_alive;
            if !keep_alive {
                c.rx_buf.clear();
            }
            c.waits_for_change = None;
            self.api_requests_served += 1;
            self.pump_tx(conn_idx);
        } else if method == "GET" && path_base == "/input/policy/status" {
            let body = crate::input_device_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/input/policy/selftest" {
            let (ok, body) = crate::input_device_policy::selftest_json();
            let code = if ok {
                "200 OK"
            } else {
                "500 Internal Server Error"
            };
            self.send_api_http_response(conn_idx, code, "application/json", &body);
        } else if method == "GET" && path_base == "/input/controllers/policy" {
            let body = crate::controller_input_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/input/controllers/selftest" {
            let body = crate::controller_input_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/input" {
            match crate::kvm::handle_input_json(body_part) {
                Ok(want_reboot) => {
                    if want_reboot {
                        self.end_session(conn_idx, RemoteEnd::Begin(Goal::Restart { entry: None }));
                    } else {
                        self.send_api_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            "{\"ok\":true}\n",
                        );
                    }
                }
                Err(msg) => self.send_api_json_ok_err(conn_idx, "400 Bad Request", msg),
            }
        } else if (method == "GET" || method == "POST") && path_base == "/gpu/config" {
            if method == "POST" {
                let parse_b = |k: &str| -> Option<bool> {
                    query_param_cow(path, k)
                        .and_then(|v| match v.as_ref() {
                            "1" | "true" | "yes" | "on" => Some(true),
                            "0" | "false" | "no" | "off" => Some(false),
                            _ => None,
                        })
                        .or_else(|| crate::tools::extract_json_bool(body_part, k))
                };
                let parse_u = |k: &str| -> Option<usize> {
                    query_param_cow(path, k)
                        .and_then(|v| v.parse::<usize>().ok())
                        .or_else(|| extract_json_uint_ref(body_part, k))
                };
                crate::nvgpu_qwen4::set_config(crate::nvgpu_qwen4::Qwen4ConfigUpdate {
                    dense_q4: parse_b("dense_q4"),
                    promote_min_freq: parse_u("promote_min_freq")
                        .map(|v| v.min(u16::MAX as usize) as u16),
                    max_promote_per_layer: parse_u("max_promote"),
                    max_inflight_ce: parse_u("max_inflight"),
                    ctx_override: parse_u("ctx"),
                    moe_spec_budget: parse_u("moe_spec"),
                    dflash_enabled: parse_b("dflash"),
                    dflash_q4: parse_b("df_q4"),
                    dflash_adaptive: parse_b("df_adapt"),
                    dflash_draft_max: parse_u("draft_max"),
                    dflash_p_min_x100: parse_u("p_min"),
                    mtp_enabled: parse_b("mtp"),
                    mtp_draft_max: parse_u("mtp_k"),
                    cpu_workers: parse_u("cpu_workers"),
                    qmd_prof: parse_b("qmd_prof"),
                    cache_mib: parse_u("cache_mib"),
                });
                if parse_b("reset_prof") == Some(true) {
                    crate::nvgpu_qwen4::reset_prof();
                }
            }
            let c = crate::nvgpu_qwen4::get_config();
            let prof = crate::nvgpu_qwen4::prof_line().unwrap_or_default();
            let status_line = crate::nvgpu_llm::status_line();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            body.reserve(512 + status_line.len() + prof.len());
            let _ = write!(
                body,
                "{{\"dense_q4\":{},\"promote_min_freq\":{},\"max_promote\":{},\"max_inflight\":{},\"ctx\":{},\"moe_spec\":{},\"dflash\":{},\"df_q4\":{},\"df_adapt\":{},\"draft_max\":{},\"p_min\":{},\"mtp\":{},\"mtp_k\":{},\"cpu_workers\":{},\"qmd_prof\":{},\"cache_mib\":{},\"status\":\"",
                c.dense_q4,
                c.promote_min_freq,
                c.max_promote_per_layer,
                c.max_inflight_ce,
                c.ctx_override,
                c.moe_spec_budget,
                c.dflash_enabled,
                c.dflash_q4,
                c.dflash_adaptive,
                c.dflash_draft_max,
                c.dflash_p_min_x100,
                c.mtp_enabled,
                c.mtp_draft_max,
                c.cpu_workers,
                c.qmd_prof,
                c.cache_mib,
            );
            let _ = write_json_escaped(&mut body, &status_line);
            body.push_str("\",\"prof\":\"");
            let _ = write_json_escaped(&mut body, &prof);
            body.push_str("\"}\n");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "GET" && path_base == "/gpu/qmd_prof" {
            let body = crate::nvgpu_qwen4::qmd_prof_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && (path_base == "/gpu/hal" || path_base == "/gpu/hal/status") {
            let body = crate::gpu_hal::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/hal/arch_selftest" {
            let body = crate::gpu_hal::arch_selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/gpu/vas/status" {
            let body = crate::nvgpu_exec::vas_status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/gpu/vas/clients" {
            let body = crate::nvgpu_exec::vas_clients_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/vas/selftest" {
            let body = crate::nvgpu_exec::vas_selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/gpu/faults/status" {
            let body = crate::gpu_fault_recovery::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/faults/selftest" {
            let body = crate::gpu_fault_recovery::run_selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/gpu/wgpu" {
            #[cfg(feature = "wgpu-custom")]
            let body = crate::wgpu_custom::status_json();
            #[cfg(not(feature = "wgpu-custom"))]
            let body = String::from("{\"enabled\":false}\n");
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/gpu/shaders/store" {
            let body = crate::shader_pack_store::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/shaders/store/verify" {
            match crate::shader_pack_store::verify_self_check_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/gpu/virtio_probe" {
            match crate::virtio_gpu::run_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "501 Not Implemented", &err),
            }
        } else if method == "POST" && path_base == "/demo/gpu_screenshot" {
            #[cfg(all(feature = "desktop-demo", feature = "wgpu-custom"))]
            {
                let tab = query_param_cow(path, "tab");
                let w = query_param_cow(path, "w")
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(640);
                let h = query_param_cow(path, "h")
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(360);
                match crate::demo_host::render_wgpu_demo_bmp(tab.as_deref(), w, h) {
                    Ok(bmp) => self.send_api_http_bytes(conn_idx, "200 OK", "image/bmp", &bmp),
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err)
                    }
                }
            }
            #[cfg(not(all(feature = "desktop-demo", feature = "wgpu-custom")))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without desktop-demo,wgpu-custom features\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/load_shader_pack" {
            #[cfg(feature = "wgpu-custom")]
            {
                let pack_path = query_param_cow(path, "path")
                    .unwrap_or(Cow::Borrowed("/EFI/cranos/SHADERS.CRNP"));
                match crate::wgpu_custom::load_shader_pack_from_path(&pack_path) {
                    Ok(entries) => {
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        body.reserve(pack_path.len() + 48);
                        body.push_str("{\"ok\":true,\"path\":\"");
                        let _ = write_json_escaped(&mut body, &pack_path);
                        body.push_str("\",\"entries\":");
                        push_u64_dec(&mut body, entries as u64);
                        body.push_str("}\n");
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/compile_spirv" {
            #[cfg(feature = "wgpu-custom")]
            {
                let spv_path = query_param(path, "path").unwrap_or_default();
                let stage = query_param(path, "stage").unwrap_or_default();
                let entry = query_param(path, "entry").unwrap_or_else(|| String::from("main"));
                let sm = match query_param(path, "sm") {
                    Some(raw) => match raw.parse::<u32>() {
                        Ok(val) => Some(val),
                        Err(_) => {
                            self.send_api_http_response(
                                conn_idx,
                                "422 Unprocessable Entity",
                                "application/json",
                                "{\"ok\":false,\"error\":\"invalid sm parameter\"}\n",
                            );
                            return;
                        }
                    },
                    None => None,
                };
                let hash_raw = query_param(path, "wgsl_hash").unwrap_or_default();
                let hash_hex = hash_raw.strip_prefix("0x").unwrap_or(&hash_raw);
                let wgsl_hash = match u64::from_str_radix(hash_hex, 16) {
                    Ok(val) => val,
                    Err(_) => {
                        self.send_api_http_response(
                            conn_idx,
                            "422 Unprocessable Entity",
                            "application/json",
                            "{\"ok\":false,\"error\":\"invalid hex wgsl_hash parameter\"}\n",
                        );
                        return;
                    }
                };
                let surface_id = match query_param(path, "surface_id") {
                    Some(raw) => match raw.parse::<u64>().ok().filter(|&v| v != 0) {
                        Some(val) => val,
                        None => {
                            self.send_api_http_response(
                                conn_idx,
                                "422 Unprocessable Entity",
                                "application/json",
                                "{\"ok\":false,\"error\":\"invalid surface_id parameter\"}\n",
                            );
                            return;
                        }
                    },
                    None => {
                        self.send_api_http_response(
                            conn_idx,
                            "422 Unprocessable Entity",
                            "application/json",
                            "{\"ok\":false,\"error\":\"missing surface_id parameter\"}\n",
                        );
                        return;
                    }
                };
                if spv_path.is_empty() {
                    self.send_api_http_response(
                        conn_idx,
                        "422 Unprocessable Entity",
                        "application/json",
                        "{\"ok\":false,\"error\":\"missing path parameter\"}\n",
                    );
                    return;
                }
                match crate::wgpu_custom::compile_spirv_from_path(
                    surface_id, &spv_path, wgsl_hash, &stage, &entry, sm,
                ) {
                    Ok((pack_id, target_sm, crnv_bytes)) => {
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        let _ = writeln!(
                            body,
                            "{{\"ok\":true,\"pack_id\":{pack_id},\"surface_id\":{surface_id},\"sm\":{target_sm},\"crnv_bytes\":{crnv_bytes}}}"
                        );
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/compile_wgsl" {
            #[cfg(feature = "wgpu-custom")]
            {
                match crate::wgpu_custom::compile_wgsl_http_request(path, body_part) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        let body = err.to_http_422_json();
                        self.send_api_http_response(
                            conn_idx,
                            err.http_status(),
                            "application/json",
                            &body,
                        );
                    }
                }
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "GET" && path_base == "/gpu/compiler/status" {
            let body = crate::shader_compiler_ring3::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/compiler/selftest" {
            let (ok, body) = crate::shader_compiler_ring3::run_fault_recovery_selftest_json();
            let status = if ok {
                "200 OK"
            } else {
                "500 Internal Server Error"
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/revoke_surface" {
            #[cfg(feature = "wgpu-custom")]
            {
                match crate::wgpu_custom::revoke_surface_http_request(path, body_part) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/bench_keys" {
            #[cfg(feature = "wgpu-custom")]
            {
                let keys = query_param_cow(path, "keys")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(40)
                    .clamp(1, 200);
                let frames = query_param_cow(path, "frames")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(8)
                    .clamp(1, 64);
                match crate::render_bench::run_json(keys, frames) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err)
                    }
                }
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/wgpu_demo_probe" {
            #[cfg(all(feature = "desktop-demo", feature = "wgpu-custom"))]
            {
                let tab = query_param_cow(path, "tab");
                let w = query_param_cow(path, "w")
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(640);
                let h = query_param_cow(path, "h")
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(360);
                let present =
                    query_param_cow(path, "present").is_some_and(|v| v == "1" || v == "true");
                match crate::demo_host::run_wgpu_demo_probe(tab.as_deref(), w, h, present) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err)
                    }
                }
            }
            #[cfg(not(all(feature = "desktop-demo", feature = "wgpu-custom")))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without desktop-demo,wgpu-custom features\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/wgpu_shader_security_probe" {
            #[cfg(feature = "wgpu-custom")]
            match crate::wgpu_custom::run_shader_security_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err),
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/wgpu_3d_ext_probe" {
            #[cfg(feature = "wgpu-custom")]
            match crate::wgpu_custom::run_ext_3d_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err),
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/wgpu_3d_probe" {
            #[cfg(feature = "wgpu-custom")]
            match crate::wgpu_custom::run_3d_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err),
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/wgpu_probe" {
            #[cfg(feature = "wgpu-custom")]
            match crate::wgpu_custom::run_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err),
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"rebuild cranos-kernel with --features wgpu-custom\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/probe_3d" {
            match crate::nvgpu_exec::probe_turing_3d() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => {
                    self.send_api_json_ok_err_squote(conn_idx, "500 Internal Server Error", &err)
                }
            }
        } else if method == "POST" && path_base == "/gpu/3d_clear" {
            match crate::nvgpu_3d::run_clear_and_tex_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => {
                    self.send_api_json_ok_err_squote(conn_idx, "500 Internal Server Error", &err)
                }
            }
        } else if method == "POST" && path_base == "/gpu/3d_triangle" {
            match crate::nvgpu_3d::run_triangle_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => {
                    self.send_api_json_ok_err_squote(conn_idx, "500 Internal Server Error", &err)
                }
            }
        } else if method == "POST" && path_base == "/gpu/3d_wgsl" {
            match crate::nvgpu_3d::run_cranpose_wgsl_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => {
                    self.send_api_json_ok_err_squote(conn_idx, "500 Internal Server Error", &err)
                }
            }
        } else if method == "GET" && path_base == "/boot/slots" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::BootSlots {
                    conn_idx,
                    op: crate::boot_slots::HttpOp::Status,
                });
        } else if method == "GET" && path_base == "/boot/last_crash" {
            let body = crate::crash_log::read_last();
            self.send_api_http_response(conn_idx, "200 OK", "text/plain; charset=utf-8", &body);
        } else if method == "POST" && path_base == "/boot/arm_b" {
            let tries = query_param(path, "tries")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(1);
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::BootSlots {
                    conn_idx,
                    op: crate::boot_slots::HttpOp::ArmB { tries },
                });
        } else if method == "POST" && path_base == "/boot/promote" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::BootSlots {
                    conn_idx,
                    op: crate::boot_slots::HttpOp::Promote,
                });
        } else if method == "POST" && path_base == "/boot/clear_b" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::BootSlots {
                    conn_idx,
                    op: crate::boot_slots::HttpOp::ClearB,
                });
        } else if method == "GET" && path_base == "/boot/warm-handoff/status" {
            let body = crate::warm_handoff::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/boot/warm-handoff/quiesce" {
            let body = crate::warm_handoff_quiesce::readiness_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/boot/warm-handoff/quiesce/selftest" {
            match crate::warm_handoff_quiesce::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => {
                    self.send_api_http_response(
                        conn_idx,
                        "422 Unprocessable Entity",
                        "application/json",
                        &body,
                    );
                }
            }
        } else if method == "POST" && path_base == "/boot/warm-reboot" {
            let target_str = query_param(path, "target")
                .or_else(|| crate::tools::extract_json_str(body_part, "target"));
            let path_param = query_param(path, "path")
                .or_else(|| crate::tools::extract_json_str(body_part, "path"));
            let sha_str = query_param(path, "sha256")
                .or_else(|| crate::tools::extract_json_str(body_part, "sha256"));
            let dry_run = query_param(path, "dry_run")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                || crate::tools::extract_json_bool(body_part, "dry_run") == Some(true);
            let consume_try = query_param(path, "consume_try")
                .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
                .or_else(|| crate::tools::extract_json_bool(body_part, "consume_try"))
                .unwrap_or(true);

            let expected_sha256 = match sha_str {
                Some(ref s) if !s.trim().is_empty() => {
                    match cranos_runtime::warm_handoff::parse_sha256_hex(s) {
                        Some(d) => Some(d),
                        None => {
                            self.send_api_http_response(
                                conn_idx,
                                "400 Bad Request",
                                "application/json",
                                "{\"ok\":false,\"error\":\"sha256 must be 64 hex characters\"}\n",
                            );
                            return;
                        }
                    }
                }
                _ => None,
            };

            let target = match target_str.as_deref() {
                None | Some("") => match path_param {
                    Some(p) if !p.trim().is_empty() => {
                        crate::boot_slots::WarmTarget::Path { path: p }
                    }
                    _ => crate::boot_slots::WarmTarget::Auto,
                },
                Some("auto") => crate::boot_slots::WarmTarget::Auto,
                Some("slot_b") | Some("b") | Some("B") => crate::boot_slots::WarmTarget::SlotB,
                Some("stable") | Some("Stable") => crate::boot_slots::WarmTarget::Stable,
                Some("path") => match path_param {
                    Some(p) if !p.trim().is_empty() => {
                        crate::boot_slots::WarmTarget::Path { path: p }
                    }
                    _ => {
                        self.send_api_http_response(
                            conn_idx,
                            "400 Bad Request",
                            "application/json",
                            "{\"ok\":false,\"error\":\"target=path requires path parameter\"}\n",
                        );
                        return;
                    }
                },
                Some(other) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(other.len() + 96);
                    body.push_str("{\"ok\":false,\"error\":\"unknown warm-reboot target '");
                    let _ = write_json_escaped(&mut body, other);
                    body.push_str("' (want auto|slot_b|stable|path)\"}\n");
                    self.finish_api_scratch(conn_idx, "400 Bad Request", "application/json", body);
                    return;
                }
            };

            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::WarmReboot {
                    conn_idx,
                    req: crate::warm_handoff::WarmRebootRequest {
                        target,
                        expected_sha256,
                        dry_run,
                        consume_try,
                    },
                });
        } else if method == "GET" && path_base == "/clipboard" {
            let body = crate::clipboard::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/clipboard" {
            let mut body = core::mem::take(&mut self.api_body_scratch);
            let mut json_scratch = self.take_api_json_scratch();
            let body_res: Result<(), String> = (|| {
                let req = parse_net_clipboard_req(body_part, &mut json_scratch)
                    .map_err(|_| String::from("invalid JSON"))?;
                if let Some(text) = req.text.map(|s| s.resolve(&json_scratch)) {
                    let g = crate::clipboard::set_host_text("API", text).map_err(String::from)?;
                    write_net_clipboard_gen_json_into(g, &mut body);
                    return Ok(());
                }
                match req.action.map(|s| s.resolve(&json_scratch)) {
                    Some("approve") => {
                        let binding = crate::live_window::active_binding()
                            .ok_or_else(|| String::from("no active container"))?;
                        let shown = req.generation;
                        let (g, label) = crate::clipboard::approve_container(binding, shown)
                            .map_err(String::from)?;
                        write_net_clipboard_approve_json_into(g, &label, &mut body);
                        Ok(())
                    }
                    Some("policy") => {
                        let mode = req
                            .mode
                            .map(|s| s.resolve(&json_scratch))
                            .and_then(cranos_runtime::clipboard::ClipboardPolicy::parse)
                            .ok_or_else(|| String::from("expected mode: manual or auto"))?;
                        let binding = crate::live_window::active_binding()
                            .ok_or_else(|| String::from("no active container"))?;
                        let label = crate::clipboard::set_container_policy(binding, mode)
                            .ok_or_else(|| String::from("container not registered"))?;
                        write_net_clipboard_policy_json_into(mode.as_str(), &label, &mut body);
                        Ok(())
                    }
                    Some("clear") => {
                        crate::clipboard::clear_history();
                        body.clear();
                        body.push_str("{\"ok\":true,\"cleared\":true}\n");
                        Ok(())
                    }
                    _ => Err(String::from(
                        "expected text or action (approve|policy|clear)",
                    )),
                }
            })();
            self.return_api_json_scratch(json_scratch);
            match body_res {
                Ok(()) => self.finish_api_scratch(conn_idx, "200 OK", "application/json", body),
                Err(e) => {
                    if body.capacity() <= 65_536 {
                        self.api_body_scratch = body;
                    }
                    self.send_api_json_ok_err(conn_idx, "400 Bad Request", &e);
                }
            }
        } else if method == "GET" && path_base == "/displays" {
            let outputs = crate::gpu_bridge::display_outputs_snapshot().map(|inv| inv.json());
            let (gw, gh) = crate::fb::screen_dims();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            let _ = writeln!(
                body,
                "{{\"gop\":[{gw},{gh}],\"outputs\":{}}}",
                outputs.as_deref().unwrap_or("null")
            );
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "POST" && path_base == "/displays/mode" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::DisplaySetMode {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "GET" && path_base == "/apps/search" {
            let query = query_param(path, "q").unwrap_or_default();
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::AppSearch { conn_idx, query });
        } else if method == "GET" && path_base == "/apps/install/status" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::AppInstallStatus { conn_idx });
        } else if method == "POST" && path_base == "/apps/install/rescan" {
            crate::app_installer::rescan_builder();
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::AppInstallStatus { conn_idx });
        } else if method == "POST" && path_base == "/apps/install/cancel" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::AppInstallCancel {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "POST" && path_base == "/apps/install" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::AppInstall {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "GET" && path_base == "/apps/catalog/policy" {
            let body = crate::app_catalog_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/apps/catalog/selftest" {
            match crate::app_catalog_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/apps/url-router/policy" {
            let body = crate::url_scheme_router::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/apps/url-router/selftest" {
            match crate::url_scheme_router::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/apps/packages/catalog" {
            let (status, body) = crate::app_installer::revisions::catalog_json();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/apps/packages/publish" {
            let (status, body) = crate::app_installer::revisions::publish_json(body_part);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/apps/packages/rollback" {
            let app_id = query_param(path, "app_id")
                .or_else(|| crate::tools::extract_json_str(body_part, "app_id"))
                .unwrap_or_default();
            let (status, body) = crate::app_installer::revisions::rollback_json(&app_id);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/apps/packages/mode" {
            let app_id = query_param(path, "app_id")
                .or_else(|| crate::tools::extract_json_str(body_part, "app_id"))
                .unwrap_or_default();
            let mode = query_param(path, "mode")
                .or_else(|| crate::tools::extract_json_str(body_part, "mode"))
                .unwrap_or_default();
            let group = query_param(path, "group")
                .or_else(|| crate::tools::extract_json_str(body_part, "group"));
            let (status, body) =
                crate::app_installer::revisions::switch_mode_json(&app_id, &mode, group.as_deref());
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/apps/packages/remove" {
            let app_id = query_param(path, "app_id")
                .or_else(|| crate::tools::extract_json_str(body_part, "app_id"))
                .unwrap_or_default();
            let (status, body) = crate::app_installer::revisions::remove_app_json(&app_id);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/apps/packages/home/write" {
            let app_id = query_param(path, "app")
                .or_else(|| crate::tools::extract_json_str(body_part, "app"))
                .unwrap_or_default();
            let rel_path = query_param(path, "path")
                .or_else(|| crate::tools::extract_json_str(body_part, "path"))
                .unwrap_or_default();
            let content = crate::tools::extract_json_str(body_part, "content")
                .unwrap_or_else(|| String::from(body_part));
            let (status, body) = crate::app_installer::revisions::home_write_json(
                &app_id,
                &rel_path,
                content.as_bytes(),
            );
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/apps/packages/home/read" {
            let app_id = query_param(path, "app").unwrap_or_default();
            let rel_path = query_param(path, "path").unwrap_or_default();
            match crate::app_installer::revisions::home_read_bytes(&app_id, &rel_path) {
                Ok(bytes) => {
                    self.send_api_http_bytes(
                        conn_idx,
                        "200 OK",
                        "application/octet-stream",
                        &bytes,
                    );
                }
                Err((status, body)) => {
                    self.send_api_http_response(conn_idx, status, "application/json", &body);
                }
            }
        } else if method == "GET" && path_base == "/apps/packages/home/list" {
            let app_id = query_param(path, "app").unwrap_or_default();
            let (status, body) = crate::app_installer::revisions::home_list_json(&app_id);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/vr/games" {
            let rescan = query_param_cow(path, "rescan").as_deref() == Some("1");
            if rescan {
                crate::vr_games::show(crate::vr_games::find());
            }
            let games = crate::vr_games::list();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            body.reserve(64 + games.len() * 192);
            body.push_str("{\"games\":[");
            for (i, g) in games.iter().enumerate() {
                write_vr_game_entry_json_into(
                    &mut body,
                    i,
                    &g.app_id,
                    &g.exe_rel,
                    &g.install_dir,
                    &g.library_root,
                    &g.name,
                );
            }
            body.push_str("],\"ok\":true}");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "POST" && path_base == "/vr/games/launch" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::VrLaunchGame {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "GET" && path_base == "/vm/window" {
            let body = crate::live_window::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/vm/status" {
            let mut body = crate::svm::status_json();
            crate::smp::append_core_idle_field_to_vm_status_json(&mut body);
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/vm/virt/status" {
            let body = crate::vtx::virt_status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/vmm/profiles" {
            let body = crate::vmm_profiles::profiles_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/vmm/profiles/selftest" {
            let body = crate::vmm_profiles::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/smp/tls_check" {
            let body = crate::smp_selftest::tls_check_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/smp/selftest" {
            let body = crate::smp_selftest::run_selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/worker/stats" {
            let body = crate::worker::stats_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/worker/status" {
            let id = query_param(path, "id")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let body = crate::worker::status_json(id);
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/worker/start" {
            match crate::worker::start_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/worker/cancel" {
            let id = crate::tools::extract_json_u64(body_part, "id").unwrap_or(0);
            let body = crate::worker::cancel_json(id);
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/services/ipc/status" {
            let body = crate::services::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/services/ipc/revoke" {
            match crate::services::revoke_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/services/ipc/mic_pcm" {
            match crate::services::push_mic_pcm_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/services/ipc/camera_frame" {
            match crate::services::enqueue_camera_frame_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/services/ipc/tls_fixture" {
            match crate::services::tls_fixture_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/ring3_ui/status" {
            let body = crate::ring3_ui_host::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/ring3_ui/exec_elf" {
            let (ok, body) = crate::ring3_ui_host::exec_ring3_ui_elf_json(body_part);
            let status = if ok {
                "200 OK"
            } else {
                "422 Unprocessable Entity"
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/toolchain/differential/status" {
            let body = crate::compiler_differential::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/toolchain/differential/selftest" {
            let body = crate::compiler_differential::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/security/vault/policy" {
            let body = crate::secret_vault_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/security/vault/selftest" {
            let body = crate::secret_vault_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/security/capabilities/status" {
            let body = crate::capability_broker::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/security/capabilities/selftest" {
            let body = crate::capability_broker::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/security/attestation/status" {
            let body = crate::measured_boot_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/security/attestation/selftest" {
            match crate::measured_boot_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/security/loader/policy" {
            let body = crate::elf_loader_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/security/loader/selftest" {
            let body = crate::elf_loader_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/packages/tx/policy" {
            let body = crate::package_update_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/packages/tx/selftest" {
            let body = crate::package_update_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/security/remote/policy" {
            let body = crate::remote_access_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/security/remote/selftest" {
            let body = crate::remote_access_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/system/app-watchdog/policy" {
            let body = crate::app_watchdog_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/system/app-watchdog/selftest" {
            let body = crate::app_watchdog_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/toolchain/proc-macro/policy" {
            let body = crate::proc_macro_sandbox::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/toolchain/proc-macro/selftest" {
            let body = crate::proc_macro_sandbox::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/drivers" {
            let body = crate::driver_host::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/drivers/receipts" {
            let body = crate::driver_host::receipts_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/drivers/camera/status" {
            let body = crate::driver_host::camera_status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/drivers/camera/replay" {
            match crate::driver_host::camera_replay_attach_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/camera/replay/disconnect" {
            match crate::driver_host::camera_replay_disconnect_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/camera/replay/reconnect" {
            match crate::driver_host::camera_replay_reconnect_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/camera/replay/detach" {
            let body = crate::driver_host::camera_replay_detach_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/drivers/net/status" {
            let body = crate::net_driver_sdk::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/drivers/net/selftest" {
            match crate::net_driver_sdk::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/drivers/gpu/status" {
            let body = crate::gpu_driver_sdk::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST"
            && (path_base == "/drivers/gpu/probe" || path_base == "/drivers/gpu/reset")
        {
            let result = if path_base == "/drivers/gpu/probe" {
                crate::gpu_driver_sdk::probe_json()
            } else {
                crate::gpu_driver_sdk::reset_json()
            };
            match result {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/drivers/serial/status" {
            let body = crate::usb_serial::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/drivers/serial/selftest" {
            let body = crate::usb_serial::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/drivers/storage/status" {
            let body = crate::storage_driver_sdk::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/drivers/storage/selftest" {
            let body = crate::storage_driver_sdk::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/drivers/policy/status" {
            let body = crate::boot_driver_guard::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/drivers/policy/evaluate" {
            match crate::boot_driver_guard::evaluate_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/policy/selftest" {
            let body = crate::boot_driver_guard::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/drivers/status" {
            let id = query_param_cow(path, "id")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let body = crate::driver_host::job_status_json(id);
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/drivers/trial" {
            match crate::driver_host::trial_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/cancel" {
            let id = crate::tools::extract_json_u64(body_part, "id").unwrap_or(0);
            let body = crate::driver_host::cancel_json(id);
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/drivers/install" {
            match crate::driver_host::install_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/rollback" {
            match crate::driver_host::rollback_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/uninstall" {
            match crate::driver_host::uninstall_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/fault" {
            match crate::driver_host::fault_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/service/start" {
            match crate::driver_service::start_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/service/stop" {
            match crate::driver_service::stop_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/service/call" {
            match crate::driver_service::call_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/drivers/service/reply" {
            let name = query_param_cow(path, "name").unwrap_or_default();
            let id = query_param_cow(path, "id")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let body = crate::driver_service::reply_json(&name, id);
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/drivers/service/cancel_call" {
            match crate::driver_service::cancel_call_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/dev/acceptance/status" {
            let body = crate::dev_acceptance::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/dev/acceptance/run" {
            match crate::dev_acceptance::run_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/dev/status" {
            let body = crate::dev_loop::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/dev/receipts" {
            let body = crate::dev_loop::receipts_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/dev/test" {
            let id = query_param_cow(path, "id")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let body = crate::dev_loop::test_status_json(id);
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/dev/policy" {
            match crate::dev_loop::set_policy_user_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err((code, err)) => {
                    self.send_api_json_ok_err(conn_idx, dev_http_status(code), &err)
                }
            }
        } else if method == "POST" && path_base == "/dev/cancel" {
            match crate::dev_loop::cancel_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err((code, err)) => {
                    self.send_api_json_ok_err(conn_idx, dev_http_status(code), &err)
                }
            }
        } else if method == "POST" && (path_base == "/dev/op" || path_base == "/dev/llm_op") {
            let caller = if path_base == "/dev/llm_op" {
                cranos_runtime::dev_loop::DevCaller::Llm
            } else {
                cranos_runtime::dev_loop::DevCaller::User
            };
            if crate::dev_loop::is_async_kernel_op(body_part) {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::DevKernelOp {
                        conn_idx,
                        caller,
                        body: String::from(body_part),
                    });
            } else {
                match crate::dev_loop::exec_op_json(caller, body_part) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err((code, err)) => {
                        self.send_api_json_ok_err(conn_idx, dev_http_status(code), &err)
                    }
                }
            }
        } else if method == "POST" && path_base == "/vm/probe" {
            if !crate::svm::is_supported() && crate::vtx::is_supported() {
                let (status, body) = crate::vtx::run_vtx_probe();
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            } else {
                match crate::svm::run_vmrun_probe() {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err_squote(conn_idx, "501 Not Implemented", &err)
                    }
                }
            }
        } else if method == "POST" && path_base == "/vm/vtx_probe" {
            let (status, body) = crate::vtx::run_vtx_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_ondemand_guest" {
            let (status, body) = crate::vtx::run_vtx_ondemand_guest_cycle();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_snapshot_probe" {
            let (status, body) = crate::vtx::run_vtx_snapshot_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_device_probe" {
            let (status, body) = crate::vtx::run_vtx_device_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_virtio_probe" {
            let (status, body) = crate::vtx::run_vtx_virtio_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_smp_probe" {
            let (status, body) = crate::vtx::run_vtx_smp_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_zygote_probe" {
            let (status, body) = crate::vtx::run_vtx_zygote_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_net_fb_probe" {
            let (status, body) = crate::vtx::run_vtx_net_fb_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_container_probe" {
            let (status, body) = crate::vtx::run_vtx_container_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_pool_probe" {
            let (status, body) = crate::vtx::run_vtx_pool_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_mp_snd_probe" {
            let (status, body) = crate::vtx::run_vtx_mp_snd_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_gpu_snap_probe" {
            let (status, body) = crate::vtx::run_vtx_gpu_snap_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_smp_huge_probe" {
            let (status, body) = crate::vtx::run_vtx_smp_huge_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_pci_smp_linux_probe" {
            let (status, body) = crate::vtx::run_vtx_pci_smp_linux_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_uefi_ovmf_probe" {
            let (status, body) = crate::vtx::run_vtx_uefi_ovmf_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_ovmf_platform_probe" {
            let (status, body) = crate::vtx::run_vtx_ovmf_platform_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_ovmf_zygote_probe" {
            let (status, body) = crate::vtx::run_vtx_ovmf_zygote_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_virtio_dual_os_probe" {
            let (status, body) = crate::vtx::run_vtx_virtio_dual_os_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_linux_zygote_probe" {
            let (status, body) = crate::vtx::run_vtx_linux_zygote_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_media_balloon_probe" {
            let (status, body) = crate::vtx::run_vtx_media_balloon_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_venus_v2_nested_probe" {
            let (status, body) = crate::vtx::run_vtx_venus_v2_nested_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_host_services_dualos_probe" {
            let (status, body) = crate::vtx::run_vtx_host_services_dualos_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_vtd_pci_lifecycle_probe" {
            let (status, body) = crate::vtx::run_vtx_vtd_pci_lifecycle_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_ipc_build_budget_probe" {
            let (status, body) = crate::vtx::run_vtx_ipc_build_budget_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_bootstrap_driver_sandbox_probe" {
            let (status, body) = crate::vtx::run_vtx_bootstrap_driver_sandbox_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_gpu_shared_arbiter_capture_probe" {
            let (status, body) = crate::vtx::run_vtx_gpu_shared_arbiter_capture_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST"
            && path_base == "/vm/vtx_multiwindow_clipboard_intent_audio_probe"
        {
            let (status, body) = crate::vtx::run_vtx_multiwindow_clipboard_intent_audio_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_vr_zygote_dual_workload_probe" {
            let (status, body) = crate::vtx::run_vtx_vr_zygote_dual_workload_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_autonomous_loop_updates_tray_probe" {
            let (status, body) = crate::vtx::run_vtx_autonomous_loop_updates_tray_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_multidisplay_vfs_bootgate_probe" {
            let (status, body) = crate::vtx::run_vtx_multidisplay_vfs_bootgate_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_idle_power_warm_display_probe" {
            let (status, body) = crate::vtx::run_vtx_idle_power_warm_display_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_live_sleep_zerocopy_autoprep_probe" {
            let (status, body) = crate::vtx::run_vtx_live_sleep_zerocopy_autoprep_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_direct_blk_eject_glx_gpuidle_probe" {
            let (status, body) = crate::vtx::run_vtx_direct_blk_eject_glx_gpuidle_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_ap_handback_wait_hiber_probe" {
            let (status, body) = crate::vtx::run_vtx_ap_handback_wait_hiber_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_rcu_wait_cache_wake_probe" {
            let (status, body) = crate::vtx::run_vtx_rcu_wait_cache_wake_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_vkinit_cmdline_id_multiprotocol_probe" {
            let (status, body) = crate::vtx::run_vtx_vkinit_cmdline_id_multiprotocol_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_async_wl_warm_vk_idle_ap_probe" {
            let (status, body) = crate::vtx::run_vtx_async_wl_warm_vk_idle_ap_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_readahead_hint_driver_warmup_probe" {
            let (status, body) = crate::vtx::run_vtx_readahead_hint_driver_warmup_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_halted_sleep_start_pages_probe" {
            let (status, body) = crate::vtx::run_vtx_halted_sleep_start_pages_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_boot_linux" {
            let img_path = query_param(path, "path")
                .unwrap_or_else(|| String::from(crate::build_service::DEFAULT_LINUX_KERNEL));
            let initrd_path = query_param(path, "initrd");
            let mem_mib = query_param(path, "mem_mib")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(128);
            let max_exits = query_param(path, "max_exits")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(50_000);
            let cmdline = crate::tools::extract_json_str(body_part.trim(), "cmdline");
            let (status, body) = crate::vtx::boot_linux_bzimage_vtx(
                &img_path,
                initrd_path.as_deref(),
                mem_mib,
                max_exits,
                cmdline.as_deref(),
            );
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/window_probe" {
            match crate::svm::run_window_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "501 Not Implemented", &err),
            }
        } else if method == "POST" && path_base == "/vm/virtio_probe" {
            match crate::svm::run_virtio_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "501 Not Implemented", &err),
            }
        } else if method == "POST" && path_base == "/vm/pci_probe" {
            match crate::svm::run_pci_passthrough_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "501 Not Implemented", &err),
            }
        } else if method == "POST" && path_base == "/vm/venus_probe" {
            match crate::svm::run_venus_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "501 Not Implemented", &err),
            }
        } else if method == "GET" && path_base == "/gpu/service/status" {
            let status = crate::gpu_bridge::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/gpu/service/bar1_race_selftest" {
            let body = crate::gpu_bridge::bar1_race_selftest_json();
            self.send_api_json_line(conn_idx, "200 OK", &body);
        } else if method == "GET" && path_base == "/services/ring3/status" {
            let body = crate::ring3_core_services::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/services/ring3/start" {
            let body = crate::ring3_core_services::start_persistent_services_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/services/ring3/stop" {
            let body = crate::ring3_core_services::stop_persistent_services_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/services/ring3/http/test" {
            let (code, body) = crate::ring3_core_services::http_test_json(body_part);
            let status = match code {
                200 => "200 OK",
                400 => "400 Bad Request",
                _ => "503 Service Unavailable",
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/services/ring3/xapian/query" {
            let (code, body) = crate::ring3_core_services::xapian_query_json(body_part);
            let status = match code {
                200 => "200 OK",
                400 => "400 Bad Request",
                500 => "500 Internal Server Error",
                _ => "503 Service Unavailable",
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/services/ring3/qwen/dispatch" {
            let (code, body) = crate::ring3_core_services::qwen_dispatch_json(body_part);
            let status = match code {
                200 => "200 OK",
                400 => "400 Bad Request",
                422 => "422 Unprocessable Entity",
                500 => "500 Internal Server Error",
                _ => "503 Service Unavailable",
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/vmm/ring3/status" {
            let body = crate::ring3_vmm::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/vmm/ring3/verify" {
            let (code, body) = crate::ring3_vmm::verify_json(body_part);
            let status = match code {
                200 => "200 OK",
                400 => "400 Bad Request",
                500 => "500 Internal Server Error",
                _ => "503 Service Unavailable",
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vmm/ring3/stop" {
            let body = crate::ring3_vmm::stop_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/service/stop" {
            let force = query_param_cow(path, "force")
                .is_some_and(|v| matches!(v.as_ref(), "1" | "true" | "yes"))
                || crate::tools::extract_json_bool(body_part, "force").unwrap_or(false);
            match crate::gpu_bridge::stop_idle_service(force) {
                Ok(stopping) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    let _ = writeln!(body, "{{\"ok\":true,\"stopping\":{stopping}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "409 Conflict", &err),
            }
        } else if method == "GET" && path_base == "/usb/net/status" {
            let status = crate::net::usb::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "GET" && path_base == "/usb/policy/status" {
            let body = crate::usb_device_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/usb/policy/selftest" {
            match crate::usb_device_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/adb/status" {
            let status = crate::adb::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/adb/connect" {
            let timeout_ms = query_param_cow(path, "timeout_ms")
                .and_then(|s| s.parse::<u64>().ok())
                .or_else(|| crate::tools::extract_json_u64(body_part, "timeout_ms"))
                .unwrap_or(15_000)
                .clamp(500, 60_000);
            match crate::adb::connect(timeout_ms) {
                Ok(banner) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(banner.len() + 28);
                    body.push_str("{\"ok\":true,\"banner\":\"");
                    let _ = write_json_escaped(&mut body, &banner);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "502 Bad Gateway", &err),
            }
        } else if method == "POST" && path_base == "/adb/shell" {
            let trimmed = body_part.trim();
            let cmd = query_param_cow(path, "cmd")
                .or_else(|| crate::tools::extract_json_str(trimmed, "cmd").map(Cow::Owned))
                .unwrap_or(Cow::Borrowed(trimmed));
            let timeout_ms = query_param_cow(path, "timeout_ms")
                .and_then(|s| s.parse::<u64>().ok())
                .or_else(|| crate::tools::extract_json_u64(trimmed, "timeout_ms"))
                .unwrap_or(15_000)
                .clamp(500, 120_000);
            if cmd.trim().is_empty() {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"missing cmd\"}\n",
                );
            } else {
                match crate::adb::shell(cmd.trim(), timeout_ms) {
                    Ok(output) => {
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        body.reserve(output.len() + 28);
                        body.push_str("{\"ok\":true,\"output\":\"");
                        let _ = write_json_escaped(&mut body, &output);
                        body.push_str("\"}\n");
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                    Err(err) => self.send_api_json_ok_err(conn_idx, "502 Bad Gateway", &err),
                }
            }
        } else if method == "POST" && path_base == "/adb/push" {
            let trimmed = body_part.trim();
            let src = query_param_cow(path, "src")
                .or_else(|| crate::tools::extract_json_str(trimmed, "src").map(Cow::Owned))
                .unwrap_or_default();
            let dst = query_param_cow(path, "dst")
                .or_else(|| crate::tools::extract_json_str(trimmed, "dst").map(Cow::Owned))
                .unwrap_or_default();
            if src.trim().is_empty() || dst.trim().is_empty() {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"missing src or dst\"}\n",
                );
            } else {
                match crate::adb::push_host_file(src.trim(), dst.trim()) {
                    Ok(bytes) => {
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        let _ = writeln!(body, "{{\"ok\":true,\"bytes\":{bytes}}}");
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                    Err(err) => self.send_api_json_ok_err(conn_idx, "502 Bad Gateway", &err),
                }
            }
        } else if method == "POST" && path_base == "/adb/cmd" {
            let trimmed = body_part.trim();
            let args = query_param_cow(path, "args")
                .or_else(|| crate::tools::extract_json_str(trimmed, "args").map(Cow::Owned))
                .unwrap_or(Cow::Borrowed(trimmed));
            match crate::adb::exec_cli(&args) {
                Ok(output) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(output.len() + 28);
                    body.push_str("{\"ok\":true,\"output\":\"");
                    let _ = write_json_escaped(&mut body, &output);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "502 Bad Gateway", &err),
            }
        } else if method == "POST" && path_base == "/adb/key" {
            let trimmed = body_part.trim();
            let (priv_pem, pub_opt) = if trimmed.starts_with('{') {
                let k = crate::tools::extract_json_str(trimmed, "key").unwrap_or_default();
                let p = crate::tools::extract_json_str(trimmed, "pub");
                (k, p)
            } else {
                (String::from(trimmed), None)
            };
            match crate::adb::set_key_pem(
                priv_pem.as_bytes(),
                pub_opt.as_ref().map(|s| s.as_bytes()),
            ) {
                Ok(src) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(src.len() + 28);
                    body.push_str("{\"ok\":true,\"source\":\"");
                    let _ = write_json_escaped(&mut body, &src);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "400 Bad Request", &err),
            }
        } else if method == "GET" && path_base == "/remote/status" {
            let body = crate::remote_window::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/remote/screenshot" {
            if let Some(bmp) = crate::remote_window::screenshot_bmp() {
                self.send_api_http_bytes(conn_idx, "200 OK", "image/bmp", &bmp);
            } else {
                self.send_api_http_response(
                    conn_idx,
                    "404 Not Found",
                    "application/json",
                    "{\"ok\":false,\"error\":\"no remote window frame captured\"}\n",
                );
            }
        } else if method == "POST" && path_base == "/remote/connect" {
            let host = query_param(path, "host").unwrap_or_default();
            let port = query_param(path, "port")
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(5920);
            let x = query_param(path, "x")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(0);
            let y = query_param(path, "y")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(0);
            if let Some(ip) = parse_ipv4(&host) {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::RemoteWindow {
                        conn_idx,
                        cmd: crate::remote_window::RemoteWindowCmd::Connect { ip, port, x, y },
                    });
            } else {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"invalid IPv4 host parameter\"}\n",
                );
            }
        } else if method == "POST" && path_base == "/remote/pull" {
            let present = query_param(path, "present").as_deref() == Some("1");
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::RemoteWindow {
                    conn_idx,
                    cmd: crate::remote_window::RemoteWindowCmd::Pull { present },
                });
        } else if method == "POST" && path_base == "/remote/input" {
            let kind =
                query_param(path, "kind").and_then(|s| crate::remote_window::parse_input_kind(&s));
            let flags = query_param(path, "flags")
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(0);
            let a = query_param(path, "a")
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(0);
            let b = query_param(path, "b")
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(0);
            if let Some(kind) = kind {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::RemoteWindow {
                        conn_idx,
                        cmd: crate::remote_window::RemoteWindowCmd::Input { kind, flags, a, b },
                    });
            } else {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"kind must be move(2), button(3), or key(4)\"}\n",
                );
            }
        } else if method == "POST" && path_base == "/remote/disconnect" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::RemoteWindow {
                    conn_idx,
                    cmd: crate::remote_window::RemoteWindowCmd::Disconnect,
                });
        } else if method == "POST" && path_base == "/vm/boot_linux" {
            let img_path = query_param(path, "path")
                .unwrap_or_else(|| String::from(crate::build_service::DEFAULT_LINUX_KERNEL));
            let initrd_path = query_param(path, "initrd");
            let blk_path = query_param(path, "blk");
            let mem_mib = query_param(path, "mem_mib")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(256);
            let max_exits = query_param(path, "max_exits")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(50_000);
            let cmdline = crate::tools::extract_json_str(body_part.trim(), "cmdline");
            let gpu_pt = query_param(path, "gpu_passthrough")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            if !crate::svm::is_supported() && crate::vtx::is_supported() && !gpu_pt {
                let (status, body) = crate::vtx::boot_linux_bzimage_vtx(
                    &img_path,
                    initrd_path.as_deref(),
                    mem_mib,
                    max_exits,
                    cmdline.as_deref(),
                );
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            } else {
                match crate::svm::boot_linux_bzimage_from_ext4(
                    &img_path,
                    initrd_path.as_deref(),
                    blk_path.as_deref(),
                    mem_mib,
                    max_exits,
                    cmdline.as_deref(),
                    if gpu_pt {
                        crate::svm::TestCard::Given
                    } else {
                        crate::svm::TestCard::None
                    },
                    None,
                ) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        let status = if err.contains("AMD SVM") || err.contains("AMD-Vi") {
                            "501 Not Implemented"
                        } else {
                            "422 Unprocessable Entity"
                        };
                        self.send_api_json_ok_err(conn_idx, status, &err);
                    }
                }
            }
        } else if method == "POST" && path_base == "/vm/card_smoke" {
            match crate::nvgpu_card::run_card_link_smoke() {
                Ok(msg) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(msg.len() + 28);
                    body.push_str("{\"ok\":true,\"smoke\":\"");
                    let _ = write_json_escaped(&mut body, &msg);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(msg) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &msg),
            }
        } else if method == "POST" && path_base == "/vm/card_test" {
            let number = |name| query_param(path, name).and_then(|s| s.parse::<u64>().ok());
            let seconds = number("seconds").unwrap_or(400).min(900);
            let request = crate::card_test::Request {
                image: query_param(path, "image")
                    .unwrap_or_else(|| "vol0:/cranos/suspend-test.img".into()),
                seconds,
                limit: number("limit").unwrap_or(seconds + 120).min(1_200),
            };
            self.end_session(conn_idx, RemoteEnd::TestCard(request));
        } else if method == "GET" && path_base == "/vm/iommu" {
            let body = crate::iommu::status_json();
            let status = if body.contains("\"ok\":true") {
                "200 OK"
            } else {
                "501 Not Implemented"
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/iommu/driver_probe" {
            let b_raw = query_param(path, "bus");
            let d_raw = query_param(path, "dev");
            let f_raw = query_param(path, "func");
            let target_res: Result<Option<(u8, u8, u8)>, String> = if b_raw.is_none()
                && d_raw.is_none()
                && f_raw.is_none()
            {
                Ok(None)
            } else {
                match (
                    b_raw.and_then(|s| s.parse::<u8>().ok()),
                    d_raw.and_then(|s| s.parse::<u8>().ok()).filter(|&d| d < 32),
                    f_raw.and_then(|s| s.parse::<u8>().ok()).filter(|&f| f < 8),
                ) {
                    (Some(b), Some(d), Some(f)) => Ok(Some((b, d, f))),
                    _ => Err(String::from(
                        "expected bus (0..=255), dev (0..=31), and func (0..=7) query parameters",
                    )),
                }
            };
            match target_res.and_then(crate::iommu::driver_domain_roundtrip_probe) {
                Ok(body) => {
                    let status = if body.contains("\"ok\":true") {
                        "200 OK"
                    } else {
                        "500 Internal Server Error"
                    };
                    self.send_api_http_response(conn_idx, status, "application/json", &body);
                }
                Err(err) => {
                    let status = if err.contains("AMD-Vi unavailable")
                        || err.contains("IOMMU unavailable")
                    {
                        "501 Not Implemented"
                    } else {
                        "422 Unprocessable Entity"
                    };
                    self.send_api_json_ok_err(conn_idx, status, &err);
                }
            }
        } else if method == "POST" && path_base == "/vm/gpu_handoff" {
            let mem_mib = query_param_cow(path, "mem_mib")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(64);
            let do_flr = query_param_cow(path, "flr")
                .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("false"));
            let reinit = query_param_cow(path, "reinit")
                .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("false"));
            match crate::iommu::handoff_gpu_roundtrip(mem_mib, do_flr, reinit) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => {
                    let status = if err.contains("AMD-Vi unavailable")
                        || err.contains("IOMMU unavailable")
                    {
                        "501 Not Implemented"
                    } else {
                        "422 Unprocessable Entity"
                    };
                    self.send_api_json_ok_err(conn_idx, status, &err);
                }
            }
        } else if method == "POST" && path_base == "/vm/probe64" {
            match crate::svm::run_long_mode_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err_squote(conn_idx, "501 Not Implemented", &err),
            }
        } else if method == "GET" && path_base == "/gpu/vsync" {
            let body = crate::nvgpu_ui::vsync_status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET"
            && (path_base == "/gpu/compositor" || path_base == "/gpu/compositor/status")
        {
            let body = crate::gpu_compositor::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/compositor" {
            if let Some(b) = query_param(path, "backend") {
                if b.eq_ignore_ascii_case("cpu_reference") || b.eq_ignore_ascii_case("cpu") {
                    crate::gpu_compositor::set_preferred_backend(
                        cranos_runtime::compositor::CompositorBackendKind::CpuReference,
                    );
                } else if b.eq_ignore_ascii_case("gpu_textured_quad")
                    || b.eq_ignore_ascii_case("gpu")
                {
                    crate::gpu_compositor::set_preferred_backend(
                        cranos_runtime::compositor::CompositorBackendKind::GpuTexturedQuad,
                    );
                }
            }
            if query_param(path, "inject_alloc_fail")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            {
                crate::gpu_compositor::inject_next_alloc_failure();
            }
            let body = crate::gpu_compositor::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/backdrop_isolation_probe" {
            match crate::gpu_compositor::run_backdrop_isolation_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => {
                    self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err);
                }
            }
        } else if method == "POST" && path_base == "/gpu/quad_composite_probe" {
            #[cfg(feature = "wgpu-custom")]
            match crate::wgpu_custom::run_quad_composite_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => {
                    self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err);
                }
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "GET" && path_base == "/gpu/vram_arbiter" {
            let body = crate::vram_arbiter::status_json(self.inference);
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/display/topology" {
            let body = crate::display_topology::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/display/topology" {
            match crate::display_topology::apply_http_update(path, body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/demo/open" {
            let tab = query_param(path, "tab")
                .or_else(|| crate::tools::extract_json_str(body_part.trim(), "tab"));
            let gpu = query_param(path, "gpu")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions.push(PendingHttpAction::DemoMode {
                conn_idx,
                open: true,
                tab,
                gpu,
            });
        } else if method == "POST" && path_base == "/demo/close" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions.push(PendingHttpAction::DemoMode {
                conn_idx,
                open: false,
                tab: None,
                gpu: false,
            });
        } else if method == "POST" && path_base == "/gpu/vram_arbiter" {
            if let Some(mib) = query_param(path, "ui_pool_mib")
                .and_then(|v| v.parse::<u32>().ok())
                .or_else(|| {
                    crate::tools::extract_json_u64(body_part, "ui_pool_mib").map(|v| v as u32)
                })
            {
                let _ = crate::vram_arbiter::set_opt_in_ui_pool_mib(mib);
            }
            if let Some(us) = query_param(path, "chunk_deadline_us")
                .and_then(|v| v.parse::<u64>().ok())
                .or_else(|| crate::tools::extract_json_u64(body_part, "chunk_deadline_us"))
            {
                let _ = crate::vram_arbiter::set_chunk_deadline_us(us);
            }
            let body = crate::vram_arbiter::status_json(self.inference);
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/vram_arbiter/selftest" {
            let body = crate::vram_arbiter::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/glass_blur" {
            let q_u32 = |k: &str, def: u32| {
                query_param(path, k)
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(def)
            };
            let x = q_u32("x", 160);
            let y = q_u32("y", 120);
            let w = q_u32("w", 800);
            let h = q_u32("h", 500);
            let radius = q_u32("radius", 8);
            let alpha = q_u32("alpha", 72).min(255) as u8;
            let tint_rgb = query_param(path, "tint")
                .and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok())
                .unwrap_or(0x1E293B);
            let sync = q_u32("sync", 0) != 0;
            match crate::nvgpu_ui::apply_glass_blur_rect(x, y, w, h, radius, tint_rgb, alpha, sync)
            {
                Ok(us) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    let _ = writeln!(
                        body,
                        "{{\"ok\":true,\"rect\":[{x},{y},{w},{h}],\"radius\":{radius},\"us\":{us},\"llm_vram_mib\":0}}"
                    );
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "503 Service Unavailable", &err),
            }
        } else if method == "POST" && path_base == "/ram/reload" {
            let trimmed = body_part.trim();
            let file_path = crate::tools::extract_json_str(trimmed, "path")
                .or_else(|| query_param(path, "path"))
                .unwrap_or_default();
            let content = crate::tools::extract_json_str(trimmed, "content").unwrap_or_default();
            match crate::cranscript::ram_hot_reload(&file_path, &content) {
                Ok(bytes) => {
                    crate::work_state::mark_volatile_ram();
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(file_path.len() + 48);
                    body.push_str("{\"ok\":true,\"path\":\"");
                    let _ = write_json_escaped(&mut body, &file_path);
                    body.push_str("\",\"bytes\":");
                    push_u64_dec(&mut body, bytes as u64);
                    body.push_str("}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(err.len() + 48);
                    body.push_str("{\"ok\":false,\"kept_prior\":true,\"error\":\"");
                    let _ = write_json_escaped(&mut body, &err);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(
                        conn_idx,
                        "422 Unprocessable Entity",
                        "application/json",
                        body,
                    );
                }
            }
        } else if method == "GET" && path_base == "/ram/read" {
            let file_path = query_param(path, "path").unwrap_or_default();
            match crate::cranscript::ram_read(&file_path) {
                Some(content) => {
                    self.send_api_http_response(
                        conn_idx,
                        "200 OK",
                        "text/plain; charset=utf-8",
                        &content,
                    );
                }
                None => {
                    self.send_api_http_response(
                        conn_idx,
                        "404 Not Found",
                        "application/json",
                        "{\"ok\":false,\"error\":\"not found\"}\n",
                    );
                }
            }
        } else if method == "POST" && path_base == "/ram/delete" {
            let file_path = crate::tools::extract_json_str(body_part.trim(), "path")
                .or_else(|| query_param(path, "path"))
                .unwrap_or_default();
            let deleted = crate::cranscript::ram_delete(&file_path);
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            let _ = writeln!(body, "{{\"ok\":true,\"deleted\":{deleted}}}");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "GET" && path_base == "/persist/status" {
            let body = crate::persist::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/persist/save" {
            match crate::persist::save_ram_state() {
                Ok(sum) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(sum.path.len() + sum.note.len() + 80);
                    body.push_str("{\"ok\":true,\"path\":\"");
                    let _ = write_json_escaped(&mut body, &sum.path);
                    let _ = write!(
                        body,
                        "\",\"files\":{},\"tools\":{},\"bytes\":{},\"note\":\"",
                        sum.files, sum.tools, sum.bytes
                    );
                    let _ = write_json_escaped(&mut body, &sum.note);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err),
            }
        } else if method == "GET" && path_base == "/personal/status" {
            let (status, body) = crate::private_volume::personal::status_json();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/personal/namespace" {
            let name = query_param(path, "name")
                .or_else(|| crate::tools::extract_json_str(body_part, "name"))
                .unwrap_or_default();
            let quota_bytes = query_param(path, "quota_bytes")
                .and_then(|s| s.parse::<u64>().ok())
                .or_else(|| crate::tools::extract_json_u64(body_part, "quota_bytes"));
            let max_files = query_param(path, "max_files")
                .and_then(|s| s.parse::<usize>().ok())
                .or_else(|| {
                    crate::tools::extract_json_u64(body_part, "max_files").map(|v| v as usize)
                });
            let (status, body) =
                crate::private_volume::personal::open_namespace_json(&name, quota_bytes, max_files);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/personal/quota" {
            let ns =
                query_param(path, "ns").or_else(|| crate::tools::extract_json_str(body_part, "ns"));
            let quota_bytes = query_param(path, "quota_bytes")
                .and_then(|s| s.parse::<u64>().ok())
                .or_else(|| crate::tools::extract_json_u64(body_part, "quota_bytes"));
            let max_files = query_param(path, "max_files")
                .and_then(|s| s.parse::<usize>().ok())
                .or_else(|| {
                    crate::tools::extract_json_u64(body_part, "max_files").map(|v| v as usize)
                });
            let volume_quota_bytes = query_param(path, "volume_quota_bytes")
                .and_then(|s| s.parse::<u64>().ok())
                .or_else(|| crate::tools::extract_json_u64(body_part, "volume_quota_bytes"));
            let (status, body) = crate::private_volume::personal::set_quota_json(
                ns.as_deref(),
                quota_bytes,
                max_files,
                volume_quota_bytes,
            );
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/personal/write" {
            let (ns, handle_ns, token, generation) = parse_personal_auth(path, body_part);
            let rel_path = query_param(path, "path")
                .or_else(|| crate::tools::extract_json_str(body_part, "path"))
                .unwrap_or_default();
            let content = crate::tools::extract_json_str(body_part, "content")
                .unwrap_or_else(|| String::from(body_part));
            let (status, body) = crate::private_volume::personal::write_file_json(
                &ns,
                &handle_ns,
                token,
                generation,
                &rel_path,
                content.as_bytes(),
            );
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/personal/read" {
            let (ns, handle_ns, token, generation) = parse_personal_auth(path, "");
            let rel_path = query_param(path, "path").unwrap_or_default();
            match crate::private_volume::personal::read_file_bytes(
                &ns, &handle_ns, token, generation, &rel_path,
            ) {
                Ok(bytes) => {
                    self.send_api_http_bytes(
                        conn_idx,
                        "200 OK",
                        "application/octet-stream",
                        &bytes,
                    );
                }
                Err((status, body)) => {
                    self.send_api_http_response(conn_idx, status, "application/json", &body);
                }
            }
        } else if method == "GET" && path_base == "/personal/list" {
            let (ns, handle_ns, token, generation) = parse_personal_auth(path, "");
            let (status, body) = crate::private_volume::personal::list_files_json(
                &ns, &handle_ns, token, generation,
            );
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/personal/delete" {
            let (ns, handle_ns, token, generation) = parse_personal_auth(path, body_part);
            let rel_path = query_param(path, "path")
                .or_else(|| crate::tools::extract_json_str(body_part, "path"))
                .unwrap_or_default();
            let (status, body) = crate::private_volume::personal::delete_file_json(
                &ns, &handle_ns, token, generation, &rel_path,
            );
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/personal/rename" {
            let (ns, handle_ns, token, generation) = parse_personal_auth(path, body_part);
            let from_rel = query_param(path, "from")
                .or_else(|| crate::tools::extract_json_str(body_part, "from"))
                .unwrap_or_default();
            let to_rel = query_param(path, "to")
                .or_else(|| crate::tools::extract_json_str(body_part, "to"))
                .unwrap_or_default();
            let (status, body) = crate::private_volume::personal::rename_file_json(
                &ns, &handle_ns, token, generation, &from_rel, &to_rel,
            );
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/vfs/volumes" {
            let (status, body) = crate::vfs_ro::unified::volumes_json();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vfs/volumes/detach" {
            let vol = parse_param_str(path, body_part, "volume");
            let (status, body) = crate::vfs_ro::unified::detach_volume_json(&vol);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/vfs/grants" {
            let (status, body) = crate::vfs_ro::unified::list_grants_json();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vfs/grants" {
            let mode = parse_param_str(path, body_part, "mode");
            let consumer = parse_param_str(path, body_part, "consumer");
            let vol = parse_param_str(path, body_part, "volume");
            let rel_path = parse_param_str(path, body_part, "path");
            let is_dir = crate::tools::extract_json_bool(body_part, "is_dir").unwrap_or(false);
            let volumes_csv = parse_param_str(path, body_part, "volumes");
            let rights = parse_param_str(path, body_part, "rights");
            let (status, body) = crate::vfs_ro::unified::create_grant_json(
                &mode,
                &consumer,
                &vol,
                &rel_path,
                is_dir,
                &volumes_csv,
                &rights,
            );
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vfs/grants/revoke" {
            let grant_id = parse_param_u64(path, body_part, "grant_id");
            let (status, body) = crate::vfs_ro::unified::revoke_grant_json(grant_id);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vfs/handle" {
            let grant_id = parse_param_u64(path, body_part, "grant_id");
            let consumer = parse_param_str(path, body_part, "consumer");
            let rel_path = parse_param_str(path, body_part, "path");
            let (status, body) =
                crate::vfs_ro::unified::open_handle_json(grant_id, &consumer, &rel_path);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/vfs/handle/list" {
            let handle_id = parse_param_u64(path, "", "handle_id");
            let consumer = parse_param_str(path, "", "consumer");
            let (status, body) = crate::vfs_ro::unified::list_handle_json(handle_id, &consumer);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/vfs/handle/read" {
            let handle_id = parse_param_u64(path, "", "handle_id");
            let consumer = parse_param_str(path, "", "consumer");
            let offset = parse_param_u64(path, "", "offset");
            let max_bytes = parse_param_u64(path, "", "max_bytes");
            let cap = if max_bytes == 0 {
                65_536
            } else {
                max_bytes as usize
            };
            match crate::vfs_ro::unified::read_handle_bytes(handle_id, &consumer, offset, cap) {
                Ok(bytes) => {
                    self.send_api_http_bytes(
                        conn_idx,
                        "200 OK",
                        "application/octet-stream",
                        &bytes,
                    );
                }
                Err((status, body)) => {
                    self.send_api_http_response(conn_idx, status, "application/json", &body);
                }
            }
        } else if method == "POST" && path_base == "/vfs/op/begin" {
            let handle_id = parse_param_u64(path, body_part, "handle_id");
            let consumer = parse_param_str(path, body_part, "consumer");
            let (status, body) = crate::vfs_ro::unified::begin_op_json(handle_id, &consumer);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vfs/cancel" {
            let op_id = parse_param_u64(path, body_part, "op_id");
            let (status, body) = crate::vfs_ro::unified::cancel_op_json(op_id);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/vfs/op/finish" {
            let op_id = parse_param_u64(path, "", "op_id");
            let consumer = parse_param_str(path, "", "consumer");
            let offset = parse_param_u64(path, "", "offset");
            let max_bytes = parse_param_u64(path, "", "max_bytes");
            let cap = if max_bytes == 0 {
                65_536
            } else {
                max_bytes as usize
            };
            match crate::vfs_ro::unified::finish_op_bytes(op_id, &consumer, offset, cap) {
                Ok(bytes) => {
                    self.send_api_http_bytes(
                        conn_idx,
                        "200 OK",
                        "application/octet-stream",
                        &bytes,
                    );
                }
                Err((status, body)) => {
                    self.send_api_http_response(conn_idx, status, "application/json", &body);
                }
            }
        } else if method == "GET" && path_base == "/vfs/mount/list" {
            let grant_id = parse_param_u64(path, "", "grant_id");
            let consumer = parse_param_str(path, "", "consumer");
            let mount_path = parse_param_str(path, "", "path");
            let (status, body) =
                crate::vfs_ro::unified::mount_list_json(grant_id, &consumer, &mount_path);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/vfs/mount/read" {
            let grant_id = parse_param_u64(path, "", "grant_id");
            let consumer = parse_param_str(path, "", "consumer");
            let mount_path = parse_param_str(path, "", "path");
            let offset = parse_param_u64(path, "", "offset");
            let max_bytes = parse_param_u64(path, "", "max_bytes");
            let cap = if max_bytes == 0 {
                65_536
            } else {
                max_bytes as usize
            };
            match crate::vfs_ro::unified::mount_read_bytes(
                grant_id,
                &consumer,
                &mount_path,
                offset,
                cap,
            ) {
                Ok(bytes) => {
                    self.send_api_http_bytes(
                        conn_idx,
                        "200 OK",
                        "application/octet-stream",
                        &bytes,
                    );
                }
                Err((status, body)) => {
                    self.send_api_http_response(conn_idx, status, "application/json", &body);
                }
            }
        } else if method == "GET" && path_base == "/sandbox/modules" {
            let body = crate::elf_store::list_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/sandbox/install" {
            let name = query_param_cow(path, "name").unwrap_or_default();
            let a0 = query_param_cow(path, "a0")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            let a1 = query_param_cow(path, "a1")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            let expect_rax =
                query_param_cow(path, "expect_rax").and_then(|v| v.parse::<u64>().ok());
            let hex = crate::tools::extract_json_str(body_part.trim(), "hex").unwrap_or_default();
            let res = crate::elf_loader::decode_hex(&hex).and_then(|elf| {
                crate::elf_store::install_verified(&name, &elf, a0, a1, expect_rax)
            });
            match res {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/sandbox/run" {
            let name = query_param_cow(path, "name").unwrap_or_default();
            let a0 = query_param_cow(path, "a0")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            let a1 = query_param_cow(path, "a1")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            match crate::elf_store::run_module(&name, a0, a1) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "404 Not Found", &err),
            }
        } else if method == "POST" && path_base == "/sandbox/remove" {
            let name = query_param_cow(path, "name").unwrap_or_default();
            match crate::elf_store::remove_module(&name) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "404 Not Found", &err),
            }
        } else if method == "POST" && path_base == "/elf/exec" {
            let trimmed = body_part.trim();
            let hex = crate::tools::extract_json_str(trimmed, "hex").unwrap_or_default();
            let a0 = query_param_cow(path, "a0")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            let a1 = query_param_cow(path, "a1")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            match crate::elf_loader::decode_hex(&hex) {
                Ok(elf) => match crate::elf_loader::exec_elf64(&elf, a0, a1, 0, 0, 250) {
                    Ok(run) => {
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        let _ = writeln!(
                            body,
                            "{{\"ok\":true,\"rax\":{},\"entry_va\":\"{:#x}\",\"code_bytes\":{},\"elapsed_ns\":{}}}",
                            run.rax, run.code_va, run.code_bytes, run.elapsed_ns
                        );
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                    Err(err) => {
                        let mut msg = String::with_capacity(32);
                        let _ = write!(msg, "{err:?}");
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &msg);
                    }
                },
                Err(err) => self.send_api_json_ok_err(conn_idx, "400 Bad Request", &err),
            }
        } else if method == "POST" && path_base == "/compose/leaf/register" {
            let (ok, body) = crate::compose_rt::leaf_register_json(body_part);
            let status = if ok {
                "200 OK"
            } else {
                "422 Unprocessable Entity"
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/compose/leaf/eval" {
            let (ok, body) = crate::compose_rt::leaf_eval_json(body_part);
            let status = if ok {
                "200 OK"
            } else {
                "422 Unprocessable Entity"
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/compose/leaf/promote" {
            let (ok, body) = crate::compose_rt::leaf_promote_json(body_part);
            let status = if ok {
                "200 OK"
            } else {
                "422 Unprocessable Entity"
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/compose/leaf/rollback" {
            let (ok, body) = crate::compose_rt::leaf_rollback_json(body_part);
            let status = if ok {
                "200 OK"
            } else {
                "422 Unprocessable Entity"
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/compose/leaf/status" {
            let app = query_param_cow(path, "app").unwrap_or_default();
            let func = query_param_cow(path, "func").unwrap_or_default();
            let (ok, body) = crate::compose_rt::leaf_status_json(&app, &func);
            let status = if ok { "200 OK" } else { "404 Not Found" };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/compose/shader/render" {
            let (ok, body) = crate::compose_rt::render_app_shader_json(body_part);
            let status = if ok {
                "200 OK"
            } else {
                "422 Unprocessable Entity"
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/persist/load" {
            match crate::persist::load_ram_state() {
                Ok(sum) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(sum.path.len() + 64);
                    body.push_str("{\"ok\":true,\"path\":\"");
                    let _ = write_json_escaped(&mut body, &sum.path);
                    let _ = writeln!(
                        body,
                        "\",\"files\":{},\"tools\":{},\"bytes\":{}}}",
                        sum.files, sum.tools, sum.bytes
                    );
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "404 Not Found", &err),
            }
        } else if method == "GET" && path_base == "/gpu/probe" {
            let body = crate::nvgpu::probe_report();
            self.send_api_http_response(conn_idx, "200 OK", "text/plain; charset=utf-8", &body);
        } else if method == "POST" && path_base == "/gpu/pause" {
            match crate::nvgpu_exec::pause_compute() {
                Ok(()) => {
                    self.send_api_http_response(
                        conn_idx,
                        "200 OK",
                        "application/json",
                        "{\"ok\":true,\"paused\":true}\n",
                    );
                }
                Err(msg) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &msg),
            }
        } else if method == "POST" && path_base == "/gpu/resume" {
            crate::nvgpu_exec::resume_compute();
            self.send_api_http_response(
                conn_idx,
                "200 OK",
                "application/json",
                "{\"ok\":true,\"paused\":false}\n",
            );
        } else if method == "POST" && path_base == "/gpu/init" {
            if crate::gpu_bridge::is_card_service_ready() {
                crate::nvgpu_card::clear_shared_card_unsupported();
                if crate::nvgpu_exec::try_attach_shared_compute() {
                    self.send_api_http_response(
                        conn_idx,
                        "200 OK",
                        "application/json",
                        "{\"ok\":true,\"mode\":\"shared\",\"status\":\"shared compute ready\"}\n",
                    );
                } else {
                    self.send_api_http_response(
                        conn_idx,
                        "500 Internal Server Error",
                        "application/json",
                        "{\"ok\":false,\"mode\":\"shared\",\"error\":\"shared compute attach failed\"}\n",
                    );
                }
            } else {
                match crate::nvgpu::init_gsp() {
                    Ok(msg) => {
                        #[cfg(feature = "wgpu-custom")]
                        crate::wgpu_custom::reset_gr_fault();
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        body.reserve(msg.len() + 28);
                        body.push_str("{\"ok\":true,\"status\":\"");
                        let _ = write_json_escaped(&mut body, &msg);
                        body.push_str("\"}\n");
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                    Err(msg) => {
                        self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &msg)
                    }
                }
            }
        } else if method == "POST" && path_base == "/gpu/bench" {
            match crate::nvgpu_exec::run_bench() {
                Ok(msg) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(msg.len() + 28);
                    body.push_str("{\"ok\":true,\"bench\":\"");
                    let _ = write_json_escaped(&mut body, &msg);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(msg) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &msg),
            }
        } else if method == "POST" && path_base == "/gpu/ui_bench" {
            match crate::nvgpu_ui::run_ui_bench() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(msg) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &msg),
            }
        } else if method == "POST" && path_base == "/gpu/unload" {
            match crate::nvgpu::unload_gsp() {
                Ok(msg) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(msg.len() + 28);
                    body.push_str("{\"ok\":true,\"status\":\"");
                    let _ = write_json_escaped(&mut body, &msg);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(msg) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &msg),
            }
        } else if method == "GET" && path_base == "/power/sleep/status" {
            let body = crate::s3_sleep::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/power/sleep" {
            let dry_run = crate::tools::extract_json_bool(body_part, "dry_run").unwrap_or(false);
            let delay_ms = crate::tools::extract_json_u64(body_part, "delay_ms")
                .unwrap_or(200)
                .clamp(50, 5_000);
            match crate::s3_sleep::preflight_check() {
                Ok(pf) => {
                    if dry_run {
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        let _ = writeln!(
                            body,
                            "{{\"ok\":true,\"dry_run\":true,\"entering_s3\":false,\"supported\":true,\"ready\":true,\"pm1a_cnt\":\"{:#x}\",\"facs_addr\":\"{:#x}\",\"trampoline_phys\":\"{:#x}\",\"s3_slp_typ_a\":{},\"s3_slp_typ_b\":{}}}",
                            pf.plan.ports.control_a,
                            pf.plan.facs_phys,
                            pf.trampoline_phys,
                            pf.plan.sleep.a,
                            pf.plan.sleep.b
                        );
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    } else {
                        self.pending_sleep = Some(
                            cpu::now_nanos().saturating_add(delay_ms.saturating_mul(1_000_000)),
                        );
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        let _ = writeln!(
                            body,
                            "{{\"ok\":true,\"entering_s3\":true,\"delay_ms\":{delay_ms},\"pm1a_cnt\":\"{:#x}\",\"facs_addr\":\"{:#x}\",\"trampoline_phys\":\"{:#x}\"}}",
                            pf.plan.ports.control_a, pf.plan.facs_phys, pf.trampoline_phys
                        );
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                }
                Err(rej) => {
                    let status = if rej.supported {
                        "409 Conflict"
                    } else {
                        "501 Not Implemented"
                    };
                    let blockers = crate::s3_sleep::blockers_json(&rej.active_blockers);
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(blockers.len() + rej.reason.len() + 80);
                    let _ = write!(
                        body,
                        "{{\"ok\":false,\"entering_s3\":false,\"supported\":{},\"active_blockers\":{blockers},\"error\":\"",
                        rej.supported
                    );
                    let _ = write_json_escaped(&mut body, &rej.reason);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(conn_idx, status, "application/json", body);
                }
            }
        } else if method == "GET" && path_base == "/power/sleep/policy" {
            let target = query_param_cow(path, "target");
            match crate::s3_device_policy::policy_json(target.as_deref()) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_serde_err(conn_idx, "400 Bad Request", true, &err, false),
            }
        } else if method == "POST" && path_base == "/power/sleep/policy" {
            let target = query_param_cow(path, "target");
            match crate::s3_device_policy::update_policy_json(body_part, target.as_deref()) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_serde_err(conn_idx, "400 Bad Request", true, &err, false),
            }
        } else if method == "POST" && path_base == "/power/sleep/selftest" {
            let (ok, body) = crate::s3_device_policy::selftest_json();
            let code = if ok {
                "200 OK"
            } else {
                "500 Internal Server Error"
            };
            self.send_api_http_response(conn_idx, code, "application/json", &body);
        } else if method == "GET" && path_base == "/power/battery/policy" {
            let body = crate::battery_power_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/power/battery/selftest" {
            match crate::battery_power_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/power/idle/policy" {
            let body = crate::session_idle_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/power/idle/selftest" {
            let body = crate::session_idle_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/reboot" {
            let body = crate::session_end::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && (path_base == "/reboot" || path_base == "/poweroff") {
            let goal = if path_base == "/poweroff" {
                Goal::PowerOff
            } else {
                let entry = query_param_cow(path, "entry")
                    .or_else(|| crate::tools::extract_json_str(body_part, "entry").map(Cow::Owned));
                Goal::Restart {
                    entry: entry.as_deref().and_then(parse_boot_hex_u16),
                }
            };
            let wants = |key| crate::tools::extract_json_bool(body_part, key) == Some(true);
            if wants("force") {
                self.pending_end = Some((cpu::now_nanos() + 250_000_000, goal));
                let body = crate::session_end::remote_answer(goal, Vec::new());
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            } else if wants("cancel") {
                self.end_session(conn_idx, RemoteEnd::Cancel);
            } else {
                self.end_session(conn_idx, RemoteEnd::Begin(goal));
            }
        } else if method == "GET" && path_base == "/sys" {
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            body.reserve(2048);
            body.push_str(crate::RELEASE);
            body.push_str(" Bare-Metal Rescue, Sandbox, Network & KVM Node\n");
            let vnc_port = self.vnc_port();
            for iface in self.router.interfaces() {
                let drv = self
                    .iface_by_id(iface.id)
                    .map_or("none", |k| k.hw.driver_name());
                let lease = iface.ipv4;
                let mut mac_buf = [0u8; 17];
                format_mac_buf(iface.mac, &mut mac_buf);
                let mac_s = core::str::from_utf8(&mac_buf).unwrap_or("00:00:00:00:00:00");
                let mut ip_b = [0u8; 15];
                let mut mask_b = [0u8; 15];
                let mut gw_b = [0u8; 15];
                let mut dns_b = [0u8; 15];
                let ip_n = format_ipv4_buf(lease.map_or([0; 4], |l| l.ip), &mut ip_b);
                let mask_n = format_ipv4_buf(lease.map_or([0; 4], |l| l.mask), &mut mask_b);
                let gw_n = format_ipv4_buf(lease.map_or([0; 4], |l| l.gw), &mut gw_b);
                let dns_n = format_ipv4_buf(lease.map_or([0; 4], |l| l.dns), &mut dns_b);
                let _ = writeln!(
                    body,
                    "NIC {}: {} [{}] ({}) link={}({}Mbps) IP={} Mask={} GW={} DNS={} VNC=:{}",
                    iface.name,
                    drv,
                    iface.kind.as_str(),
                    mac_s,
                    if iface.link_up { "UP" } else { "DOWN" },
                    iface.speed_mbps,
                    core::str::from_utf8(&ip_b[..ip_n]).unwrap_or("0.0.0.0"),
                    core::str::from_utf8(&mask_b[..mask_n]).unwrap_or("0.0.0.0"),
                    core::str::from_utf8(&gw_b[..gw_n]).unwrap_or("0.0.0.0"),
                    core::str::from_utf8(&dns_b[..dns_n]).unwrap_or("0.0.0.0"),
                    vnc_port
                );
            }
            let _ = writeln!(body, "ESP: {}", crate::fat32::summary_line());
            let _ = writeln!(body, "NTFS: {}", crate::ntfs::summary_line());
            let _ = writeln!(body, "Sandbox: {}", crate::sandbox::summary_line());
            let _ = writeln!(
                body,
                "GPU: {} | LLM: {}",
                crate::nvgpu::summary_line(),
                crate::nvgpu_llm::status_line()
            );
            if let Some(pl) = crate::nvgpu_qwen4::prof_line() {
                let _ = writeln!(body, "Qwen4Prof: {pl}");
            }
            let _ = write!(body, "Model: {}\n\n", self.active_model_name);
            body.push_str(&nvme::smart_and_gpt_report());
            body.push('\n');
            body.push_str(&crate::ring0::gpu_report());
            self.finish_api_scratch(conn_idx, "200 OK", "text/plain", body);
        } else if method == "GET" && path_base == "/search/web" {
            let q = query_param(path, "q").unwrap_or_default();
            if q.trim().is_empty() {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"missing ?q=\"}\n",
                );
                return;
            }
            let limit = query_param(path, "n")
                .or_else(|| query_param(path, "limit"))
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(5);
            let engine = query_param(path, "engine");
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::WebSearch {
                    conn_idx,
                    query: q,
                    limit,
                    engine,
                });
        } else if method == "GET" && path_base == "/search/fetch" {
            let url = query_param(path, "url").unwrap_or_default();
            if url.trim().is_empty() {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"missing ?url=\"}\n",
                );
                return;
            }
            let max_chars = query_param(path, "max")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8000);
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions.push(PendingHttpAction::WebFetch {
                conn_idx,
                url,
                max_chars,
            });
        } else if (method == "GET" || method == "POST") && path_base == "/search/config" {
            if let Some(u) = query_param_cow(path, "searxng")
                .or_else(|| crate::tools::extract_json_str(body_part, "searxng").map(Cow::Owned))
            {
                crate::web::set_searxng_url(&u);
            }
            let cur = crate::web::searxng_url().unwrap_or_default();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            body.reserve(cur.len() + 28);
            body.push_str("{\"ok\":true,\"searxng\":\"");
            push_json_escape_strict(&mut body, &cur);
            body.push_str("\"}\n");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "POST" && path_base == "/search/index" {
            let p = query_param(path, "path")
                .or_else(|| crate::tools::extract_json_str(body_part, "path"))
                .unwrap_or_else(|| String::from("/"));
            let max_files = query_param(path, "max_files")
                .and_then(|s| s.parse::<usize>().ok())
                .or_else(|| {
                    crate::tools::extract_json_u64(body_part, "max_files").map(|v| v as usize)
                })
                .unwrap_or(8000);
            let max_mb = query_param(path, "max_mb")
                .and_then(|s| s.parse::<usize>().ok())
                .or_else(|| crate::tools::extract_json_u64(body_part, "max_mb").map(|v| v as usize))
                .unwrap_or(128);
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::SearchIndex {
                    conn_idx,
                    path: p,
                    max_files,
                    max_mb,
                });
        } else if method == "GET" && path_base == "/search/files" {
            let q = query_param_cow(path, "q").unwrap_or_default();
            let mode = query_param_cow(path, "mode").unwrap_or(Cow::Borrowed("bm25"));
            let limit = query_param_cow(path, "limit")
                .or_else(|| query_param_cow(path, "n"))
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(10);
            match crate::search_index::query(&q, &mode, limit) {
                Ok((hits, us)) => {
                    let body = crate::search_index::format_hits_json(&q, &mode, us, &hits);
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(e) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(e.len() + 28);
                    body.push_str("{\"ok\":false,\"error\":\"");
                    push_json_escape_strict(&mut body, &e);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(conn_idx, "400 Bad Request", "application/json", body);
                }
            }
        } else if method == "GET" && path_base == "/search/status" {
            let body = match crate::search_index::stats() {
                Some(s) => crate::search_index::format_stats_json(&s),
                None => String::from("{\"ok\":true,\"docs\":0,\"indexed\":false}\n"),
            };
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/zim/browse" {
            self.send_api_http_response(
                conn_idx,
                "200 OK",
                "text/html; charset=utf-8",
                crate::zim::BROWSE_HTML,
            );
        } else if method == "GET" && path_base == "/zim/list" {
            let rescan = query_param(path, "rescan")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::ZimList { conn_idx, rescan });
        } else if method == "GET" && path_base == "/zim/search" {
            let query = query_param(path, "q")
                .or_else(|| query_param(path, "query"))
                .unwrap_or_default();
            let archive = query_param(path, "archive").filter(|s| !s.trim().is_empty());
            let mode = query_param(path, "mode").filter(|s| !s.trim().is_empty());
            let limit = query_param(path, "limit")
                .or_else(|| query_param(path, "n"))
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(10);
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::ZimSearch {
                    conn_idx,
                    query,
                    archive,
                    mode,
                    limit,
                });
        } else if method == "GET" && path_base == "/zim/read" {
            let archive = query_param(path, "archive").unwrap_or_default();
            let art_path = query_param(path, "path").unwrap_or_default();
            let max_chars = query_param(path, "max")
                .or_else(|| query_param(path, "max_chars"))
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8000);
            let offset = query_param(path, "offset")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
            let raw = query_param(path, "raw")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions.push(PendingHttpAction::ZimRead {
                conn_idx,
                archive,
                path: art_path,
                max_chars,
                offset,
                raw,
            });
        } else if method == "GET" && path_base == "/desktop/text/policy" {
            let body = crate::display_text_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/desktop/text/selftest" {
            let (ok, body) = crate::display_text_policy::selftest_json();
            let code = if ok {
                "200 OK"
            } else {
                "500 Internal Server Error"
            };
            self.send_api_http_response(conn_idx, code, "application/json", &body);
        } else if (method == "GET" || method == "POST") && path_base == "/desktop" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions.push(PendingHttpAction::Desktop {
                conn_idx,
                payload: if method == "POST" {
                    String::from(body_part)
                } else {
                    String::new()
                },
            });
        } else if method == "GET" && path_base == "/desktop/controls" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::DesktopControls { conn_idx });
        } else if method == "GET" && path_base == "/desktop/work_state" {
            let status = crate::work_state::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "GET" && path_base == "/desktop/tray" {
            let body = crate::system_tray::tray_status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/desktop/tray/invoke" {
            let (status, body) = crate::system_tray::invoke_tray_json(body_part);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/desktop/hotkeys" {
            let body = crate::system_tray::hotkeys_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/desktop/pacer/status" {
            let body = crate::frame_pacer::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/desktop/pacer/selftest" {
            let body = crate::frame_pacer::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/desktop/workspace/policy" {
            let body = crate::workspace_window_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/desktop/workspace/selftest" {
            let body = crate::workspace_window_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/desktop/dnd/policy" {
            let body = crate::notification_dnd_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/desktop/dnd/selftest" {
            let body = crate::notification_dnd_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/desktop/dnd-transfer/policy" {
            let body = crate::dnd_transfer_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/desktop/dnd-transfer/selftest" {
            match crate::dnd_transfer_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/desktop/color/policy" {
            let body = crate::color_management_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/desktop/color/selftest" {
            let body = crate::color_management_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/desktop/print/policy" {
            let body = crate::print_spool_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/desktop/print/selftest" {
            match crate::print_spool_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/desktop/screen-share/policy" {
            let body = crate::screen_share_portal::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/desktop/screen-share/selftest" {
            match crate::screen_share_portal::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/storage/service" {
            let status = crate::storage_bridge::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/storage/service/start" {
            match crate::tools::start_storage_service_vm() {
                Ok(()) => {
                    let svc = crate::storage_bridge::status_json();
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(svc.len() + 32);
                    let _ = writeln!(body, "{{\"ok\":true,\"storage_service\":{svc}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
            }
        } else if method == "POST" && path_base == "/storage/service/stop" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::StopStorageService { conn_idx });
        } else if method == "GET" && path_base == "/storage/sticks" {
            let status = crate::sticks::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "GET" && path_base == "/storage/volumes/health" {
            let body = crate::volume_health_status::health_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/storage/volumes/selftest" {
            match crate::volume_health_status::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/storage/snapshots/retention" {
            let body = crate::snapshot_retention_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/storage/snapshots/retention/selftest" {
            match crate::snapshot_retention_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "POST" && path_base == "/storage/sticks" {
            match crate::sticks::api(body_part) {
                Ok(()) => self.send_api_http_response(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    "{\"ok\":true}\n",
                ),
                Err(why) => self.send_api_serde_err(conn_idx, "200 OK", true, &why, true),
            }
        } else if method == "POST" && path_base == "/storage/vfs" {
            let mut json_scratch = self.take_api_json_scratch();
            match parse_net_storage_vfs_req(body_part, &mut json_scratch) {
                Ok(v) => {
                    let action = String::from(v.action.map_or("", |x| x.resolve(&json_scratch)));
                    let path = String::from(v.path.map_or("", |x| x.resolve(&json_scratch)));
                    // The disk can be slow. The desktop goes on until the answer comes.
                    self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                    self.pending_http_actions.push(if action == "write" {
                        PendingHttpAction::WriteText {
                            conn_idx,
                            path,
                            text: String::from(v.text.map_or("", |x| x.resolve(&json_scratch))),
                        }
                    } else {
                        PendingHttpAction::Files {
                            conn_idx,
                            action,
                            path,
                            dst: v.dst.map(|x| String::from(x.resolve(&json_scratch))),
                        }
                    });
                }
                Err(_) => self.send_api_http_response(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    "{\"ok\":false,\"error\":\"invalid JSON body\"}\n",
                ),
            }
            self.return_api_json_scratch(json_scratch);
        } else if method == "GET" && path_base == "/storage/qos/status" {
            let body = crate::io_qos_scheduler::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/storage/qos/selftest" {
            match crate::io_qos_scheduler::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/cpu/topology/policy" {
            let body = crate::cpu_topology_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/cpu/topology/selftest" {
            match crate::cpu_topology_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/memory/pressure/policy" {
            let body = crate::memory_pressure_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/memory/pressure/selftest" {
            match crate::memory_pressure_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/gpu/arbiter/policy" {
            let body = crate::gpu_queue_arbiter::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/arbiter/selftest" {
            match crate::gpu_queue_arbiter::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/gpu/media-engine/policy" {
            let body = crate::media_codec_arbiter::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/media-engine/selftest" {
            match crate::media_codec_arbiter::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/zygote/status" {
            let status = crate::zygote_bridge::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/zygote/warm" {
            let mut json_scratch = self.take_api_json_scratch();
            match parse_net_zygote_warm_req(body_part, &mut json_scratch) {
                Ok(v) => {
                    let group = v.group.map_or("desktop", |x| x.resolve(&json_scratch));
                    let image = v.image.map_or("venus", |x| x.resolve(&json_scratch));
                    let venus = v.venus.unwrap_or(true);
                    let web = v.web.unwrap_or(true);
                    match crate::tools::start_zygote_group_vm(group, image, venus, web) {
                        Ok(surface) => {
                            let z = crate::zygote_bridge::status_json();
                            let mut body = core::mem::take(&mut self.api_body_scratch);
                            body.clear();
                            body.reserve(group.len() + z.len() + 48);
                            let _ = writeln!(
                                body,
                                "{{\"ok\":true,\"group\":{group:?},\"surface_id\":{surface},\"zygote\":{z}}}"
                            );
                            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                        }
                        Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
                    }
                }
                Err(_) => self.send_api_http_response(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    "{\"ok\":false,\"error\":\"invalid JSON body\"}\n",
                ),
            }
            self.return_api_json_scratch(json_scratch);
        } else if method == "POST" && path_base == "/zygote/spawn" {
            let mut json_scratch = self.take_api_json_scratch();
            match parse_net_zygote_spawn_req(body_part, &mut json_scratch) {
                Ok(v) => {
                    let group = v.group.map_or("desktop", |x| x.resolve(&json_scratch));
                    let program = v.program.map_or("", |x| x.resolve(&json_scratch));
                    let label = v.label.map_or(program, |x| x.resolve(&json_scratch));
                    let web = v.web.unwrap_or(false);
                    let venus = v.venus.unwrap_or(false);
                    let x11 = v.x11.unwrap_or(false);
                    let open_file = v.open_file.map_or("", |x| x.resolve(&json_scratch));
                    let mut flags = 0u32;
                    if venus {
                        flags |= cranos_runtime::zygote::SPAWN_FLAG_WAYLAND
                            | cranos_runtime::zygote::SPAWN_FLAG_VENUS;
                    }
                    if x11 {
                        flags |= cranos_runtime::zygote::SPAWN_FLAG_X11;
                    }
                    if web {
                        flags |= cranos_runtime::zygote::SPAWN_FLAG_WEB;
                    }
                    match crate::zygote_bridge::enqueue_spawn_raw(
                        group, None, program, label, flags, 0, "", "", open_file,
                    ) {
                        Ok((binding, app_id)) => {
                            let _ = crate::live_window::focus_surface(binding.surface);
                            let mut body = core::mem::take(&mut self.api_body_scratch);
                            body.clear();
                            let _ = writeln!(
                                body,
                                "{{\"ok\":true,\"group\":{group:?},\"app_id\":{app_id},\"surface_id\":{}}}",
                                binding.surface
                            );
                            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                        }
                        Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
                    }
                }
                Err(_) => self.send_api_http_response(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    "{\"ok\":false,\"error\":\"invalid JSON body\"}\n",
                ),
            }
            self.return_api_json_scratch(json_scratch);
        } else if method == "POST" && path_base == "/zygote/kill" {
            let mut json_scratch = self.take_api_json_scratch();
            match parse_net_zygote_kill_req(body_part, &mut json_scratch) {
                Ok(v) => {
                    let group = v.group.map_or("desktop", |x| x.resolve(&json_scratch));
                    let app_id = v.app_id.unwrap_or(0) as u32;
                    match crate::zygote_bridge::enqueue_kill(group, app_id) {
                        Ok(()) => self.send_api_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            "{\"ok\":true}\n",
                        ),
                        Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
                    }
                }
                Err(_) => self.send_api_http_response(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    "{\"ok\":false,\"error\":\"invalid JSON body\"}\n",
                ),
            }
            self.return_api_json_scratch(json_scratch);
        } else if method == "POST" && path_base == "/zygote/stop" {
            let mut json_scratch = self.take_api_json_scratch();
            match parse_net_zygote_stop_req(body_part, &mut json_scratch) {
                Ok(v) => {
                    let group = v.map_or("desktop", |x| x.resolve(&json_scratch));
                    match crate::zygote_bridge::enqueue_shutdown(group) {
                        Ok(()) => self.send_api_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            "{\"ok\":true}\n",
                        ),
                        Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
                    }
                }
                Err(_) => self.send_api_http_response(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    "{\"ok\":false,\"error\":\"invalid JSON body\"}\n",
                ),
            }
            self.return_api_json_scratch(json_scratch);
        } else if method == "GET" && path_base == "/apps" {
            let (profiles, apps, win11_avail) = crate::app_registry::snapshot();
            let hotkeys = crate::system_config::effective_hotkeys();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            body.reserve(512 + (profiles.len() + apps.len() + hotkeys.len()) * 128);
            let _ = write!(
                body,
                "{{\"ok\":true,\"win11_available\":{win11_avail},\"profiles\":["
            );
            for (i, p) in profiles.iter().enumerate() {
                if i > 0 {
                    body.push(',');
                }
                let _ = write!(
                    body,
                    "{{\"id\":{:?},\"label\":{:?},\"image\":{:?},\"shared\":{},\"pool_warm\":{}}}",
                    p.id,
                    p.label,
                    p.image,
                    p.shared,
                    crate::vm_snapshot_host::has_base_snapshot(&p.image)
                );
            }
            body.push_str("],\"apps\":[");
            for (i, a) in apps.iter().enumerate() {
                if i > 0 {
                    body.push(',');
                }
                let _ = write!(
                    body,
                    "{{\"id\":{:?},\"label\":{:?},\"source\":{:?},\"backend\":{:?},\"command\":{:?}}}",
                    a.id,
                    a.label,
                    a.source.as_str(),
                    a.backend.as_str(),
                    a.command
                );
            }
            body.push_str("],\"hotkeys\":[");
            for (i, h) in hotkeys.iter().enumerate() {
                if i > 0 {
                    body.push(',');
                }
                let _ = write!(
                    body,
                    "{{\"id\":{:?},\"chord\":{:?},\"action\":{:?},\"intercept_in_guest\":{}}}",
                    h.id,
                    h.chord.display_label(),
                    h.action.label(),
                    h.intercept_in_guest
                );
            }
            let vb = crate::vram_arbiter::current_ui_vram_budget();
            let _ = write!(
                body,
                "],\"vram_budget\":{{\"ui_reserve_mib\":{},\"model_budget_mib\":{},\"kv_budget_mib\":{},\"chunk_deadline_us\":{}}}}}\n",
                vb.ui_reserve_mib(),
                vb.model_budget_mib(),
                vb.kv_budget_mib(),
                crate::vram_arbiter::chunk_deadline_us(),
            );
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "POST" && path_base == "/vm/warm_base" {
            let mut json_scratch = self.take_api_json_scratch();
            let image_slot = parse_net_opt_str_field(body_part, "image", &mut json_scratch);
            let image = image_slot.map_or("chrome", |x| x.resolve(&json_scratch));
            match crate::tools::warm_base_container(image) {
                Ok(msg) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(msg.len() + 32);
                    let _ = writeln!(body, "{{\"ok\":true,\"message\":{msg:?}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
            }
            self.return_api_json_scratch(json_scratch);
        } else if method == "GET" && path_base == "/desktop/pause" {
            let (longest, disk) = crate::pass_time::take_longest_us();
            let saving = crate::fat32::is_saving()
                || crate::vr_captures::is_saving()
                || crate::boot_slots::is_busy();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            let _ = writeln!(
                body,
                "{{\"longest_us\":{longest},\"disk_us\":{disk},\"saving\":{saving}}}"
            );
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "GET" && path_base == "/vm/snapshots" {
            let status = crate::vm_snapshot_host::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/vm/snapshot/bench" {
            let keep = parse_net_opt_bool_field(body_part, "keep", true);
            match crate::vm_snapshot_host::run_cow_snapshot_hardware_bench(keep) {
                Ok(json) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &json)
                }
                Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
            }
        } else if method == "POST" && path_base == "/vm/snapshot/capture" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::VmSnapshotCapture {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "POST" && path_base == "/vm/snapshot/restore" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::VmSnapshotRestore {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "GET" && path_base == "/vm/cow-pool/status" {
            let body = crate::cow_snapshot_pool::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/vm/cow-pool/selftest" {
            match crate::cow_snapshot_pool::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/vm/uefi/status" {
            let status = crate::svm_uefi::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/vm/uefi/stop" {
            let stopped = crate::svm_uefi::request_stop();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            let _ = writeln!(body, "{{\"ok\":true,\"stopping\":{stopped}}}");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "POST" && path_base == "/vm/uefi/store" {
            let storing = crate::svm_uefi::request_store();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            let _ = writeln!(body, "{{\"ok\":true,\"storing\":{storing}}}");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "GET" && path_base == "/vm/uefi/stored" {
            let body = crate::svm_uefi::stored::status_json(path.contains("hash=1"));
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "DELETE" && path_base == "/vm/uefi/stored" {
            let removed = crate::svm_uefi::stored::forget();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            let _ = writeln!(body, "{{\"ok\":true,\"removed\":{removed}}}");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "POST" && path_base == "/vm/uefi/shutdown" {
            let sent = crate::svm_uefi::request_graceful_shutdown();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            let _ = writeln!(body, "{{\"ok\":true,\"graceful_shutdown\":{sent}}}");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "POST" && path_base == "/vm/uefi/launch_app" {
            let mut json_scratch = self.take_api_json_scratch();
            let mut args: Vec<String> = Vec::new();
            let req = parse_net_uefi_launch_app_req(body_part, &mut json_scratch, &mut args);
            let exe = req.exe.map_or("", |x| x.resolve(&json_scratch));
            let label = req.label.map_or("", |x| x.resolve(&json_scratch));
            let cwd = req.cwd.map_or("", |x| x.resolve(&json_scratch));
            // With a disk the call does the same as a click on a program of this Windows.
            let disk = req.disk.map(|x| String::from(x.resolve(&json_scratch)));
            let opens = disk.is_some();
            let network = req
                .network
                .and_then(|x| crate::svm_uefi::GuestNetwork::parse(x.resolve(&json_scratch)));
            let container = disk.map(|disk| {
                let mut container = crate::svm_uefi::UefiVmLaunchConfig::programs(disk, None, None);
                container.network = network.unwrap_or(container.network);
                container
            });
            let sent = container
                .map_or(Ok(()), crate::svm_uefi::windows_base::open)
                .map_err(String::from)
                .and_then(|()| {
                    crate::win_agent_host::enqueue_app_launch(
                        String::from(label),
                        String::from(exe),
                        args,
                        String::from(cwd),
                        opens,
                    )
                });
            self.return_api_json_scratch(json_scratch);
            match sent {
                Ok(run_id) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    let _ = writeln!(body, "{{\"ok\":true,\"run_id\":{run_id}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
            }
        } else if method == "POST" && path_base == "/vm/uefi/recovery_desktop" {
            let open = parse_net_opt_bool_field(body_part, "open", true);
            match crate::win_agent_host::set_recovery_desktop(open) {
                Ok(()) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    let _ = writeln!(body, "{{\"ok\":true,\"recovery_desktop\":{open}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
            }
        } else if method == "POST" && path_base == "/vm/uefi/boot" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::VmUefiBoot {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "POST" && path_base == "/vm/snapshot/app" {
            let req = parse_net_snapshot_app_req(body_part);
            let exit_after = req.exit;
            let surface_req = req.surface_id;
            let triggered = surface_req
                .or_else(crate::svm_smp::active_app_surface)
                .or_else(crate::svm::active_single_vcpu_surface)
                .filter(|sid| crate::home_mark::save(*sid, exit_after));
            match triggered {
                Some(sid) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    let _ = writeln!(
                        body,
                        "{{\"ok\":true,\"surface_id\":{sid},\"exit\":{exit_after}}}"
                    );
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                None => self.send_api_http_response(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    "{\"ok\":false,\"error\":\"no active app vm\"}\n",
                ),
            }
        } else if method == "DELETE" && path_base == "/vm/snapshots" {
            let mut json_scratch = self.take_api_json_scratch();
            let name_slot = parse_net_opt_str_field(body_part, "name", &mut json_scratch);
            let cleared = if let Some(name) = name_slot
                .map(|x| x.resolve(&json_scratch))
                .filter(|n| !n.is_empty())
            {
                if name == cranos_runtime::linux_base::KEY {
                    crate::svm::linux_base::request();
                }
                let store_removed = if let Some(key) = name.strip_prefix("app:") {
                    crate::vm_snapshot_store::delete_slot(key)
                } else {
                    crate::vm_snapshot_store::delete_slot(name)
                };
                usize::from(crate::vm_snapshot_host::delete_snapshot(name) || store_removed)
            } else {
                crate::svm::linux_base::request();
                crate::vm_snapshot_host::clear_snapshots() + crate::vm_snapshot_store::clear_slots()
            };
            self.return_api_json_scratch(json_scratch);
            let snapshots = crate::vm_snapshot_host::status_json();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            body.reserve(snapshots.len() + 48);
            let _ = writeln!(
                body,
                "{{\"ok\":true,\"removed\":{cleared},\"snapshots\":{snapshots}}}"
            );
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "GET" && path_base == "/vulkan/status" {
            let status = crate::vulkan_host::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/vulkan/bench" {
            let present = parse_net_opt_bool_field(body_part, "present", true);
            match crate::vulkan_host::run_vulkan_hardware_bench(present) {
                Ok(json) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &json)
                }
                Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
            }
        } else if method == "POST" && path_base == "/vulkan/venus" {
            let mut json_scratch = self.take_api_json_scratch();
            match parse_net_vulkan_venus_req(body_part, &mut json_scratch) {
                Ok(v) => {
                    let hex = v.map_or("", |x| x.resolve(&json_scratch));
                    match crate::vulkan_host::execute_venus_hex(hex) {
                        Ok(json) => self.send_api_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            &json,
                        ),
                        Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
                    }
                }
                Err(_) => self.send_api_http_response(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    "{\"ok\":false,\"error\":\"invalid JSON body\"}\n",
                ),
            }
            self.return_api_json_scratch(json_scratch);
        } else if method == "GET" && path_base == "/vulkan/pv_vsock/status" {
            let status = crate::vulkan_host::pv_vsock_status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &status);
        } else if method == "POST" && path_base == "/vulkan/pv_vsock/selftest" {
            let body = crate::vulkan_host::run_pv_vsock_selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && (path_base == "/audio" || path_base == "/audio/status") {
            let status = crate::audio::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/audio" {
            match crate::audio::apply_http_json(body_part) {
                Ok(json) => self.send_api_json_line(conn_idx, "200 OK", &json),
                Err(err) => self.send_api_debug_ok_err(conn_idx, "400 Bad Request", &err),
            }
        } else if method == "POST" && path_base == "/audio/output/disconnect" {
            match crate::audio::disconnect_output_http_json() {
                Ok(json) => self.send_api_json_line(conn_idx, "200 OK", &json),
                Err(err) => self.send_api_debug_ok_err(conn_idx, "503 Service Unavailable", &err),
            }
        } else if method == "POST" && path_base == "/audio/output/restart" {
            match crate::audio::restart_output_http_json() {
                Ok(json) => self.send_api_json_line(conn_idx, "200 OK", &json),
                Err(err) => self.send_api_debug_ok_err(conn_idx, "503 Service Unavailable", &err),
            }
        } else if method == "GET" && path_base == "/audio/router/status" {
            let body = crate::audio_router_status::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/audio/router/selftest" {
            match crate::audio_router_status::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/media/sessions/status" {
            let body = crate::media_session_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/media/sessions/selftest" {
            match crate::media_session_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/system/backup/policy" {
            let body = crate::config_backup_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/system/backup/selftest" {
            match crate::config_backup_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/system/maintenance/policy" {
            let body = crate::maintenance_sched_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/system/maintenance/selftest" {
            match crate::maintenance_sched_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/storage/trash/policy" {
            let body = crate::trash_retention_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/storage/trash/selftest" {
            match crate::trash_retention_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/storage/nvme-health/policy" {
            let body = crate::nvme_health_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/storage/nvme-health/selftest" {
            match crate::nvme_health_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/system/quotas" {
            let body = crate::resource_quota::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/system/quotas/selftest" {
            match crate::resource_quota::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/system/supervisor/status" {
            let body = crate::service_supervisor::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/system/supervisor/selftest" {
            let body = crate::service_supervisor::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/capture/pipeline/status" {
            let body = crate::capture_pipeline::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/capture/pipeline/selftest" {
            match crate::capture_pipeline::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/config" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::ConfigStatus { conn_idx });
        } else if method == "GET" && path_base == "/time" {
            let status = crate::local_time::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "GET" && path_base == "/time/sync/policy" {
            let body = crate::time_sync_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/time/sync/selftest" {
            let (ok, body) = crate::time_sync_policy::selftest_json();
            let code = if ok {
                "200 OK"
            } else {
                "500 Internal Server Error"
            };
            self.send_api_http_response(conn_idx, code, "application/json", &body);
        } else if method == "POST" && path_base == "/config" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::SystemConfig {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "GET" && path_base == "/containers/mounts" {
            let container = query_param(path, "container");
            let (status, body) = crate::container_mount_policy::status_json(container.as_deref());
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/containers/mounts/grant" {
            let (status, body) = crate::container_mount_policy::grant_json(body_part);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/containers/mounts/revoke" {
            let (status, body) = crate::container_mount_policy::revoke_json(body_part);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/containers/mounts/check" {
            let (status, body) = crate::container_mount_policy::check_json(body_part);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/config/containers" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::ContainersConfig {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "GET" && path_base == "/intents" {
            let target_path = query_param_cow(path, "path");
            let verb = query_param_cow(path, "verb")
                .and_then(|v| cranos_runtime::intent::IntentVerb::parse(&v));
            let json = crate::intents::resolution_json(target_path.as_deref(), verb);
            self.send_api_json_line(conn_idx, "200 OK", &json);
        } else if method == "POST" && path_base == "/intents/default" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::IntentsDefault {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "POST" && path_base == "/files/open" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::FilesOpen {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "GET" && path_base == "/vr/status" {
            let status = crate::vr_host::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "GET" && path_base == "/vr/menu" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::VrMenu { conn_idx });
        } else if method == "POST" && path_base == "/vr/menu/request" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::VrMenuRequest {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "GET" && path_base == "/vr/stream" {
            let cfg = crate::vr_host::stream_config_json();
            self.send_api_json_line(conn_idx, "200 OK", &cfg);
        } else if method == "POST" && path_base == "/vr/stream" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::VrSetStream {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "GET" && path_base == "/vr/stream/policy" {
            let body = crate::vr_stream_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/vr/stream/selftest" {
            let body = crate::vr_stream_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/vr/captures" {
            let captures = crate::vr_captures::list_captures_json();
            self.send_api_json_line(conn_idx, "200 OK", &captures);
        } else if method == "POST" && path_base == "/vr/captures/screenshot" {
            // The answer comes when the disk has the picture.
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            let client = HttpClient {
                conn_idx,
                token: self.api_conns[conn_idx].generation,
            };
            let then = crate::vr_captures::Then::Answer(client, "Saved");
            if let Err(err) =
                crate::vr_captures::capture_desktop_screenshot("cranvr-screenshot", then)
            {
                self.send_api_serde_err(conn_idx, "500 Internal Server Error", true, &err, true);
            }
        } else if method == "POST" && path_base == "/vr/captures/cutout" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            let client = HttpClient {
                conn_idx,
                token: self.api_conns[conn_idx].generation,
            };
            let then = crate::vr_captures::Then::Answer(client, "Saved");
            const CENTER_CUTOUT: [[f32; 2]; 4] =
                [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]];
            if let Err(err) = crate::vr_captures::capture_desktop_cutout(&CENTER_CUTOUT, then) {
                self.send_api_serde_err(conn_idx, "500 Internal Server Error", true, &err, true);
            }
        } else if method == "POST" && path_base == "/vr/captures/recording" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            let client = HttpClient {
                conn_idx,
                token: self.api_conns[conn_idx].generation,
            };
            let then = crate::vr_captures::Then::Answer(client, "Saved");
            if let Err(err) = crate::vr_captures::capture_sample_mp4_recording(then) {
                self.send_api_serde_err(conn_idx, "500 Internal Server Error", true, &err, true);
            }
        } else if method == "POST" && path_base == "/vr/captures/quest_sync" {
            let kind_param = query_param_cow(path, "kind");
            let is_video = kind_param
                .as_deref()
                .is_some_and(|k| k.eq_ignore_ascii_case("video") || k.eq_ignore_ascii_case("mp4"));
            let trimmed_body = body_part.trim();
            let use_default_payload = trimmed_body.is_empty() || trimmed_body == "{}";
            let (kind, hint_name, payload) = if is_video {
                (
                    cranvr_proto::message::CaptureKind::Video,
                    "quest_clip.mp4",
                    if use_default_payload {
                        // Minimal valid ISO BMFF ftyp header payload for Quest video sync transfer.
                        b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom\x00\x00\x00\x08free"
                            .to_vec()
                    } else {
                        body_part.as_bytes().to_vec()
                    },
                )
            } else {
                let png = if use_default_payload {
                    crate::fb::snapshot_shadow_bytes()
                        .and_then(|(w, h, stride, fmt, pixels)| {
                            crate::vr_captures::encode_desktop_screenshot_png(
                                w, h, stride, fmt, &pixels,
                            )
                            .ok()
                        })
                        .unwrap_or_else(|| b"\x89PNG\r\n\x1a\nQUESTSYNC".to_vec())
                } else {
                    body_part.as_bytes().to_vec()
                };
                (
                    cranvr_proto::message::CaptureKind::Screenshot,
                    "quest_shot.png",
                    png,
                )
            };
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            let client = HttpClient {
                conn_idx,
                token: self.api_conns[conn_idx].generation,
            };
            let then = crate::vr_captures::Then::Answer(client, "Synced");
            if let Err(err) =
                crate::vr_captures::receive_quest_sync_capture(kind, hint_name, payload, then)
            {
                self.send_api_serde_err(conn_idx, "500 Internal Server Error", true, &err, true);
            }
        } else if method == "POST" && path_base == "/vr/captures/discard" {
            let name = query_param(path, "name")
                .or_else(|| crate::tools::extract_json_str(body_part, "name"))
                .unwrap_or_default();
            match crate::vr_captures::discard_unsaved_capture(&name) {
                Ok(freed_bytes) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    let _ = writeln!(
                        body,
                        "{{\"discarded\":true,\"freed_bytes\":{freed_bytes},\"ok\":true}}"
                    );
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => {
                    let status = if err == "capture not found" {
                        "404 Not Found"
                    } else if err == "invalid capture filename" {
                        "400 Bad Request"
                    } else {
                        "409 Conflict"
                    };
                    self.send_api_serde_err(conn_idx, status, true, err, true);
                }
            }
        } else if method == "POST" && path_base == "/vr/captures/sync" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::SaveCaptures { conn_idx });
        } else if method == "GET"
            && let Some(cap_name) = path_base.strip_prefix("/vr/captures/")
        {
            let decoded = url_decode(cap_name);
            if let Some((content_type, bytes)) = crate::vr_captures::read_capture(&decoded) {
                self.send_api_http_bytes(conn_idx, "200 OK", content_type, &bytes);
            } else {
                self.send_api_http_response(
                    conn_idx,
                    "404 Not Found",
                    "application/json",
                    "{\"error\":\"capture not found\"}\n",
                );
            }
        } else if method == "POST" && path_base == "/vr/pair/approve" {
            let code = query_param(path, "code")
                .and_then(|s| s.replace(' ', "").parse::<u32>().ok())
                .or_else(|| crate::tools::extract_json_u64(body_part, "code").map(|v| v as u32))
                .or_else(|| {
                    crate::tools::extract_json_str(body_part, "code")
                        .and_then(|s| s.replace(' ', "").parse::<u32>().ok())
                });
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::VrPairApprove { conn_idx, code });
        } else if method == "POST" && path_base == "/vr/pair/deny" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::VrPairDeny { conn_idx });
        } else if method == "GET" && path_base == "/vr/desktop/status" {
            let status = crate::desktop_bridge::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/vr/desktop/grant" {
            let grant_id = crate::desktop_bridge::grant_host_desktop();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            let _ = writeln!(body, "{{\"ok\":true,\"grant_id\":{grant_id}}}");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "POST" && path_base == "/vr/desktop/revoke" {
            crate::desktop_bridge::revoke_host_desktop();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", "{\"ok\":true}\n");
        } else if method == "GET" && path_base == "/vr/workspace" {
            let body = crate::vr_spatial_workspace::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/vr/workspace/lift" {
            let (status, body) = crate::vr_spatial_workspace::lift_json(body_part);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vr/workspace/dock" {
            let (status, body) = crate::vr_spatial_workspace::dock_json(body_part);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/v1/models" {
            let m = if self.active_model_name.is_empty() {
                "none"
            } else {
                self.active_model_name.as_str()
            };
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            body.reserve(m.len() + 64);
            body.push_str("{\"object\":\"list\",\"data\":[{\"id\":\"");
            let _ = write_json_escaped(&mut body, m);
            body.push_str("\",\"object\":\"model\",\"owned_by\":\"cranos\"}]}\n");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "POST" && path_base == "/v1/chat/completions" {
            let loading = MODEL_LOADING_ACTIVE.load(Ordering::Acquire);
            if (self.active_model_name.is_empty() && !loading) || self.pending_api_prompt.is_some()
            {
                self.send_api_http_response(
                    conn_idx,
                    "503 Service Unavailable",
                    "application/json",
                    "{\"error\":\"no model loaded or inference busy\"}\n",
                );
                return;
            }
            match crate::openai::parse_chat_request(body_part) {
                Ok(req) => {
                    self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                    self.pending_api_prompt = Some((conn_idx, req));
                }
                Err(e) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(e.len() + 56);
                    body.push_str("{\"error\":{\"message\":\"");
                    let _ = write_json_escaped(&mut body, e);
                    body.push_str("\",\"type\":\"invalid_request_error\"}}\n");
                    self.finish_api_scratch(conn_idx, "400 Bad Request", "application/json", body);
                }
            }
        } else {
            self.send_api_http_response(
                conn_idx,
                "404 Not Found",
                "application/json",
                "{\"endpoints\":[\"/health\",\"/kvm\",\"/screen.bmp\",\"/logs\",\"/sys\",\"/triage\",\"/bundle.json\",\"/tools\",\"POST /tool\",\"POST /script\",\"POST /sandbox\",\"/gpu/hal\",\"/gpu/hal/status\",\"/gpu/probe\",\"POST /gpu/init\",\"POST /gpu/config\",\"POST /gpu/bench\",\"POST /gpu/ui_bench\",\"POST /gpu/unload\",\"/power/sleep/status\",\"POST /power/sleep\",\"/vm/status\",\"/vm/virt/status\",\"/adb/status\",\"POST /adb/connect\",\"POST /adb/shell\",\"POST /adb/push\",\"POST /adb/cmd\",\"POST /adb/key\",\"/wifi/status\",\"POST /wifi/scan\",\"POST /wifi/connect\",\"POST /wifi/disconnect\",\"POST /wifi/forget\",\"/capture.pcap\",\"/boot/entries\",\"/boot/trace\",\"/boot/budget\",\"POST /boot/budget/compare\",\"/boot/warm-handoff/status\",\"POST /boot/warm-reboot\",\"/models\",\"POST /models/load\",\"POST /models/unload\",\"/fs\",\"/disk/raw\",\"/ntfs/list\",\"/esp/list\",\"/esp/read\",\"POST /esp/write\",\"/bench.bin\",\"POST /input\",\"/reboot\",\"POST /reboot\",\"POST /poweroff\",\"/search/web\",\"/search/fetch\",\"/search/config\",\"POST /search/config\",\"POST /search/index\",\"/search/files\",\"/search/status\",\"/zim/list\",\"/zim/search\",\"/zim/read\",\"/zim/browse\",\"/desktop\",\"POST /desktop\",\"/v1/models\",\"POST /v1/chat/completions\"]}\n",
            );
        }
    }

    fn pump_guest_rx_ap(&mut self, budget: usize) {
        let mut buf = [0u8; BUF_SIZE];
        let mut woke_bsp = false;
        for _ in 0..budget {
            if self.deferred_host_rx.is_full() {
                break;
            }
            let Some((iface, n)) = self.recv_frame_any(&mut buf) else {
                break;
            };
            let frame = &buf[..n];
            if frame.len() < 14 {
                continue;
            }
            let mut src_mac = [0u8; 6];
            src_mac.copy_from_slice(&frame[6..12]);
            if self.router.is_local_mac(src_mac) {
                continue;
            }
            let eth_type = u16::from_be_bytes([frame[12], frame[13]]);
            let payload = &frame[14..];
            if eth_type == ETH_TYPE_IPV4
                && let Some(ip) = parse_ipv4_packet(payload)
            {
                let total_len = ip.total_len;
                let src_ip = ip.src_ip;
                let dst_ip = ip.dst_ip;
                self.router.record_neighbor(iface, src_ip, src_mac);

                let lease = self
                    .router
                    .interface(iface)
                    .filter(|i| i.link_up)
                    .and_then(|i| i.ipv4);
                if let Some(lease) = lease
                    && lease.is_configured()
                    && dst_ip != lease.ip
                {
                    if ip.proto == IP_PROTO_UDP && lease.matches_broadcast(dst_ip) {
                        let _ = guest::incoming(self, iface, &payload[..total_len]);
                        let l4 = &payload[ip.ihl..total_len];
                        let wants_bcast = l4.len() >= 8
                            && self
                                .router
                                .wants_udp_broadcast(u16::from_be_bytes([l4[2], l4[3]]));
                        if wants_bcast && self.deferred_host_rx.push(iface, frame) && !woke_bsp {
                            woke_bsp = true;
                            crate::smp::wake_bsp();
                        }
                    }
                    continue;
                }
                if guest::incoming(self, iface, &payload[..total_len]) {
                    continue;
                }
            }
            if self.deferred_host_rx.push(iface, frame) && !woke_bsp {
                woke_bsp = true;
                crate::smp::wake_bsp();
            }
        }
    }

    fn handle_background_frame(&mut self, iface: IfaceId, frame: &[u8]) {
        if self
            .iface_by_id(iface)
            .is_some_and(|k| k.acquiring.is_some())
            && self.receive_address(iface, frame)
        {
            return;
        }
        if frame.len() < 14 {
            return;
        }
        let mut src_mac = [0u8; 6];
        src_mac.copy_from_slice(&frame[6..12]);
        if self.router.is_local_mac(src_mac) {
            return;
        }
        let eth_type = u16::from_be_bytes([frame[12], frame[13]]);
        let payload = &frame[14..];

        if eth_type == ETH_TYPE_ARP
            && let Some(arp) = parse_arp_packet(payload)
        {
            self.router
                .record_neighbor(iface, arp.sender_ip, arp.sender_mac);
            let local_ip = self
                .router
                .interface(iface)
                .filter(|i| i.link_up)
                .map_or([0; 4], |i| i.ip());
            if arp.op == 1 && local_ip != [0; 4] && arp.target_ip == local_ip {
                self.send_arp_on(iface, 2, arp.sender_mac, arp.sender_ip, arp.sender_mac);
            }
            return;
        }

        if eth_type == ETH_TYPE_IPV4
            && let Some(ip) = parse_ipv4_packet(payload)
        {
            let ihl = ip.ihl;
            let total_len = ip.total_len;
            let proto = ip.proto;
            let src_ip = ip.src_ip;
            let dst_ip = ip.dst_ip;
            self.router.record_neighbor(iface, src_ip, src_mac);

            let Some(lease) = self
                .router
                .interface(iface)
                .filter(|i| i.link_up)
                .and_then(|i| i.ipv4)
            else {
                return;
            };
            if !lease.is_configured() {
                return;
            }
            if dst_ip != lease.ip {
                if proto == IP_PROTO_UDP && lease.matches_broadcast(dst_ip) {
                    let _ = guest::incoming(self, iface, &payload[..total_len]);
                    self.dispatch_udp_subs(
                        iface,
                        src_mac,
                        src_ip,
                        dst_ip,
                        &payload[ihl..total_len],
                        cpu::now_nanos(),
                    );
                }
                return;
            }
            if guest::incoming(self, iface, &payload[..total_len]) {
                return;
            }
            let l4 = &payload[ihl..total_len];
            if proto == IP_PROTO_ICMP {
                let mut reply = [0u8; MAX_ICMP_PAYLOAD];
                if let Some(reply_len) = build_icmp_echo_reply_into(l4, &mut reply) {
                    self.send_ipv4_raw_on(
                        iface,
                        src_mac,
                        lease.ip,
                        src_ip,
                        IP_PROTO_ICMP,
                        &reply[..reply_len],
                    );
                }
            } else if proto == IP_PROTO_TCP {
                if !self.handle_client_tcp(iface, src_ip, l4) {
                    self.handle_api_tcp(iface, lease.ip, src_mac, src_ip, l4);
                }
            } else if proto == IP_PROTO_UDP {
                let rx_ns = cpu::now_nanos();
                if !self.handle_client_dns(iface, l4)
                    && !self.handle_client_sntp(iface, src_ip, l4, rx_ns)
                {
                    self.dispatch_udp_subs(iface, src_mac, src_ip, dst_ip, l4, rx_ns);
                }
            }
        }
    }

    fn set_address(&mut self, iface: IfaceId, lease: dhcp::Lease, from_dhcp: bool) {
        let dns = if lease.dns != [0; 4] {
            lease.dns
        } else {
            lease.gw
        };
        if let Some(idx) = self.iface_idx(iface) {
            self.ifaces[idx].dhcp_ntp = if from_dhcp { lease.ntp } else { [0; 4] };
        }
        self.router.set_ipv4(
            iface,
            Some(Ipv4Lease {
                ip: lease.ip,
                mask: lease.mask,
                gw: lease.gw,
                dns,
                from_dhcp,
            }),
        );
        self.sync_primary_ipv4_cache();
        crate::boot_trace::record_ipv4_ready();
        if from_dhcp {
            crate::boot_trace::record_dhcp_ready();
        }
        if dns != [0; 4] {
            crate::boot_trace::record_dns_configured();
        }
        NET_IFACE_REV.fetch_add(1, Ordering::Release);
        let name = self
            .router
            .interface(iface)
            .map(|i| i.name.clone())
            .unwrap_or_default();
        if self.router.interface(iface).is_some_and(|i| i.link_up) {
            self.send_arp_on(iface, 1, [0; 6], lease.ip, [0xFF; 6]);
        }
        let mut ip_b = [0u8; 15];
        let mut mask_b = [0u8; 15];
        let mut gw_b = [0u8; 15];
        let mut dns_b = [0u8; 15];
        let ip_n = format_ipv4_buf(lease.ip, &mut ip_b);
        let mask_n = format_ipv4_buf(lease.mask, &mut mask_b);
        let gw_n = format_ipv4_buf(lease.gw, &mut gw_b);
        let dns_n = format_ipv4_buf(dns, &mut dns_b);
        kprintln!(
            "[net] {} IP={} Mask={} GW={} DNS={} ({})",
            if from_dhcp {
                "DHCP lease"
            } else {
                "Static IPv4 fallback active"
            },
            core::str::from_utf8(&ip_b[..ip_n]).unwrap_or("0.0.0.0"),
            core::str::from_utf8(&mask_b[..mask_n]).unwrap_or("0.0.0.0"),
            core::str::from_utf8(&gw_b[..gw_n]).unwrap_or("0.0.0.0"),
            core::str::from_utf8(&dns_b[..dns_n]).unwrap_or("0.0.0.0"),
            name
        );
    }

    fn address_action(&mut self, idx: usize, action: dhcp::Action) {
        use dhcp::Action;
        let id = self.ifaces[idx].id;
        match action {
            Action::Bind(lease) => {
                self.ifaces[idx].acquiring = None;
                self.set_address(id, lease, true);
            }
            Action::Timeout => {
                self.ifaces[idx].acquiring = None;
                self.ifaces[idx].next_probe = cpu::now_nanos().saturating_add(2_000_000_000);
                let needs_ip = self
                    .router
                    .interface(id)
                    .is_some_and(|i| i.link_up && i.ipv4.is_none());
                if needs_ip
                    && let Some(lease) = self.static_fallback
                    && !self.has_static_assigned()
                {
                    self.set_address(id, lease, false);
                }
            }
            Action::Discover | Action::Request { .. } => {
                let Some(client) = &self.ifaces[idx].acquiring else {
                    return;
                };
                let request = match action {
                    Action::Request { ip, server } => Some((ip, server)),
                    _ => None,
                };
                let mac = self.ifaces[idx].hw.mac();
                let packet = client.packet(mac, request);
                self.send_udp_on(id, [0xFF; 6], [0; 4], [255; 4], 68, 67, &packet);
            }
        }
    }

    fn receive_address(&mut self, iface: IfaceId, frame: &[u8]) -> bool {
        crate::pal::event_time();
        let Some(idx) = self.iface_idx(iface) else {
            return false;
        };
        let mac = self.ifaces[idx].hw.mac();
        let Some(xid) = self.ifaces[idx].acquiring.as_ref().map(|c| c.xid) else {
            return false;
        };
        let Some(reply) = parse_dhcp_reply(frame, xid, Some(mac)) else {
            return false;
        };
        let lease = dhcp::Lease {
            ip: reply.yiaddr,
            mask: reply.mask,
            gw: reply.router,
            dns: reply.dns,
            ntp: reply.ntp,
        };
        let action = self.ifaces[idx]
            .acquiring
            .as_mut()
            .and_then(|c| c.receive(cpu::now_nanos(), reply.msg_type, reply.server_ip, lease));
        if let Some(action) = action {
            self.address_action(idx, action);
        }
        true
    }

    fn sync_primary_ipv4_cache(&self) {
        let bits = self
            .router
            .primary_interface()
            .map(|i| i.ip())
            .filter(|ip| *ip != [0; 4])
            .map_or(0u32, u32::from_be_bytes);
        PRIMARY_IPV4_BITS.store(bits, Ordering::Release);
    }

    fn begin_address(&mut self, idx: usize, now: u64, interval: u64) {
        let salt = self.ifaces[idx].id.0 as u32;
        self.ifaces[idx].acquiring = Some(dhcp::Client::start_for(now, interval, salt));
        self.address_action(idx, dhcp::Action::Discover);
    }

    fn reset_api_conn(&mut self, idx: usize) {
        self.on_vr_close(idx);
        if self
            .pending_api_prompt
            .as_ref()
            .is_some_and(|(conn_idx, _)| *conn_idx == idx)
        {
            self.pending_api_prompt = None;
        }
        self.api_conns[idx].reset();
    }

    fn on_interface_down(&mut self, idx: usize, id: IfaceId, now: u64) {
        self.ifaces[idx].acquiring = None;
        self.ifaces[idx].dhcp_ntp = [0; 4];
        self.ifaces[idx].next_probe = now.saturating_add(200_000_000);
        self.router.set_ipv4(id, None);
        self.sync_primary_ipv4_cache();
        NET_IFACE_REV.fetch_add(1, Ordering::Release);
        let mut closed = 0usize;
        for ci in 0..MAX_TCP_CONNS {
            if self.api_conns[ci].state != ApiConnState::Free
                && self.api_conns[ci].tuple.iface == id
            {
                self.reset_api_conn(ci);
                closed += 1;
            }
        }
        if let Some(iface) = self.router.interface(id) {
            kprintln!(
                "[net] Interface {} link DOWN (closed {} bound conn(s))",
                iface.name,
                closed
            );
        }
    }

    fn sync_interface_link(&mut self, idx: usize, now: u64) -> bool {
        let id = self.ifaces[idx].id;
        let (up, mbps, full) = self.ifaces[idx].hw.link_status();
        let epoch = self.ifaces[idx].hw.link_epoch();
        let epoch_changed = epoch != self.ifaces[idx].last_link_epoch;
        self.ifaces[idx].last_link_epoch = epoch;
        let was_up = self.router.interface(id).is_some_and(|i| i.link_up);
        let went_down = self.router.set_link(id, up, mbps, full);
        if went_down || (was_up && epoch_changed) {
            self.on_interface_down(idx, id, now);
            if up {
                self.ifaces[idx].next_probe = now;
            }
        } else if !was_up && up {
            self.ifaces[idx].next_probe = now;
            crate::boot_trace::record_nic_link();
            NET_IFACE_REV.fetch_add(1, Ordering::Release);
        }
        up
    }

    // One transition per interface per poll. Normal RX handles replies between
    // deadlines, so no timer holds the desktop or the network lock.
    fn poll_interfaces(&mut self, now: u64) {
        for idx in 0..self.ifaces.len() {
            let id = self.ifaces[idx].id;
            if now >= self.ifaces[idx].next_link_check {
                self.sync_interface_link(idx, now);
                if self.ifaces[idx].link_deadline != 0 && now >= self.ifaces[idx].link_deadline {
                    self.ifaces[idx].link_deadline = 0;
                }
                self.ifaces[idx].next_link_check =
                    now.saturating_add(if self.ifaces[idx].link_deadline != 0 {
                        10_000_000
                    } else {
                        200_000_000
                    });
            }

            if self.ifaces[idx].acquiring.is_some() {
                let action = self.ifaces[idx]
                    .acquiring
                    .as_mut()
                    .and_then(|c| c.tick(now));
                if let Some(action) = action {
                    self.address_action(idx, action);
                }
                continue;
            }

            let needs_dhcp = self
                .router
                .interface(id)
                .is_some_and(|i| i.link_up && i.ipv4.is_none());
            if needs_dhcp && now >= self.ifaces[idx].next_probe {
                let starting = self.ifaces[idx].link_deadline != 0;
                self.ifaces[idx].link_deadline = 0;
                self.begin_address(idx, now, if starting { 1_000_000_000 } else { 450_000_000 });
            }
        }
    }

    fn send_beacons(&mut self, now: u64) {
        if now >= 30_000_000_000 {
            return;
        }
        for idx in 0..self.ifaces.len() {
            let id = self.ifaces[idx].id;
            if now.saturating_sub(self.ifaces[idx].last_beacon_ns) < 3_000_000_000 {
                continue;
            }
            let Some((ip, mac, up, mbps, drv)) = self
                .router
                .interface(id)
                .filter(|i| i.is_routable())
                .map(|i| {
                    (
                        i.ip(),
                        i.mac,
                        i.link_up,
                        i.speed_mbps,
                        self.ifaces[idx].hw.driver_name(),
                    )
                })
            else {
                continue;
            };
            self.ifaces[idx].last_beacon_ns = now;
            let mut msg = StackStr::<160>::new();
            let _ = write!(msg, "CRANOS v0.10 ip=");
            let _ = write_ipv4(&mut msg, ip);
            let _ = write!(msg, " http={} vnc={} mac=", API_PORT, self.vnc_port());
            let _ = write_mac(&mut msg, mac);
            let _ = writeln!(
                msg,
                " link={}({}) nic={}",
                if up { "UP" } else { "DOWN" },
                mbps,
                drv
            );
            self.send_udp_on(id, [0xFF; 6], ip, [255; 4], 9999, 9999, msg.as_bytes());
        }
    }
}

fn parse_dhcp_reply(
    frame: &[u8],
    xid: u32,
    expected_mac: Option<[u8; 6]>,
) -> Option<DhcpReplySpec> {
    parse_dhcp_reply_frame(frame, xid, expected_mac)
}

// ============================================================================
// Public Kernel API (Boot Init, Polling, HTTP Server, Raw Specialist Tools)
// ============================================================================

/// Initializes the hardware-agnostic network stack state from boot configuration
/// (`\EFI\cranos\airgap`, `\EFI\cranos\token`, `\EFI\cranos\no_vnc`, `\EFI\cranos\net.cfg`).
///
/// Separate from wired NIC discovery so machines with no supported Ethernet NIC still have an
/// initialized stack preserving auth, VNC, and static fallback settings when a wireless or
/// dynamic network driver registers the first interface later.
pub fn init_stack(boot_info: &cranos_boot_info::BootInfo) -> bool {
    if boot_info.airgap_mode != 0 {
        AIRGAP_MODE.store(true, Ordering::Release);
        NET_READY.store(false, Ordering::Release);
        *NET_STATE.lock() = None;
        kprintln!("[net] AIR-GAP MODE active (\\EFI\\cranos\\airgap) — network hardware disabled");
        return false;
    }

    AIRGAP_MODE.store(false, Ordering::Release);
    let mut guard = NET_STATE.lock();
    if guard.is_none() {
        let auth_token = String::from(boot_info.auth_token_str());
        *guard = Some(NetStack {
            router: NetRouter::new(),
            ifaces: Vec::new(),
            rx_rr: 0,
            static_fallback: (boot_info.has_static_net != 0 && boot_info.static_ip != [0; 4])
                .then_some(dhcp::Lease {
                    ip: boot_info.static_ip,
                    mask: if boot_info.static_mask != [0; 4] {
                        boot_info.static_mask
                    } else {
                        [255, 255, 255, 0]
                    },
                    gw: boot_info.static_gw,
                    dns: boot_info.static_dns,
                    ntp: [0; 4],
                }),
            udp_queues: Vec::new(),
            auth_token,
            vnc_disabled: boot_info.vnc_disabled != 0,
            ip_id: 1,
            ephemeral_port: 49152,
            api_conns: core::array::from_fn(|_| ApiConn::new()),
            pending_api_prompt: None,
            pending_http_actions: Vec::new(),
            active_model_name: String::new(),
            inference: None,
            api_requests_served: 0,
            receive: listener::ReceiveStats::default(),
            pending_end: None,
            pending_sleep: None,
            deferred_host_rx: DeferredHostRx::new(),
            client: client::ClientPool::new(),
            next_vr_conn_id: 1,
            vr_events: VecDeque::new(),
            api_req_scratch: String::new(),
            api_body_scratch: String::new(),
            api_json_scratch: String::new(),
        });
    }
    let ready = guard.as_ref().is_some_and(|st| st.router.is_ready());
    NET_READY.store(ready, Ordering::Release);
    true
}

/// Initializes the network stack and probes PCIe Ethernet controllers (RTL8168 / Intel e1000).
/// Returns `true` when at least one network interface is registered and ready; when no wired NIC
/// is present (and air-gap mode is off), the stack remains initialized for later wireless or
/// dynamic interface registration via `register_device`.
pub fn init(pml4_phys: u64, boot_info: &cranos_boot_info::BootInfo) -> bool {
    if !init_stack(boot_info) {
        return false;
    }

    // Probe ALL matching Ethernet NICs in a single pass so multi-NIC machines register every
    // interface concurrently under independent L2/L3 state (zero early-break on first active link).
    let mut count = 0usize;
    let mut matched = 0usize;
    for d in pci::devices()
        .iter()
        .filter(|d| d.class == 0x02 && d.subclass == 0x00)
    {
        count += 1;
        let probed = if d.vendor == 0x10EC
            && matches!(
                d.device,
                0x8168 | 0x8169 | 0x8161 | 0x8162 | 0x8136 | 0x8125 | 0x8126
            ) {
            init_rtl8168(pml4_phys, d)
        } else if d.vendor == 0x8086
            && matches!(
                d.device,
                0x100E | 0x100F | 0x1004 | 0x100C | 0x10D3 | 0x10EA
            )
        {
            init_e1000(pml4_phys, d)
        } else {
            None
        };
        if let Some(n) = probed
            && register_device(Box::new(n)).is_some()
        {
            matched += 1;
        }
    }

    if count == 0 {
        kprintln!("[net] No PCIe Ethernet NIC detected (stack initialized; awaiting interface)");
        return is_ready();
    }

    if matched == 0 {
        kprintln!(
            "[net] Found {} Ethernet NIC(s), none matched RTL8168/e1000 (stack initialized; awaiting interface)",
            count
        );
    }

    is_ready()
}

pub(crate) fn register_device(dev: Box<dyn NetDevice>) -> Option<IfaceId> {
    if is_airgap() {
        return None;
    }
    let mut guard = NET_STATE.lock();
    let st = guard.as_mut()?;
    let now = cpu::now_nanos();
    let id = st.register_device(dev, now)?;
    st.poll_interfaces(now);
    st.log_interface_ready(id);
    let irq_capable = st
        .ifaces
        .iter()
        .any(|ki| ki.hw.irq_stats().mode == IrqMode::Msi);
    NET_IRQ_CAPABLE.store(irq_capable, Ordering::Release);
    NET_READY.store(st.router.is_ready(), Ordering::Release);
    Some(id)
}

pub fn is_ready() -> bool {
    NET_READY.load(Ordering::Acquire)
}

static MODEL_LOADING_ACTIVE: AtomicBool = AtomicBool::new(false);
static QUEUED_PROMPT_PENDING: AtomicBool = AtomicBool::new(false);

pub fn set_model_loading(active: bool) {
    MODEL_LOADING_ACTIVE.store(active, Ordering::Release);
}

pub fn set_queued_prompt_pending(pending: bool) {
    QUEUED_PROMPT_PENDING.store(pending, Ordering::Release);
}

static BOOT_MILESTONES: std::sync::Mutex<cranos_runtime::boot_profile::BootMilestones> =
    std::sync::Mutex::new(cranos_runtime::boot_profile::BootMilestones::new());

pub fn record_desktop_interactive(ms: u64) {
    BOOT_MILESTONES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .mark_desktop_interactive(ms);
}

pub fn record_model_ready(ms: u64, tools_ready: bool) {
    BOOT_MILESTONES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .mark_model_ready(ms, tools_ready);
}

pub fn record_model_unloaded() {
    BOOT_MILESTONES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .mark_model_unloaded();
}

pub fn record_first_token(ms: u64) {
    BOOT_MILESTONES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .mark_first_token(ms);
}

pub fn record_boot_recovery(reason: &str, cancelled: bool) {
    BOOT_MILESTONES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .mark_recovery(reason, cancelled);
}

fn write_opt_u64_json(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

fn write_milestones_json_into(out: &mut String, queued_api_prompt: bool) {
    let m = BOOT_MILESTONES.lock().unwrap_or_else(|e| e.into_inner());
    out.push_str("{\"desktop_interactive_ms\":");
    write_opt_u64_json(out, m.desktop_interactive_ms);
    out.push_str(",\"model_ready_ms\":");
    write_opt_u64_json(out, m.model_ready_ms);
    out.push_str(",\"tools_ready_ms\":");
    write_opt_u64_json(out, m.tools_ready_ms);
    out.push_str(",\"first_token_ms\":");
    write_opt_u64_json(out, m.first_token_ms);
    let _ = write!(
        out,
        ",\"load_cancelled\":{},\"queued_prompt\":{},\"queued_api_prompt\":{},\"recovery_reason\":",
        m.load_cancelled,
        QUEUED_PROMPT_PENDING.load(Ordering::Acquire),
        queued_api_prompt,
    );
    match m.recovery_reason.as_deref() {
        Some(r) => {
            out.push('"');
            let _ = write_json_escaped(out, r);
            out.push('"');
        }
        None => out.push_str("null"),
    }
    out.push('}');
}

fn write_inference_json_into(out: &mut String, info: Option<crate::llm_session::InferenceInfo>) {
    let Some(info) = info else {
        out.push_str("null");
        return;
    };
    let (backend, reason) = info.current();
    // CPU clients expect the original model descriptor, including after a GPU fallback.
    let cooling = match backend {
        "gpu" | "hybrid" if info.gpu_cooling() => ",\"gpu_cooling\":true",
        "gpu" | "hybrid" => ",\"gpu_cooling\":false",
        _ => "",
    };
    let _ = write!(
        out,
        "{{\"backend\":\"{backend}\",\"supports_tools\":{},\"fallback_reason\":",
        info.supports_tools
    );
    match reason {
        Some(r) => {
            let _ = write!(out, "\"{r}\"");
        }
        None => out.push_str("null"),
    }
    out.push_str(cooling);
    out.push('}');
}

pub fn inference_json(info: Option<crate::llm_session::InferenceInfo>) -> String {
    let mut out = String::with_capacity(96);
    write_inference_json_into(&mut out, info);
    out
}

static ZERO_BLOCK_MODE: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);
static ZERO_BLOCK_DRAIN: AtomicBool = AtomicBool::new(false);
static ZERO_BLOCK_MODELS_BOOT: AtomicBool = AtomicBool::new(false);
static ZERO_BLOCK_ZIMS_BOOT: AtomicBool = AtomicBool::new(false);
static ZERO_BLOCK_GSP_EAGER: AtomicBool = AtomicBool::new(false);
static BOOT_GGUF_SCAN_US: AtomicU64 = AtomicU64::new(0);
static BOOT_ZIM_SCAN_US: AtomicU64 = AtomicU64::new(0);
static BOOT_GSP_INIT_US: AtomicU64 = AtomicU64::new(0);

/// Records the resolved zero-block boot plan for `GET /boot/zero_block` telemetry.
pub fn record_zero_block_boot_plan(plan: cranos_runtime::boot_profile::ZeroBlockBootPlan) {
    ZERO_BLOCK_MODE.store(plan.mode.to_u8(), Ordering::Release);
    ZERO_BLOCK_DRAIN.store(plan.drain_startup_before_desktop, Ordering::Release);
    ZERO_BLOCK_MODELS_BOOT.store(plan.scan_models_at_boot, Ordering::Release);
    ZERO_BLOCK_ZIMS_BOOT.store(plan.scan_zims_at_boot, Ordering::Release);
    ZERO_BLOCK_GSP_EAGER.store(plan.eager_gsp_init, Ordering::Release);
}

/// Records BSP microseconds spent scanning GGUF models at boot.
pub fn record_boot_gguf_scan_us(us: u64) {
    BOOT_GGUF_SCAN_US.store(us, Ordering::Release);
}

/// Records BSP microseconds spent scanning Kiwix ZIM archives at boot.
pub fn record_boot_zim_scan_us(us: u64) {
    BOOT_ZIM_SCAN_US.store(us, Ordering::Release);
}

/// Records BSP microseconds spent initializing GPU GSP eagerly at boot.
pub fn record_boot_gsp_init_us(us: u64) {
    BOOT_GSP_INIT_US.store(us, Ordering::Release);
}

fn zero_block_boot_json() -> String {
    use cranos_runtime::boot_profile::{
        BootModeKind, LazyDiscoveryPhase, ZeroBlockBootTelemetry, write_zero_block_boot_json_into,
    };
    let models_scanned = crate::model_loader::is_models_scanned();
    let models_scanning = crate::model_loader::is_models_scanning();
    let zim_scanned = crate::zim::is_scanned();
    let zim_scanning = crate::zim::is_scanning();
    let telemetry = ZeroBlockBootTelemetry {
        mode: BootModeKind::from_u8(ZERO_BLOCK_MODE.load(Ordering::Acquire)),
        drain_startup_before_desktop: ZERO_BLOCK_DRAIN.load(Ordering::Acquire),
        models_scanned_at_boot: ZERO_BLOCK_MODELS_BOOT.load(Ordering::Acquire),
        zims_scanned_at_boot: ZERO_BLOCK_ZIMS_BOOT.load(Ordering::Acquire),
        gsp_eager_init: ZERO_BLOCK_GSP_EAGER.load(Ordering::Acquire),
        boot_gguf_scan_us: BOOT_GGUF_SCAN_US.load(Ordering::Acquire),
        boot_zim_scan_us: BOOT_ZIM_SCAN_US.load(Ordering::Acquire),
        boot_gsp_init_us: BOOT_GSP_INIT_US.load(Ordering::Acquire),
        models_scanned,
        zim_scanned,
        models_discovery_phase: LazyDiscoveryPhase::from_flags(models_scanning, models_scanned),
        zim_discovery_phase: LazyDiscoveryPhase::from_flags(zim_scanning, zim_scanned),
        models_off_ui_scans: crate::model_loader::models_off_ui_scan_count(),
        zim_off_ui_scans: crate::zim::off_ui_scan_count(),
    };
    let mut out = String::with_capacity(384);
    write_zero_block_boot_json_into(&mut out, &telemetry);
    out
}

/// Formats the `GET /models` JSON payload from an already-discovered model list (used by
/// off-UI-thread `PendingHttpAction::ListModels` without blocking Core 0).
pub fn format_models_list_json(models: &[crate::ext4::DiscoveredModel]) -> String {
    let (active_name, inference) = {
        let guard = NET_STATE.lock();
        guard.as_ref().map_or((String::new(), None), |st| {
            (st.active_model_name.clone(), st.inference)
        })
    };
    let mut body = String::with_capacity(256 + models.len() * 192);
    body.push_str("{\"active\":\"");
    let _ = write_json_escaped(&mut body, &active_name);
    body.push_str("\",\"inference\":");
    write_inference_json_into(&mut body, inference);
    body.push_str(",\"models\":[");
    for (i, m) in models.iter().enumerate() {
        let dpath = m.display_path();
        write_model_row_json_into(
            &mut body,
            i,
            &m.title,
            &m.filename,
            &dpath,
            &m.arch,
            m.size_bytes / (1024 * 1024),
        );
    }
    let vb = crate::vram_arbiter::current_ui_vram_budget();
    let _ = write!(
        body,
        "],\"vram_budget\":{{\"ui_reserve_mib\":{},\"model_budget_mib\":{},\"kv_budget_mib\":{},\"chunk_deadline_us\":{}}}}}\n",
        vb.ui_reserve_mib(),
        vb.model_budget_mib(),
        vb.kv_budget_mib(),
        crate::vram_arbiter::chunk_deadline_us(),
    );
    body
}

pub fn set_active_model(session: Option<&crate::llm_session::LlmSession>) {
    if is_airgap() {
        return;
    }
    if let Some(st) = NET_STATE.lock().as_mut() {
        st.active_model_name.clear();
        if let Some(s) = session {
            st.active_model_name.push_str(s.model_name());
        }
        st.inference = session.map(|s| s.inference());
    }
}

pub fn ip_string() -> String {
    if !is_ready() {
        return String::from("offline");
    }
    if let Some(st) = NET_STATE.lock().as_ref()
        && let Some(iface) = st.router.primary_interface()
        && iface.ip() != [0; 4]
    {
        return format_ip(iface.ip());
    }
    String::from("no-ip")
}

pub fn summary_line() -> String {
    if is_airgap() {
        return String::from("AIR-GAP MODE (NIC hardware disabled)");
    }
    if !is_ready() {
        return String::from("No supported Ethernet NIC");
    }
    if let Some(st) = NET_STATE.lock().as_ref()
        && let Some(iface) = st.router.primary_interface()
    {
        let drv = st
            .iface_by_id(iface.id)
            .map_or("NIC", |k| k.hw.driver_name());
        let extra = st
            .router
            .interfaces()
            .iter()
            .filter(|i| i.id != iface.id && i.is_routable())
            .count();
        if iface.is_routable() {
            let mut s = String::with_capacity(96);
            write_net_summary_routable_into(
                &NetRoutableSummary {
                    drv,
                    speed_mbps: iface.speed_mbps,
                    ip: iface.ip(),
                    api_port: API_PORT,
                    vnc_port: st.vnc_port(),
                    extra_ifaces: extra,
                },
                &mut s,
            );
            s
        } else {
            let mut s = String::with_capacity(drv.len() + 48);
            write_net_summary_unroutable_into(drv, iface.link_up, iface.mac, &mut s);
            s
        }
    } else {
        String::from("offline")
    }
}

/// Returns true when any HTTP or VNC TCP connection has queued/in-flight TX data so the
/// main loop avoids halting between ACKs and sustains full Gigabit transfer throughput.
pub fn has_pending_tx() -> bool {
    if !is_ready() {
        return false;
    }
    if let Some(st) = NET_STATE.lock().as_ref() {
        if st.pending_end.is_some() || st.pending_sleep.is_some() {
            return true;
        }
        return st.api_conns.iter().any(ApiConn::has_unsent_or_inflight);
    }
    false
}

/// Performs a single non-blocking poll of newly arrived NIC RX packets and pending TX,
/// returning `true` only if at least one packet was received or TX bytes were flushed.
pub fn poll_nonblocking_progress() -> bool {
    if !is_ready() {
        return false;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return false;
    };
    let mut progressed = false;
    let mut buf = [0u8; BUF_SIZE];
    while let Some((iface, n)) = st.deferred_host_rx.pop_into(&mut buf) {
        st.handle_background_frame(iface, &buf[..n]);
        progressed = true;
    }
    for _ in 0..128 {
        let Some((iface, n)) = st.recv_frame_any(&mut buf) else {
            break;
        };
        st.handle_background_frame(iface, &buf[..n]);
        progressed = true;
    }
    for i in 0..MAX_TCP_CONNS {
        let state = st.api_conns[i].state;
        if matches!(state, ApiConnState::Established | ApiConnState::Streaming)
            && st.api_conns[i].has_unsent_or_inflight()
        {
            let before = st.api_conns[i].tx_sent;
            st.pump_tx(i);
            if st.api_conns[i].tx_sent != before {
                progressed = true;
            }
        }
    }
    progressed
}

/// Arms wired NIC RX MSI interrupts right before Core 0 enters idle `HLT`/CC6 sleep using a
/// zero-race NAPI protocol. Returns `true` when it is safe to sleep, or `false` if an RX packet
/// is already pending (so the caller skips `HLT` and drains `net::poll()` immediately).
pub fn arm_rx_irq_for_idle() -> bool {
    if !NET_IRQ_CAPABLE.load(Ordering::Acquire) || !is_ready() {
        return true;
    }
    let Some(mut guard) = NET_STATE.try_lock() else {
        return false;
    };
    let Some(st) = guard.as_mut() else {
        return true;
    };
    if st.deferred_host_rx.count > 0 {
        return false;
    }
    let _ = crate::idt::take_net_rx_irq_pending();
    let mut armed_count = 0usize;
    let mut rx_pending = false;
    for ki in &mut st.ifaces {
        match ki.hw.arm_rx_irq_for_idle() {
            ArmOutcome::ArmedForIdle => armed_count += 1,
            ArmOutcome::RxAlreadyPending => {
                rx_pending = true;
                break;
            }
            ArmOutcome::NotCapable => {}
        }
    }
    if rx_pending || crate::idt::has_net_rx_irq_pending() {
        let irq_fired = crate::idt::take_net_rx_irq_pending();
        for ki in &mut st.ifaces {
            ki.hw.disarm_rx_irq_on_wake(irq_fired);
        }
        NET_IRQ_ARMED.store(false, Ordering::Release);
        return false;
    }
    NET_IRQ_ARMED.store(armed_count > 0, Ordering::Release);
    true
}

/// Masks wired NIC RX MSI interrupts immediately after Core 0 wakes from idle `HLT`/CC6 sleep
/// so active polling and burst traffic execute without interrupt storms. Returns `true` when a
/// wired NIC RX MSI interrupt woke Core 0.
pub fn on_idle_wake() -> bool {
    let was_armed = NET_IRQ_ARMED.swap(false, Ordering::AcqRel);
    let irq_fired = crate::idt::take_net_rx_irq_pending();
    if !was_armed && !irq_fired {
        return false;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return irq_fired;
    };
    let mut woke = false;
    for ki in &mut st.ifaces {
        woke |= ki.hw.disarm_rx_irq_on_wake(irq_fired);
    }
    woke
}

/// Polls the NIC RX ring for ARP, incoming ICMP ping, HTTP/KVM/OpenAI API, and VNC (:5900).
pub fn poll() {
    if NET_IRQ_ARMED.load(Ordering::Acquire) || crate::idt::has_net_rx_irq_pending() {
        let _ = on_idle_wake();
    }
    crate::wifi::poll_tick();
    if !is_ready() {
        return;
    }
    let forced;
    let sleep_due;
    {
        let mut guard = NET_STATE.lock();
        let Some(st) = guard.as_mut() else {
            return;
        };
        let now = cpu::now_nanos();
        st.poll_interfaces(now);
        st.send_beacons(now);
        let mut buf = [0u8; BUF_SIZE];
        while let Some((iface, n)) = st.deferred_host_rx.pop_into(&mut buf) {
            st.handle_background_frame(iface, &buf[..n]);
        }
        for _ in 0..256 {
            let Some((iface, n)) = st.recv_frame_any(&mut buf) else {
                break;
            };
            st.handle_background_frame(iface, &buf[..n]);
        }
        for i in 0..MAX_TCP_CONNS {
            let state = st.api_conns[i].state;
            if state == ApiConnState::Free {
                continue;
            }
            let idle = now.saturating_sub(st.api_conns[i].last_ns);
            let expired = match state {
                ApiConnState::SynRecvd | ApiConnState::FinWait => idle > 5_000_000_000,
                ApiConnState::Established => match st.api_conns[i].kind {
                    ConnKind::Http => idle > 20_000_000_000,
                    ConnKind::Vnc => idle > 600_000_000_000,
                    ConnKind::CranVr => idle > 60_000_000_000,
                },
                ApiConnState::WaitingLlm | ApiConnState::Streaming => false,
                ApiConnState::Free => false,
            };
            if expired {
                if st.api_conns[i].is_idle_keep_alive_http() {
                    let (t, s, a) = (
                        st.api_conns[i].tuple,
                        st.api_conns[i].our_una,
                        st.api_conns[i].peer_seq,
                    );
                    st.send_tcp_on(t, s, a, TCP_ACK | TCP_FIN, &[]);
                }
                st.reset_api_conn(i);
            } else if matches!(state, ApiConnState::Established | ApiConnState::Streaming) {
                st.pump_tx(i);
            }
        }
        forced = st.pending_end.take_if(|(at, _)| now >= *at);
        sleep_due = st.pending_sleep.take_if(|at| now >= *at);
    }
    if let Some((_, goal)) = forced {
        kprintln!(
            "[net] {} without the programs, for a remote caller",
            goal.verb()
        );
        crate::interactive::checkpoint();
        crate::storage_bridge::unmount_before_restart();
        cpu::finish(goal);
    }
    if sleep_due.is_some()
        && let Err(err) = crate::s3_sleep::enter_s3()
    {
        kprintln!("[net] scheduled S3 sleep refused: {}", err);
    }
}

/// Quiesces NIC RX/TX DMA rings and clears bus-mastering before ACPI S3 sleep while
/// preserving interface state, IPv4 leases, and router configuration for fast resume.
pub fn suspend_for_s3() {
    NET_READY.store(false, Ordering::Release);
    NET_IRQ_CAPABLE.store(false, Ordering::Release);
    NET_IRQ_ARMED.store(false, Ordering::Release);
    let _ = crate::idt::take_net_rx_irq_pending();
    if let Some(st) = NET_STATE.lock().as_mut() {
        for i in 0..MAX_TCP_CONNS {
            if st.api_conns[i].state != ApiConnState::Free {
                st.reset_api_conn(i);
            }
        }
        for ki in &mut st.ifaces {
            ki.hw.suspend_rx_irq();
            ki.hw.shutdown_dma();
        }
    }
}

/// Restores wired Ethernet NICs after ACPI S3 resume using existing DMA rings and leases.
pub fn resume_after_s3(pml4_phys: u64) -> usize {
    if is_airgap() {
        return 0;
    }
    let mut resumed = 0usize;
    let mut guard = NET_STATE.lock();
    if let Some(st) = guard.as_mut() {
        for ki in &mut st.ifaces {
            if ki.hw.resume_dma(pml4_phys) {
                resumed += 1;
            }
        }
        let now = cpu::now_nanos();
        st.poll_interfaces(now);
        let irq_capable = st
            .ifaces
            .iter()
            .any(|ki| ki.hw.irq_stats().mode == IrqMode::Msi);
        NET_IRQ_CAPABLE.store(irq_capable, Ordering::Release);
        NET_IRQ_ARMED.store(false, Ordering::Release);
        NET_READY.store(st.router.is_ready(), Ordering::Release);
    }
    resumed
}

/// Disables NIC RX/TX DMA rings, masks NIC interrupts, and clears PCI bus-mastering before reboot.
pub fn shutdown_for_reboot() {
    if !NET_READY.swap(false, Ordering::AcqRel) {
        return;
    }
    NET_IRQ_CAPABLE.store(false, Ordering::Release);
    NET_IRQ_ARMED.store(false, Ordering::Release);
    let deadline = cpu::now_nanos().saturating_add(20_000_000);
    let guard = loop {
        if let Some(g) = NET_STATE.try_lock() {
            break Some(g);
        }
        if cpu::now_nanos() >= deadline {
            break None;
        }
        core::hint::spin_loop();
    };
    if let Some(guard) = guard
        && let Some(st) = guard.as_ref()
    {
        for ki in &st.ifaces {
            ki.hw.shutdown_dma();
        }
    }
}

/// Allocates an ephemeral UDP/TCP port from the network stack's dynamic port counter.
pub fn alloc_ephemeral_port() -> Result<u16, &'static str> {
    if is_airgap() {
        return Err("airgap mode active");
    }
    let mut guard = NET_STATE.lock();
    let st = guard.as_mut().ok_or("network stack unavailable")?;
    let port = st.ephemeral_port;
    st.ephemeral_port = st.ephemeral_port.wrapping_add(1).max(49152);
    Ok(port)
}

/// Registers an independent UDP consumer on `port` across all active network interfaces.
pub fn subscribe_udp(port: u16, allow_broadcast: bool) -> Result<UdpSubId, &'static str> {
    if is_airgap() {
        return Err("airgap mode active");
    }
    let mut guard = NET_STATE.lock();
    let st = guard.as_mut().ok_or("network stack unavailable")?;
    let id = st.router.subscribe_udp(port, allow_broadcast)?;
    st.udp_queues.push((id, VecDeque::new()));
    Ok(id)
}

#[allow(dead_code)]
pub fn unsubscribe_udp(id: UdpSubId) -> bool {
    if is_airgap() {
        return false;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return false;
    };
    if let Some(pos) = st.udp_queues.iter().position(|(sid, _)| *sid == id) {
        st.udp_queues.swap_remove(pos);
    }
    st.router.unsubscribe_udp(id)
}

pub fn drain_udp(id: UdpSubId, out: &mut Vec<UdpDatagram>) {
    if !is_ready() {
        return;
    }
    if let Some(st) = NET_STATE.lock().as_mut()
        && let Some((_, queue)) = st.udp_queues.iter_mut().find(|(sid, _)| *sid == id)
    {
        out.extend(queue.drain(..));
    }
}

/// Transmits a batch of UDP datagrams on `pinned_iface` (failing closed if down) or via automatic
/// multi-interface egress selection, returning the number of datagrams accepted by hardware.
pub fn udp_send_batch(
    pinned_iface: Option<IfaceId>,
    dst_ip: [u8; 4],
    dst_mac: Option<[u8; 6]>,
    src_port: u16,
    dst_port: u16,
    payloads: &[Vec<u8>],
) -> usize {
    if payloads.is_empty() || !is_ready() {
        return 0;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return 0;
    };
    let Some(route) = st.router.select_egress(pinned_iface, dst_ip) else {
        return 0;
    };
    let Some(mac) = dst_mac.or(route.next_hop_mac) else {
        st.send_arp_on(route.iface, 1, [0; 6], route.next_hop, [0xFF; 6]);
        return 0;
    };
    let mut sent = 0usize;
    for payload in payloads {
        if st.send_udp_on(
            route.iface,
            mac,
            route.local_ip,
            dst_ip,
            src_port,
            dst_port,
            payload,
        ) {
            sent += 1;
        }
    }
    sent
}

pub fn drain_vr_events(out: &mut Vec<VrNetEvent>) {
    if !is_ready() {
        return;
    }
    if let Some(st) = NET_STATE.lock().as_mut() {
        out.extend(st.vr_events.drain(..));
    }
}

pub fn vr_tcp_send(conn_id: u32, data: &[u8]) -> bool {
    if data.is_empty() {
        return true;
    }
    if !is_ready() {
        return false;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return false;
    };
    let Some(idx) = st.api_conns.iter().position(|c| {
        c.kind == ConnKind::CranVr
            && c.state == ApiConnState::Established
            && c.vr_conn_id == conn_id
            && !c.close_after_tx
    }) else {
        return false;
    };
    let conn = &mut st.api_conns[idx];
    if !cranos_runtime::tcp::append_record(
        &mut conn.tx_buf,
        &mut conn.tx_acked,
        &mut conn.tx_sent,
        VR_TCP_MAX_TX_BUF,
        data,
    ) {
        return false;
    }
    st.pump_tx(idx);
    true
}

pub fn vr_tcp_close(conn_id: u32) {
    if !is_ready() {
        return;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return;
    };
    if let Some(idx) = st.api_conns.iter().position(|c| {
        c.kind == ConnKind::CranVr
            && c.state == ApiConnState::Established
            && c.vr_conn_id == conn_id
    }) {
        st.api_conns[idx].close_after_tx = true;
        st.pump_tx(idx);
    }
}

// Read by /vr/status while NET_STATE may already be held. Count local
// acceptance at the NIC, separately from receiver-reported packet loss.
static VR_UDP_ATTEMPTED: AtomicU64 = AtomicU64::new(0);
static VR_UDP_REJECTED: AtomicU64 = AtomicU64::new(0);

pub fn vr_udp_counts() -> (u64, u64) {
    (
        VR_UDP_ATTEMPTED.load(Ordering::Relaxed),
        VR_UDP_REJECTED.load(Ordering::Relaxed),
    )
}

pub fn vr_udp_send_batch(
    iface: IfaceId,
    dst_ip: [u8; 4],
    dst_mac: Option<[u8; 6]>,
    src_port: u16,
    dst_port: u16,
    payloads: &[Vec<u8>],
) {
    if payloads.is_empty() {
        return;
    }
    let count = payloads.len() as u64;
    VR_UDP_ATTEMPTED.fetch_add(count, Ordering::Relaxed);
    let sent = udp_send_batch(Some(iface), dst_ip, dst_mac, src_port, dst_port, payloads) as u64;
    let rejected = count.saturating_sub(sent);
    if rejected != 0 {
        VR_UDP_REJECTED.fetch_add(rejected, Ordering::Relaxed);
    }
}

pub fn take_pending_http_action() -> Option<PendingHttpAction> {
    if !is_ready() {
        return None;
    }
    NET_STATE.lock().as_mut().and_then(|st| {
        if st.pending_http_actions.is_empty() {
            None
        } else {
            Some(st.pending_http_actions.remove(0))
        }
    })
}

pub fn http_conn_token(conn_idx: usize) -> Option<u64> {
    if !is_ready() {
        return None;
    }
    let guard = NET_STATE.lock();
    let conn = guard.as_ref()?.api_conns.get(conn_idx)?;
    (conn.state == ApiConnState::WaitingLlm).then_some(conn.generation)
}

pub fn http_conn_waiting(conn_idx: usize, token: u64) -> bool {
    if !is_ready() {
        return false;
    }
    let guard = NET_STATE.lock();
    guard
        .as_ref()
        .and_then(|st| st.api_conns.get(conn_idx))
        .is_some_and(|c| c.state == ApiConnState::WaitingLlm && c.generation == token)
}

/// A client that waits for an answer. A later client on the same connection never gets it.
#[derive(Clone, Copy, Debug)]
pub struct HttpClient {
    pub conn_idx: usize,
    pub token: u64,
}

impl HttpClient {
    pub fn new(conn_idx: usize) -> Option<Self> {
        http_conn_token(conn_idx).map(|token| Self { conn_idx, token })
    }

    pub fn answer(self, body: &str) {
        self.answer_status("200 OK", body);
    }

    /// `status` is a line like `200 OK`. The body is JSON.
    pub fn answer_status(self, status: &str, body: &str) {
        finish_http_response_for(
            self.conn_idx,
            self.token,
            status,
            "application/json",
            body.as_bytes(),
        );
    }
}

pub fn finish_http_response_for(
    conn_idx: usize,
    token: u64,
    status: &str,
    content_type: &str,
    body: &[u8],
) {
    if !is_ready() {
        return;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return;
    };
    if conn_idx >= st.api_conns.len()
        || st.api_conns[conn_idx].state != ApiConnState::WaitingLlm
        || st.api_conns[conn_idx].generation != token
    {
        return;
    }
    st.send_api_http_bytes_extra(conn_idx, status, content_type, "", body);
}

pub fn finish_http_response(conn_idx: usize, status: &str, content_type: &str, body: &[u8]) {
    finish_http_response_extra(conn_idx, status, content_type, "", body);
}

/// Answers a request that works for this session also without the disk.
pub fn finish_http_change(conn_idx: usize, saved: &str, not_saved: String) {
    if let Some(conn) = NET_STATE
        .lock()
        .as_mut()
        .and_then(|net| net.api_conns.get_mut(conn_idx))
    {
        conn.without_disk = Some(not_saved);
    }
    finish_http_response(conn_idx, "200 OK", "application/json", saved.as_bytes());
}

pub fn finish_http_response_extra(
    conn_idx: usize,
    status: &str,
    content_type: &str,
    extra_hdrs: &str,
    body: &[u8],
) {
    if !is_ready() {
        return;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return;
    };
    if conn_idx >= st.api_conns.len() || st.api_conns[conn_idx].state != ApiConnState::WaitingLlm {
        return;
    }
    st.send_api_http_bytes_extra(conn_idx, status, content_type, extra_hdrs, body);
}

/// A connection owns its receipt so a recycled TCP slot never receives
/// an earlier client's response. The builder can outlive a disconnect.
pub fn await_build(idx: usize, receipt: crate::tools::BuildReceipt) {
    if let Some(conn) = NET_STATE
        .lock()
        .as_mut()
        .and_then(|st| st.api_conns.get_mut(idx))
        && conn.state == ApiConnState::WaitingLlm
    {
        conn.build = Some(receipt);
    }
}

pub fn take_completed_build() -> Option<(
    usize,
    crate::tools::PendingInvocation,
    crate::tools::ToolOutcome,
)> {
    let mut guard = NET_STATE.lock();
    let st = guard.as_mut()?;
    for (idx, conn) in st.api_conns.iter_mut().enumerate() {
        if conn.state == ApiConnState::WaitingLlm
            && conn
                .build
                .as_ref()
                .is_some_and(crate::tools::is_build_complete)
        {
            let receipt = conn.build.take()?;
            if let Some((inv, outcome)) = crate::tools::take_completed_build(receipt) {
                return Some((idx, inv, outcome));
            }
        }
    }
    None
}

pub fn take_pending_api_prompt() -> Option<(usize, crate::openai::OpenAiChatRequest)> {
    if !is_ready() {
        return None;
    }
    NET_STATE
        .lock()
        .as_mut()
        .and_then(|st| st.pending_api_prompt.take())
}

pub fn cancel_pending_api_prompt(reason: &str) -> bool {
    let Some((conn_idx, _)) = take_pending_api_prompt() else {
        return false;
    };
    let mut body = String::with_capacity(reason.len() + 18);
    write_json_error_into(&mut body, reason);
    finish_http_response(
        conn_idx,
        "503 Service Unavailable",
        "application/json",
        body.as_bytes(),
    );
    true
}

pub fn is_api_conn_alive(conn_idx: usize) -> bool {
    if !is_ready() {
        return false;
    }
    let guard = NET_STATE.lock();
    let Some(st) = guard.as_ref() else {
        return false;
    };
    conn_idx < st.api_conns.len()
        && matches!(
            st.api_conns[conn_idx].state,
            ApiConnState::WaitingLlm | ApiConnState::Streaming
        )
}

pub fn begin_api_sse(conn_idx: usize) -> bool {
    if !is_ready() {
        return false;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return false;
    };
    if conn_idx >= st.api_conns.len() || st.api_conns[conn_idx].state != ApiConnState::WaitingLlm {
        return false;
    }
    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nX-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n";
    let c = &mut st.api_conns[conn_idx];
    c.state = ApiConnState::Streaming;
    c.keep_alive = false;
    c.tx_buf.clear();
    c.tx_acked = 0;
    c.tx_sent = 0;
    c.tx_buf.extend_from_slice(hdr.as_bytes());
    c.close_after_tx = false;
    c.rx_buf.clear();
    st.api_requests_served += 1;
    st.pump_tx(conn_idx);
    true
}

pub fn push_api_sse_chunk(conn_idx: usize, data: &[u8]) -> bool {
    if data.is_empty() || !is_ready() {
        return is_api_conn_alive(conn_idx);
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return false;
    };
    if conn_idx >= st.api_conns.len() || st.api_conns[conn_idx].state != ApiConnState::Streaming {
        return false;
    }
    let c = &mut st.api_conns[conn_idx];
    if c.tx_acked >= 4096 && c.tx_acked == c.tx_buf.len() {
        c.tx_buf.clear();
        c.tx_acked = 0;
        c.tx_sent = 0;
    }
    append_chunked_frame(&mut c.tx_buf, data);
    st.pump_tx(conn_idx);
    true
}

pub fn finish_api_sse(conn_idx: usize) {
    if !is_ready() {
        return;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return;
    };
    if conn_idx >= st.api_conns.len() || st.api_conns[conn_idx].state != ApiConnState::Streaming {
        return;
    }
    let c = &mut st.api_conns[conn_idx];
    c.tx_buf.extend_from_slice(b"0\r\n\r\n");
    c.close_after_tx = true;
    st.pump_tx(conn_idx);
}

pub fn finish_api_json(conn_idx: usize, body: &str) {
    if !is_ready() {
        return;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return;
    };
    if conn_idx >= st.api_conns.len() || st.api_conns[conn_idx].state != ApiConnState::WaitingLlm {
        return;
    }
    st.send_api_http_response(conn_idx, "200 OK", "application/json", body);
}

#[derive(Clone, Debug)]
pub struct InterfaceUiSummary {
    pub name: String,
    pub driver: String,
    pub kind: &'static str,
    pub link_up: bool,
    pub speed_mbps: u32,
    pub ip: String,
    pub gw: String,
    pub mac: String,
}

/// Interface that carries the traffic of the desktop, as the menu bar shows it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DesktopLink {
    pub wireless: bool,
    pub up: bool,
    pub address: Option<[u8; 4]>,
}

/// Returns the primary interface, or `None` before the network starts and without an adapter.
pub fn desktop_link() -> Option<DesktopLink> {
    let guard = NET_STATE.lock();
    let iface = guard.as_ref()?.router.primary_interface()?;
    Some(DesktopLink {
        wireless: iface.kind == LinkKind::Wifi,
        up: iface.link_up,
        address: iface.is_routable().then(|| iface.ip()),
    })
}

static NET_IFACE_REV: AtomicU64 = AtomicU64::new(1);
static PRIMARY_IPV4_BITS: AtomicU32 = AtomicU32::new(0);

/// Returns the active primary IPv4 address without acquiring `NET_STATE`.
pub fn primary_ipv4() -> Option<[u8; 4]> {
    let bits = PRIMARY_IPV4_BITS.load(Ordering::Acquire);
    (bits != 0).then(|| bits.to_be_bytes())
}

/// Returns the NTP server advertised via DHCP Option 42 on the primary interface, if any.
pub fn dhcp_ntp_server() -> Option<[u8; 4]> {
    if is_airgap() || !is_ready() {
        return None;
    }
    let guard = NET_STATE.lock();
    let st = guard.as_ref()?;
    let primary_id = st.router.primary_interface()?.id;
    let ntp = st.iface_by_id(primary_id)?.dhcp_ntp;
    cranos_runtime::sntp::is_valid_unicast_ipv4(ntp).then_some(ntp)
}

pub fn interfaces_revision() -> u64 {
    NET_IFACE_REV.load(Ordering::Acquire)
}

pub fn interface_summaries() -> Vec<InterfaceUiSummary> {
    let guard = NET_STATE.lock();
    let Some(st) = guard.as_ref() else {
        return Vec::new();
    };
    let ifaces = st.router.interfaces();
    let mut out = Vec::with_capacity(ifaces.len());
    for iface in ifaces {
        let driver = st
            .iface_by_id(iface.id)
            .map_or("unknown", |ki| ki.hw.driver_name());
        let lease = iface.ipv4;
        out.push(InterfaceUiSummary {
            name: iface.name.clone(),
            driver: String::from(driver),
            kind: iface.kind.as_str(),
            link_up: iface.link_up,
            speed_mbps: iface.speed_mbps,
            ip: format_ip(lease.map_or([0; 4], |l| l.ip)),
            gw: format_ip(lease.map_or([0; 4], |l| l.gw)),
            mac: format_mac(iface.mac),
        });
    }
    out
}

/// Returns PCI `(bus, dev, func)` locations claimed by active kernel network interfaces.
/// Lock-free so it is safe to query from synchronous HTTP API handlers holding `NET_STATE`.
pub fn claimed_pci_bdfs() -> Vec<(u8, u8, u8)> {
    let mut out = Vec::with_capacity(CLAIMED_NIC_BDFS.len());
    for slot in &CLAIMED_NIC_BDFS {
        let raw = slot.load(Ordering::Acquire);
        if (raw & 0x8000_0000) != 0 {
            let loc = (
                ((raw >> 8) & 0xFF) as u8,
                ((raw >> 3) & 0x1F) as u8,
                (raw & 0x07) as u8,
            );
            if !out.contains(&loc) {
                out.push(loc);
            }
        }
    }
    out
}

pub fn info_report() -> String {
    if is_airgap() {
        return String::from(
            "AIR-GAP MODE active (\\EFI\\cranos\\airgap): network hardware disabled",
        );
    }
    if !is_ready() {
        return String::from("no bare-metal network interface initialized");
    }
    let guard = NET_STATE.lock();
    let Some(st) = guard.as_ref() else {
        return String::from("offline");
    };
    let primary_ip = st.router.primary_interface().map_or([0; 4], |i| i.ip());
    let mut out = String::with_capacity(256 + st.router.interfaces().len() * 256);
    for (n, iface) in st.router.interfaces().iter().enumerate() {
        if n > 0 {
            out.push('\n');
        }
        let Some(ki) = st.iface_by_id(iface.id) else {
            continue;
        };
        let pci = ki.hw.pci_loc();
        let (vendor, device) = ki.hw.pci_ids();
        let (tx, rx) = ki.hw.counters();
        let lease = iface.ipv4;
        write_nic_info_block_into(
            &mut out,
            &NicInfoBlock {
                name: &iface.name,
                driver: ki.hw.driver_name(),
                kind: iface.kind.as_str(),
                pci,
                vendor,
                device,
                mmio_base: ki.hw.mmio_base(),
                mac: iface.mac,
                link_up: iface.link_up,
                speed_mbps: iface.speed_mbps,
                full_duplex: iface.full_duplex,
                ip: lease.map_or([0; 4], |l| l.ip),
                mask: lease.map_or([0; 4], |l| l.mask),
                gw: lease.map_or([0; 4], |l| l.gw),
                dns: lease.map_or([0; 4], |l| l.dns),
                tx,
                rx,
                arp_cache_len: iface.neighbors.len(),
            },
        );
    }
    let mut ip_buf = [0u8; 15];
    let ip_n = format_ipv4_buf(primary_ip, &mut ip_buf);
    let ip_s = core::str::from_utf8(&ip_buf[..ip_n]).unwrap_or("0.0.0.0");
    let _ = write!(
        out,
        "\nAPI/KVM: http://{ip_s}:{API_PORT} (/kvm, /triage, /bundle.json, /tool, /script, /capture.pcap, /fs, /disk/raw, /esp/list, /boot/entries, /models; served={})\nVNC Server: vnc://{ip_s}:{} (RFB 3.8)",
        st.api_requests_served,
        st.vnc_port()
    );
    out
}

pub fn run_dhcp_refresh() -> Result<String, &'static str> {
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    {
        let mut guard = NET_STATE.lock();
        let Some(st) = guard.as_mut() else {
            return Err("NIC missing");
        };
        let now = cpu::now_nanos();
        let mut up_count = 0usize;
        let mut started = 0usize;
        let mut already = 0usize;
        for idx in 0..st.ifaces.len() {
            if !st.sync_interface_link(idx, now) {
                continue;
            }
            up_count += 1;
            if st.ifaces[idx].acquiring.is_some() {
                already += 1;
            } else {
                st.begin_address(idx, now, 1_000_000_000);
                started += 1;
            }
        }
        if up_count == 0 {
            return Err("no Ethernet link");
        }
        if started == 0 && already > 0 {
            return Ok(String::from("DHCP already in progress"));
        }
        Ok(String::from(
            "DHCP renewal started. Check network status for the address.",
        ))
    }
}

/// Resolves a hostname via raw UDP DNS A-record query to an active interface's DHCP DNS server.
pub fn dns_resolve(host: &str) -> Result<[u8; 4], &'static str> {
    block_on_net(dns_resolve_async(host))
}

/// Sends raw ICMP Echo Requests and measures exact hardware TSC round-trip latency in microseconds.
pub fn ping(target: &str, count: usize) -> Result<String, &'static str> {
    let dst_ip = dns_resolve(target)?;
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    let n_pings = count.clamp(1, 8);
    {
        let mut guard = NET_STATE.lock();
        let Some(st) = guard.as_mut() else {
            return Err("NIC missing");
        };
        let (route, dst_mac) = st
            .resolve_route_and_mac(None, dst_ip, 800)
            .ok_or("ARP resolution failed for target/gateway")?;
        let ident = 0x434Fu16; // "CO"
        let mut rtts_us = [0u64; 8];
        let mut rtt_count = 0usize;
        let mut buf = [0u8; BUF_SIZE];

        for seq in 1..=(n_pings as u16) {
            let mut icmp = [0u8; PING_ICMP_LEN];
            build_icmp_echo_request_into(ident, seq, &mut icmp);

            let t0 = cpu::now_nanos();
            st.send_ipv4_raw_on(
                route.iface,
                dst_mac,
                route.local_ip,
                dst_ip,
                IP_PROTO_ICMP,
                &icmp,
            );
            let deadline = t0 + 900_000_000;
            while cpu::now_nanos() < deadline {
                if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                    let f = &buf[..n];
                    if rx_iface == route.iface
                        && let Some(r) = parse_icmp_ipv4_frame(f)
                        && r.src_ip == dst_ip
                        && r.icmp_type == 0
                        && r.ident == ident
                        && r.seq == seq
                    {
                        if rtt_count < rtts_us.len() {
                            rtts_us[rtt_count] = cpu::now_nanos().saturating_sub(t0) / 1_000;
                            rtt_count += 1;
                        }
                        break;
                    }
                    st.handle_background_frame(rx_iface, f);
                }
                core::hint::spin_loop();
            }
            fb::pump_live_without_net();
        }

        let mut out = String::with_capacity(target.len() + 96);
        write_net_ping_summary_into(target, dst_ip, n_pings, &rtts_us[..rtt_count], &mut out);
        Ok(out)
    }
}

/// Sweeps the active `/24` LAN subnet with raw ARP Who-Has probes to discover live hardware hosts.
pub fn arp_scan_lan() -> Result<String, &'static str> {
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    {
        let mut guard = NET_STATE.lock();
        let Some(st) = guard.as_mut() else {
            return Err("NIC missing");
        };
        let Some((iface_id, local_ip, gw)) = st
            .router
            .primary_interface()
            .filter(|i| i.is_routable())
            .and_then(|i| Some((i.id, i.ipv4?.ip, i.ipv4?.gw)))
        else {
            return Err("no local IPv4 (run DHCP first)");
        };
        let base = [local_ip[0], local_ip[1], local_ip[2]];
        let mut buf = [0u8; BUF_SIZE];
        let mut found: Vec<([u8; 4], [u8; 6])> = Vec::with_capacity(8);

        // Send probes in 16-host bursts while harvesting replies between bursts
        for host in 1..=254u8 {
            let target = [base[0], base[1], base[2], host];
            if target == local_ip {
                continue;
            }
            st.send_arp_on(iface_id, 1, [0; 6], target, [0xFF; 6]);
            if (host & 0x0F) == 0 {
                let dl = cpu::now_nanos() + 25_000_000;
                while cpu::now_nanos() < dl {
                    if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                        st.handle_background_frame(rx_iface, &buf[..n]);
                    }
                    core::hint::spin_loop();
                }
                fb::pump_live_without_net();
            }
        }
        let tail_dl = cpu::now_nanos() + 250_000_000;
        while cpu::now_nanos() < tail_dl {
            if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                st.handle_background_frame(rx_iface, &buf[..n]);
            }
            core::hint::spin_loop();
        }

        if let Some(iface) = st.router.interface(iface_id) {
            for (ip, mac) in iface.neighbors.iter() {
                if ip[0] == base[0] && ip[1] == base[1] && ip[2] == base[2] {
                    found.push((ip, mac));
                }
            }
        }
        found.sort_by_key(|(ip, _)| ip[3]);
        let mut ip_buf = [0u8; 15];
        let ip_n = format_ipv4_buf(local_ip, &mut ip_buf);
        let ip_s = core::str::from_utf8(&ip_buf[..ip_n]).unwrap_or("0.0.0.0");
        let mut out = String::with_capacity(96 + found.len().min(40) * 48);
        let _ = writeln!(
            out,
            "ARP LAN scan {}.{}.{}.0/24 ({} live host(s) + self {}):",
            base[0],
            base[1],
            base[2],
            found.len(),
            ip_s
        );
        for (ip, mac) in found.iter().take(40) {
            write_arp_scan_line_into(&mut out, *ip, *mac, *ip == gw);
        }
        Ok(out)
    }
}

/// Performs a raw TCP SYN port scan against a host (sends SYN, classifies SYN-ACK=OPEN, RST=CLOSED).
pub fn tcp_port_scan(target: &str, ports: &[u16]) -> Result<String, &'static str> {
    let dst_ip = dns_resolve(target)?;
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    let default_ports: &[u16] = &[22, 53, 80, 443, 445, 3000, 3389, 5432, 8080, 8443, 9090];
    let list = if ports.is_empty() {
        default_ports
    } else {
        ports
    };
    {
        let mut guard = NET_STATE.lock();
        let Some(st) = guard.as_mut() else {
            return Err("NIC missing");
        };
        let (route, dst_mac) = st
            .resolve_route_and_mac(None, dst_ip, 800)
            .ok_or("ARP resolution failed")?;
        let mut open = [0u16; 24];
        let mut open_count = 0usize;
        let mut closed = 0usize;
        let mut filtered = 0usize;
        let mut buf = [0u8; BUF_SIZE];

        for &port in list.iter().take(24) {
            let sport = st.ephemeral_port;
            st.ephemeral_port = st.ephemeral_port.wrapping_add(1).max(49152);
            let seq = 0x2200_0000u32.wrapping_add(port as u32);
            let tuple = TcpTuple {
                iface: route.iface,
                local_ip: route.local_ip,
                local_port: sport,
                peer_mac: dst_mac,
                peer_ip: dst_ip,
                peer_port: port,
            };
            st.send_tcp_on(tuple, seq, 0, TCP_SYN, &[]);

            let deadline = cpu::now_nanos() + 180_000_000;
            let mut state = 0u8; // 1=open, 2=closed
            while cpu::now_nanos() < deadline {
                if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                    let f = &buf[..n];
                    if rx_iface == route.iface
                        && let Some(seg) = parse_tcp_ipv4_frame(f)
                        && seg.src_ip == dst_ip
                        && seg.src_port == port
                        && seg.dst_port == sport
                    {
                        if (seg.flags & (TCP_SYN | TCP_ACK)) == (TCP_SYN | TCP_ACK) {
                            state = 1;
                            st.send_tcp_on(tuple, seq.wrapping_add(1), 0, TCP_RST, &[]);
                        } else if (seg.flags & TCP_RST) != 0 {
                            state = 2;
                        }
                        break;
                    }
                    st.handle_background_frame(rx_iface, f);
                }
                core::hint::spin_loop();
            }
            match state {
                1 => {
                    if open_count < open.len() {
                        open[open_count] = port;
                        open_count += 1;
                    }
                }
                2 => closed += 1,
                _ => filtered += 1,
            }
            fb::pump_live_without_net();
        }
        let mut out = String::with_capacity(target.len() + 72 + open_count * 7);
        write_net_tcp_scan_summary_into(
            target,
            dst_ip,
            &open[..open_count],
            closed,
            filtered,
            &mut out,
        );
        Ok(out)
    }
}

/// Captures raw wire frames off all active interfaces for `duration_ms` (promiscuous capture) and decodes them.
pub fn sniff_wire(duration_ms: u64) -> Result<String, &'static str> {
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    let ms = duration_ms.clamp(100, 3000);
    {
        let mut guard = NET_STATE.lock();
        let Some(st) = guard.as_mut() else {
            return Err("NIC missing");
        };
        for ki in &st.ifaces {
            ki.hw.set_promisc(true);
        }
        let mut lines_buf = String::with_capacity(1536);
        let mut line_count = 0usize;
        let mut total = 0usize;
        let mut buf = [0u8; BUF_SIZE];
        let deadline = cpu::now_nanos() + ms * 1_000_000;
        while cpu::now_nanos() < deadline {
            if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                total += 1;
                let f = &buf[..n];
                if line_count < 24 && f.len() >= 14 {
                    lines_buf.push_str("  ");
                    write_sniff_frame_desc_into(&mut lines_buf, f);
                    lines_buf.push('\n');
                    line_count += 1;
                }
                st.handle_background_frame(rx_iface, f);
            }
            fb::pump_live_without_net();
            core::hint::spin_loop();
        }
        for ki in &st.ifaces {
            ki.hw.set_promisc(false);
        }
        let mut out = String::with_capacity(48 + lines_buf.len());
        let _ = writeln!(out, "Raw wire capture ({ms}ms): {total} frames");
        out.push_str(&lines_buf);
        Ok(out)
    }
}

/// Performs a bare-metal TCP + HTTP/1.1 GET request (e.g. `http://192.168.50.1/` or `host:port/path`).
pub fn http_get(url_or_host: &str) -> Result<String, &'static str> {
    let target = parse_http_get_url(url_or_host);
    let host = target.host;
    let port = target.port;
    let path = target.path;
    let dst_ip = dns_resolve(host)?;
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    {
        let mut guard = NET_STATE.lock();
        let Some(st) = guard.as_mut() else {
            return Err("NIC missing");
        };
        let (route, dst_mac) = st
            .resolve_route_and_mac(None, dst_ip, 800)
            .ok_or("ARP resolve failed")?;
        let sport = st.ephemeral_port;
        st.ephemeral_port = st.ephemeral_port.wrapping_add(1).max(49152);
        let mut our_seq = 0x3300_0000u32.wrapping_add((cpu::now_nanos() as u32) & 0xFFFF);
        let tuple = TcpTuple {
            iface: route.iface,
            local_ip: route.local_ip,
            local_port: sport,
            peer_mac: dst_mac,
            peer_ip: dst_ip,
            peer_port: port,
        };

        // 1. TCP SYN -> SYN-ACK
        st.send_tcp_on(tuple, our_seq, 0, TCP_SYN, &[]);
        let mut peer_seq = 0u32;
        let mut connected = false;
        let mut buf = [0u8; BUF_SIZE];
        let dl1 = cpu::now_nanos() + 1_500_000_000;
        while cpu::now_nanos() < dl1 {
            if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                let f = &buf[..n];
                if rx_iface == route.iface
                    && let Some(seg) = parse_tcp_ipv4_frame(f)
                    && seg.src_ip == dst_ip
                    && seg.src_port == port
                    && seg.dst_port == sport
                {
                    if (seg.flags & (TCP_SYN | TCP_ACK)) == (TCP_SYN | TCP_ACK) {
                        peer_seq = seg.seq.wrapping_add(1);
                        our_seq = our_seq.wrapping_add(1);
                        connected = true;
                        break;
                    } else if (seg.flags & TCP_RST) != 0 {
                        return Err("TCP connection refused (RST)");
                    }
                }
                st.handle_background_frame(rx_iface, f);
            }
            core::hint::spin_loop();
        }
        if !connected {
            return Err("TCP connect timed out");
        }

        // 2. ACK + HTTP/1.1 GET
        let mut req_buf = [0u8; 1024];
        let req_len = if let Some(len) = build_http_get_request_into(path, host, &mut req_buf) {
            st.send_tcp_on(tuple, our_seq, peer_seq, TCP_ACK | TCP_PSH, &req_buf[..len]);
            len
        } else {
            let mut req = String::with_capacity(path.len() + host.len() + 72);
            write_net_http_get_fallback_into(path, host, &mut req);
            st.send_tcp_on(tuple, our_seq, peer_seq, TCP_ACK | TCP_PSH, req.as_bytes());
            req.len()
        };
        our_seq = our_seq.wrapping_add(req_len as u32);

        // 3. Receive response chunks up to 2.5 KiB
        let mut resp = Vec::with_capacity(2600);
        let dl2 = cpu::now_nanos() + 2_000_000_000;
        while cpu::now_nanos() < dl2 && resp.len() < 2600 {
            if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                let f = &buf[..n];
                if rx_iface == route.iface
                    && let Some(seg) = parse_tcp_ipv4_frame(f)
                    && seg.src_ip == dst_ip
                    && seg.src_port == port
                    && seg.dst_port == sport
                {
                    if !seg.payload.is_empty() && seg.seq == peer_seq {
                        let take = seg.payload.len().min(2600 - resp.len());
                        resp.extend_from_slice(&seg.payload[..take]);
                        peer_seq = peer_seq.wrapping_add(seg.payload.len() as u32);
                        st.send_tcp_on(tuple, our_seq, peer_seq, TCP_ACK, &[]);
                    }
                    if (seg.flags & (TCP_FIN | TCP_RST)) != 0 {
                        st.send_tcp_on(
                            tuple,
                            our_seq,
                            peer_seq.wrapping_add(1),
                            TCP_ACK | TCP_FIN,
                            &[],
                        );
                        break;
                    }
                }
                st.handle_background_frame(rx_iface, f);
            }
            fb::pump_live_without_net();
            core::hint::spin_loop();
        }
        let text = String::from_utf8_lossy(&resp).into_owned();
        if text.is_empty() {
            Err("HTTP response empty or timed out")
        } else {
            Ok(text)
        }
    }
}

/// Blocking bare-metal outbound TCP stream pinned to its egress interface, with ACK/retransmit and out-of-order reassembly.
pub struct NetTcpStream {
    tuple: TcpTuple,
    our_seq: u32,
    peer_seq: u32,
    peer_mss: usize,
    rx_buf: Vec<u8>,
    rx_pos: usize,
    ooo: Vec<(u32, Vec<u8>)>,
    fin_seq: Option<u32>,
    peer_closed: bool,
    closed: bool,
}

impl NetTcpStream {
    pub fn connect(dst_ip: [u8; 4], dport: u16, timeout_ms: u64) -> Result<Self, String> {
        if !is_ready() {
            return Err(String::from("no Ethernet NIC ready"));
        }
        {
            let mut guard = NET_STATE.lock();
            let st = guard.as_mut().ok_or_else(|| String::from("NIC missing"))?;
            let (route, dst_mac) =
                st.resolve_route_and_mac(None, dst_ip, 1200)
                    .ok_or_else(|| {
                        let mut msg = String::with_capacity(40);
                        write_net_arp_resolve_err_into(dst_ip, &mut msg);
                        msg
                    })?;
            let sport = st.ephemeral_port;
            st.ephemeral_port = st.ephemeral_port.wrapping_add(1).max(49152);
            let isn = 0x3900_0000u32.wrapping_add((cpu::now_nanos() as u32) & 0x00FF_FFFF);
            let syn_opts = [2u8, 4, 0x05, 0xB4]; // MSS = 1460
            let tuple = TcpTuple {
                iface: route.iface,
                local_ip: route.local_ip,
                local_port: sport,
                peer_mac: dst_mac,
                peer_ip: dst_ip,
                peer_port: dport,
            };
            st.send_tcp_opts_on(tuple, isn, 0, TCP_SYN, &syn_opts, &[]);

            let t0 = cpu::now_nanos();
            let dl = t0 + timeout_ms.clamp(500, 15_000) * 1_000_000;
            let mut next_retry = t0 + 600_000_000;
            let mut buf = [0u8; BUF_SIZE];
            while cpu::now_nanos() < dl {
                let now = cpu::now_nanos();
                if now >= next_retry {
                    st.send_tcp_opts_on(tuple, isn, 0, TCP_SYN, &syn_opts, &[]);
                    next_retry = now + 800_000_000;
                }
                if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                    let f = &buf[..n];
                    if rx_iface == tuple.iface
                        && let Some(seg) = parse_tcp_ipv4_frame(f)
                        && seg.src_ip == dst_ip
                        && seg.src_port == dport
                        && seg.dst_port == sport
                    {
                        if (seg.flags & (TCP_SYN | TCP_ACK)) == (TCP_SYN | TCP_ACK) {
                            let pseq = seg.seq.wrapping_add(1);
                            let our_seq = isn.wrapping_add(1);
                            let peer_mss = parse_tcp_mss_option(seg.options, TCP_MSS);
                            st.send_tcp_on(tuple, our_seq, pseq, TCP_ACK, &[]);
                            return Ok(Self {
                                tuple,
                                our_seq,
                                peer_seq: pseq,
                                peer_mss,
                                rx_buf: Vec::new(),
                                rx_pos: 0,
                                ooo: Vec::new(),
                                fin_seq: None,
                                peer_closed: false,
                                closed: false,
                            });
                        } else if (seg.flags & TCP_RST) != 0 {
                            let mut msg = String::with_capacity(48);
                            write_net_tcp_refused_err_into(dst_ip, dport, &mut msg);
                            return Err(msg);
                        }
                    }
                    st.handle_background_frame(rx_iface, f);
                }
                core::hint::spin_loop();
            }
            let mut msg = String::with_capacity(48);
            write_net_tcp_timeout_err_into(dst_ip, dport, &mut msg);
            Err(msg)
        }
    }

    fn ingest_tcp(&mut self, st: &mut NetStack, tcp: &[u8]) -> Option<u32> {
        let fl = tcp[13];
        if (fl & TCP_RST) != 0 {
            self.peer_closed = true;
            return None;
        }
        let ack = if (fl & TCP_ACK) != 0 {
            Some(u32::from_be_bytes([tcp[8], tcp[9], tcp[10], tcp[11]]))
        } else {
            None
        };
        let doff = ((tcp[12] >> 4) as usize) * 4;
        if doff < 20 || doff > tcp.len() {
            return ack;
        }
        let data = &tcp[doff..];
        let rseq = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]);
        if (fl & TCP_FIN) != 0 {
            self.fin_seq = Some(rseq.wrapping_add(data.len() as u32));
        }

        let mut need_ack = false;
        if !data.is_empty() {
            let diff = rseq.wrapping_sub(self.peer_seq) as i32;
            if diff == 0 {
                self.rx_buf.extend_from_slice(data);
                self.peer_seq = self.peer_seq.wrapping_add(data.len() as u32);
                self.drain_ooo();
                need_ack = true;
            } else if diff < 0 {
                let overlap = (-diff) as usize;
                if overlap < data.len() {
                    let tail = &data[overlap..];
                    self.rx_buf.extend_from_slice(tail);
                    self.peer_seq = self.peer_seq.wrapping_add(tail.len() as u32);
                    self.drain_ooo();
                }
                need_ack = true;
            } else if (diff as usize) < 131_072 && self.ooo.len() < 32 {
                if !self.ooo.iter().any(|(s, _)| *s == rseq) {
                    self.ooo.push((rseq, data.to_vec()));
                }
                need_ack = true;
            }
        }
        if let Some(fseq) = self.fin_seq
            && self.peer_seq == fseq
            && !self.peer_closed
        {
            self.peer_seq = self.peer_seq.wrapping_add(1);
            self.peer_closed = true;
            need_ack = true;
        }
        if need_ack {
            st.send_tcp_on(self.tuple, self.our_seq, self.peer_seq, TCP_ACK, &[]);
        }
        ack
    }

    fn drain_ooo(&mut self) {
        loop {
            let mut progressed = false;
            let mut i = 0usize;
            while i < self.ooo.len() {
                let diff = self.ooo[i].0.wrapping_sub(self.peer_seq) as i32;
                if diff <= 0 {
                    let (_, seg) = self.ooo.swap_remove(i);
                    let overlap = (-diff) as usize;
                    if overlap < seg.len() {
                        let tail = &seg[overlap..];
                        self.rx_buf.extend_from_slice(tail);
                        self.peer_seq = self.peer_seq.wrapping_add(tail.len() as u32);
                        progressed = true;
                    }
                } else {
                    i += 1;
                }
            }
            if !progressed {
                break;
            }
        }
    }

    pub fn write_all(&mut self, data: &[u8]) -> Result<(), String> {
        if self.closed || self.peer_closed {
            return Err(String::from("TCP stream closed"));
        }
        {
            let mut guard = NET_STATE.lock();
            let st = guard.as_mut().ok_or_else(|| String::from("NIC missing"))?;
            if !st
                .router
                .interface(self.tuple.iface)
                .is_some_and(|i| i.is_routable())
            {
                return Err(String::from("network interface link down"));
            }
            let mut off = 0usize;
            let mut buf = [0u8; BUF_SIZE];
            while off < data.len() {
                let take = (data.len() - off).min(self.peer_mss);
                let chunk = &data[off..off + take];
                let seg_seq = self.our_seq;
                let seg_end = seg_seq.wrapping_add(take as u32);
                let flags = if off + take >= data.len() {
                    TCP_ACK | TCP_PSH
                } else {
                    TCP_ACK
                };
                self.our_seq = seg_end;
                let mut acked = false;
                for _attempt in 0..8 {
                    st.send_tcp_on(self.tuple, seg_seq, self.peer_seq, flags, chunk);
                    let rto = cpu::now_nanos() + 350_000_000;
                    while cpu::now_nanos() < rto {
                        if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                            let f = &buf[..n];
                            if rx_iface == self.tuple.iface
                                && f.len() >= 54
                                && u16::from_be_bytes([f[12], f[13]]) == ETH_TYPE_IPV4
                            {
                                let ip = &f[14..];
                                let ihl = ((ip[0] & 0x0F) as usize) * 4;
                                let tlen =
                                    (u16::from_be_bytes([ip[2], ip[3]]) as usize).min(ip.len());
                                if ip[9] == IP_PROTO_TCP
                                    && ip[12..16] == self.tuple.peer_ip
                                    && tlen >= ihl + 20
                                {
                                    let tcp = &ip[ihl..tlen];
                                    if u16::from_be_bytes([tcp[0], tcp[1]]) == self.tuple.peer_port
                                        && u16::from_be_bytes([tcp[2], tcp[3]])
                                            == self.tuple.local_port
                                    {
                                        if let Some(ack) = self.ingest_tcp(st, tcp)
                                            && ack.wrapping_sub(seg_end) < 0x8000_0000
                                        {
                                            acked = true;
                                            break;
                                        }
                                        if self.peer_closed {
                                            return Err(String::from(
                                                "TCP peer reset during write",
                                            ));
                                        }
                                        continue;
                                    }
                                }
                            }
                            st.handle_background_frame(rx_iface, f);
                        }
                        core::hint::spin_loop();
                    }
                    if acked {
                        break;
                    }
                }
                if !acked {
                    return Err(String::from("TCP write ACK timed out"));
                }
                off += take;
            }
            Ok(())
        }
    }

    pub fn read(&mut self, out: &mut [u8], timeout_ms: u64) -> Result<usize, String> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.rx_pos < self.rx_buf.len() {
            let take = (self.rx_buf.len() - self.rx_pos).min(out.len());
            out[..take].copy_from_slice(&self.rx_buf[self.rx_pos..self.rx_pos + take]);
            self.rx_pos += take;
            if self.rx_pos == self.rx_buf.len() {
                self.rx_buf.clear();
                self.rx_pos = 0;
            }
            return Ok(take);
        }
        if self.peer_closed || self.closed {
            return Ok(0);
        }
        {
            let mut guard = NET_STATE.lock();
            let st = guard.as_mut().ok_or_else(|| String::from("NIC missing"))?;
            if !st
                .router
                .interface(self.tuple.iface)
                .is_some_and(|i| i.is_routable())
            {
                return Err(String::from("network interface link down"));
            }
            let dl = cpu::now_nanos() + timeout_ms.clamp(200, 15_000) * 1_000_000;
            let mut buf = [0u8; BUF_SIZE];
            while cpu::now_nanos() < dl {
                if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                    let f = &buf[..n];
                    if rx_iface == self.tuple.iface
                        && f.len() >= 54
                        && u16::from_be_bytes([f[12], f[13]]) == ETH_TYPE_IPV4
                    {
                        let ip = &f[14..];
                        let ihl = ((ip[0] & 0x0F) as usize) * 4;
                        let tlen = (u16::from_be_bytes([ip[2], ip[3]]) as usize).min(ip.len());
                        if ip[9] == IP_PROTO_TCP
                            && ip[12..16] == self.tuple.peer_ip
                            && tlen >= ihl + 20
                        {
                            let tcp = &ip[ihl..tlen];
                            if u16::from_be_bytes([tcp[0], tcp[1]]) == self.tuple.peer_port
                                && u16::from_be_bytes([tcp[2], tcp[3]]) == self.tuple.local_port
                            {
                                self.ingest_tcp(st, tcp);
                                if self.rx_pos < self.rx_buf.len() {
                                    let take = (self.rx_buf.len() - self.rx_pos).min(out.len());
                                    out[..take].copy_from_slice(
                                        &self.rx_buf[self.rx_pos..self.rx_pos + take],
                                    );
                                    self.rx_pos += take;
                                    if self.rx_pos == self.rx_buf.len() {
                                        self.rx_buf.clear();
                                        self.rx_pos = 0;
                                    }
                                    return Ok(take);
                                }
                                if self.peer_closed {
                                    return Ok(0);
                                }
                                continue;
                            }
                        }
                    }
                    st.handle_background_frame(rx_iface, f);
                }
                fb::pump_live_without_net();
                core::hint::spin_loop();
            }
            Err(String::from("TCP read timed out"))
        }
    }

    pub fn close(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        if let Some(st) = NET_STATE.lock().as_mut() {
            st.send_tcp_on(
                self.tuple,
                self.our_seq,
                self.peer_seq,
                TCP_ACK | TCP_FIN,
                &[],
            );
            self.our_seq = self.our_seq.wrapping_add(1);
        }
    }
}

impl Drop for NetTcpStream {
    fn drop(&mut self) {
        self.close();
    }
}

/// Sends a Wake-on-LAN magic packet (102 bytes: 6x 0xFF + 16x target MAC) via both
/// raw Layer-2 EtherType `0x0842` broadcast and UDP `255.255.255.255:9` across active links.
pub fn send_wol(mac_str: &str) -> Result<String, &'static str> {
    let target_mac =
        parse_mac(mac_str).ok_or("invalid MAC address (expected aa:bb:cc:dd:ee:ff)")?;
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    let mut magic = [0u8; WOL_MAGIC_LEN];
    let magic_len = build_wol_magic_into(target_mac, &mut magic);
    {
        let mut guard = NET_STATE.lock();
        let Some(st) = guard.as_mut() else {
            return Err("NIC missing");
        };
        let mut l2_ok = false;
        let mut udp_ok = false;
        let mut targets = [(IfaceId(0), [0u8; 4]); 16];
        let mut target_count = 0usize;
        for i in st.router.interfaces() {
            if i.link_up && target_count < targets.len() {
                targets[target_count] = (i.id, i.ip());
                target_count += 1;
            }
        }
        for &(iface, ip) in &targets[..target_count] {
            if st.send_eth_on(iface, [0xFF; 6], ETH_TYPE_WOL, &magic[..magic_len]) {
                l2_ok = true;
            }
            if ip != [0; 4]
                && st.send_udp_on(iface, [0xFF; 6], ip, [255; 4], 9, 9, &magic[..magic_len])
            {
                udp_ok = true;
            }
        }
        let mut out = String::with_capacity(80);
        write_wol_status_into(&mut out, target_mac, l2_ok, udp_ok);
        Ok(out)
    }
}

/// Audits the LAN for active and rogue DHCP servers using both RFC 2131 `DHCPINFORM`
/// (instant zero-lease response from configured servers) and passive `DHCPDISCOVER`
/// (catches rogue servers that ignore `DHCPINFORM`). Never sends `DHCPREQUEST`.
pub fn detect_dhcp_servers(duration_ms: u64) -> Result<String, &'static str> {
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    let ms = duration_ms.clamp(600, 4000);
    {
        let mut guard = NET_STATE.lock();
        let Some(st) = guard.as_mut() else {
            return Err("NIC missing");
        };
        let Some((iface_id, local_ip, local_mac)) =
            st.router.primary_interface().map(|i| (i.id, i.ip(), i.mac))
        else {
            return Err("NIC missing");
        };
        let now_lo = cpu::now_nanos() as u32;
        let xid_inform = 0x494E_464Fu32 ^ now_lo;
        let xid_disc = 0x524F_4755u32 ^ now_lo.rotate_left(7);

        let mut inform = [0u8; 300];
        inform[0] = 1; // BOOTREQUEST
        inform[1] = 1; // Ethernet
        inform[2] = 6;
        inform[4..8].copy_from_slice(&xid_inform.to_be_bytes());
        inform[10..12].copy_from_slice(&0x8000u16.to_be_bytes()); // broadcast reply
        inform[12..16].copy_from_slice(&local_ip); // ciaddr = our current IP
        inform[28..34].copy_from_slice(&local_mac);
        inform[236..240].copy_from_slice(&[99, 130, 83, 99]);
        inform[240] = 53;
        inform[241] = 1;
        inform[242] = 8; // DHCPINFORM
        inform[243] = 55;
        inform[244] = 3;
        inform[245] = 1;
        inform[246] = 3;
        inform[247] = 6;
        inform[248] = 255;

        let probe_mac = [0x02, 0x43, 0x52, 0x41, 0x4E, (now_lo & 0xFF) as u8];
        let mut disc = [0u8; 300];
        disc[0] = 1;
        disc[1] = 1;
        disc[2] = 6;
        disc[4..8].copy_from_slice(&xid_disc.to_be_bytes());
        disc[10..12].copy_from_slice(&0x8000u16.to_be_bytes());
        disc[28..34].copy_from_slice(&probe_mac);
        disc[236..240].copy_from_slice(&[99, 130, 83, 99]);
        disc[240] = 53;
        disc[241] = 1;
        disc[242] = 1; // DHCPDISCOVER
        disc[243] = 55;
        disc[244] = 3;
        disc[245] = 1;
        disc[246] = 3;
        disc[247] = 6;
        disc[248] = 255;

        if let Some(ki) = st.iface_by_id(iface_id) {
            ki.hw.set_promisc(true);
        }
        if local_ip != [0; 4] {
            st.send_udp_on(iface_id, [0xFF; 6], local_ip, [255; 4], 68, 67, &inform);
        }
        st.send_udp_on(iface_id, [0xFF; 6], [0; 4], [255; 4], 68, 67, &disc);

        type DhcpProbeServer = ([u8; 4], [u8; 6], [u8; 4], [u8; 4], [u8; 4], &'static str);
        let mut servers: Vec<DhcpProbeServer> = Vec::with_capacity(4);
        let mut buf = [0u8; BUF_SIZE];
        let start_ns = cpu::now_nanos();
        let deadline = start_ns + ms * 1_000_000;
        let retry_at = start_ns + (ms / 2).min(500) * 1_000_000;
        let mut retried = false;
        while cpu::now_nanos() < deadline {
            if !retried && cpu::now_nanos() >= retry_at {
                retried = true;
                if local_ip != [0; 4] {
                    st.send_udp_on(iface_id, [0xFF; 6], local_ip, [255; 4], 68, 67, &inform);
                }
                st.send_udp_on(iface_id, [0xFF; 6], [0; 4], [255; 4], 68, 67, &disc);
            }
            if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                let f = &buf[..n];
                let hit = if rx_iface == iface_id {
                    parse_dhcp_reply(f, xid_inform, None)
                        .filter(|r| r.msg_type == 5)
                        .map(|r| (r, "ACK/INFORM"))
                        .or_else(|| {
                            parse_dhcp_reply(f, xid_disc, None)
                                .filter(|r| r.msg_type == 2)
                                .map(|r| (r, "OFFER"))
                        })
                } else {
                    None
                };
                if let Some((r, kind)) = hit {
                    let mut smac = [0u8; 6];
                    smac.copy_from_slice(&f[6..12]);
                    if !servers.iter().any(|s| s.0 == r.server_ip && s.1 == smac) {
                        servers.push((r.server_ip, smac, r.yiaddr, r.router, r.dns, kind));
                    }
                } else {
                    st.handle_background_frame(rx_iface, f);
                }
            }
            fb::pump_live_without_net();
            core::hint::spin_loop();
        }
        if let Some(ki) = st.iface_by_id(iface_id) {
            ki.hw.set_promisc(false);
        }
        let status = match servers.len() {
            0 => "NO DHCP SERVERS RESPONDED",
            1 => "OK (1 DHCP server)",
            _ => "ALERT: MULTIPLE / ROGUE DHCP SERVERS DETECTED!",
        };
        let mut out = String::with_capacity(64 + servers.len() * 112);
        let _ = writeln!(out, "DHCP Audit ({ms}ms): {status}");
        for (i, (si, smac, yi, ro, dn, kind)) in servers.iter().enumerate() {
            write_dhcp_audit_line_into(&mut out, i, kind, *si, *smac, *yi, *ro, *dn);
        }
        Ok(out)
    }
}

/// Captures raw Ethernet frames off active interfaces in promiscuous mode and emits a standard
/// Wireshark-compatible little-endian libpcap binary (`magic = 0xa1b2c3d4`, `LINKTYPE_ETHERNET = 1`).
pub fn capture_pcap(duration_ms: u64) -> Result<(Vec<u8>, usize), &'static str> {
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    let ms = duration_ms.clamp(100, 5000);
    const MAX_PCAP_BYTES: usize = 512 * 1024;
    {
        let mut guard = NET_STATE.lock();
        let Some(st) = guard.as_mut() else {
            return Err("NIC missing");
        };
        for ki in &st.ifaces {
            ki.hw.set_promisc(true);
        }
        let mut pcap = Vec::with_capacity(65536);
        // 24-byte libpcap global header (little-endian)
        pcap.extend_from_slice(&0xA1B2_C3D4u32.to_le_bytes());
        pcap.extend_from_slice(&2u16.to_le_bytes()); // major
        pcap.extend_from_slice(&4u16.to_le_bytes()); // minor
        pcap.extend_from_slice(&0i32.to_le_bytes()); // thiszone
        pcap.extend_from_slice(&0u32.to_le_bytes()); // sigfigs
        pcap.extend_from_slice(&(BUF_SIZE as u32).to_le_bytes()); // snaplen
        pcap.extend_from_slice(&1u32.to_le_bytes()); // LINKTYPE_ETHERNET

        let mut count = 0usize;
        let mut buf = [0u8; BUF_SIZE];
        let start_ns = cpu::now_nanos();
        let deadline = start_ns + ms * 1_000_000;
        while cpu::now_nanos() < deadline && pcap.len() + 16 + 64 < MAX_PCAP_BYTES {
            if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                let f = &buf[..n];
                let rel_us = cpu::now_nanos().saturating_sub(start_ns) / 1_000;
                let ts_sec = (rel_us / 1_000_000) as u32;
                let ts_usec = (rel_us % 1_000_000) as u32;
                let cap_len = n.min(MAX_PCAP_BYTES.saturating_sub(pcap.len() + 16));
                if cap_len >= 14 {
                    pcap.extend_from_slice(&ts_sec.to_le_bytes());
                    pcap.extend_from_slice(&ts_usec.to_le_bytes());
                    pcap.extend_from_slice(&(cap_len as u32).to_le_bytes());
                    pcap.extend_from_slice(&(n as u32).to_le_bytes());
                    pcap.extend_from_slice(&f[..cap_len]);
                    count += 1;
                }
                st.handle_background_frame(rx_iface, f);
            }
            fb::pump_live_without_net();
            core::hint::spin_loop();
        }
        for ki in &st.ifaces {
            ki.hw.set_promisc(false);
        }
        Ok((pcap, count))
    }
}
