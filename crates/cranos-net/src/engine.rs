//! Hardware-agnostic multi-interface L2/L3/L4 protocol engine driving any [`NetDevice`].

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use cranos_runtime::http_wire::{
    ApiNetIrqSummary, InterfaceJsonRow, MAX_ETH_FRAME, MAX_ICMP_PAYLOAD, UdpFrameSpec,
    build_icmp_echo_reply_into, build_udp_ipv4_eth_frame_into, format_ipv4_buf,
    write_interface_json,
};
use cranos_runtime::kernel_net_process_hotpath::{
    ARP_ETH_FRAME_LEN, ArpFrameSpec, ETH_TYPE_WOL, Ipv4RawFrameSpec, NicInfoBlock, TcpEthFrameSpec,
    WOL_MAGIC_LEN, build_arp_eth_frame_into, build_eth_frame_into, build_ipv4_raw_eth_frame_into,
    build_tcp_ipv4_eth_frame_into, build_wol_magic_into, parse_arp_packet, parse_ipv4_packet,
    write_api_net_prefix_into, write_iface_name_into, write_nic_info_block_into,
    write_wol_status_into,
};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    NetRoutableSummary, write_net_summary_routable_into, write_net_summary_unroutable_into,
};
use cranos_runtime::net_iface::{EgressRoute, IfaceId, LinkKind, NetRouter, UdpDatagram, UdpSubId};
use cranos_runtime::net_irq::{IrqMode, NicIrqStats};

use crate::device::{
    API_PORT, DeferredRxQueue, DesktopLink, InterfaceUiSummary, MAX_UDP_SUB_QUEUE, NetDevice,
    TcpTuple,
};
use crate::dhcp::{DhcpAction, DhcpClient, DhcpLease, parse_dhcp_reply};
use crate::wire::{
    ETH_TYPE_ARP, ETH_TYPE_IPV4, IP_PROTO_ICMP, IP_PROTO_UDP, build_beacon_message, format_ip,
    format_mac,
};
use cranos_runtime::net_iface::Ipv4Lease;

/// Per-interface device handle and DHCP/link-polling runtime state.
pub struct EngineIface {
    /// Router-assigned interface identifier.
    pub id: IfaceId,
    /// Underlying network device implementation.
    pub hw: Box<dyn NetDevice>,
    /// Startup link-up fast-poll deadline in nanoseconds.
    pub link_deadline: u64,
    /// Next link-status poll timestamp in nanoseconds.
    pub next_link_check: u64,
    /// Next DHCP probe timestamp in nanoseconds.
    pub next_probe: u64,
    /// Active DHCPv4 acquisition state machine, if running.
    pub acquiring: Option<DhcpClient>,
    /// NTP server IPv4 address learned from DHCP Option 42.
    pub dhcp_ntp: [u8; 4],
    /// Last UDP discovery beacon timestamp in nanoseconds.
    pub last_beacon_ns: u64,
    /// Last observed `hw.link_epoch()` value.
    pub last_link_epoch: u64,
}

/// Classification of one received Ethernet frame after L2/ARP/IPv4/ICMP processing in [`NetEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RxDispatch<'a> {
    /// Frame was ignored, dropped, or fully handled internally (e.g., ARP reply or ICMP echo reply).
    Handled,
    /// Broadcast UDP datagram matching the interface subnet (deliver to guests + UDP subscribers).
    BroadcastUdp {
        /// Source Ethernet MAC address.
        src_mac: [u8; 6],
        /// Source IPv4 address.
        src_ip: [u8; 4],
        /// Destination broadcast IPv4 address.
        dst_ip: [u8; 4],
        /// Full IPv4 packet bytes (`payload[..total_len]`).
        ipv4_packet: &'a [u8],
        /// L4 UDP header and payload bytes.
        udp: &'a [u8],
    },
    /// Unicast IPv4 packet addressed to this interface's configured local IP.
    LocalIpv4 {
        /// Configured local IPv4 address of the receiving interface.
        local_ip: [u8; 4],
        /// Source Ethernet MAC address.
        src_mac: [u8; 6],
        /// Source IPv4 address.
        src_ip: [u8; 4],
        /// Destination IPv4 address (`== local_ip`).
        dst_ip: [u8; 4],
        /// IPv4 protocol number (`IP_PROTO_TCP`, `IP_PROTO_UDP`, `IP_PROTO_ICMP`, ...).
        proto: u8,
        /// Full IPv4 packet bytes (`payload[..total_len]`).
        ipv4_packet: &'a [u8],
        /// L4 payload slice following the IPv4 header.
        l4: &'a [u8],
    },
}

/// Side-effect notification emitted by [`NetEngine`] when link or IPv4 address state changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineEvent {
    /// Interface physical link transitioned from down to up.
    LinkUp {
        /// Interface that came up.
        iface: IfaceId,
    },
    /// Interface went down or changed link epoch (caller should close bound TCP sessions).
    LinkDown {
        /// Interface that went down or re-associated.
        iface: IfaceId,
    },
    /// Interface bound a DHCP or static fallback IPv4 lease.
    AddressBound {
        /// Interface that received the address.
        iface: IfaceId,
        /// Bound lease fields.
        lease: DhcpLease,
        /// Effective DNS server (`lease.dns`, or `lease.gw` when `lease.dns` is unset).
        effective_dns: [u8; 4],
        /// `true` when learned via DHCP, `false` for static fallback.
        from_dhcp: bool,
    },
}

/// Hardware-agnostic multi-interface network protocol engine.
///
/// Owns routing tables, registered [`NetDevice`]s, round-robin RX scheduling, L2/L3/L4 frame
/// builders, UDP subscription queues, IPv4 identification counter, dynamic ephemeral port
/// allocation, DHCP/link lifecycle, and the deferred AP-to-BSP RX queue.
pub struct NetEngine {
    /// Multi-interface routing, neighbor/ARP cache, and UDP subscription table.
    pub router: NetRouter,
    /// Registered network interfaces.
    pub ifaces: Vec<EngineIface>,
    rx_rr: usize,
    /// Optional static IPv4 fallback lease applied if DHCP times out.
    pub static_fallback: Option<DhcpLease>,
    /// Per-subscription bounded inbound UDP datagram queues.
    pub udp_queues: Vec<(UdpSubId, VecDeque<UdpDatagram>)>,
    /// Monotonic IPv4 identification counter.
    pub ip_id: u16,
    /// Next dynamic ephemeral TCP/UDP source port (`>= 49152`).
    pub ephemeral_port: u16,
    /// Cross-core deferred RX queue.
    pub deferred_host_rx: DeferredRxQueue,
}

impl Default for NetEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl NetEngine {
    /// Creates an empty multi-interface network engine with no registered devices.
    pub fn new() -> Self {
        Self {
            router: NetRouter::new(),
            ifaces: Vec::new(),
            rx_rr: 0,
            static_fallback: None,
            udp_queues: Vec::new(),
            ip_id: 1,
            ephemeral_port: 49152,
            deferred_host_rx: DeferredRxQueue::new(),
        }
    }

    /// Configures an optional static IPv4 fallback lease used when DHCP times out.
    pub fn set_static_fallback(&mut self, fallback: Option<DhcpLease>) {
        self.static_fallback = fallback;
    }

    /// Returns the big-endian `u32` representation of the primary interface IPv4 address, or `0`.
    pub fn primary_ipv4_bits(&self) -> u32 {
        self.router
            .primary_interface()
            .map(|i| i.ip())
            .filter(|ip| *ip != [0; 4])
            .map_or(0u32, u32::from_be_bytes)
    }

    fn bind_address(
        &mut self,
        iface: IfaceId,
        lease: DhcpLease,
        from_dhcp: bool,
        events: &mut Vec<EngineEvent>,
    ) {
        let effective_dns = if lease.dns != [0; 4] {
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
                dns: effective_dns,
                from_dhcp,
            }),
        );
        if self.router.interface(iface).is_some_and(|i| i.link_up) {
            self.send_arp_on(iface, 1, [0; 6], lease.ip, [0xFF; 6]);
        }
        events.push(EngineEvent::AddressBound {
            iface,
            lease,
            effective_dns,
            from_dhcp,
        });
    }

    fn apply_dhcp_action(
        &mut self,
        idx: usize,
        action: DhcpAction,
        now_ns: u64,
        events: &mut Vec<EngineEvent>,
    ) {
        let id = self.ifaces[idx].id;
        match action {
            DhcpAction::Bind(lease) => {
                self.ifaces[idx].acquiring = None;
                self.bind_address(id, lease, true, events);
            }
            DhcpAction::Timeout => {
                self.ifaces[idx].acquiring = None;
                self.ifaces[idx].next_probe = now_ns.saturating_add(2_000_000_000);
                let needs_ip = self
                    .router
                    .interface(id)
                    .is_some_and(|i| i.link_up && i.ipv4.is_none());
                if needs_ip
                    && let Some(lease) = self.static_fallback
                    && !self.has_static_assigned()
                {
                    self.bind_address(id, lease, false, events);
                }
            }
            DhcpAction::Discover | DhcpAction::Request { .. } => {
                let Some(client) = &self.ifaces[idx].acquiring else {
                    return;
                };
                let request = match action {
                    DhcpAction::Request { ip, server } => Some((ip, server)),
                    _ => None,
                };
                let mac = self.ifaces[idx].hw.mac();
                let packet = client.packet(mac, request);
                self.send_udp_on(id, [0xFF; 6], [0; 4], [255; 4], 68, 67, &packet);
            }
        }
    }

    /// Starts a fresh RFC 2131 DHCPv4 acquisition exchange on interface `idx`.
    pub fn begin_dhcp(
        &mut self,
        idx: usize,
        now_ns: u64,
        interval_ns: u64,
        events: &mut Vec<EngineEvent>,
    ) {
        let salt = self.ifaces[idx].id.0 as u32;
        self.ifaces[idx].acquiring = Some(DhcpClient::start_for(now_ns, interval_ns, salt));
        self.apply_dhcp_action(idx, DhcpAction::Discover, now_ns, events);
    }

    /// Processes a potential DHCP reply Ethernet frame on `iface`; returns `true` if consumed.
    pub fn receive_dhcp_frame(
        &mut self,
        iface: IfaceId,
        frame: &[u8],
        now_ns: u64,
        events: &mut Vec<EngineEvent>,
    ) -> bool {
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
        let lease = DhcpLease {
            ip: reply.yiaddr,
            mask: reply.mask,
            gw: reply.router,
            dns: reply.dns,
            ntp: reply.ntp,
        };
        let action = self.ifaces[idx]
            .acquiring
            .as_mut()
            .and_then(|c| c.receive(now_ns, reply.msg_type, reply.server_ip, lease));
        if let Some(action) = action {
            self.apply_dhcp_action(idx, action, now_ns, events);
        }
        true
    }

    /// Polls link status and epoch on interface `idx`, clearing address state on link-down.
    /// Returns `true` when the link is currently up.
    pub fn sync_interface_link(
        &mut self,
        idx: usize,
        now_ns: u64,
        events: &mut Vec<EngineEvent>,
    ) -> bool {
        let id = self.ifaces[idx].id;
        let (up, mbps, full) = self.ifaces[idx].hw.link_status();
        let epoch = self.ifaces[idx].hw.link_epoch();
        let epoch_changed = epoch != self.ifaces[idx].last_link_epoch;
        self.ifaces[idx].last_link_epoch = epoch;
        let was_up = self.router.interface(id).is_some_and(|i| i.link_up);
        let went_down = self.router.set_link(id, up, mbps, full);
        if went_down || (was_up && epoch_changed) {
            self.ifaces[idx].acquiring = None;
            self.ifaces[idx].dhcp_ntp = [0; 4];
            self.ifaces[idx].next_probe = now_ns.saturating_add(200_000_000);
            self.router.set_ipv4(id, None);
            events.push(EngineEvent::LinkDown { iface: id });
            if up {
                self.ifaces[idx].next_probe = now_ns;
            }
        } else if !was_up && up {
            self.ifaces[idx].next_probe = now_ns;
            events.push(EngineEvent::LinkUp { iface: id });
        }
        up
    }

    /// Advances link polling and non-blocking DHCP timers across all registered interfaces.
    pub fn poll_interfaces(&mut self, now_ns: u64, events: &mut Vec<EngineEvent>) {
        for idx in 0..self.ifaces.len() {
            let id = self.ifaces[idx].id;
            if now_ns >= self.ifaces[idx].next_link_check {
                self.sync_interface_link(idx, now_ns, events);
                if self.ifaces[idx].link_deadline != 0 && now_ns >= self.ifaces[idx].link_deadline {
                    self.ifaces[idx].link_deadline = 0;
                }
                self.ifaces[idx].next_link_check =
                    now_ns.saturating_add(if self.ifaces[idx].link_deadline != 0 {
                        10_000_000
                    } else {
                        200_000_000
                    });
            }

            if self.ifaces[idx].acquiring.is_some() {
                let action = self.ifaces[idx]
                    .acquiring
                    .as_mut()
                    .and_then(|c| c.tick(now_ns));
                if let Some(action) = action {
                    self.apply_dhcp_action(idx, action, now_ns, events);
                }
                continue;
            }

            let needs_dhcp = self
                .router
                .interface(id)
                .is_some_and(|i| i.link_up && i.ipv4.is_none());
            if needs_dhcp && now_ns >= self.ifaces[idx].next_probe {
                let starting = self.ifaces[idx].link_deadline != 0;
                self.ifaces[idx].link_deadline = 0;
                self.begin_dhcp(
                    idx,
                    now_ns,
                    if starting { 1_000_000_000 } else { 450_000_000 },
                    events,
                );
            }
        }
    }

    /// Periodically broadcasts UDP port 9999 boot discovery beacons during the first 30 seconds.
    pub fn send_beacons(&mut self, now_ns: u64, vnc_port: u16) {
        if now_ns >= 30_000_000_000 {
            return;
        }
        for idx in 0..self.ifaces.len() {
            let id = self.ifaces[idx].id;
            if now_ns.saturating_sub(self.ifaces[idx].last_beacon_ns) < 3_000_000_000 {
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
            self.ifaces[idx].last_beacon_ns = now_ns;
            let msg = build_beacon_message(ip, mac, vnc_port, up, mbps, drv);
            self.send_udp_on(id, [0xFF; 6], ip, [255; 4], 9999, 9999, msg.as_bytes());
        }
    }

    /// Registers `hw`, assigns its interface name (`ethN` / `wlanN`), seeds link state, and
    /// returns `(iface_id, pci_loc)`.
    pub fn register_device(
        &mut self,
        hw: Box<dyn NetDevice>,
        now_ns: u64,
    ) -> Option<(IfaceId, (u8, u8, u8))> {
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
        let pci_loc = hw.pci_loc();
        self.router.set_link(id, up, mbps, full);
        self.ifaces.push(EngineIface {
            id,
            hw,
            link_deadline: now_ns.saturating_add(4_200_000_000),
            next_link_check: 0,
            next_probe: 0,
            acquiring: None,
            dhcp_ntp: [0; 4],
            last_beacon_ns: 0,
            last_link_epoch: epoch,
        });
        Some((id, pci_loc))
    }

    /// Returns the index in `self.ifaces` matching `id`.
    pub fn iface_idx(&self, id: IfaceId) -> Option<usize> {
        self.ifaces.iter().position(|k| k.id == id)
    }

    /// Returns a shared reference to the interface entry matching `id`.
    pub fn iface_by_id(&self, id: IfaceId) -> Option<&EngineIface> {
        self.ifaces.iter().find(|k| k.id == id)
    }

    /// Allocates the next dynamic ephemeral port in `49152..=65535`.
    pub fn alloc_ephemeral_port(&mut self) -> u16 {
        let port = self.ephemeral_port;
        self.ephemeral_port = self.ephemeral_port.wrapping_add(1).max(49152);
        port
    }

    /// Returns `true` when any interface holds a non-DHCP static IPv4 configuration.
    pub fn has_static_assigned(&self) -> bool {
        self.router
            .interfaces()
            .iter()
            .any(|i| i.ipv4.is_some_and(|l| !l.from_dhcp && l.is_configured()))
    }

    /// Registers a UDP port subscription and allocates its bounded receive queue.
    pub fn subscribe_udp(
        &mut self,
        port: u16,
        allow_broadcast: bool,
    ) -> Result<UdpSubId, &'static str> {
        let id = self.router.subscribe_udp(port, allow_broadcast)?;
        self.udp_queues.push((id, VecDeque::new()));
        Ok(id)
    }

    /// Unregisters a UDP port subscription and drops its queued datagrams.
    pub fn unsubscribe_udp(&mut self, id: UdpSubId) -> bool {
        if let Some(pos) = self.udp_queues.iter().position(|(sid, _)| *sid == id) {
            self.udp_queues.swap_remove(pos);
        }
        self.router.unsubscribe_udp(id)
    }

    /// Drains all queued UDP datagrams for `id` into `out`.
    pub fn drain_udp(&mut self, id: UdpSubId, out: &mut Vec<UdpDatagram>) {
        if let Some((_, queue)) = self.udp_queues.iter_mut().find(|(sid, _)| *sid == id) {
            out.extend(queue.drain(..));
        }
    }

    /// Toggles promiscuous L2 filtering across all registered interfaces.
    pub fn set_promisc_all(&self, enable: bool) {
        for ki in &self.ifaces {
            ki.hw.set_promisc(enable);
        }
    }

    /// Transmits a raw Ethernet II frame on `iface`.
    pub fn send_eth_on(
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

    /// Transmits an ARP request (`op = 1`) or reply (`op = 2`) on `iface`.
    pub fn send_arp_on(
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

    /// Transmits a raw IPv4 packet carrying L4 payload `l4` on `iface`.
    pub fn send_ipv4_raw_on(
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

    /// Transmits one UDP/IPv4/Ethernet frame on `iface`.
    #[allow(clippy::too_many_arguments)]
    pub fn send_udp_on(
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

    /// Transmits a batch of UDP payloads via `pinned_iface` or automatic egress selection,
    /// triggering an ARP request if the next-hop MAC is not yet cached.
    pub fn send_udp_batch(
        &mut self,
        pinned_iface: Option<IfaceId>,
        dst_ip: [u8; 4],
        dst_mac: Option<[u8; 6]>,
        src_port: u16,
        dst_port: u16,
        payloads: &[Vec<u8>],
    ) -> usize {
        if payloads.is_empty() {
            return 0;
        }
        let Some(route) = self.router.select_egress(pinned_iface, dst_ip) else {
            return 0;
        };
        let Some(mac) = dst_mac.or(route.next_hop_mac) else {
            self.send_arp_on(route.iface, 1, [0; 6], route.next_hop, [0xFF; 6]);
            return 0;
        };
        let mut sent = 0usize;
        for payload in payloads {
            if self.send_udp_on(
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

    /// Flushes queued TX frames on `iface`.
    pub fn flush_tx_on(&mut self, iface: IfaceId) {
        if let Some(idx) = self.iface_idx(iface) {
            self.ifaces[idx].hw.flush_tx();
        }
    }

    /// Transmits a TCP segment immediately without TCP options.
    pub fn send_tcp_on(
        &mut self,
        tuple: TcpTuple,
        seq: u32,
        ack: u32,
        flags: u8,
        data: &[u8],
    ) -> bool {
        self.send_tcp_frame_on(tuple, seq, ack, flags, &[], data, false)
    }

    /// Queues a TCP segment for batched TX doorbell flush.
    pub fn send_tcp_queued_on(
        &mut self,
        tuple: TcpTuple,
        seq: u32,
        ack: u32,
        flags: u8,
        data: &[u8],
    ) -> bool {
        self.send_tcp_frame_on(tuple, seq, ack, flags, &[], data, true)
    }

    /// Transmits a TCP segment immediately with custom TCP header options.
    pub fn send_tcp_opts_on(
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

    /// Encodes and transmits (or queues) a TCP/IPv4/Ethernet frame.
    #[allow(clippy::too_many_arguments)]
    pub fn send_tcp_frame_on(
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

    /// Receives one pending Ethernet frame across all interfaces in fair round-robin order.
    pub fn recv_frame_any(&mut self, out: &mut [u8]) -> Option<(IfaceId, usize)> {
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

    /// Dispatches an inbound UDP payload to all matching registered subscribers.
    pub fn dispatch_udp_subs(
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

    /// Processes Ethernet framing, local-MAC loop suppression, ARP neighbor learning & replies,
    /// and IPv4 destination classification for one received frame.
    pub fn classify_and_reply_l2<'a>(&mut self, iface: IfaceId, frame: &'a [u8]) -> RxDispatch<'a> {
        if frame.len() < 14 {
            return RxDispatch::Handled;
        }
        let mut src_mac = [0u8; 6];
        src_mac.copy_from_slice(&frame[6..12]);
        if self.router.is_local_mac(src_mac) {
            return RxDispatch::Handled;
        }
        let eth_type = u16::from_be_bytes([frame[12], frame[13]]);
        let payload = &frame[14..];

        if eth_type == ETH_TYPE_ARP {
            if let Some(arp) = parse_arp_packet(payload) {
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
            }
            return RxDispatch::Handled;
        }

        if eth_type != ETH_TYPE_IPV4 {
            return RxDispatch::Handled;
        }
        let Some(ip) = parse_ipv4_packet(payload) else {
            return RxDispatch::Handled;
        };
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
            return RxDispatch::Handled;
        };
        if !lease.is_configured() {
            return RxDispatch::Handled;
        }
        if dst_ip != lease.ip {
            if proto == IP_PROTO_UDP && lease.matches_broadcast(dst_ip) {
                return RxDispatch::BroadcastUdp {
                    src_mac,
                    src_ip,
                    dst_ip,
                    ipv4_packet: &payload[..total_len],
                    udp: &payload[ihl..total_len],
                };
            }
            return RxDispatch::Handled;
        }

        RxDispatch::LocalIpv4 {
            local_ip: lease.ip,
            src_mac,
            src_ip,
            dst_ip,
            proto,
            ipv4_packet: &payload[..total_len],
            l4: &payload[ihl..total_len],
        }
    }

    /// Replies to an inbound ICMP Echo Request if valid; returns `true` when a reply was sent.
    pub fn reply_icmp_echo(
        &mut self,
        iface: IfaceId,
        src_mac: [u8; 6],
        local_ip: [u8; 4],
        src_ip: [u8; 4],
        l4: &[u8],
    ) -> bool {
        let mut reply = [0u8; MAX_ICMP_PAYLOAD];
        let Some(reply_len) = build_icmp_echo_reply_into(l4, &mut reply) else {
            return false;
        };
        self.send_ipv4_raw_on(
            iface,
            src_mac,
            local_ip,
            src_ip,
            IP_PROTO_ICMP,
            &reply[..reply_len],
        )
    }

    /// Broadcasts Wake-on-LAN magic packets (L2 `0x0842` + UDP `:9`) on all active links.
    pub fn send_wol_all(&mut self, target_mac: [u8; 6]) -> String {
        let mut magic = [0u8; WOL_MAGIC_LEN];
        let magic_len = build_wol_magic_into(target_mac, &mut magic);
        let mut l2_ok = false;
        let mut udp_ok = false;
        let mut targets = [(IfaceId(0), [0u8; 4]); 16];
        let mut target_count = 0usize;
        for i in self.router.interfaces() {
            if i.link_up && target_count < targets.len() {
                targets[target_count] = (i.id, i.ip());
                target_count += 1;
            }
        }
        for &(iface, ip) in &targets[..target_count] {
            if self.send_eth_on(iface, [0xFF; 6], ETH_TYPE_WOL, &magic[..magic_len]) {
                l2_ok = true;
            }
            if ip != [0; 4]
                && self.send_udp_on(iface, [0xFF; 6], ip, [255; 4], 9, 9, &magic[..magic_len])
            {
                udp_ok = true;
            }
        }
        let mut out = String::with_capacity(80);
        write_wol_status_into(&mut out, target_mac, l2_ok, udp_ok);
        out
    }

    /// Selects an egress route and returns cached next-hop MAC if already resolved.
    pub fn select_egress(
        &self,
        pinned_iface: Option<IfaceId>,
        dst_ip: [u8; 4],
    ) -> Option<EgressRoute> {
        self.router.select_egress(pinned_iface, dst_ip)
    }

    /// Writes the JSON array of all registered interfaces into `out`.
    pub fn write_interfaces_json_into(&self, out: &mut String) {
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

    /// Writes the full `/api/net` JSON object into `out`.
    pub fn write_api_net_json_into(&self, vector_rx_irqs: u64, out: &mut String) {
        let mut summary = ApiNetIrqSummary::default();
        for ki in &self.ifaces {
            summary.record_interface(ki.hw.link_kind() == LinkKind::Wifi, ki.hw.irq_stats());
        }
        if summary.mode == IrqMode::Msi {
            summary.rx_irqs = summary.wakes.max(vector_rx_irqs);
        }
        out.reserve(280 + self.router.interfaces().len() * 256);
        write_api_net_prefix_into(out, &summary);
        self.write_interfaces_json_into(out);
        out.push_str("}\n");
    }

    /// Returns the desktop status bar summary for the primary interface.
    pub fn desktop_link(&self) -> Option<DesktopLink> {
        let iface = self.router.primary_interface()?;
        Some(DesktopLink {
            wireless: iface.kind == LinkKind::Wifi,
            up: iface.link_up,
            address: iface.is_routable().then(|| iface.ip()),
        })
    }

    /// Builds UI-ready summary cards for all registered network interfaces.
    pub fn interface_summaries(&self) -> Vec<InterfaceUiSummary> {
        let ifaces = self.router.interfaces();
        let mut out = Vec::with_capacity(ifaces.len());
        for iface in ifaces {
            let driver = self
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

    /// Formats the compact single-line primary interface status banner.
    pub fn format_summary_line(&self, vnc_port: u16) -> String {
        if let Some(iface) = self.router.primary_interface() {
            let drv = self
                .iface_by_id(iface.id)
                .map_or("NIC", |k| k.hw.driver_name());
            let extra = self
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
                        vnc_port,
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

    /// Formats the multi-interface diagnostic report returned by `info_report()`.
    pub fn format_info_report(&self, api_requests_served: u64, vnc_port: u16) -> String {
        let primary_ip = self.router.primary_interface().map_or([0; 4], |i| i.ip());
        let mut out = String::with_capacity(256 + self.router.interfaces().len() * 256);
        for (n, iface) in self.router.interfaces().iter().enumerate() {
            if n > 0 {
                out.push('\n');
            }
            let Some(ki) = self.iface_by_id(iface.id) else {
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
            "\nAPI/KVM: http://{ip_s}:{API_PORT} (/kvm, /triage, /bundle.json, /tool, /script, /capture.pcap, /fs, /disk/raw, /esp/list, /boot/entries, /models; served={api_requests_served})\nVNC Server: vnc://{ip_s}:{vnc_port} (RFB 3.8)",
        );
        out
    }
}
