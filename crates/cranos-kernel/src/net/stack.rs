//! Kernel network stack lifecycle: `NetStack` state, PCI NIC probe, RX/TX polling,
//! idle MSI IRQ arming, ACPI S3 suspend/resume, reboot teardown, and UDP/link APIs.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use cranos_net::device::{
    API_PORT, BUF_SIZE, BdfRegistry, DesktopLink, InterfaceUiSummary, MAX_TCP_CONNS, NetDevice,
    TcpTuple as NetTcpTuple, VrNetEvent,
};
use cranos_net::dhcp::DhcpLease;
use cranos_net::engine::{EngineEvent, NetEngine, RxDispatch};
use cranos_net::wire::{
    ETH_TYPE_IPV4, IP_PROTO_ICMP, IP_PROTO_TCP, IP_PROTO_UDP, TCP_ACK, TCP_FIN, format_ip,
    format_ipv4_buf, format_mac_buf, parse_ipv4_packet,
};
use cranos_runtime::net_iface::{EgressRoute, IfaceId, UdpDatagram, UdpSubId};
use cranos_runtime::net_irq::{ArmOutcome, IrqMode};
use cranos_runtime::session_end::Goal;

use crate::cpu;
use crate::kprintln;
use crate::pci;
use crate::sync::SpinMutex;

use super::api_server::PendingHttpAction;
use super::client;
use super::guest;
use super::listener::{self, ApiConn, ApiConnState, ConnKind, TcpTuple};
use super::nic;

#[inline]
fn to_net_tuple(t: TcpTuple) -> NetTcpTuple {
    NetTcpTuple {
        iface: t.iface,
        local_ip: t.local_ip,
        local_port: t.local_port,
        peer_mac: t.peer_mac,
        peer_ip: t.peer_ip,
        peer_port: t.peer_port,
    }
}

pub(super) struct NetStack {
    pub(super) engine: NetEngine,
    pub(super) auth_token: String,
    pub(super) vnc_disabled: bool,
    pub(super) api_conns: [ApiConn; MAX_TCP_CONNS],
    pub(super) pending_api_prompt: Option<(usize, crate::openai::OpenAiChatRequest)>,
    pub(super) pending_http_actions: Vec<PendingHttpAction>,
    pub(super) active_model_name: String,
    pub(super) inference: Option<crate::llm_session::InferenceInfo>,
    pub(super) api_requests_served: u64,
    pub(super) receive: listener::ReceiveStats,
    pub(super) pending_end: Option<(u64, Goal)>,
    pub(super) pending_sleep: Option<u64>,
    pub(super) client: client::ClientPool,
    pub(super) next_vr_conn_id: u32,
    pub(super) vr_events: VecDeque<VrNetEvent>,
    pub(super) api_req_scratch: String,
    pub(super) api_body_scratch: String,
    pub(super) api_json_scratch: String,
    engine_events_scratch: Vec<EngineEvent>,
}

static NET_READY: AtomicBool = AtomicBool::new(false);
static NET_IRQ_CAPABLE: AtomicBool = AtomicBool::new(false);
static NET_IRQ_ARMED: AtomicBool = AtomicBool::new(false);
static AIRGAP_MODE: AtomicBool = AtomicBool::new(false);
pub(super) static LAST_REMOTE_ACTIVITY_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static WATCHDOG_LEFT_S: AtomicU32 = AtomicU32::new(0);
static CLAIMED_NIC_BDFS: BdfRegistry = BdfRegistry::new();
pub(super) static NET_STATE: SpinMutex<Option<NetStack>> = SpinMutex::new(None);
static NET_IFACE_REV: AtomicU64 = AtomicU64::new(1);
static PRIMARY_IPV4_BITS: AtomicU32 = AtomicU32::new(0);

pub fn is_airgap() -> bool {
    AIRGAP_MODE.load(Ordering::Acquire)
}

pub fn last_remote_activity_ns() -> u64 {
    LAST_REMOTE_ACTIVITY_NS.load(Ordering::Acquire)
}

pub fn set_watchdog_left_s(secs: u32) {
    WATCHDOG_LEFT_S.store(secs, Ordering::Release);
}

impl NetStack {
    fn register_device(&mut self, hw: Box<dyn NetDevice>, now: u64) -> Option<IfaceId> {
        let (id, pci_loc) = self.engine.register_device(hw, now)?;
        CLAIMED_NIC_BDFS.record(pci_loc);
        NET_IFACE_REV.fetch_add(1, Ordering::Release);
        Some(id)
    }

    fn log_interface_ready(&self, id: IfaceId) {
        let Some(ki) = self.engine.iface_by_id(id) else {
            return;
        };
        let Some(iface) = self.engine.router.interface(id) else {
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

    pub(super) fn send_eth_on(
        &mut self,
        iface: IfaceId,
        dst_mac: [u8; 6],
        eth_type: u16,
        payload: &[u8],
    ) -> bool {
        self.engine.send_eth_on(iface, dst_mac, eth_type, payload)
    }

    pub(super) fn send_arp_on(
        &mut self,
        iface: IfaceId,
        op: u16,
        target_mac: [u8; 6],
        target_ip: [u8; 4],
        eth_dst: [u8; 6],
    ) {
        self.engine
            .send_arp_on(iface, op, target_mac, target_ip, eth_dst);
    }

    pub(super) fn send_ipv4_raw_on(
        &mut self,
        iface: IfaceId,
        dst_mac: [u8; 6],
        src_ip: [u8; 4],
        dst_ip: [u8; 4],
        proto: u8,
        l4: &[u8],
    ) -> bool {
        self.engine
            .send_ipv4_raw_on(iface, dst_mac, src_ip, dst_ip, proto, l4)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn send_udp_on(
        &mut self,
        iface: IfaceId,
        dst_mac: [u8; 6],
        src_ip: [u8; 4],
        dst_ip: [u8; 4],
        src_port: u16,
        dst_port: u16,
        data: &[u8],
    ) -> bool {
        self.engine
            .send_udp_on(iface, dst_mac, src_ip, dst_ip, src_port, dst_port, data)
    }

    pub(super) fn flush_tx_on(&mut self, iface: IfaceId) {
        self.engine.flush_tx_on(iface);
    }

    pub(super) fn send_tcp_on(
        &mut self,
        tuple: TcpTuple,
        seq: u32,
        ack: u32,
        flags: u8,
        data: &[u8],
    ) -> bool {
        self.engine
            .send_tcp_on(to_net_tuple(tuple), seq, ack, flags, data)
    }

    pub(super) fn send_tcp_queued_on(
        &mut self,
        tuple: TcpTuple,
        seq: u32,
        ack: u32,
        flags: u8,
        data: &[u8],
    ) -> bool {
        self.engine
            .send_tcp_queued_on(to_net_tuple(tuple), seq, ack, flags, data)
    }

    pub(super) fn send_tcp_opts_on(
        &mut self,
        tuple: TcpTuple,
        seq: u32,
        ack: u32,
        flags: u8,
        opts: &[u8],
        data: &[u8],
    ) -> bool {
        self.engine
            .send_tcp_opts_on(to_net_tuple(tuple), seq, ack, flags, opts, data)
    }

    pub(super) fn recv_frame_any(&mut self, out: &mut [u8]) -> Option<(IfaceId, usize)> {
        self.engine.recv_frame_any(out)
    }

    pub(super) fn resolve_route_and_mac(
        &mut self,
        pinned_iface: Option<IfaceId>,
        dst_ip: [u8; 4],
        timeout_ms: u64,
    ) -> Option<(EgressRoute, [u8; 6])> {
        let route = self.engine.router.select_egress(pinned_iface, dst_ip)?;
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
                        .engine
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

    pub(super) fn write_interfaces_json_into(&self, out: &mut String) {
        self.engine.write_interfaces_json_into(out);
    }

    pub(super) fn write_api_net_json_into(&self, out: &mut String) {
        self.engine
            .write_api_net_json_into(crate::idt::net_rx_irq_total(), out);
    }

    fn apply_engine_events(&mut self) {
        let mut events = core::mem::take(&mut self.engine_events_scratch);
        for ev in events.drain(..) {
            match ev {
                EngineEvent::LinkUp { .. } => {
                    crate::boot_trace::record_nic_link();
                    NET_IFACE_REV.fetch_add(1, Ordering::Release);
                }
                EngineEvent::LinkDown { iface } => {
                    PRIMARY_IPV4_BITS.store(self.engine.primary_ipv4_bits(), Ordering::Release);
                    NET_IFACE_REV.fetch_add(1, Ordering::Release);
                    let mut closed = 0usize;
                    for ci in 0..MAX_TCP_CONNS {
                        if self.api_conns[ci].state != ApiConnState::Free
                            && self.api_conns[ci].tuple.iface == iface
                        {
                            self.reset_api_conn(ci);
                            closed += 1;
                        }
                    }
                    if let Some(st) = self.engine.router.interface(iface) {
                        kprintln!(
                            "[net] Interface {} link DOWN (closed {} bound conn(s))",
                            st.name,
                            closed
                        );
                    }
                }
                EngineEvent::AddressBound {
                    iface,
                    lease,
                    effective_dns,
                    from_dhcp,
                } => {
                    PRIMARY_IPV4_BITS.store(self.engine.primary_ipv4_bits(), Ordering::Release);
                    crate::boot_trace::record_ipv4_ready();
                    if from_dhcp {
                        crate::boot_trace::record_dhcp_ready();
                    }
                    if effective_dns != [0; 4] {
                        crate::boot_trace::record_dns_configured();
                    }
                    NET_IFACE_REV.fetch_add(1, Ordering::Release);
                    let name = self
                        .engine
                        .router
                        .interface(iface)
                        .map(|i| i.name.as_str())
                        .unwrap_or("");
                    let mut ip_b = [0u8; 15];
                    let mut mask_b = [0u8; 15];
                    let mut gw_b = [0u8; 15];
                    let mut dns_b = [0u8; 15];
                    let ip_n = format_ipv4_buf(lease.ip, &mut ip_b);
                    let mask_n = format_ipv4_buf(lease.mask, &mut mask_b);
                    let gw_n = format_ipv4_buf(lease.gw, &mut gw_b);
                    let dns_n = format_ipv4_buf(effective_dns, &mut dns_b);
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
            }
        }
        self.engine_events_scratch = events;
    }

    pub(super) fn begin_address(&mut self, idx: usize, now: u64, interval: u64) {
        self.engine_events_scratch.clear();
        self.engine
            .begin_dhcp(idx, now, interval, &mut self.engine_events_scratch);
        self.apply_engine_events();
    }

    pub(super) fn sync_interface_link(&mut self, idx: usize, now: u64) -> bool {
        self.engine_events_scratch.clear();
        let up = self
            .engine
            .sync_interface_link(idx, now, &mut self.engine_events_scratch);
        self.apply_engine_events();
        up
    }

    fn poll_interfaces(&mut self, now: u64) {
        self.engine_events_scratch.clear();
        self.engine
            .poll_interfaces(now, &mut self.engine_events_scratch);
        self.apply_engine_events();
    }

    pub(super) fn pump_guest_rx_ap(&mut self, budget: usize) {
        let mut buf = [0u8; BUF_SIZE];
        let mut woke_bsp = false;
        for _ in 0..budget {
            if self.engine.deferred_host_rx.is_full() {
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
            if self.engine.router.is_local_mac(src_mac) {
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
                self.engine.router.record_neighbor(iface, src_ip, src_mac);

                let lease = self
                    .engine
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
                                .engine
                                .router
                                .wants_udp_broadcast(u16::from_be_bytes([l4[2], l4[3]]));
                        if wants_bcast
                            && self.engine.deferred_host_rx.push(iface, frame)
                            && !woke_bsp
                        {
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
            if self.engine.deferred_host_rx.push(iface, frame) && !woke_bsp {
                woke_bsp = true;
                crate::smp::wake_bsp();
            }
        }
    }

    pub(super) fn handle_background_frame(&mut self, iface: IfaceId, frame: &[u8]) {
        if self
            .engine
            .iface_by_id(iface)
            .is_some_and(|k| k.acquiring.is_some())
        {
            crate::pal::event_time();
            self.engine_events_scratch.clear();
            let consumed = self.engine.receive_dhcp_frame(
                iface,
                frame,
                cpu::now_nanos(),
                &mut self.engine_events_scratch,
            );
            self.apply_engine_events();
            if consumed {
                return;
            }
        }
        match self.engine.classify_and_reply_l2(iface, frame) {
            RxDispatch::Handled => {}
            RxDispatch::BroadcastUdp {
                src_mac,
                src_ip,
                dst_ip,
                ipv4_packet,
                udp,
            } => {
                let _ = guest::incoming(self, iface, ipv4_packet);
                self.engine.dispatch_udp_subs(
                    iface,
                    src_mac,
                    src_ip,
                    dst_ip,
                    udp,
                    cpu::now_nanos(),
                );
            }
            RxDispatch::LocalIpv4 {
                local_ip,
                src_mac,
                src_ip,
                dst_ip,
                proto,
                ipv4_packet,
                l4,
            } => {
                if guest::incoming(self, iface, ipv4_packet) {
                    return;
                }
                if proto == IP_PROTO_ICMP {
                    self.engine
                        .reply_icmp_echo(iface, src_mac, local_ip, src_ip, l4);
                } else if proto == IP_PROTO_TCP {
                    if !self.handle_client_tcp(iface, src_ip, l4) {
                        self.handle_api_tcp(iface, local_ip, src_mac, src_ip, l4);
                    }
                } else if proto == IP_PROTO_UDP {
                    let rx_ns = cpu::now_nanos();
                    if !self.handle_client_dns(iface, l4)
                        && !self.handle_client_sntp(iface, src_ip, l4, rx_ns)
                    {
                        self.engine
                            .dispatch_udp_subs(iface, src_mac, src_ip, dst_ip, l4, rx_ns);
                    }
                }
            }
        }
    }
}

/// Initializes the hardware-agnostic network stack state from boot configuration
/// (`\EFI\cranos\airgap`, `\EFI\cranos\token`, `\EFI\cranos\no_vnc`, `\EFI\cranos\net.cfg`).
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
        let mut engine = NetEngine::new();
        engine.set_static_fallback(
            (boot_info.has_static_net != 0 && boot_info.static_ip != [0; 4]).then_some(DhcpLease {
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
        );
        let auth_token = String::from(boot_info.auth_token_str());
        *guard = Some(NetStack {
            engine,
            auth_token,
            vnc_disabled: boot_info.vnc_disabled != 0,
            api_conns: core::array::from_fn(|_| ApiConn::new()),
            pending_api_prompt: None,
            pending_http_actions: Vec::new(),
            active_model_name: String::new(),
            inference: None,
            api_requests_served: 0,
            receive: listener::ReceiveStats::default(),
            pending_end: None,
            pending_sleep: None,
            client: client::ClientPool::new(),
            next_vr_conn_id: 1,
            vr_events: VecDeque::new(),
            api_req_scratch: String::new(),
            api_body_scratch: String::new(),
            api_json_scratch: String::new(),
            engine_events_scratch: Vec::new(),
        });
    }
    let ready = guard.as_ref().is_some_and(|st| st.engine.router.is_ready());
    NET_READY.store(ready, Ordering::Release);
    true
}

/// Initializes the network stack and probes PCIe Ethernet controllers (RTL8168 / Intel e1000).
pub fn init(pml4_phys: u64, boot_info: &cranos_boot_info::BootInfo) -> bool {
    if !init_stack(boot_info) {
        return false;
    }

    let mut count = 0usize;
    let mut matched = 0usize;
    for d in pci::devices()
        .iter()
        .filter(|d| d.class == 0x02 && d.subclass == 0x00)
    {
        count += 1;
        if let Some(dev) = nic::probe_pci_nic(pml4_phys, d)
            && register_device(dev).is_some()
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
        .engine
        .ifaces
        .iter()
        .any(|ki| ki.hw.irq_stats().mode == IrqMode::Msi);
    NET_IRQ_CAPABLE.store(irq_capable, Ordering::Release);
    NET_READY.store(st.engine.router.is_ready(), Ordering::Release);
    Some(id)
}

pub(crate) fn refresh_irq_capable() {
    if is_airgap() {
        return;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return;
    };
    let now = cpu::now_nanos();
    st.poll_interfaces(now);
    let irq_capable = st
        .engine
        .ifaces
        .iter()
        .any(|ki| ki.hw.irq_stats().mode == IrqMode::Msi);
    NET_IRQ_CAPABLE.store(irq_capable, Ordering::Release);
    NET_READY.store(st.engine.router.is_ready(), Ordering::Release);
}

pub fn is_ready() -> bool {
    NET_READY.load(Ordering::Acquire)
}

pub fn ip_string() -> String {
    if !is_ready() {
        return String::from("offline");
    }
    if let Some(st) = NET_STATE.lock().as_ref()
        && let Some(iface) = st.engine.router.primary_interface()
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
    NET_STATE.lock().as_ref().map_or_else(
        || String::from("offline"),
        |st| st.engine.format_summary_line(st.vnc_port()),
    )
}

/// Returns true when any HTTP or VNC TCP connection has queued/in-flight TX data so the
/// main loop avoids halting between ACKs and sustains full Gigabit transfer throughput.
pub fn has_pending_tx() -> bool {
    if crate::wifi::wants_immediate_poll() {
        return true;
    }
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
    while let Some((iface, n)) = st.engine.deferred_host_rx.pop_into(&mut buf) {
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
    if !st.engine.deferred_host_rx.is_empty() {
        return false;
    }
    let _ = crate::idt::take_net_rx_irq_pending();
    let mut armed_count = 0usize;
    let mut rx_pending = false;
    for ki in &mut st.engine.ifaces {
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
        for ki in &mut st.engine.ifaces {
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
    for ki in &mut st.engine.ifaces {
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
        let vnc_port = st.vnc_port();
        st.engine.send_beacons(now, vnc_port);
        let mut buf = [0u8; BUF_SIZE];
        while let Some((iface, n)) = st.engine.deferred_host_rx.pop_into(&mut buf) {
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
        for ki in &mut st.engine.ifaces {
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
        for ki in &mut st.engine.ifaces {
            if ki.hw.resume_dma(pml4_phys) {
                resumed += 1;
            }
        }
        let now = cpu::now_nanos();
        st.poll_interfaces(now);
        let irq_capable = st
            .engine
            .ifaces
            .iter()
            .any(|ki| ki.hw.irq_stats().mode == IrqMode::Msi);
        NET_IRQ_CAPABLE.store(irq_capable, Ordering::Release);
        NET_IRQ_ARMED.store(false, Ordering::Release);
        NET_READY.store(st.engine.router.is_ready(), Ordering::Release);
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
        for ki in &st.engine.ifaces {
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
    Ok(st.engine.alloc_ephemeral_port())
}

/// Registers an independent UDP consumer on `port` across all active network interfaces.
pub fn subscribe_udp(port: u16, allow_broadcast: bool) -> Result<UdpSubId, &'static str> {
    if is_airgap() {
        return Err("airgap mode active");
    }
    let mut guard = NET_STATE.lock();
    let st = guard.as_mut().ok_or("network stack unavailable")?;
    st.engine.subscribe_udp(port, allow_broadcast)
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
    st.engine.unsubscribe_udp(id)
}

pub fn drain_udp(id: UdpSubId, out: &mut Vec<UdpDatagram>) {
    if !is_ready() {
        return;
    }
    if let Some(st) = NET_STATE.lock().as_mut() {
        st.engine.drain_udp(id, out);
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
    st.engine
        .send_udp_batch(pinned_iface, dst_ip, dst_mac, src_port, dst_port, payloads)
}

/// Returns the primary interface, or `None` before the network starts and without an adapter.
pub fn desktop_link() -> Option<DesktopLink> {
    NET_STATE.lock().as_ref()?.engine.desktop_link()
}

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
    let primary_id = st.engine.router.primary_interface()?.id;
    let ntp = st.engine.iface_by_id(primary_id)?.dhcp_ntp;
    cranos_runtime::sntp::is_valid_unicast_ipv4(ntp).then_some(ntp)
}

pub fn interfaces_revision() -> u64 {
    NET_IFACE_REV.load(Ordering::Acquire)
}

pub fn interface_summaries() -> Vec<InterfaceUiSummary> {
    NET_STATE
        .lock()
        .as_ref()
        .map_or_else(Vec::new, |st| st.engine.interface_summaries())
}

/// Returns PCI `(bus, dev, func)` locations claimed by active kernel network interfaces.
/// Lock-free so it is safe to query from synchronous HTTP API handlers holding `NET_STATE`.
pub fn claimed_pci_bdfs() -> Vec<(u8, u8, u8)> {
    CLAIMED_NIC_BDFS.list()
}
