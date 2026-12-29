use cranos_net::device::BUF_SIZE;
use cranos_net::engine::RxDispatch;
use cranos_net::wire::{
    ETH_TYPE_IPV4, IP_PROTO_ICMP, IP_PROTO_TCP, IP_PROTO_UDP, parse_ipv4_packet,
};
use cranos_runtime::net_iface::IfaceId;

use crate::cpu;

use super::super::guest;
use super::state::NetStack;

impl NetStack {
    pub(in crate::net) fn pump_guest_rx_ap(&mut self, budget: usize) {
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

    pub(in crate::net) fn handle_background_frame(&mut self, iface: IfaceId, frame: &[u8]) {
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
