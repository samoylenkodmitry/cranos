use alloc::string::String;

use cranos_net::device::{BUF_SIZE, TcpTuple as NetTcpTuple};
use cranos_runtime::net_iface::{EgressRoute, IfaceId};

use crate::cpu;

use super::super::listener::TcpTuple;
use super::state::NetStack;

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

impl NetStack {
    pub(in crate::net) fn send_eth_on(
        &mut self,
        iface: IfaceId,
        dst_mac: [u8; 6],
        eth_type: u16,
        payload: &[u8],
    ) -> bool {
        self.engine.send_eth_on(iface, dst_mac, eth_type, payload)
    }

    pub(in crate::net) fn send_arp_on(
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

    pub(in crate::net) fn send_ipv4_raw_on(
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
    pub(in crate::net) fn send_udp_on(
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

    pub(in crate::net) fn flush_tx_on(&mut self, iface: IfaceId) {
        self.engine.flush_tx_on(iface);
    }

    pub(in crate::net) fn send_tcp_on(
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

    pub(in crate::net) fn send_tcp_queued_on(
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

    pub(in crate::net) fn send_tcp_opts_on(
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

    pub(in crate::net) fn recv_frame_any(&mut self, out: &mut [u8]) -> Option<(IfaceId, usize)> {
        self.engine.recv_frame_any(out)
    }

    pub(in crate::net) fn resolve_route_and_mac(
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

    pub(in crate::net) fn write_interfaces_json_into(&self, out: &mut String) {
        self.engine.write_interfaces_json_into(out);
    }

    pub(in crate::net) fn write_api_net_json_into(&self, out: &mut String) {
        self.engine
            .write_api_net_json_into(crate::idt::net_rx_irq_total(), out);
    }
}
