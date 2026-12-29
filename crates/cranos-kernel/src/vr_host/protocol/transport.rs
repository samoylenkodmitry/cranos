use alloc::vec::Vec;

use cranos_runtime::kernel_system_ui_vr_host_hotpath::with_display_prefixed;
use cranvr_proto::discovery::{Answer, DEFAULT_PORT};
use cranvr_proto::message::{HostDatagram, RejectReason};
use cranvr_proto::session::HostSessionCore;

use crate::kprintln;
use crate::net::{CRANVR_PORT, IfaceId, UdpDatagram};

use super::super::state::*;

impl VrHostState {
    pub(in crate::vr_host) fn handle_discovery_udp_ipv4(
        &mut self,
        iface: IfaceId,
        src_ip: [u8; 4],
        src_mac: [u8; 6],
        src_port: u16,
        payload: &[u8],
        outbox: &mut Ipv4Outbox,
    ) {
        let Some(reply) =
            Answer::reply_to(payload, DEFAULT_PORT, self.fingerprint(), HOST_DISPLAY_NAME)
        else {
            return;
        };
        self.discovery_replies = self.discovery_replies.wrapping_add(1);
        if let Some(sess) = self.session.as_mut() {
            sess.discovery_replies_session = sess.discovery_replies_session.wrapping_add(1);
        }
        outbox.push_udp_owned(iface, src_ip, Some(src_mac), CRANVR_PORT, src_port, reply);
    }

    pub(in crate::vr_host) fn handle_discovery_udp_usb(
        &mut self,
        src_ip: [u8; 16],
        src_mac: [u8; 6],
        src_port: u16,
        payload: &[u8],
    ) {
        let Some(reply) =
            Answer::reply_to(payload, DEFAULT_PORT, self.fingerprint(), HOST_DISPLAY_NAME)
        else {
            return;
        };
        self.discovery_replies = self.discovery_replies.wrapping_add(1);
        self.send_usb_udp(src_ip, src_mac, CRANVR_PORT, src_port, &[reply]);
    }

    pub(in crate::vr_host) fn accept_transport_conn(
        &mut self,
        transport: PeerTransport,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        if self.session.is_some() {
            kprintln!(
                "[vr] rejecting extra {} connection while session active",
                transport.label()
            );
            let mut rejector = HostSessionCore::new(self.identity_clone(), true);
            let mut out = core::mem::take(&mut self.tcp_scratch);
            out.clear();
            rejector.reject(RejectReason::Busy, &mut out);
            self.emit_tcp_slice_to_peer(transport, &out, now_ns, outbox);
            self.reclaim_tcp_scratch(out);
            self.close_peer(transport, now_ns, outbox);
            return;
        }
        kprintln!("[vr] accepted {} TCP control connection", transport.label());
        self.session = Some(ActiveSession::new(transport, self.identity_clone()));
    }

    pub(in crate::vr_host) fn feed_session_tcp(
        &mut self,
        transport_match: impl Fn(PeerTransport) -> bool,
        bytes: &[u8],
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let matches = self
            .session
            .as_ref()
            .is_some_and(|s| transport_match(s.transport));
        if !matches {
            return;
        }
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let (transport, events_res) = {
            let sess = self.session.as_mut().expect("checked");
            let tr = sess.transport;
            let res = sess.core.feed_tcp(bytes, &mut out_tcp);
            (tr, res)
        };
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
        match events_res {
            Ok(events) => {
                for ev in events {
                    self.handle_session_event(ev, now_ns, outbox);
                    if self.session.is_none() {
                        break;
                    }
                }
            }
            Err(err) => {
                with_display_prefixed::<192, _, _>("protocol error: ", &err, |reason| {
                    self.teardown_session(reason, now_ns, outbox);
                });
            }
        }
    }

    pub(in crate::vr_host) fn feed_session_udp_ipv4(
        &mut self,
        dgram: UdpDatagram,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let UdpDatagram {
            iface,
            src_ip,
            src_mac,
            src_port,
            mut payload,
            ..
        } = dgram;
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let ev = {
            let Some(sess) = self.session.as_mut() else {
                self.reclaim_tcp_scratch(out_tcp);
                return;
            };
            let PeerTransport::Ipv4 {
                iface: sess_iface,
                peer_ip,
                ..
            } = sess.transport
            else {
                self.reclaim_tcp_scratch(out_tcp);
                return;
            };
            if sess_iface != iface || peer_ip != src_ip {
                self.reclaim_tcp_scratch(out_tcp);
                return;
            }
            let ev = match sess.core.feed_udp(&mut payload, &mut out_tcp) {
                Ok(ev) => ev,
                Err(_) => {
                    self.reclaim_tcp_scratch(out_tcp);
                    return;
                }
            };
            if let PeerTransport::Ipv4 {
                peer_mac: pm,
                udp_port,
                ..
            } = &mut sess.transport
            {
                *pm = src_mac;
                *udp_port = Some(src_port);
            }
            (sess.transport, ev)
        };
        let (transport, ev) = ev;
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
        if let Some(event) = ev {
            self.handle_session_event(event, now_ns, outbox);
        }
    }

    pub(in crate::vr_host) fn feed_session_udp_usb(
        &mut self,
        src_ip: [u8; 16],
        src_mac: [u8; 6],
        src_port: u16,
        mut payload: Vec<u8>,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let ev = {
            let Some(sess) = self.session.as_mut() else {
                self.reclaim_tcp_scratch(out_tcp);
                return;
            };
            let PeerTransport::UsbIpv6 { peer_ip, .. } = sess.transport else {
                self.reclaim_tcp_scratch(out_tcp);
                return;
            };
            if peer_ip != src_ip {
                self.reclaim_tcp_scratch(out_tcp);
                return;
            }
            let ev = match sess.core.feed_udp(&mut payload, &mut out_tcp) {
                Ok(ev) => ev,
                Err(_) => {
                    self.reclaim_tcp_scratch(out_tcp);
                    return;
                }
            };
            if let PeerTransport::UsbIpv6 {
                peer_mac: pm,
                udp_port,
                ..
            } = &mut sess.transport
            {
                *pm = src_mac;
                *udp_port = Some(src_port);
            }
            (sess.transport, ev)
        };
        let (transport, ev) = ev;
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
        if let Some(event) = ev {
            self.handle_session_event(event, now_ns, outbox);
        }
    }

    pub(in crate::vr_host) fn send_host_datagram(
        &mut self,
        dg: &HostDatagram,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let mut udp_arena = core::mem::take(&mut self.udp_arena);
        udp_arena.clear();
        let transport = {
            let Some(sess) = self.session.as_mut() else {
                self.tcp_scratch = out_tcp;
                self.udp_arena = udp_arena;
                return;
            };
            if sess
                .core
                .send_datagram(dg, &mut out_tcp, |raw| udp_arena.push(raw))
                .is_err()
            {
                self.tcp_scratch = out_tcp;
                self.udp_arena = udp_arena;
                return;
            }
            sess.transport
        };
        self.emit_udp_arena_to_peer(transport, &udp_arena, outbox);
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        udp_arena.clear_bounded(256 * 1024, 512);
        self.udp_arena = udp_arena;
        self.reclaim_tcp_scratch(out_tcp);
    }
}
