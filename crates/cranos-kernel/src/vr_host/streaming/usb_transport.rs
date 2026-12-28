use cranos_runtime::usb_ipv6::{UsbIpv6Event, UsbIpv6Stack};

use crate::kprintln;
use crate::net::{self, CRANVR_MEDIA_PORT, CRANVR_PORT};

use super::super::state::*;

impl VrHostState {
    pub(in crate::vr_host) fn poll_usb_transport(&mut self, now_ns: u64, outbox: &mut Ipv4Outbox) {
        let attached = net::usb::is_attached();
        if attached && self.usb_stack.is_none() {
            net::usb::set_host_active(true);
            let dev_mac = net::usb::device_mac();
            let stack = UsbIpv6Stack::new(dev_mac, CRANVR_PORT);
            let ip = stack.host_ip();
            kprintln!(
                "[vr] bare-metal USB 3.0 IPv6 link up ({:02x}{:02x}::{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x})",
                ip[0],
                ip[1],
                ip[8],
                ip[9],
                ip[10],
                ip[11],
                ip[12],
                ip[13],
                ip[14],
                ip[15]
            );
            self.usb_stack = Some(stack);
        } else if !attached && self.usb_stack.is_some() {
            kprintln!("[vr] USB 3.0 CDC-NCM detached");
            self.usb_stack = None;
            if self
                .session
                .as_ref()
                .is_some_and(|s| s.transport.is_cable())
            {
                self.teardown_session("USB cable detached", now_ns, outbox);
            }
            return;
        }

        let mut events = core::mem::take(&mut self.usb_events_scratch);
        events.clear();
        if let Some(stack) = self.usb_stack.as_mut() {
            for _ in 0..128 {
                let Some(frame) = net::usb::host_recv() else {
                    break;
                };
                stack.handle_frame(&frame, now_ns);
            }
            stack.poll_timers(now_ns);
            while let Some(ev) = stack.pop_event() {
                events.push(ev);
            }
        }

        for ev in events.drain(..) {
            match ev {
                UsbIpv6Event::Udp {
                    src_ip,
                    src_mac,
                    src_port,
                    dst_port,
                    payload,
                } => {
                    if dst_port == CRANVR_PORT {
                        self.handle_discovery_udp_usb(src_ip, src_mac, src_port, &payload);
                    } else if dst_port == CRANVR_MEDIA_PORT {
                        self.feed_session_udp_usb(
                            src_ip, src_mac, src_port, payload, now_ns, outbox,
                        );
                    }
                }
                UsbIpv6Event::TcpAccepted {
                    conn_id,
                    peer_ip,
                    peer_mac,
                    ..
                } => {
                    self.accept_transport_conn(
                        PeerTransport::UsbIpv6 {
                            conn_id,
                            peer_ip,
                            peer_mac,
                            udp_port: None,
                        },
                        now_ns,
                        outbox,
                    );
                }
                UsbIpv6Event::TcpData { conn_id, data } => {
                    self.feed_session_tcp(|tr| tr.matches_usb_conn(conn_id), &data, now_ns, outbox);
                }
                UsbIpv6Event::TcpClosed { conn_id } => {
                    if self
                        .session
                        .as_ref()
                        .is_some_and(|s| s.transport.matches_usb_conn(conn_id))
                    {
                        self.teardown_session("USB TCP closed", now_ns, outbox);
                    }
                }
            }
        }
        if events.capacity() > 128 {
            events.shrink_to(128);
        }
        self.usb_events_scratch = events;

        self.flush_usb_tx();
    }

    pub(in crate::vr_host) fn flush_usb_tx(&mut self) {
        if let Some(stack) = self.usb_stack.as_mut() {
            net::usb::flush_tx(stack);
        }
    }
}
