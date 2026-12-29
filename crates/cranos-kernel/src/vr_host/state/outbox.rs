use alloc::vec::Vec;

use cranos_runtime::vr_host_hotpath::{ByteBufPool, UdpPacketArena};

use crate::net::{IfaceId, LinkKind, UdpDatagram, VrNetEvent};

pub(in crate::vr_host) enum Ipv4Outbound {
    TcpSend {
        conn_id: u32,
        data: Vec<u8>,
    },
    TcpClose {
        conn_id: u32,
    },
    UdpSend {
        iface: IfaceId,
        dst_ip: [u8; 4],
        dst_mac: Option<[u8; 6]>,
        src_port: u16,
        dst_port: u16,
        payload: Vec<u8>,
    },
    UdpSendBatch {
        iface: IfaceId,
        dst_ip: [u8; 4],
        dst_mac: Option<[u8; 6]>,
        src_port: u16,
        dst_port: u16,
        payloads: Vec<Vec<u8>>,
    },
}

pub(in crate::vr_host) struct Ipv4Outbox {
    pub(in crate::vr_host) items: Vec<Ipv4Outbound>,
    pub(in crate::vr_host) pkt_pool: ByteBufPool,
    pub(in crate::vr_host) batch_pool: Vec<Vec<Vec<u8>>>,
}

impl Ipv4Outbox {
    pub(in crate::vr_host) const fn new() -> Self {
        Self {
            items: Vec::new(),
            pkt_pool: ByteBufPool::new(128, 16_384),
            batch_pool: Vec::new(),
        }
    }

    pub(in crate::vr_host) fn push_tcp_slice(&mut self, conn_id: u32, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let buf = self.pkt_pool.take_copy(data);
        self.items
            .push(Ipv4Outbound::TcpSend { conn_id, data: buf });
    }

    pub(in crate::vr_host) fn push_tcp_close(&mut self, conn_id: u32) {
        self.items.push(Ipv4Outbound::TcpClose { conn_id });
    }

    pub(in crate::vr_host) fn push_udp_owned(
        &mut self,
        iface: IfaceId,
        dst_ip: [u8; 4],
        dst_mac: Option<[u8; 6]>,
        src_port: u16,
        dst_port: u16,
        payload: Vec<u8>,
    ) {
        self.items.push(Ipv4Outbound::UdpSend {
            iface,
            dst_ip,
            dst_mac,
            src_port,
            dst_port,
            payload,
        });
    }

    pub(in crate::vr_host) fn push_udp_arena(
        &mut self,
        iface: IfaceId,
        dst_ip: [u8; 4],
        dst_mac: Option<[u8; 6]>,
        src_port: u16,
        dst_port: u16,
        arena: &UdpPacketArena,
    ) {
        if arena.is_empty() {
            return;
        }
        let mut payloads = self.batch_pool.pop().unwrap_or_default();
        payloads.clear();
        if payloads.capacity() < arena.len() {
            payloads.reserve(arena.len() - payloads.len());
        }
        for pkt in arena.iter() {
            payloads.push(self.pkt_pool.take_copy(pkt));
        }
        self.items.push(Ipv4Outbound::UdpSendBatch {
            iface,
            dst_ip,
            dst_mac,
            src_port,
            dst_port,
            payloads,
        });
    }
}

pub(in crate::vr_host) struct PollIoScratch {
    pub(in crate::vr_host) ipv4_disc_udp: Vec<UdpDatagram>,
    pub(in crate::vr_host) ipv4_media_udp: Vec<UdpDatagram>,
    pub(in crate::vr_host) ipv4_events: Vec<VrNetEvent>,
    pub(in crate::vr_host) outbox: Ipv4Outbox,
}

impl PollIoScratch {
    pub(in crate::vr_host) const fn new() -> Self {
        Self {
            ipv4_disc_udp: Vec::new(),
            ipv4_media_udp: Vec::new(),
            ipv4_events: Vec::new(),
            outbox: Ipv4Outbox::new(),
        }
    }

    pub(in crate::vr_host) fn clear_bounded(&mut self) {
        self.ipv4_disc_udp.clear();
        if self.ipv4_disc_udp.capacity() > 64 {
            self.ipv4_disc_udp.shrink_to(64);
        }
        self.ipv4_media_udp.clear();
        if self.ipv4_media_udp.capacity() > 256 {
            self.ipv4_media_udp.shrink_to(256);
        }
        self.ipv4_events.clear();
        if self.ipv4_events.capacity() > 64 {
            self.ipv4_events.shrink_to(64);
        }
        self.outbox.items.clear();
        if self.outbox.items.capacity() > 64 {
            self.outbox.items.shrink_to(64);
        }
    }
}

impl Default for PollIoScratch {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::vr_host) enum PeerTransport {
    Ipv4 {
        iface: IfaceId,
        link_kind: LinkKind,
        conn_id: u32,
        peer_ip: [u8; 4],
        peer_mac: [u8; 6],
        udp_port: Option<u16>,
    },
    UsbIpv6 {
        conn_id: u32,
        peer_ip: [u8; 16],
        peer_mac: [u8; 6],
        udp_port: Option<u16>,
    },
}

impl PeerTransport {
    pub(in crate::vr_host) fn is_cable(self) -> bool {
        matches!(self, Self::UsbIpv6 { .. })
    }

    pub(in crate::vr_host) fn label(self) -> &'static str {
        match self {
            Self::Ipv4 { link_kind, .. } => link_kind.as_str(),
            Self::UsbIpv6 { .. } => "usb-ipv6",
        }
    }

    pub(in crate::vr_host) fn matches_ipv4_conn(self, conn_id: u32) -> bool {
        matches!(self, Self::Ipv4 { conn_id: c, .. } if c == conn_id)
    }

    pub(in crate::vr_host) fn matches_usb_conn(self, conn_id: u32) -> bool {
        matches!(self, Self::UsbIpv6 { conn_id: c, .. } if c == conn_id)
    }
}
