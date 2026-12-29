use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_net::device::{MAX_VR_EVENTS, VR_TCP_MAX_TX_BUF, VrNetEvent};
use cranos_runtime::net_iface::{IfaceId, LinkKind};

use super::super::listener::{ApiConnState, ConnKind};
use super::super::stack::{NET_STATE, NetStack, is_ready, udp_send_batch};

// Read by /vr/status while NET_STATE may already be held. Count local
// acceptance at the NIC, separately from receiver-reported packet loss.
static VR_UDP_ATTEMPTED: AtomicU64 = AtomicU64::new(0);
static VR_UDP_REJECTED: AtomicU64 = AtomicU64::new(0);

impl NetStack {
    fn push_vr_event(&mut self, ev: VrNetEvent) {
        if self.vr_events.len() < MAX_VR_EVENTS {
            self.vr_events.push_back(ev);
        }
    }

    pub(in crate::net) fn on_vr_accept(&mut self, idx: usize) {
        let id = self.next_vr_conn_id;
        self.next_vr_conn_id = self.next_vr_conn_id.wrapping_add(1).max(1);
        let iface = self.api_conns[idx].tuple.iface;
        let link_kind = self
            .engine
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

    pub(in crate::net) fn on_vr_rx(&mut self, idx: usize) {
        let c = &mut self.api_conns[idx];
        if c.vr_conn_id == 0 || c.rx_buf.is_empty() {
            return;
        }
        let conn_id = c.vr_conn_id;
        let data = core::mem::take(&mut c.rx_buf);
        self.push_vr_event(VrNetEvent::TcpData { conn_id, data });
    }

    pub(in crate::net) fn on_vr_close(&mut self, idx: usize) {
        let c = &mut self.api_conns[idx];
        if c.kind == ConnKind::CranVr && c.vr_conn_id != 0 {
            let conn_id = core::mem::replace(&mut c.vr_conn_id, 0);
            self.push_vr_event(VrNetEvent::TcpClosed { conn_id });
        }
    }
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
