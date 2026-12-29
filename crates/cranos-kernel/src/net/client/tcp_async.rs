use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::checkpoint;
use cranos_runtime::kernel_client_tasks_tray_hotpath::TcpOooQueue;
use cranos_runtime::kernel_core_loop_hotpath::write_tcp_endpoint_error_into;

use super::super::{NET_STATE, TCP_ACK, TCP_MSS, TCP_PSH, TCP_SYN, TcpTuple, cpu, is_ready};
use super::arp::resolve_route_and_mac_async;
use super::pool::{ClientTcpSlot, ClientTcpState, MAX_CLIENT_TCP};

#[derive(Clone, Copy)]
pub(super) struct InflightTx {
    pub(super) seg_seq: u32,
    pub(super) seg_end: u32,
    pub(super) len: usize,
    pub(super) flags: u8,
    pub(super) next_rto_ns: u64,
    pub(super) retries: u8,
}

/// Non-blocking outbound bare-metal TCP stream driven cooperatively across desktop frames.
pub struct AsyncTcpStream {
    pub(super) id: u64,
    pub(super) timeout_ms: u64,
    pub(super) closed: bool,
    pub(super) tx_buf: Vec<u8>,
    pub(super) tx_pos: usize,
    pub(super) inflight: Option<InflightTx>,
}

impl AsyncTcpStream {
    pub async fn connect(dst_ip: [u8; 4], dport: u16, timeout_ms: u64) -> Result<Self, String> {
        if !is_ready() {
            return Err(String::from("no Ethernet NIC ready"));
        }
        let (route, dst_mac) = resolve_route_and_mac_async(None, dst_ip, 1200)
            .await
            .map_err(|_| {
                let mut msg = String::with_capacity(48);
                write_tcp_endpoint_error_into(&mut msg, "ARP resolve failed for ", dst_ip, None);
                msg
            })?;

        let syn_opts = [2u8, 4, 0x05, 0xB4]; // MSS = 1460
        let (id, tuple, isn) = {
            let mut guard = NET_STATE.lock();
            let st = guard.as_mut().ok_or_else(|| String::from("NIC missing"))?;
            if st.client.tcp.len() >= MAX_CLIENT_TCP {
                return Err(String::from("too many concurrent outbound TCP connections"));
            }
            let id = st.client.alloc_id();
            let sport = st.engine.alloc_ephemeral_port();
            let isn = 0x3900_0000u32
                .wrapping_add((cpu::now_nanos() as u32) & 0x00FF_FFFF)
                .wrapping_add((id as u32).wrapping_mul(65537));
            let tuple = TcpTuple {
                iface: route.iface,
                local_ip: route.local_ip,
                local_port: sport,
                peer_mac: dst_mac,
                peer_ip: dst_ip,
                peer_port: dport,
            };
            st.client.tcp.push(ClientTcpSlot {
                id,
                tuple,
                state: ClientTcpState::Connecting,
                isn,
                our_seq: isn,
                highest_ack: isn,
                peer_seq: 0,
                peer_mss: TCP_MSS,
                rx_buf: Vec::new(),
                rx_pos: 0,
                ooo: TcpOooQueue::new(),
                fin_seq: None,
                peer_closed: false,
            });
            st.send_tcp_opts_on(tuple, isn, 0, TCP_SYN, &syn_opts, &[]);
            (id, tuple, isn)
        };

        let stream = Self {
            id,
            timeout_ms,
            closed: false,
            tx_buf: Vec::new(),
            tx_pos: 0,
            inflight: None,
        };
        let t0 = cpu::now_nanos();
        let dl = t0.saturating_add(timeout_ms.clamp(500, 15_000) * 1_000_000);
        let mut next_retry = t0.saturating_add(600_000_000);
        loop {
            checkpoint().await;
            let now = cpu::now_nanos();
            {
                let mut guard = NET_STATE.lock();
                let st = guard.as_mut().ok_or_else(|| String::from("NIC missing"))?;
                let slot = st
                    .client
                    .tcp
                    .iter()
                    .find(|s| s.id == stream.id)
                    .ok_or_else(|| String::from("TCP slot missing"))?;
                match slot.state {
                    ClientTcpState::Established => return Ok(stream),
                    ClientTcpState::Refused => {
                        let mut msg = String::with_capacity(56);
                        write_tcp_endpoint_error_into(
                            &mut msg,
                            "TCP connection refused by ",
                            dst_ip,
                            Some(dport),
                        );
                        return Err(msg);
                    }
                    ClientTcpState::Connecting => {}
                }
                if now >= next_retry && now < dl {
                    st.send_tcp_opts_on(tuple, isn, 0, TCP_SYN, &syn_opts, &[]);
                    next_retry = now.saturating_add(800_000_000);
                }
            }
            if now >= dl {
                let mut msg = String::with_capacity(56);
                write_tcp_endpoint_error_into(
                    &mut msg,
                    "TCP connect timeout to ",
                    dst_ip,
                    Some(dport),
                );
                return Err(msg);
            }
        }
    }

    pub async fn write_all_async(&mut self, data: &[u8]) -> Result<(), String> {
        if self.closed {
            return Err(String::from("TCP stream closed"));
        }
        let mut off = 0usize;
        while off < data.len() {
            let (tuple, seg_seq, seg_end, take, flags) = {
                let mut guard = NET_STATE.lock();
                let st = guard.as_mut().ok_or_else(|| String::from("NIC missing"))?;
                let pos = st
                    .client
                    .tcp
                    .iter()
                    .position(|s| s.id == self.id)
                    .ok_or_else(|| String::from("TCP stream closed"))?;
                let iface = st.client.tcp[pos].tuple.iface;
                if !st
                    .engine
                    .router
                    .interface(iface)
                    .is_some_and(|i| i.is_routable())
                {
                    return Err(String::from("network interface link down"));
                }
                let slot = &mut st.client.tcp[pos];
                if slot.peer_closed {
                    return Err(String::from("TCP stream closed"));
                }
                let take = (data.len() - off).min(slot.peer_mss);
                let seg_seq = slot.our_seq;
                let seg_end = seg_seq.wrapping_add(take as u32);
                let flags = if off + take >= data.len() {
                    TCP_ACK | TCP_PSH
                } else {
                    TCP_ACK
                };
                slot.our_seq = seg_end;
                let tuple = slot.tuple;
                let pseq = slot.peer_seq;
                st.send_tcp_on(tuple, seg_seq, pseq, flags, &data[off..off + take]);
                (tuple, seg_seq, seg_end, take, flags)
            };

            let mut acked = false;
            for attempt in 0..8 {
                if attempt > 0 {
                    let mut guard = NET_STATE.lock();
                    let st = guard.as_mut().ok_or_else(|| String::from("NIC missing"))?;
                    let Some(slot) = st.client.tcp.iter().find(|s| s.id == self.id) else {
                        return Err(String::from("TCP stream closed"));
                    };
                    if slot.peer_closed {
                        return Err(String::from("TCP peer reset during write"));
                    }
                    let pseq = slot.peer_seq;
                    st.send_tcp_on(tuple, seg_seq, pseq, flags, &data[off..off + take]);
                }
                let rto = cpu::now_nanos().saturating_add(350_000_000);
                loop {
                    checkpoint().await;
                    let now = cpu::now_nanos();
                    {
                        let guard = NET_STATE.lock();
                        let st = guard.as_ref().ok_or_else(|| String::from("NIC missing"))?;
                        let Some(slot) = st.client.tcp.iter().find(|s| s.id == self.id) else {
                            return Err(String::from("TCP stream closed"));
                        };
                        if !st
                            .engine
                            .router
                            .interface(slot.tuple.iface)
                            .is_some_and(|i| i.is_routable())
                        {
                            return Err(String::from("network interface link down"));
                        }
                        if slot.highest_ack.wrapping_sub(seg_end) < 0x8000_0000 {
                            acked = true;
                            break;
                        }
                        if slot.peer_closed {
                            return Err(String::from("TCP peer reset during write"));
                        }
                    }
                    if now >= rto {
                        break;
                    }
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

    pub async fn read_async(&mut self, out: &mut [u8]) -> Result<usize, String> {
        if out.is_empty() || self.closed {
            return Ok(0);
        }
        let dl = cpu::now_nanos().saturating_add(self.timeout_ms.clamp(200, 15_000) * 1_000_000);
        loop {
            {
                let mut guard = NET_STATE.lock();
                let st = guard.as_mut().ok_or_else(|| String::from("NIC missing"))?;
                let Some(pos) = st.client.tcp.iter().position(|s| s.id == self.id) else {
                    return Ok(0);
                };
                let got = st.client.tcp[pos].take_rx(out);
                if got > 0 {
                    return Ok(got);
                }
                if st.client.tcp[pos].peer_closed {
                    return Ok(0);
                }
                let iface = st.client.tcp[pos].tuple.iface;
                if !st
                    .engine
                    .router
                    .interface(iface)
                    .is_some_and(|i| i.is_routable())
                {
                    return Err(String::from("network interface link down"));
                }
            }
            if cpu::now_nanos() >= dl {
                return Err(String::from("TCP read timed out"));
            }
            checkpoint().await;
        }
    }
}
