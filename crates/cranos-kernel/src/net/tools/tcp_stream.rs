use alloc::string::String;

use cranos_net::device::{BUF_SIZE, TcpTuple as NetTcpTuple};
use cranos_net::tcp_stream::{HandshakeStep, TCP_SYN_MSS_OPT, TcpStreamCore, classify_syn_reply};
use cranos_net::wire::{TCP_ACK, TCP_FIN, TCP_SYN};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    write_net_arp_resolve_err_into, write_net_tcp_refused_err_into, write_net_tcp_timeout_err_into,
};

use crate::cpu;
use crate::fb;

use super::super::stack::{NET_STATE, is_ready};

/// Blocking bare-metal outbound TCP stream pinned to its egress interface, with ACK/retransmit and out-of-order reassembly.
pub struct NetTcpStream {
    core: TcpStreamCore,
}

impl NetTcpStream {
    pub fn connect(dst_ip: [u8; 4], dport: u16, timeout_ms: u64) -> Result<Self, String> {
        if !is_ready() {
            return Err(String::from("no Ethernet NIC ready"));
        }
        let mut guard = NET_STATE.lock();
        let st = guard.as_mut().ok_or_else(|| String::from("NIC missing"))?;
        let (route, dst_mac) = st
            .resolve_route_and_mac(None, dst_ip, 1200)
            .ok_or_else(|| {
                let mut msg = String::with_capacity(40);
                write_net_arp_resolve_err_into(dst_ip, &mut msg);
                msg
            })?;
        let sport = st.engine.alloc_ephemeral_port();
        let isn = 0x3900_0000u32.wrapping_add((cpu::now_nanos() as u32) & 0x00FF_FFFF);
        let tuple = NetTcpTuple {
            iface: route.iface,
            local_ip: route.local_ip,
            local_port: sport,
            peer_mac: dst_mac,
            peer_ip: dst_ip,
            peer_port: dport,
        };
        st.engine
            .send_tcp_opts_on(tuple, isn, 0, TCP_SYN, &TCP_SYN_MSS_OPT, &[]);

        let t0 = cpu::now_nanos();
        let dl = t0 + timeout_ms.clamp(500, 15_000) * 1_000_000;
        let mut next_retry = t0 + 600_000_000;
        let mut buf = [0u8; BUF_SIZE];
        while cpu::now_nanos() < dl {
            let now = cpu::now_nanos();
            if now >= next_retry {
                st.engine
                    .send_tcp_opts_on(tuple, isn, 0, TCP_SYN, &TCP_SYN_MSS_OPT, &[]);
                next_retry = now + 800_000_000;
            }
            if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                let f = &buf[..n];
                if rx_iface == tuple.iface {
                    match classify_syn_reply(f, dst_ip, dport, sport) {
                        HandshakeStep::Established { peer_seq, peer_mss } => {
                            let our_seq = isn.wrapping_add(1);
                            st.engine
                                .send_tcp_on(tuple, our_seq, peer_seq, TCP_ACK, &[]);
                            return Ok(Self {
                                core: TcpStreamCore::established(
                                    tuple, our_seq, peer_seq, peer_mss,
                                ),
                            });
                        }
                        HandshakeStep::Refused => {
                            let mut msg = String::with_capacity(48);
                            write_net_tcp_refused_err_into(dst_ip, dport, &mut msg);
                            return Err(msg);
                        }
                        HandshakeStep::Ignored => {}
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

    pub fn write_all(&mut self, data: &[u8]) -> Result<(), String> {
        if self.core.is_closed() || self.core.is_peer_closed() {
            return Err(String::from("TCP stream closed"));
        }
        let mut guard = NET_STATE.lock();
        let st = guard.as_mut().ok_or_else(|| String::from("NIC missing"))?;
        if !st
            .engine
            .router
            .interface(self.core.tuple.iface)
            .is_some_and(|i| i.is_routable())
        {
            return Err(String::from("network interface link down"));
        }
        let mut off = 0usize;
        let mut buf = [0u8; BUF_SIZE];
        while off < data.len() {
            let (seg_seq, seg_end, flags, chunk) = self.core.next_tx_chunk(data, off);
            let mut acked = false;
            for _attempt in 0..8 {
                st.engine
                    .send_tcp_on(self.core.tuple, seg_seq, self.core.peer_seq, flags, chunk);
                let rto = cpu::now_nanos() + 350_000_000;
                while cpu::now_nanos() < rto {
                    if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                        let f = &buf[..n];
                        if rx_iface == self.core.tuple.iface
                            && let Some(tcp) = self.core.match_eth_frame(f)
                        {
                            let res = self.core.ingest_tcp(tcp);
                            if res.need_ack {
                                st.engine.send_tcp_on(
                                    self.core.tuple,
                                    self.core.our_seq,
                                    self.core.peer_seq,
                                    TCP_ACK,
                                    &[],
                                );
                            }
                            if let Some(ack) = res.ack
                                && TcpStreamCore::ack_covers(ack, seg_end)
                            {
                                acked = true;
                                break;
                            }
                            if self.core.is_peer_closed() {
                                return Err(String::from("TCP peer reset during write"));
                            }
                            continue;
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
            off += chunk.len();
        }
        Ok(())
    }

    pub fn read(&mut self, out: &mut [u8], timeout_ms: u64) -> Result<usize, String> {
        if out.is_empty() {
            return Ok(0);
        }
        let buffered = self.core.read_buffered(out);
        if buffered > 0 {
            return Ok(buffered);
        }
        if self.core.is_peer_closed() || self.core.is_closed() {
            return Ok(0);
        }
        let mut guard = NET_STATE.lock();
        let st = guard.as_mut().ok_or_else(|| String::from("NIC missing"))?;
        if !st
            .engine
            .router
            .interface(self.core.tuple.iface)
            .is_some_and(|i| i.is_routable())
        {
            return Err(String::from("network interface link down"));
        }
        let dl = cpu::now_nanos() + timeout_ms.clamp(200, 15_000) * 1_000_000;
        let mut buf = [0u8; BUF_SIZE];
        while cpu::now_nanos() < dl {
            if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                let f = &buf[..n];
                if rx_iface == self.core.tuple.iface
                    && let Some(tcp) = self.core.match_eth_frame(f)
                {
                    let res = self.core.ingest_tcp(tcp);
                    if res.need_ack {
                        st.engine.send_tcp_on(
                            self.core.tuple,
                            self.core.our_seq,
                            self.core.peer_seq,
                            TCP_ACK,
                            &[],
                        );
                    }
                    let got = self.core.read_buffered(out);
                    if got > 0 {
                        return Ok(got);
                    }
                    if self.core.is_peer_closed() {
                        return Ok(0);
                    }
                    continue;
                }
                st.handle_background_frame(rx_iface, f);
            }
            fb::pump_live_without_net();
            core::hint::spin_loop();
        }
        Err(String::from("TCP read timed out"))
    }

    pub fn close(&mut self) {
        if !self.core.mark_closed() {
            return;
        }
        if let Some(st) = NET_STATE.lock().as_mut() {
            st.engine.send_tcp_on(
                self.core.tuple,
                self.core.our_seq,
                self.core.peer_seq,
                TCP_ACK | TCP_FIN,
                &[],
            );
            self.core.advance_fin_seq();
        }
    }
}

impl Drop for NetTcpStream {
    fn drop(&mut self) {
        self.close();
    }
}
