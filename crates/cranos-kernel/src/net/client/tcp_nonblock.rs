use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::compact_and_append_tx_buf;

use super::super::{NET_STATE, TCP_ACK, TCP_FIN, TCP_PSH, TCP_RST, cpu};
use super::pool::ClientTcpState;
use super::tcp_async::{AsyncTcpStream, InflightTx};

const MAX_CLIENT_TCP_TX_QUEUE: usize = 64 * 1024;
const TCP_TX_RTO_NS: u64 = 350_000_000;
const TCP_TX_MAX_RETRIES: u8 = 8;

/// Non-blocking TCP operation outcome for cooperative callers.
pub enum TcpNonblockErr {
    WouldBlock,
    TimedOut,
    Closed,
    Io(&'static str),
}

impl AsyncTcpStream {
    /// Advances queued outbound TCP segments and handles RTO retransmissions without blocking.
    /// Returns `Ok(true)` once all queued bytes have been acknowledged by the peer.
    pub fn poll_tx(&mut self) -> Result<bool, TcpNonblockErr> {
        if self.closed {
            return Err(TcpNonblockErr::Closed);
        }
        loop {
            let mut guard = NET_STATE.lock();
            let st = guard.as_mut().ok_or(TcpNonblockErr::Io("NIC missing"))?;
            let Some(pos) = st.client.tcp.iter().position(|s| s.id == self.id) else {
                return Err(TcpNonblockErr::Closed);
            };
            let iface = st.client.tcp[pos].tuple.iface;
            if !st
                .engine
                .router
                .interface(iface)
                .is_some_and(|i| i.is_routable())
            {
                return Err(TcpNonblockErr::Io("network interface link down"));
            }
            if let Some(mut inflight) = self.inflight {
                let slot = &st.client.tcp[pos];
                if slot.highest_ack.wrapping_sub(inflight.seg_end) < 0x8000_0000 {
                    self.tx_pos += inflight.len;
                    if self.tx_pos >= self.tx_buf.len() {
                        self.tx_buf.clear();
                        self.tx_pos = 0;
                    }
                    self.inflight = None;
                    continue;
                }
                if slot.peer_closed {
                    return Err(TcpNonblockErr::Closed);
                }
                let now = cpu::now_nanos();
                if now >= inflight.next_rto_ns {
                    if inflight.retries >= TCP_TX_MAX_RETRIES {
                        return Err(TcpNonblockErr::TimedOut);
                    }
                    let tuple = slot.tuple;
                    let pseq = slot.peer_seq;
                    let end = self.tx_pos + inflight.len;
                    st.send_tcp_on(
                        tuple,
                        inflight.seg_seq,
                        pseq,
                        inflight.flags,
                        &self.tx_buf[self.tx_pos..end],
                    );
                    inflight.retries += 1;
                    inflight.next_rto_ns = now.saturating_add(TCP_TX_RTO_NS);
                    self.inflight = Some(inflight);
                }
                return Ok(false);
            }
            if self.tx_pos >= self.tx_buf.len() {
                return Ok(true);
            }
            if st.client.tcp[pos].peer_closed {
                return Err(TcpNonblockErr::Closed);
            }
            let (tuple, seg_seq, seg_end, take, flags, pseq) = {
                let slot = &mut st.client.tcp[pos];
                let take = (self.tx_buf.len() - self.tx_pos).min(slot.peer_mss);
                let seg_seq = slot.our_seq;
                let seg_end = seg_seq.wrapping_add(take as u32);
                let flags = if self.tx_pos + take >= self.tx_buf.len() {
                    TCP_ACK | TCP_PSH
                } else {
                    TCP_ACK
                };
                slot.our_seq = seg_end;
                (slot.tuple, seg_seq, seg_end, take, flags, slot.peer_seq)
            };
            st.send_tcp_on(
                tuple,
                seg_seq,
                pseq,
                flags,
                &self.tx_buf[self.tx_pos..self.tx_pos + take],
            );
            self.inflight = Some(InflightTx {
                seg_seq,
                seg_end,
                len: take,
                flags,
                next_rto_ns: cpu::now_nanos().saturating_add(TCP_TX_RTO_NS),
                retries: 0,
            });
            return Ok(false);
        }
    }

    /// Buffers outbound bytes up to the bounded send queue and immediately sends the next segment.
    pub fn try_write_nonblocking(&mut self, data: &[u8]) -> Result<usize, TcpNonblockErr> {
        let _ = self.poll_tx()?;
        if data.is_empty() {
            return Ok(0);
        }
        let accept = compact_and_append_tx_buf(
            &mut self.tx_buf,
            &mut self.tx_pos,
            data,
            MAX_CLIENT_TCP_TX_QUEUE,
            16_384,
        )
        .ok_or(TcpNonblockErr::WouldBlock)?;
        let _ = self.poll_tx()?;
        Ok(accept)
    }

    /// Reads already-buffered bytes without blocking. Returns `Ok(None)` when no data is ready
    /// and `Ok(Some(0))` on clean EOF.
    pub fn try_read_nonblocking(&mut self, out: &mut [u8]) -> Result<Option<usize>, &'static str> {
        let _ = self.poll_tx();
        if out.is_empty() || self.closed {
            return Ok(Some(0));
        }
        let mut guard = NET_STATE.lock();
        let st = guard.as_mut().ok_or("NIC missing")?;
        let Some(pos) = st.client.tcp.iter().position(|s| s.id == self.id) else {
            return Ok(Some(0));
        };
        let got = st.client.tcp[pos].take_rx(out);
        if got > 0 {
            return Ok(Some(got));
        }
        if st.client.tcp[pos].peer_closed {
            return Ok(Some(0));
        }
        let iface = st.client.tcp[pos].tuple.iface;
        if !st
            .engine
            .router
            .interface(iface)
            .is_some_and(|i| i.is_routable())
        {
            return Err("network interface link down");
        }
        Ok(None)
    }

    pub fn close(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        if let Some(st) = NET_STATE.lock().as_mut()
            && let Some(pos) = st.client.tcp.iter().position(|s| s.id == self.id)
        {
            let slot = st.client.tcp.swap_remove(pos);
            match slot.state {
                ClientTcpState::Established if !slot.peer_closed => {
                    st.send_tcp_on(
                        slot.tuple,
                        slot.our_seq,
                        slot.peer_seq,
                        TCP_ACK | TCP_FIN,
                        &[],
                    );
                }
                ClientTcpState::Connecting => {
                    st.send_tcp_on(slot.tuple, slot.isn.wrapping_add(1), 0, TCP_RST, &[]);
                }
                _ => {}
            }
        }
    }
}

impl Drop for AsyncTcpStream {
    fn drop(&mut self) {
        self.close();
    }
}
