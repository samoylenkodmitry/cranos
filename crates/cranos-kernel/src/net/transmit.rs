//! The host tests exercise the same transmit loop with a simulated NIC.
use super::{NetStack, TCP_ACK, TCP_MSS, TCP_PSH, listener::Recovery};

const TCP_MAX_INFLIGHT: usize = 256 * 1024;
const TCP_RTO_NS: u64 = 150_000_000;

impl NetStack {
    pub(super) fn send_queued(&mut self, idx: usize, now: u64) {
        let c = &mut self.api_conns[idx];
        if c.tx_acked >= c.tx_buf.len() {
            return;
        }
        let timeout = now.saturating_sub(c.last_tx_ns) >= TCP_RTO_NS;
        if timeout && c.tx_sent > c.tx_acked {
            // Keep the timeout fallback for a lost retry or too few duplicate ACKs.
            c.tx_sent = c.tx_acked;
            c.recovery = Recovery::Counting(0);
        }
        let window = (c.peer_wnd as usize).min(TCP_MAX_INFLIGHT);
        let mss = c.peer_mss.clamp(536, TCP_MSS);
        for _ in 0..64 {
            let c = &self.api_conns[idx];
            let flight = c.tx_sent - c.tx_acked;
            let (offset, len) = match c.recovery {
                // Let the receiver acknowledge the retry before sending new bytes.
                Recovery::Sent => return,
                Recovery::Pending => (c.tx_acked, flight.min(window).min(mss)),
                Recovery::Counting(_) if window == 0 && flight == 0 && timeout => {
                    // A zero-window probe sends one byte per timeout.
                    (c.tx_sent, 1)
                }
                Recovery::Counting(_) => {
                    let remaining = c.tx_buf.len() - c.tx_sent;
                    (
                        c.tx_sent,
                        remaining.min(window.saturating_sub(flight)).min(mss),
                    )
                }
            };
            if len == 0 {
                return;
            }
            let seq = c.our_una.wrapping_add((offset - c.tx_acked) as u32);
            let burst_end = offset + len == c.tx_buf.len() || offset + len == c.tx_acked + window;
            let flags = if window > 0 && burst_end {
                TCP_ACK | TCP_PSH
            } else {
                TCP_ACK
            };
            let mut data = [0u8; TCP_MSS];
            data[..len].copy_from_slice(&c.tx_buf[offset..offset + len]);
            if !self.send_tcp_on(c.tuple, seq, c.peer_seq, flags, &data[..len]) {
                // A busy NIC leaves the same segment pending for the next poll.
                return;
            }
            let c = &mut self.api_conns[idx];
            c.last_tx_ns = now;
            if matches!(c.recovery, Recovery::Pending) {
                // Keep tx_sent at the end of the flight. The next ACK can
                // cover all the data already buffered beyond the gap.
                c.recovery = Recovery::Sent;
                return;
            }
            c.tx_sent += len;
        }
    }
}
