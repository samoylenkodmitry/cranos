use cranos_runtime::kernel_client_tasks_tray_hotpath::parse_tcp_mss_opt;
use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::{
    TcpClientRxDecision, plan_tcp_client_rx_data, tcp_client_ack_advances,
};
use cranos_runtime::net_iface::IfaceId;
use cranos_runtime::net_tasks::parse_dns_a_record;
use cranos_runtime::sntp;

use super::super::{NetStack, TCP_ACK, TCP_FIN, TCP_MSS, TCP_RST, TCP_SYN};
use super::pool::{ClientTcpState, MAX_CLIENT_TCP_RX_BYTES};

impl NetStack {
    pub(in crate::net) fn handle_client_dns(&mut self, iface: IfaceId, udp: &[u8]) -> bool {
        if self.client.dns.is_empty() || udp.len() < 8 + 12 {
            return false;
        }
        let dport = u16::from_be_bytes([udp[2], udp[3]]);
        let dns_p = &udp[8..];
        let mut matched = false;
        self.client.dns.for_each_mut(|slot| {
            if slot.iface == iface && slot.sport == dport {
                matched = true;
                if slot.result.is_none()
                    && let Some(res) = parse_dns_a_record(slot.txid, dns_p)
                {
                    crate::boot_trace::record_dns_resolved();
                    slot.result = Some(res);
                }
            }
        });
        matched
    }

    pub(in crate::net) fn handle_client_sntp(
        &mut self,
        iface: IfaceId,
        src_ip: [u8; 4],
        udp: &[u8],
        rx_mono_ns: u64,
    ) -> bool {
        if self.client.sntp.is_empty() || udp.len() < 8 {
            return false;
        }
        let sport = u16::from_be_bytes([udp[0], udp[1]]);
        let dport = u16::from_be_bytes([udp[2], udp[3]]);
        let payload = &udp[8..];
        let mut matched = false;
        self.client.sntp.for_each_mut(|slot| {
            if slot.iface == iface
                && slot.dst_ip == src_ip
                && slot.dst_port == sport
                && slot.sport == dport
            {
                matched = true;
                if slot.result.is_none() {
                    match sntp::parse_reply(
                        payload,
                        slot.orig_secs,
                        slot.orig_frac,
                        slot.t1_mono_ns,
                        rx_mono_ns,
                    ) {
                        Ok(sample) => slot.result = Some(sample),
                        Err(_) => {
                            slot.rejected = slot.rejected.saturating_add(1);
                            crate::local_time::record_sntp_rejection();
                        }
                    }
                }
            }
        });
        matched
    }

    pub(in crate::net) fn handle_client_tcp(
        &mut self,
        iface: IfaceId,
        src_ip: [u8; 4],
        tcp: &[u8],
    ) -> bool {
        if self.client.tcp.is_empty() || tcp.len() < 20 {
            return false;
        }
        let sport = u16::from_be_bytes([tcp[0], tcp[1]]);
        let dport = u16::from_be_bytes([tcp[2], tcp[3]]);
        let Some(pos) = self.client.tcp.iter().position(|s| {
            s.tuple.iface == iface
                && s.tuple.peer_ip == src_ip
                && s.tuple.peer_port == sport
                && s.tuple.local_port == dport
        }) else {
            return false;
        };

        let fl = tcp[13];
        let ack_send = {
            let slot = &mut self.client.tcp[pos];
            match slot.state {
                ClientTcpState::Connecting => {
                    if (fl & (TCP_SYN | TCP_ACK)) == (TCP_SYN | TCP_ACK) {
                        let ack_num = u32::from_be_bytes([tcp[8], tcp[9], tcp[10], tcp[11]]);
                        let expected_ack = slot.isn.wrapping_add(1);
                        if ack_num == expected_ack {
                            let pseq = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]])
                                .wrapping_add(1);
                            slot.our_seq = expected_ack;
                            slot.highest_ack = expected_ack;
                            slot.peer_seq = pseq;
                            slot.peer_mss = parse_tcp_mss_opt(tcp, TCP_MSS);
                            slot.state = ClientTcpState::Established;
                            Some((slot.tuple, slot.our_seq, slot.peer_seq))
                        } else {
                            None
                        }
                    } else if (fl & TCP_RST) != 0 {
                        slot.state = ClientTcpState::Refused;
                        slot.peer_closed = true;
                        None
                    } else {
                        None
                    }
                }
                ClientTcpState::Established => {
                    if (fl & TCP_RST) != 0 {
                        slot.peer_closed = true;
                        None
                    } else {
                        if (fl & TCP_ACK) != 0 {
                            let ack = u32::from_be_bytes([tcp[8], tcp[9], tcp[10], tcp[11]]);
                            if tcp_client_ack_advances(ack, slot.highest_ack, slot.our_seq) {
                                slot.highest_ack = ack;
                            }
                        }
                        let doff = ((tcp[12] >> 4) as usize) * 4;
                        let mut need_ack = false;
                        if doff >= 20 && doff <= tcp.len() {
                            let data = &tcp[doff..];
                            let rseq = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]);
                            if (fl & TCP_FIN) != 0 {
                                slot.fin_seq = Some(rseq.wrapping_add(data.len() as u32));
                            }
                            if !data.is_empty() {
                                let unread = slot.rx_buf.len().saturating_sub(slot.rx_pos);
                                match plan_tcp_client_rx_data(
                                    rseq,
                                    slot.peer_seq,
                                    data.len(),
                                    unread,
                                    MAX_CLIENT_TCP_RX_BYTES,
                                ) {
                                    TcpClientRxDecision::Accept { skip_prefix } => {
                                        let tail = &data[skip_prefix..];
                                        slot.push_rx(tail);
                                        slot.peer_seq =
                                            slot.peer_seq.wrapping_add(tail.len() as u32);
                                        slot.drain_ooo();
                                        need_ack = true;
                                    }
                                    TcpClientRxDecision::AckDuplicateOnly => {
                                        need_ack = true;
                                    }
                                    TcpClientRxDecision::InsertOoo => {
                                        if slot.ooo.insert(
                                            rseq,
                                            slot.peer_seq,
                                            data,
                                            unread,
                                            MAX_CLIENT_TCP_RX_BYTES,
                                        ) {
                                            need_ack = true;
                                        }
                                    }
                                    TcpClientRxDecision::Drop => {}
                                }
                            }
                            if let Some(fseq) = slot.fin_seq
                                && slot.peer_seq == fseq
                                && !slot.peer_closed
                            {
                                slot.peer_seq = slot.peer_seq.wrapping_add(1);
                                slot.peer_closed = true;
                                need_ack = true;
                            }
                        }
                        need_ack.then_some((slot.tuple, slot.our_seq, slot.peer_seq))
                    }
                }
                ClientTcpState::Refused => None,
            }
        };

        if let Some((tuple, seq, ack)) = ack_send {
            self.send_tcp_on(tuple, seq, ack, TCP_ACK, &[]);
        }
        true
    }
}
