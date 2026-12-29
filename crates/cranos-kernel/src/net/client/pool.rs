use alloc::vec::Vec;

use cranos_runtime::kernel_client_tasks_tray_hotpath::{TcpOooQueue, push_rx_bounded};
use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::InlineSlotPool;
use cranos_runtime::net_iface::IfaceId;
use cranos_runtime::sntp::SntpSample;

use super::super::TcpTuple;

pub(super) const MAX_CLIENT_DNS: usize = 16;
pub(super) const MAX_CLIENT_SNTP: usize = 4;
pub(super) const MAX_CLIENT_TCP: usize = 16;
pub(super) const MAX_CLIENT_TCP_RX_BYTES: usize = 512 * 1024;

pub(super) struct ClientDnsSlot {
    pub(super) id: u64,
    pub(super) iface: IfaceId,
    pub(super) sport: u16,
    pub(super) txid: u16,
    pub(super) result: Option<Result<[u8; 4], &'static str>>,
}

pub(super) struct ClientSntpSlot {
    pub(super) id: u64,
    pub(super) iface: IfaceId,
    pub(super) dst_ip: [u8; 4],
    pub(super) dst_port: u16,
    pub(super) sport: u16,
    pub(super) orig_secs: u32,
    pub(super) orig_frac: u32,
    pub(super) t1_mono_ns: u64,
    pub(super) rejected: u32,
    pub(super) result: Option<SntpSample>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ClientTcpState {
    Connecting,
    Established,
    Refused,
}

pub(super) struct ClientTcpSlot {
    pub(super) id: u64,
    pub(super) tuple: TcpTuple,
    pub(super) state: ClientTcpState,
    pub(super) isn: u32,
    pub(super) our_seq: u32,
    pub(super) highest_ack: u32,
    pub(super) peer_seq: u32,
    pub(super) peer_mss: usize,
    pub(super) rx_buf: Vec<u8>,
    pub(super) rx_pos: usize,
    pub(super) ooo: TcpOooQueue,
    pub(super) fin_seq: Option<u32>,
    pub(super) peer_closed: bool,
}

impl ClientTcpSlot {
    pub(super) fn drain_ooo(&mut self) {
        let _ = self.ooo.drain_into(
            &mut self.peer_seq,
            &mut self.rx_buf,
            &mut self.rx_pos,
            MAX_CLIENT_TCP_RX_BYTES,
        );
    }

    pub(super) fn push_rx(&mut self, bytes: &[u8]) {
        let _ = push_rx_bounded(
            &mut self.rx_buf,
            &mut self.rx_pos,
            bytes,
            MAX_CLIENT_TCP_RX_BYTES,
        );
    }

    pub(super) fn take_rx(&mut self, out: &mut [u8]) -> usize {
        if self.rx_pos >= self.rx_buf.len() {
            return 0;
        }
        let take = (self.rx_buf.len() - self.rx_pos).min(out.len());
        out[..take].copy_from_slice(&self.rx_buf[self.rx_pos..self.rx_pos + take]);
        self.rx_pos += take;
        if self.rx_pos == self.rx_buf.len() {
            self.rx_buf.clear();
            self.rx_pos = 0;
        }
        take
    }
}

pub(in crate::net) struct ClientPool {
    next_id: u64,
    pub(super) dns: InlineSlotPool<ClientDnsSlot, MAX_CLIENT_DNS>,
    pub(super) sntp: InlineSlotPool<ClientSntpSlot, MAX_CLIENT_SNTP>,
    pub(super) tcp: Vec<ClientTcpSlot>,
}

impl ClientPool {
    pub(in crate::net) fn new() -> Self {
        Self {
            next_id: 1,
            dns: InlineSlotPool::new(),
            sntp: InlineSlotPool::new(),
            tcp: Vec::with_capacity(4),
        }
    }

    pub(super) fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }
}
