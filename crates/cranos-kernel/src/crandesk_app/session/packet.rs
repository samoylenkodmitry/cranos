use alloc::borrow::Cow;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::crandesk_wire::InputAction;
use cranos_runtime::net_iface::UdpDatagram;
use cranos_runtime::vr_host_hotpath::ByteBufPool;
use cranvr_proto::secure::{TcpTx, UdpTx};
use cranvr_proto::wire::{KIND_CONTROL, KIND_DATAGRAM, PacketBuf};

use crate::net::{AsyncTcpStream, TcpNonblockErr};

pub(super) struct PollScratch {
    pub(super) pending_tcp: VecDeque<Vec<u8>>,
    pub(super) pending_udp: Vec<Vec<u8>>,
    pub(super) pending_inputs: VecDeque<(InputAction, bool)>,
    pub(super) udp_rx_scratch: Vec<UdpDatagram>,
    pub(super) pkt_pool: ByteBufPool,
    pub(super) wire_scratch: Vec<u8>,
    pub(super) pbuf: PacketBuf,
    pub(super) win_w: f32,
    pub(super) win_h: f32,
    pub(super) now: u64,
    pub(super) ui_dirty: bool,
    pub(super) new_status: Option<String>,
    pub(super) fatal_err: Option<Cow<'static, str>>,
}

pub(super) fn enqueue_sealed_control(
    pbuf: &mut PacketBuf,
    tcp_tx: &mut TcpTx,
    out_queue: &mut VecDeque<Vec<u8>>,
    pkt_pool: &mut ByteBufPool,
    payload: &[u8],
) {
    let body = pbuf.begin(KIND_CONTROL);
    body.extend_from_slice(payload);
    if let Ok(framed) = tcp_tx.seal(pbuf) {
        out_queue.push_back(pkt_pool.take_copy(framed));
    }
}

pub(super) fn enqueue_sealed_datagram(
    pbuf: &mut PacketBuf,
    udp_tx: &UdpTx,
    out_queue: &mut Vec<Vec<u8>>,
    pkt_pool: &mut ByteBufPool,
    payload: &[u8],
) {
    let body = pbuf.begin(KIND_DATAGRAM);
    body.extend_from_slice(payload);
    if udp_tx.seal(pbuf).is_ok() {
        out_queue.push(pkt_pool.take_copy(pbuf.datagram()));
    }
}

pub(super) fn flush_tcp_tx(
    stream: &mut AsyncTcpStream,
    queue: &mut VecDeque<Vec<u8>>,
    pkt_pool: &mut ByteBufPool,
) -> Result<(), &'static str> {
    let _ = stream.poll_tx();
    while let Some(front) = queue.front() {
        match stream.try_write_nonblocking(front) {
            Ok(n) if n >= front.len() => {
                if let Some(done) = queue.pop_front() {
                    pkt_pool.recycle(done);
                }
            }
            Ok(n) if n > 0 => {
                let mut rest = queue.pop_front().unwrap();
                rest.drain(..n);
                queue.push_front(rest);
                break;
            }
            Ok(_) | Err(TcpNonblockErr::WouldBlock) => break,
            Err(TcpNonblockErr::Closed) => return Err("peer closed TCP control channel"),
            Err(TcpNonblockErr::TimedOut) => return Err("TCP control write timed out"),
            Err(TcpNonblockErr::Io(msg)) => return Err(msg),
        }
    }
    Ok(())
}
