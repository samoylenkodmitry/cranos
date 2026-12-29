use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::future::Future;
use core::net::{IpAddr, Ipv4Addr, SocketAddr, SocketAddrV4};
use core::pin::Pin;
use core::task::{Context, Poll, Waker};

use cranos_runtime::net_iface::{UdpDatagram, UdpSubId};
use cranpose_services::sockets::{
    DnsLookup, DnsLookupHandle, SocketError, SocketProvider, TcpConnection, TcpStreamHandle,
    UdpSocket, UdpSocketHandle,
};

use crate::net::{self, AsyncTcpStream, TcpNonblockErr};

const TCP_CONNECT_TIMEOUT_MS: u64 = 15_000;

pub(super) struct CranosSocketProvider;

impl SocketProvider for CranosSocketProvider {
    fn resolve(&self, host: &str, port: u16) -> Result<DnsLookupHandle, SocketError> {
        let trimmed = host.trim();
        if trimmed.is_empty() {
            return Err(SocketError::InvalidAddress(String::from("empty hostname")));
        }
        if let Ok(ip) = trimmed.parse::<IpAddr>() {
            return Ok(DnsLookupHandle::new(CranosDnsLookup {
                port,
                state: DnsState::Ready(vec![SocketAddr::new(ip, port)]),
            }));
        }
        let owned_host = String::from(trimmed);
        let fut = Box::pin(async move { net::dns_resolve_async(&owned_host).await });
        Ok(DnsLookupHandle::new(CranosDnsLookup {
            port,
            state: DnsState::Pending(fut),
        }))
    }

    fn connect_tcp(&self, addr: SocketAddr) -> Result<TcpStreamHandle, SocketError> {
        let SocketAddr::V4(v4) = addr else {
            return Err(SocketError::Unsupported);
        };
        if net::is_airgap() {
            return Err(SocketError::ConnectFailed(String::from(
                "airgap mode active",
            )));
        }
        if !net::is_ready() {
            return Err(SocketError::ConnectFailed(String::from(
                "network interface not ready",
            )));
        }
        let dst_ip = v4.ip().octets();
        let port = v4.port();
        let fut =
            Box::pin(
                async move { AsyncTcpStream::connect(dst_ip, port, TCP_CONNECT_TIMEOUT_MS).await },
            );
        Ok(TcpStreamHandle::new(CranosTcpStream {
            peer: addr,
            state: TcpState::Connecting(fut),
        }))
    }

    fn bind_udp(&self, bind: SocketAddr) -> Result<UdpSocketHandle, SocketError> {
        let SocketAddr::V4(v4) = bind else {
            return Err(SocketError::Unsupported);
        };
        let port = if v4.port() == 0 {
            net::alloc_ephemeral_port().map_err(|e| SocketError::Io(String::from(e)))?
        } else {
            v4.port()
        };
        let sub_id =
            net::subscribe_udp(port, false).map_err(|e| SocketError::Io(String::from(e)))?;
        Ok(UdpSocketHandle::new(CranosUdpSocket {
            sub_id,
            local_addr: SocketAddr::V4(SocketAddrV4::new(*v4.ip(), port)),
            rx_queue: VecDeque::new(),
            rx_scratch: Vec::new(),
            tx_scratch: [Vec::new()],
        }))
    }
}

type DnsFuture = Pin<Box<dyn Future<Output = Result<[u8; 4], &'static str>> + Send>>;

enum DnsState {
    Ready(Vec<SocketAddr>),
    Pending(DnsFuture),
    Done,
}

struct CranosDnsLookup {
    port: u16,
    state: DnsState,
}

impl DnsLookup for CranosDnsLookup {
    fn poll(&mut self) -> Result<Option<Vec<SocketAddr>>, SocketError> {
        match core::mem::replace(&mut self.state, DnsState::Done) {
            DnsState::Ready(addrs) => Ok(Some(addrs)),
            DnsState::Pending(mut fut) => {
                net::poll();
                match fut.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
                    Poll::Pending => {
                        self.state = DnsState::Pending(fut);
                        Ok(None)
                    }
                    Poll::Ready(Ok(ip)) => Ok(Some(vec![SocketAddr::new(
                        IpAddr::V4(Ipv4Addr::from(ip)),
                        self.port,
                    )])),
                    Poll::Ready(Err(err)) => Err(SocketError::DnsFailed(String::from(err))),
                }
            }
            DnsState::Done => Err(SocketError::Closed),
        }
    }
}

type TcpConnectFuture = Pin<Box<dyn Future<Output = Result<AsyncTcpStream, String>> + Send>>;

enum TcpState {
    Connecting(TcpConnectFuture),
    Connected(AsyncTcpStream),
    Closed,
}

struct CranosTcpStream {
    peer: SocketAddr,
    state: TcpState,
}

fn map_tcp_err(err: TcpNonblockErr) -> SocketError {
    match err {
        TcpNonblockErr::WouldBlock => SocketError::WouldBlock,
        TcpNonblockErr::TimedOut => SocketError::TimedOut,
        TcpNonblockErr::Closed => SocketError::Closed,
        TcpNonblockErr::Io(msg) => SocketError::Io(String::from(msg)),
    }
}

impl TcpConnection for CranosTcpStream {
    fn poll_connect(&mut self) -> Result<bool, SocketError> {
        net::poll();
        match core::mem::replace(&mut self.state, TcpState::Closed) {
            TcpState::Connecting(mut fut) => {
                match fut.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
                    Poll::Pending => {
                        self.state = TcpState::Connecting(fut);
                        Ok(false)
                    }
                    Poll::Ready(Ok(stream)) => {
                        self.state = TcpState::Connected(stream);
                        Ok(true)
                    }
                    Poll::Ready(Err(err)) => Err(SocketError::ConnectFailed(err)),
                }
            }
            TcpState::Connected(mut stream) => {
                let res = stream.poll_tx().map_err(map_tcp_err);
                self.state = TcpState::Connected(stream);
                res.map(|_| true)
            }
            TcpState::Closed => Err(SocketError::Closed),
        }
    }

    fn try_read(&mut self, buf: &mut [u8]) -> Result<usize, SocketError> {
        net::poll();
        match &mut self.state {
            TcpState::Connecting(_) => Err(SocketError::WouldBlock),
            TcpState::Closed => Err(SocketError::Closed),
            TcpState::Connected(stream) => match stream.try_read_nonblocking(buf) {
                Ok(Some(n)) => Ok(n),
                Ok(None) => Err(SocketError::WouldBlock),
                Err(msg) => Err(SocketError::Io(String::from(msg))),
            },
        }
    }

    fn try_write(&mut self, data: &[u8]) -> Result<usize, SocketError> {
        net::poll();
        match &mut self.state {
            TcpState::Connecting(_) => Err(SocketError::WouldBlock),
            TcpState::Closed => Err(SocketError::Closed),
            TcpState::Connected(stream) => stream.try_write_nonblocking(data).map_err(map_tcp_err),
        }
    }

    fn flush(&mut self) -> Result<(), SocketError> {
        net::poll();
        match &mut self.state {
            TcpState::Connecting(_) => Err(SocketError::WouldBlock),
            TcpState::Closed => Err(SocketError::Closed),
            TcpState::Connected(stream) => {
                if stream.poll_tx().map_err(map_tcp_err)? {
                    Ok(())
                } else {
                    Err(SocketError::WouldBlock)
                }
            }
        }
    }

    fn shutdown(&mut self) -> Result<(), SocketError> {
        if let TcpState::Connected(mut stream) =
            core::mem::replace(&mut self.state, TcpState::Closed)
        {
            stream.close();
        }
        Ok(())
    }

    fn peer_addr(&self) -> Option<SocketAddr> {
        Some(self.peer)
    }
}

struct CranosUdpSocket {
    sub_id: UdpSubId,
    local_addr: SocketAddr,
    rx_queue: VecDeque<UdpDatagram>,
    rx_scratch: Vec<UdpDatagram>,
    tx_scratch: [Vec<u8>; 1],
}

impl UdpSocket for CranosUdpSocket {
    fn try_send_to(&mut self, data: &[u8], addr: SocketAddr) -> Result<usize, SocketError> {
        let SocketAddr::V4(dst) = addr else {
            return Err(SocketError::InvalidAddress(String::from(
                "IPv6 UDP destinations are not supported",
            )));
        };
        if net::is_airgap() {
            return Err(SocketError::Io(String::from("airgap mode active")));
        }
        if !net::is_ready() {
            return Err(SocketError::Io(String::from("network interface not ready")));
        }
        self.tx_scratch[0].clear();
        self.tx_scratch[0].extend_from_slice(data);
        let sent = net::udp_send_batch(
            None,
            dst.ip().octets(),
            None,
            self.local_addr.port(),
            dst.port(),
            &self.tx_scratch,
        );
        if sent == 0 {
            return Err(SocketError::WouldBlock);
        }
        Ok(data.len())
    }

    fn try_recv_from(&mut self, buf: &mut [u8]) -> Result<(usize, SocketAddr), SocketError> {
        net::poll();
        if self.rx_queue.is_empty() {
            self.rx_scratch.clear();
            net::drain_udp(self.sub_id, &mut self.rx_scratch);
            self.rx_queue.extend(self.rx_scratch.drain(..));
        }
        let Some(dgram) = self.rx_queue.pop_front() else {
            return Err(SocketError::WouldBlock);
        };
        let n = buf.len().min(dgram.payload.len());
        buf[..n].copy_from_slice(&dgram.payload[..n]);
        let src = SocketAddr::V4(SocketAddrV4::new(
            Ipv4Addr::from(dgram.src_ip),
            dgram.src_port,
        ));
        Ok((n, src))
    }

    fn local_addr(&self) -> Option<SocketAddr> {
        Some(self.local_addr)
    }
}

impl Drop for CranosUdpSocket {
    fn drop(&mut self) {
        let _ = net::unsubscribe_udp(self.sub_id);
    }
}
