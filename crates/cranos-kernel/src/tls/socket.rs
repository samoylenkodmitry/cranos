use core::fmt;
use embedded_io::ErrorType;
use embedded_io_async::{Read as AsyncRead, Write as AsyncWrite};

use crate::net::AsyncTcpStream;
use cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::tcp_io_error_kind_label;

#[derive(Debug)]
pub(super) struct TcpIoErr(embedded_io::ErrorKind);

fn error_kind_tag(kind: embedded_io::ErrorKind) -> u8 {
    match kind {
        embedded_io::ErrorKind::Other => 0,
        embedded_io::ErrorKind::NotFound => 1,
        embedded_io::ErrorKind::PermissionDenied => 2,
        embedded_io::ErrorKind::ConnectionRefused => 3,
        embedded_io::ErrorKind::ConnectionReset => 4,
        embedded_io::ErrorKind::ConnectionAborted => 5,
        embedded_io::ErrorKind::NotConnected => 6,
        embedded_io::ErrorKind::AddrInUse => 7,
        embedded_io::ErrorKind::AddrNotAvailable => 8,
        embedded_io::ErrorKind::BrokenPipe => 9,
        embedded_io::ErrorKind::AlreadyExists => 10,
        embedded_io::ErrorKind::InvalidInput => 11,
        embedded_io::ErrorKind::InvalidData => 12,
        embedded_io::ErrorKind::TimedOut => 13,
        embedded_io::ErrorKind::Interrupted => 14,
        embedded_io::ErrorKind::Unsupported => 15,
        embedded_io::ErrorKind::OutOfMemory => 16,
        embedded_io::ErrorKind::WriteZero => 17,
        _ => 0,
    }
}

impl fmt::Display for TcpIoErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("tcp io error: ")?;
        f.write_str(tcp_io_error_kind_label(error_kind_tag(self.0)))
    }
}

impl core::error::Error for TcpIoErr {}

impl embedded_io::Error for TcpIoErr {
    fn kind(&self) -> embedded_io::ErrorKind {
        self.0
    }
}

pub(super) struct AsyncTlsSocket {
    pub(super) inner: AsyncTcpStream,
}

impl ErrorType for AsyncTlsSocket {
    type Error = TcpIoErr;
}

impl AsyncRead for AsyncTlsSocket {
    async fn read(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error> {
        self.inner
            .read_async(buf)
            .await
            .map_err(|_| TcpIoErr(embedded_io::ErrorKind::TimedOut))
    }
}

impl AsyncWrite for AsyncTlsSocket {
    async fn write(&mut self, buf: &[u8]) -> Result<usize, Self::Error> {
        self.inner
            .write_all_async(buf)
            .await
            .map(|()| buf.len())
            .map_err(|_| TcpIoErr(embedded_io::ErrorKind::BrokenPipe))
    }

    async fn flush(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}
