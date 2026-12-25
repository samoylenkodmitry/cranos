//! Bare-metal CranOS backends for Cranpose's unified cross-platform services:
//! non-blocking TCP/UDP/DNS sockets, wall-clock & monotonic time, CSPRNG entropy,
//! durable LFN-backed FAT32 blob storage, local-only push notifications, and
//! Intel HDA / VR headset microphone capture.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::future::Future;
use core::net::{IpAddr, Ipv4Addr, SocketAddr, SocketAddrV4};
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};
use std::time::Instant;

use cranos_runtime::audio::MicSource;
use cranos_runtime::net_iface::{UdpDatagram, UdpSubId};
use cranpose_audio::backend::{
    AudioInputBackend, AudioSource, InputFormat, InputPreset, Recorder, set_platform_input,
};
use cranpose_services::AudioError;
use cranpose_services::blob_store::{BlobStore, BlobStoreError, set_platform_blob_store};
use cranpose_services::clock::{ClockProvider, set_platform_clock};
use cranpose_services::entropy::{EntropyError, EntropyProvider, set_platform_entropy};
use cranpose_services::push::{PushPlatform, PushProvider, PushToken, set_platform_push_provider};
use cranpose_services::sockets::{
    DnsLookup, DnsLookupHandle, SocketError, SocketProvider, TcpConnection, TcpStreamHandle,
    UdpSocket, UdpSocketHandle, set_platform_sockets,
};

use crate::net::{AsyncTcpStream, TcpNonblockErr};
use crate::sync::SpinMutex;
use crate::{audio, cpu, fat32, hda, local_time, net, pal, vr_runtime};

const BLOB_ROOT: &str = "/esp/blobs";
const MAX_BLOB_BYTES: usize = 16 * 1024 * 1024;
const TCP_CONNECT_TIMEOUT_MS: u64 = 15_000;
const MIC_SAMPLE_RATE: f32 = 48_000.0;
const MIC_CHANNELS: usize = 2;
const MIC_SCRATCH_SAMPLES: usize = 4096;
const MIC_SCRATCH_PCM_BYTES: usize = MIC_SCRATCH_SAMPLES * 2;
const FLUSH_TIMEOUT_NS: u64 = 2_000_000_000;

struct CranosSocketProvider;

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
            return Err(SocketError::ConnectFailed(String::from("airgap mode active")));
        }
        if !net::is_ready() {
            return Err(SocketError::ConnectFailed(String::from("network interface not ready")));
        }
        let dst_ip = v4.ip().octets();
        let port = v4.port();
        let fut = Box::pin(async move {
            AsyncTcpStream::connect(dst_ip, port, TCP_CONNECT_TIMEOUT_MS).await
        });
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
        let sub_id = net::subscribe_udp(port, false).map_err(|e| SocketError::Io(String::from(e)))?;
        Ok(UdpSocketHandle::new(CranosUdpSocket {
            sub_id,
            local_addr: SocketAddr::V4(SocketAddrV4::new(*v4.ip(), port)),
            rx_queue: VecDeque::new(),
            rx_scratch: Vec::new(),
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
                    Poll::Ready(Ok(ip)) => {
                        Ok(Some(vec![SocketAddr::new(IpAddr::V4(Ipv4Addr::from(ip)), self.port)]))
                    }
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
        if let TcpState::Connected(mut stream) = core::mem::replace(&mut self.state, TcpState::Closed)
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
        let sent = net::udp_send_batch(
            None,
            dst.ip().octets(),
            None,
            self.local_addr.port(),
            dst.port(),
            &[data.to_vec()],
        );
        if sent == 0 {
            return Err(SocketError::WouldBlock);
        }
        Ok(data.len())
    }

    fn try_recv_from(&mut self, buf: &mut [u8]) -> Result<(usize, SocketAddr), SocketError> {
        net::poll();
        self.rx_scratch.clear();
        net::drain_udp(self.sub_id, &mut self.rx_scratch);
        self.rx_queue.extend(self.rx_scratch.drain(..));
        let Some(dgram) = self.rx_queue.pop_front() else {
            return Err(SocketError::WouldBlock);
        };
        let n = buf.len().min(dgram.payload.len());
        buf[..n].copy_from_slice(&dgram.payload[..n]);
        let src = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::from(dgram.src_ip), dgram.src_port));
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

struct CranosClockProvider;

impl ClockProvider for CranosClockProvider {
    fn unix_time_ms(&self) -> u64 {
        local_time::unix_now_ns()
            .map(|ns| (ns / 1_000_000).max(0) as u64)
            .unwrap_or_else(|| local_time::unix_or_built().saturating_mul(1_000))
    }

    fn monotonic_nanos(&self) -> u64 {
        cpu::now_nanos()
    }
}

struct CranosEntropyProvider;

impl EntropyProvider for CranosEntropyProvider {
    fn fill_bytes(&self, out: &mut [u8]) -> Result<(), EntropyError> {
        pal::fill_random(out).map_err(|err| EntropyError::Unavailable(String::from(err)))
    }
}

struct CranosBlobStore;

fn validate_segment(segment: &str) -> Result<(), BlobStoreError> {
    if segment.is_empty()
        || segment.starts_with('.')
        || segment.contains("..")
        || segment.encode_utf16().count() > 255
        || !segment
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return Err(BlobStoreError::InvalidKey(String::from(segment)));
    }
    Ok(())
}

fn namespace_dir(namespace: &str) -> Result<String, BlobStoreError> {
    validate_segment(namespace)?;
    Ok(format!("{BLOB_ROOT}/{namespace}"))
}

fn blob_path(namespace: &str, key: &str) -> Result<String, BlobStoreError> {
    validate_segment(namespace)?;
    validate_segment(key)?;
    Ok(format!("{BLOB_ROOT}/{namespace}/{key}"))
}

impl BlobStore for CranosBlobStore {
    fn read(&self, namespace: &str, key: &str) -> Result<Option<Vec<u8>>, BlobStoreError> {
        let path = blob_path(namespace, key)?;
        match fat32::read_complete(&path, MAX_BLOB_BYTES) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(fat32::NOT_FOUND) => Ok(None),
            Err(err) => Err(BlobStoreError::Io(String::from(err))),
        }
    }

    fn write(&self, namespace: &str, key: &str, data: &[u8]) -> Result<(), BlobStoreError> {
        let path = blob_path(namespace, key)?;
        if data.len() > MAX_BLOB_BYTES {
            return Err(BlobStoreError::Io(String::from("blob exceeds 16 MiB limit")));
        }
        fat32::write_blob_file(&path, data, MAX_BLOB_BYTES)
            .map_err(|err| BlobStoreError::Io(String::from(err)))
    }

    fn remove(&self, namespace: &str, key: &str) -> Result<(), BlobStoreError> {
        let path = blob_path(namespace, key)?;
        fat32::remove_file_sync(&path).map_err(|err| BlobStoreError::Io(String::from(err)))
    }

    fn list_keys(&self, namespace: &str) -> Result<Vec<String>, BlobStoreError> {
        let dir = namespace_dir(namespace)?;
        let entries = match fat32::list_dir(&dir) {
            Ok(entries) => entries,
            Err(fat32::NOT_FOUND) => return Ok(Vec::new()),
            Err(err) => return Err(BlobStoreError::Io(String::from(err))),
        };
        let mut keys: Vec<String> = entries
            .into_iter()
            .filter_map(|(name, is_dir, _)| {
                (!is_dir && validate_segment(&name).is_ok()).then_some(name)
            })
            .collect();
        keys.sort();
        Ok(keys)
    }

    fn flush(&self) -> Result<(), BlobStoreError> {
        if fat32::finish(FLUSH_TIMEOUT_NS) {
            Ok(())
        } else {
            Err(BlobStoreError::Io(String::from(
                "FAT32 write queue did not drain before timeout",
            )))
        }
    }
}

struct CranosPushProvider;

impl PushProvider for CranosPushProvider {
    fn current_token(&self) -> Option<PushToken> {
        None
    }

    fn request_registration(&self) {}

    fn platform(&self) -> PushPlatform {
        PushPlatform::LocalOnly
    }
}

struct ActiveAudioInput {
    id: u64,
    recorder: Box<dyn Recorder>,
    running: Arc<AtomicBool>,
    uses_headset: bool,
    uses_hda: bool,
    pcm_scratch: Vec<u8>,
    f32_scratch: Vec<f32>,
}

static NEXT_INPUT_ID: AtomicU64 = AtomicU64::new(1);
static INPUT_ACTIVE: AtomicBool = AtomicBool::new(false);
static ACTIVE_INPUT: SpinMutex<Option<ActiveAudioInput>> = SpinMutex::new(None);

fn release_input_resources(uses_headset: bool, uses_hda: bool) {
    if uses_headset {
        audio::unregister_mic_consumer();
    }
    if uses_hda {
        hda::stop_mic();
    }
}

struct CranosAudioSource {
    id: u64,
    running: Arc<AtomicBool>,
}

impl AudioSource for CranosAudioSource {
    fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }
}

impl Drop for CranosAudioSource {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Release);
        let removed = {
            let mut guard = ACTIVE_INPUT.lock();
            if guard.as_ref().is_some_and(|s| s.id == self.id) {
                INPUT_ACTIVE.store(false, Ordering::Release);
                guard.take()
            } else {
                None
            }
        };
        if let Some(active) = removed {
            release_input_resources(active.uses_headset, active.uses_hda);
        }
    }
}

struct CranosAudioInputBackend;

impl AudioInputBackend for CranosAudioInputBackend {
    fn open(
        &self,
        recorder: Box<dyn Recorder>,
        _preset: InputPreset,
    ) -> Result<Box<dyn AudioSource>, AudioError> {
        let cfg = audio::config();
        if !cfg.mic_enabled || cfg.mic_source == MicSource::Off {
            return Err(AudioError::NotAllowed);
        }
        let prev = {
            let mut guard = ACTIVE_INPUT.lock();
            INPUT_ACTIVE.store(false, Ordering::Release);
            guard.take()
        };
        if let Some(prev) = prev {
            prev.running.store(false, Ordering::Release);
            release_input_resources(prev.uses_headset, prev.uses_hda);
        }

        let headset_connected = vr_runtime::is_connected();
        let (uses_headset, uses_hda) = match cfg.mic_source {
            MicSource::Headset => {
                if !headset_connected {
                    return Err(AudioError::Unsupported);
                }
                audio::register_mic_consumer();
                (true, false)
            }
            MicSource::Auto if headset_connected => {
                audio::register_mic_consumer();
                (true, false)
            }
            MicSource::Auto => {
                if !hda::is_mic_ready() || !hda::start_mic() {
                    return Err(AudioError::Unsupported);
                }
                (false, true)
            }
            MicSource::Off => return Err(AudioError::NotAllowed),
        };

        let id = NEXT_INPUT_ID.fetch_add(1, Ordering::Relaxed).max(1);
        let running = Arc::new(AtomicBool::new(true));
        *ACTIVE_INPUT.lock() = Some(ActiveAudioInput {
            id,
            recorder,
            running: Arc::clone(&running),
            uses_headset,
            uses_hda,
            pcm_scratch: vec![0u8; MIC_SCRATCH_PCM_BYTES],
            f32_scratch: vec![0.0f32; MIC_SCRATCH_SAMPLES],
        });
        INPUT_ACTIVE.store(true, Ordering::Release);
        Ok(Box::new(CranosAudioSource { id, running }))
    }
}

/// Cooperatively pumps active microphone input (Intel HDA DMA or CranVR headset PCM) into
/// the registered `cranpose-audio` recorder callback between desktop frames.
pub fn poll_audio_input() {
    if !INPUT_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let Some(mut active) = ACTIVE_INPUT.lock().take() else {
        INPUT_ACTIVE.store(false, Ordering::Release);
        return;
    };
    if !active.running.load(Ordering::Acquire) || (active.uses_hda && !hda::is_mic_ready()) {
        active.running.store(false, Ordering::Release);
        INPUT_ACTIVE.store(false, Ordering::Release);
        release_input_resources(active.uses_headset, active.uses_hda);
        return;
    }

    let format = InputFormat {
        sample_rate: MIC_SAMPLE_RATE,
        channels: MIC_CHANNELS,
    };
    let n = if active.uses_headset {
        let bytes = audio::read_native_mic_pcm(&mut active.pcm_scratch);
        let samples = (bytes / 2) & !1;
        const INV_I16: f32 = 1.0 / 32_768.0;
        for (dst, &[lo, hi]) in active.f32_scratch[..samples]
            .iter_mut()
            .zip(active.pcm_scratch[..samples * 2].as_chunks::<2>().0)
        {
            *dst = f32::from(i16::from_le_bytes([lo, hi])) * INV_I16;
        }
        samples
    } else {
        hda::poll_mic();
        hda::drain_mic_f32(&mut active.f32_scratch)
    };
    if n > 0 {
        active
            .recorder
            .record(&active.f32_scratch[..n], format, Some(Instant::now()));
    }

    let mut guard = ACTIVE_INPUT.lock();
    if guard.is_none() && active.running.load(Ordering::Acquire) {
        *guard = Some(active);
        INPUT_ACTIVE.store(true, Ordering::Release);
    } else {
        drop(guard);
        release_input_resources(active.uses_headset, active.uses_hda);
    }
}

/// Installs all CranOS backends for Cranpose's unified platform services.
pub fn install() {
    set_platform_sockets(Arc::new(CranosSocketProvider));
    set_platform_clock(Arc::new(CranosClockProvider));
    set_platform_entropy(Arc::new(CranosEntropyProvider));
    set_platform_blob_store(Arc::new(CranosBlobStore));
    set_platform_push_provider(Arc::new(CranosPushProvider));
    set_platform_input(Arc::new(CranosAudioInputBackend));
}
