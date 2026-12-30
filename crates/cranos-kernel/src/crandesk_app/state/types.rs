use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;

use cranos_runtime::crandesk_wire::{PREAMBLE_LEN, PathKind, TileReceiver};
use cranos_runtime::kernel_60hz_pass4_ui_clone_hotpath::SharedArcStrSlot;
use cranos_runtime::net_iface::{IfaceId, UdpSubId};
use cranpose_ui::ImageBitmap;
use cranvr_proto::secure::{Ephemeral, TcpRx, TcpTx, UdpRx, UdpTx};

use crate::net::AsyncTcpStream;

pub(in crate::crandesk_app) const MAX_PEERS: usize = 24;
pub(in crate::crandesk_app) const MEDIA_PORT_BASE: u16 = 49970;
pub(in crate::crandesk_app) const MAX_HANDSHAKE_LEN: usize = 4096;
pub(in crate::crandesk_app) const MAX_CONTROL_LEN: usize = 4 * 1024 * 1024;
pub(in crate::crandesk_app) const PROBE_INTERVAL_NS: u64 = 1_000_000_000;
pub(in crate::crandesk_app) const BITMAP_MIN_INTERVAL_NS: u64 = 16_000_000;
pub(in crate::crandesk_app) const VIEWER_HEADER_H: f32 = 34.0;

#[derive(Clone, Debug)]
pub(in crate::crandesk_app) struct DiscoveredPeer {
    pub(in crate::crandesk_app) name: String,
    pub(in crate::crandesk_app) ip: [u8; 4],
    pub(in crate::crandesk_app) port: u16,
    pub(in crate::crandesk_app) fingerprint: [u8; 8],
    pub(in crate::crandesk_app) path_kind: PathKind,
    pub(in crate::crandesk_app) last_seen_ns: u64,
}

pub(in crate::crandesk_app) enum PendingAction {
    Scan,
    Connect {
        ip: [u8; 4],
        port: u16,
        name: String,
    },
    Disconnect,
    RequestKeyframe,
    LaunchUsbAndroid,
}

pub(in crate::crandesk_app) type ConnectFut =
    Pin<Box<dyn Future<Output = Result<AsyncTcpStream, String>> + Send>>;
pub(in crate::crandesk_app) type DiscoveryReply =
    (Option<IfaceId>, [u8; 4], Option<[u8; 6]>, u16, Vec<u8>);

pub(in crate::crandesk_app) struct ActiveSession {
    pub(in crate::crandesk_app) stream: AsyncTcpStream,
    pub(in crate::crandesk_app) tcp_tx: TcpTx,
    pub(in crate::crandesk_app) tcp_rx: TcpRx,
    pub(in crate::crandesk_app) udp_tx: UdpTx,
    pub(in crate::crandesk_app) udp_rx: UdpRx,
    pub(in crate::crandesk_app) rx_buf: Vec<u8>,
    pub(in crate::crandesk_app) ready: bool,
    pub(in crate::crandesk_app) awaiting_approval: bool,
}

pub(in crate::crandesk_app) enum SessionPhase {
    Connecting,
    HandshakePreamble {
        stream: AsyncTcpStream,
        rx_buf: Vec<u8>,
    },
    HandshakeHostHello {
        stream: AsyncTcpStream,
        eph: Ephemeral,
        my_preamble: [u8; PREAMBLE_LEN],
        peer_preamble: [u8; PREAMBLE_LEN],
        rx_buf: Vec<u8>,
    },
    Active(Box<ActiveSession>),
}

pub(in crate::crandesk_app) struct ViewerSession {
    pub(in crate::crandesk_app) peer_ip: [u8; 4],
    pub(in crate::crandesk_app) peer_port: u16,
    pub(in crate::crandesk_app) host_name: SharedArcStrSlot,
    pub(in crate::crandesk_app) phase: SessionPhase,
    pub(in crate::crandesk_app) media_udp_port: u16,
    pub(in crate::crandesk_app) media_udp_sub: Option<UdpSubId>,
    pub(in crate::crandesk_app) tiles: TileReceiver,
    pub(in crate::crandesk_app) bitmap: Option<ImageBitmap>,
    pub(in crate::crandesk_app) bitmap_dirty: bool,
    pub(in crate::crandesk_app) last_bitmap_ns: u64,
    pub(in crate::crandesk_app) display_w: u32,
    pub(in crate::crandesk_app) display_h: u32,
    pub(in crate::crandesk_app) cursor_x: i32,
    pub(in crate::crandesk_app) cursor_y: i32,
    pub(in crate::crandesk_app) cursor_visible: bool,
    pub(in crate::crandesk_app) input_seq: u32,
    pub(in crate::crandesk_app) probe_seq: u32,
    pub(in crate::crandesk_app) last_probe_ns: u64,
    pub(in crate::crandesk_app) rtt_us: Option<u32>,
    pub(in crate::crandesk_app) frames_in_window: u32,
    pub(in crate::crandesk_app) fps_window_ns: u64,
    pub(in crate::crandesk_app) fps: u32,
    pub(in crate::crandesk_app) last_viewport_sent: (u32, u32),
}
