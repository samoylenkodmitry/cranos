use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::crandesk_wire::{
    DiscoveryAnswer, InputAction, PREAMBLE_LEN, PathKind, PeerHintV4, TileReceiver,
};
use cranos_runtime::kernel_60hz_pass4_ui_clone_hotpath::SharedArcStrSlot;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;
use cranos_runtime::net_iface::{IfaceId, UdpDatagram, UdpSubId};
use cranos_runtime::vr_host_hotpath::ByteBufPool;
use cranpose_ui::ImageBitmap;
use cranvr_proto::identity::{Identity, fingerprint};
use cranvr_proto::secure::{Ephemeral, TcpRx, TcpTx, UdpRx, UdpTx};
use cranvr_proto::wire::{KIND_CONTROL, PacketBuf};

use crate::cpu;
use crate::embedded_apps::{self, EmbeddedAppRegistration};
use crate::net::{self, AsyncTcpStream};
use crate::sync::SpinMutex;
use crate::vr_captures;

use super::discovery::{execute_launch_usb_android, execute_scan, poll_discovery};
use super::session::{poll_session, start_connect, tear_down_session};
use super::ui::mount;

pub(super) const MAX_PEERS: usize = 24;
pub(super) const MEDIA_PORT_BASE: u16 = 49970;
pub(super) const MAX_HANDSHAKE_LEN: usize = 4096;
pub(super) const MAX_CONTROL_LEN: usize = 4 * 1024 * 1024;
pub(super) const PROBE_INTERVAL_NS: u64 = 1_000_000_000;
pub(super) const BITMAP_MIN_INTERVAL_NS: u64 = 16_000_000;
pub(super) const VIEWER_HEADER_H: f32 = 34.0;

#[derive(Clone, Debug)]
pub(super) struct DiscoveredPeer {
    pub(super) name: String,
    pub(super) ip: [u8; 4],
    pub(super) port: u16,
    pub(super) fingerprint: [u8; 8],
    pub(super) path_kind: PathKind,
    pub(super) last_seen_ns: u64,
}

pub(super) enum PendingAction {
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

pub(super) type ConnectFut = Pin<Box<dyn Future<Output = Result<AsyncTcpStream, String>> + Send>>;
pub(super) type DiscoveryReply = (Option<IfaceId>, [u8; 4], Option<[u8; 6]>, u16, Vec<u8>);

pub(super) struct ActiveSession {
    pub(super) stream: AsyncTcpStream,
    pub(super) tcp_tx: TcpTx,
    pub(super) tcp_rx: TcpRx,
    pub(super) udp_tx: UdpTx,
    pub(super) udp_rx: UdpRx,
    pub(super) rx_buf: Vec<u8>,
    pub(super) ready: bool,
    pub(super) awaiting_approval: bool,
}

pub(super) enum SessionPhase {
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

pub(super) struct ViewerSession {
    pub(super) peer_ip: [u8; 4],
    pub(super) peer_port: u16,
    pub(super) host_name: SharedArcStrSlot,
    pub(super) phase: SessionPhase,
    pub(super) media_udp_port: u16,
    pub(super) media_udp_sub: Option<UdpSubId>,
    pub(super) tiles: TileReceiver,
    pub(super) bitmap: Option<ImageBitmap>,
    pub(super) bitmap_dirty: bool,
    pub(super) last_bitmap_ns: u64,
    pub(super) display_w: u32,
    pub(super) display_h: u32,
    pub(super) cursor_x: i32,
    pub(super) cursor_y: i32,
    pub(super) cursor_visible: bool,
    pub(super) input_seq: u32,
    pub(super) probe_seq: u32,
    pub(super) last_probe_ns: u64,
    pub(super) rtt_us: Option<u32>,
    pub(super) frames_in_window: u32,
    pub(super) fps_window_ns: u64,
    pub(super) fps: u32,
    pub(super) last_viewport_sent: (u32, u32),
}

pub(super) struct CranDeskState {
    pub(super) identity: Option<Identity>,
    pub(super) udp_sub: Option<UdpSubId>,
    pub(super) window_open: bool,
    pub(super) window_w: f32,
    pub(super) window_h: f32,
    pub(super) sharing: bool,
    pub(super) scan_nonce: u64,
    pub(super) gossip_nonce: u64,
    pub(super) last_queries_answered: u64,
    pub(super) peers: Vec<DiscoveredPeer>,
    pub(super) peers_arc: Option<Arc<[DiscoveredPeer]>>,
    pub(super) status: String,
    pub(super) status_arc: SharedArcStrSlot,
    pub(super) pending_actions: VecDeque<PendingAction>,
    pub(super) pending_inputs: VecDeque<(InputAction, bool)>,
    pub(super) pending_tcp_tx: VecDeque<Vec<u8>>,
    pub(super) pending_udp_tx: Vec<Vec<u8>>,
    pub(super) udp_rx_scratch: Vec<UdpDatagram>,
    pub(super) disc_replies_scratch: Vec<DiscoveryReply>,
    pub(super) pkt_pool: ByteBufPool,
    pub(super) wire_scratch: Vec<u8>,
    pub(super) pbuf: Option<PacketBuf>,
    pub(super) disc_ans_scratch: Option<DiscoveryAnswer>,
    pub(super) disc_hints_scratch: Vec<PeerHintV4>,
    pub(super) session: Option<ViewerSession>,
    pub(super) connect_fut: Option<ConnectFut>,
    pub(super) media_port_cursor: u16,
}

impl CranDeskState {
    const fn new() -> Self {
        Self {
            identity: None,
            udp_sub: None,
            window_open: false,
            window_w: 960.0,
            window_h: 640.0,
            sharing: true,
            scan_nonce: 0,
            gossip_nonce: 0,
            last_queries_answered: 0,
            peers: Vec::new(),
            peers_arc: None,
            status: String::new(),
            status_arc: SharedArcStrSlot::new(),
            pending_actions: VecDeque::new(),
            pending_inputs: VecDeque::new(),
            pending_tcp_tx: VecDeque::new(),
            pending_udp_tx: Vec::new(),
            udp_rx_scratch: Vec::new(),
            disc_replies_scratch: Vec::new(),
            pkt_pool: ByteBufPool::new(128, 8192),
            wire_scratch: Vec::new(),
            pbuf: None,
            disc_ans_scratch: None,
            disc_hints_scratch: Vec::new(),
            session: None,
            connect_fut: None,
            media_port_cursor: 0,
        }
    }
}

pub(super) static STATE: SpinMutex<CranDeskState> = SpinMutex::new(CranDeskState::new());
pub(super) static REVISION: AtomicU64 = AtomicU64::new(1);
static REGISTERED: AtomicBool = AtomicBool::new(false);

pub(super) fn bump_rev() {
    REVISION.fetch_add(1, Ordering::Release);
}

pub(super) fn ensure_identity() -> Identity {
    if let Some(id) = STATE.lock().identity.clone() {
        return id;
    }
    let id = vr_captures::load_or_create_identity();
    STATE.lock().identity.get_or_insert(id).clone()
}

pub(super) fn self_fingerprint() -> [u8; 8] {
    if let Some(id) = STATE.lock().identity.as_ref() {
        return fingerprint(&id.public_key());
    }
    let id = vr_captures::load_or_create_identity();
    let fp = fingerprint(&id.public_key());
    let _ = STATE.lock().identity.get_or_insert(id);
    fp
}

pub(super) fn random_nonce_32() -> [u8; 32] {
    let mut out = [0u8; 32];
    if getrandom::fill(&mut out).is_ok() {
        return out;
    }
    let mut x = cpu::now_nanos() ^ 0x9E37_79B9_7F4A_7C15;
    for chunk in out.as_chunks_mut::<8>().0 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        *chunk = z.to_le_bytes();
    }
    out
}

/// Registers the preinstalled `CranDesk` app inside [`embedded_apps`].
pub fn register() {
    if REGISTERED.swap(true, Ordering::AcqRel) {
        return;
    }
    embedded_apps::register(EmbeddedAppRegistration {
        id: "crandesk",
        label: "CranDesk",
        init: on_init,
        mount,
        on_launch: Some(on_launch),
        on_screenshot: None,
    });
}

fn on_init() {
    let mut st = STATE.lock();
    assign_str_reusing_capacity(
        &mut st.status,
        "Ready for direct LAN discovery & USB Android host",
    );
}

fn on_launch() {
    {
        let mut st = STATE.lock();
        st.window_open = true;
        st.pending_actions.push_back(PendingAction::Scan);
    }
    bump_rev();
}

pub(super) fn close_window() {
    {
        let mut st = STATE.lock();
        st.window_open = false;
        st.pending_actions.push_back(PendingAction::Disconnect);
    }
    bump_rev();
}

pub(super) fn toggle_sharing() {
    {
        let mut st = STATE.lock();
        st.sharing = !st.sharing;
        let msg = if st.sharing {
            "Sharing discovery active on UDP 9970"
        } else {
            "Discovery paused"
        };
        assign_str_reusing_capacity(&mut st.status, msg);
    }
    bump_rev();
}

pub(super) fn queue_action(action: PendingAction) {
    STATE.lock().pending_actions.push_back(action);
    bump_rev();
}

pub(super) fn queue_input(action: InputAction, reliable: bool) {
    let mut st = STATE.lock();
    if st.session.is_none() {
        return;
    }
    if st.pending_inputs.len() >= 128 {
        // Coalesce stale pointer moves under heavy motion rather than dropping clicks/keys.
        if matches!(action, InputAction::PointerMoveAbs { .. }) {
            return;
        }
        st.pending_inputs.pop_front();
    }
    st.pending_inputs.push_back((action, reliable));
}

pub(super) fn trigger_scan() {
    queue_action(PendingAction::Scan);
}

pub(super) fn connect_peer(ip: [u8; 4], port: u16, name: String) {
    queue_action(PendingAction::Connect { ip, port, name });
}

pub(super) fn disconnect() {
    queue_action(PendingAction::Disconnect);
}

pub(super) fn launch_usb_android() {
    queue_action(PendingAction::LaunchUsbAndroid);
}

/// Polls bare-metal discovery UDP `:9970` and any active encrypted CranDesk viewer session
/// on the BSP loop (near-zero cost when idle, strictly non-blocking).
pub fn poll() {
    if !net::is_ready() {
        return;
    }

    // 1. Execute at most one queued UI action outside STATE lock.
    let next_action = STATE.lock().pending_actions.pop_front();
    if let Some(action) = next_action {
        match action {
            PendingAction::Scan => execute_scan(),
            PendingAction::Connect { ip, port, name } => start_connect(ip, port, name),
            PendingAction::Disconnect => tear_down_session(Some(Cow::Borrowed("Disconnected"))),
            PendingAction::RequestKeyframe => {
                let mut st = STATE.lock();
                let CranDeskState {
                    ref mut session,
                    ref mut pbuf,
                    ref mut pkt_pool,
                    ref mut pending_tcp_tx,
                    ..
                } = *st;
                if let Some(sess) = session.as_mut()
                    && let SessionPhase::Active(active) = &mut sess.phase
                    && active.ready
                {
                    let pbuf = pbuf.get_or_insert_with(PacketBuf::new);
                    let body = pbuf.begin(KIND_CONTROL);
                    body.push(7); // ControlMsg::RequestKeyFrame
                    if let Ok(framed) = active.tcp_tx.seal(pbuf) {
                        pending_tcp_tx.push_back(pkt_pool.take_copy(framed));
                    }
                }
            }
            PendingAction::LaunchUsbAndroid => execute_launch_usb_android(),
        }
    }

    // 2. Poll LAN discovery & peer gossip on UDP :9970.
    poll_discovery();

    // 3. Poll active viewer session (connect future, handshake, TCP control, UDP tiles/input).
    poll_session();
}
