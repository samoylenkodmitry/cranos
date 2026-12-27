//! Preinstalled native CranDesk application for CranOS.
//!
//! Speaks the full encrypted `CRDK` v1 protocol directly over CranOS's bare-metal
//! Ethernet/Wi-Fi stack (`AsyncTcpStream` + `net::subscribe_udp` / `net::udp_send_batch`)
//! using `cranvr_proto::secure` (X25519 + Ed25519 + HKDF-SHA256 + AES-256-GCM) and
//! `cranos_runtime::crandesk_wire` (`CodecMode::Tiles` with `lz4_flex`), with zero Linux VM
//! or hardware video decoder required.
//!
//! Supports viewing and controlling macOS, Linux, Android (both standalone in-app host and
//! bare-metal xHCI USB ADB Variant 2 launcher via [`crate::adb`]), and iOS (ReplayKit `Tiles`
//! + Bluetooth HID bridge).

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};

use cranos_runtime::crandesk_wire::{
    CRANDESK_PORT, CandidateV4, CodecMode, DiscoveryAnswer, HostControlEvent, InputAction,
    KIND_CURSOR, KIND_DISC_ANSWER, KIND_DISC_PEERS_ANSWER, KIND_DISC_QUERY, KIND_PROBE_ACK,
    KIND_TILE, MAGIC, MouseButton, PREAMBLE_LEN, PathKind, PeerHintV4, TileReceiver, WireKey,
    build_android_shell_host_cmd, decode_cursor_pos, decode_discovery_answer_into,
    decode_host_control, decode_peers_answer_into, decode_probe_ack, encode_bye,
    encode_client_hello_into, encode_discovery_answer_into, encode_discovery_query,
    encode_feedback, encode_input_datagram_into, encode_peers_query, encode_pong_into,
    encode_probe, encode_reliable_input_into, encode_viewport_size_into,
    make_preamble, parse_android_shell_launch_output, validate_preamble,
};
use cranos_runtime::kernel_60hz_pass4_ui_clone_hotpath::SharedArcStrSlot;
use cranos_runtime::kernel_apps_bridge_hotpath::{
    write_crandesk_detail_into, write_crandesk_host_port_into, write_crandesk_hud_line_into,
    write_crandesk_lan_subtitle_into, write_crandesk_peer_label_into,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{
    crandesk_canvas_size, crandesk_clamp_viewport, crandesk_normalize_cursor,
    write_crandesk_approve_status_into, write_crandesk_auth_status_into,
    write_crandesk_connected_status_into, write_crandesk_connecting_status_into,
    write_crandesk_found_hosts_status_into, write_crandesk_prefixed_status_into,
    write_crandesk_streaming_status_into, write_crandesk_usb_active_status_into,
    write_crandesk_usb_label_into, write_crandesk_usb_started_status_into,
};
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::{
    CachedString, UiFingerprintHasher, crandesk_fit_rect, crandesk_input_modifiers,
    crandesk_pointer_norm,
};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;
use cranos_runtime::net_iface::{IfaceId, UdpDatagram, UdpSubId};
use cranos_runtime::vr_host_hotpath::ByteBufPool;
use cranos_shell::controls::Action;
use cranpose::text::{FontWeight, TextUnit};
use cranpose::{prelude::*, rememberWindowStateAt};
use cranpose_core::remember;
use cranpose_foundation::PointerButton;
use cranpose_ui::{
    Alignment, BoxSpec, Color, ColumnSpec, FocusRequester, HorizontalAlignment, ImageBitmap,
    ImageSampling, Key, KeyEvent, LinearArrangement, Modifier, Rect, RowSpec, Size,
    VerticalAlignment,
};
use cranvr_proto::identity::{Identity, fingerprint, to_hex};
use cranvr_proto::secure::{self, Ephemeral, HostHello, Role, TcpRx, TcpTx, UdpRx, UdpTx};
use cranvr_proto::wire::{KIND_CONTROL, KIND_DATAGRAM, KIND_HANDSHAKE, PacketBuf};

use crate::adb;
use crate::app_window::{AppWindow, HEADER_H, Limits};
use crate::cpu;
use crate::embedded_apps::{self, EmbeddedAppRegistration};
use crate::net::{self, AsyncTcpStream, TcpNonblockErr};
use crate::sync::SpinMutex;
use crate::vr_captures;

const MAX_PEERS: usize = 24;
const MEDIA_PORT_BASE: u16 = 49970;
const MAX_HANDSHAKE_LEN: usize = 4096;
const MAX_CONTROL_LEN: usize = 4 * 1024 * 1024;
const PROBE_INTERVAL_NS: u64 = 1_000_000_000;
const BITMAP_MIN_INTERVAL_NS: u64 = 16_000_000;
const VIEWER_HEADER_H: f32 = 34.0;

#[derive(Clone, Debug)]
struct DiscoveredPeer {
    name: String,
    ip: [u8; 4],
    port: u16,
    fingerprint: [u8; 8],
    path_kind: PathKind,
    last_seen_ns: u64,
}

enum PendingAction {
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

type ConnectFut = Pin<Box<dyn Future<Output = Result<AsyncTcpStream, String>> + Send>>;
type DiscoveryReply = (Option<IfaceId>, [u8; 4], Option<[u8; 6]>, u16, Vec<u8>);

enum SessionPhase {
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
    Active {
        stream: AsyncTcpStream,
        tcp_tx: TcpTx,
        tcp_rx: TcpRx,
        udp_tx: UdpTx,
        udp_rx: UdpRx,
        rx_buf: Vec<u8>,
        ready: bool,
        awaiting_approval: bool,
    },
}

struct ViewerSession {
    peer_ip: [u8; 4],
    peer_port: u16,
    host_name: SharedArcStrSlot,
    phase: SessionPhase,
    media_udp_port: u16,
    media_udp_sub: Option<UdpSubId>,
    tiles: TileReceiver,
    bitmap: Option<ImageBitmap>,
    bitmap_dirty: bool,
    last_bitmap_ns: u64,
    display_w: u32,
    display_h: u32,
    cursor_x: i32,
    cursor_y: i32,
    cursor_visible: bool,
    input_seq: u32,
    probe_seq: u32,
    last_probe_ns: u64,
    rtt_us: Option<u32>,
    frames_in_window: u32,
    fps_window_ns: u64,
    fps: u32,
    last_viewport_sent: (u32, u32),
}

struct CranDeskState {
    identity: Option<Identity>,
    udp_sub: Option<UdpSubId>,
    window_open: bool,
    window_w: f32,
    window_h: f32,
    sharing: bool,
    scan_nonce: u64,
    gossip_nonce: u64,
    last_queries_answered: u64,
    peers: Vec<DiscoveredPeer>,
    peers_arc: Option<Arc<[DiscoveredPeer]>>,
    status: String,
    status_arc: SharedArcStrSlot,
    pending_actions: VecDeque<PendingAction>,
    pending_inputs: VecDeque<(InputAction, bool)>,
    pending_tcp_tx: VecDeque<Vec<u8>>,
    pending_udp_tx: Vec<Vec<u8>>,
    udp_rx_scratch: Vec<UdpDatagram>,
    disc_replies_scratch: Vec<DiscoveryReply>,
    pkt_pool: ByteBufPool,
    wire_scratch: Vec<u8>,
    pbuf: Option<PacketBuf>,
    disc_ans_scratch: Option<DiscoveryAnswer>,
    disc_hints_scratch: Vec<PeerHintV4>,
    session: Option<ViewerSession>,
    connect_fut: Option<ConnectFut>,
    media_port_cursor: u16,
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

static STATE: SpinMutex<CranDeskState> = SpinMutex::new(CranDeskState::new());
static REVISION: AtomicU64 = AtomicU64::new(1);
static REGISTERED: AtomicBool = AtomicBool::new(false);

fn bump_rev() {
    REVISION.fetch_add(1, Ordering::Release);
}

fn ensure_identity() -> Identity {
    if let Some(id) = STATE.lock().identity.clone() {
        return id;
    }
    let id = vr_captures::load_or_create_identity();
    STATE.lock().identity.get_or_insert(id).clone()
}

fn self_fingerprint() -> [u8; 8] {
    let id = ensure_identity();
    fingerprint(&id.public_key())
}

fn random_nonce_32() -> [u8; 32] {
    let mut out = [0u8; 32];
    if getrandom::fill(&mut out).is_ok() {
        return out;
    }
    let mut x = cpu::now_nanos() ^ 0x9E37_79B9_7F4A_7C15;
    for chunk in out.chunks_exact_mut(8) {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        chunk.copy_from_slice(&z.to_le_bytes());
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

fn close_window() {
    {
        let mut st = STATE.lock();
        st.window_open = false;
        st.pending_actions.push_back(PendingAction::Disconnect);
    }
    bump_rev();
}

fn toggle_sharing() {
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

fn queue_action(action: PendingAction) {
    STATE.lock().pending_actions.push_back(action);
    bump_rev();
}

fn queue_input(action: InputAction, reliable: bool) {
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

/// Requests a LAN + gossip peer scan on the next BSP poll tick.
pub fn trigger_scan() {
    queue_action(PendingAction::Scan);
}

/// Requests an encrypted CranDesk viewer connection to `ip:port` on the next BSP poll tick.
pub fn connect_peer(ip: [u8; 4], port: u16, name: String) {
    queue_action(PendingAction::Connect { ip, port, name });
}

/// Disconnects any active CranDesk viewer session.
pub fn disconnect() {
    queue_action(PendingAction::Disconnect);
}

/// Launches CranDesk's Android Variant 2 host over bare-metal USB ADB and connects to it.
pub fn launch_usb_android() {
    queue_action(PendingAction::LaunchUsbAndroid);
}

fn execute_scan() {
    let nonce = cpu::now_nanos() | 1;
    let gossip_nonce = nonce.wrapping_add(0x101) | 1;
    let query_arr = encode_discovery_query(nonce);
    let query = STATE.lock().pkt_pool.take_copy(&query_arr);
    let sent = net::udp_send_batch(
        None,
        [255, 255, 255, 255],
        Some([0xff; 6]),
        CRANDESK_PORT,
        CRANDESK_PORT,
        core::slice::from_ref(&query),
    );
    let mut st = STATE.lock();
    st.pkt_pool.recycle(query);
    st.scan_nonce = nonce;
    st.gossip_nonce = gossip_nonce;
    let msg = if sent > 0 {
        "Scanning LAN & peer gossip for CranDesk hosts..."
    } else {
        "Waiting for network interface..."
    };
    assign_str_reusing_capacity(&mut st.status, msg);
    bump_rev();
}

fn tear_down_session(status_msg: Option<Cow<'static, str>>) {
    let old_sub = {
        let mut st = STATE.lock();
        let st = &mut *st;
        st.connect_fut = None;
        st.pending_inputs.clear();
        while let Some(buf) = st.pending_tcp_tx.pop_front() {
            st.pkt_pool.recycle(buf);
        }
        for buf in st.pending_udp_tx.drain(..) {
            st.pkt_pool.recycle(buf);
        }
        let mut old_sub = None;
        if let Some(mut sess) = st.session.take() {
            old_sub = sess.media_udp_sub.take();
            if let SessionPhase::Active {
                ref mut stream,
                ref mut tcp_tx,
                ..
            } = sess.phase
            {
                let pbuf = st.pbuf.get_or_insert_with(PacketBuf::new);
                let body = pbuf.begin(KIND_CONTROL);
                body.extend_from_slice(&encode_bye());
                if let Ok(framed) = tcp_tx.seal(pbuf) {
                    let _ = stream.try_write_nonblocking(framed);
                    let _ = stream.poll_tx();
                }
            }
        }
        if let Some(msg) = status_msg {
            assign_str_reusing_capacity(&mut st.status, &msg);
        }
        old_sub
    };
    if let Some(sub) = old_sub {
        let _ = net::unsubscribe_udp(sub);
    }
    bump_rev();
}

fn start_connect(ip: [u8; 4], port: u16, name: String) {
    tear_down_session(None);
    let (local_port, sub_res) = {
        let mut st = STATE.lock();
        let p = MEDIA_PORT_BASE.wrapping_add(st.media_port_cursor % 100);
        st.media_port_cursor = st.media_port_cursor.wrapping_add(1);
        (p, None::<UdpSubId>)
    };
    let _ = sub_res;
    let media_sub = net::subscribe_udp(local_port, false).ok();
    let fut: ConnectFut = Box::pin(async move { AsyncTcpStream::connect(ip, port, 5_000).await });
    {
        let mut st = STATE.lock();
        write_crandesk_connecting_status_into(&mut st.status, &name, ip, port);
        st.connect_fut = Some(fut);
        let mut host_name_slot = SharedArcStrSlot::new();
        host_name_slot.set(&name);
        st.session = Some(ViewerSession {
            peer_ip: ip,
            peer_port: port,
            host_name: host_name_slot,
            phase: SessionPhase::Connecting,
            media_udp_port: local_port,
            media_udp_sub: media_sub,
            tiles: TileReceiver::new(),
            bitmap: None,
            bitmap_dirty: false,
            last_bitmap_ns: 0,
            display_w: 1920,
            display_h: 1080,
            cursor_x: 0,
            cursor_y: 0,
            cursor_visible: false,
            input_seq: 0,
            probe_seq: 0,
            last_probe_ns: 0,
            rtt_us: None,
            frames_in_window: 0,
            fps_window_ns: cpu::now_nanos(),
            fps: 0,
            last_viewport_sent: (0, 0),
        });
    }
    bump_rev();
}

fn execute_launch_usb_android() {
    if crate::xhci::adb_info().is_none() {
        assign_str_reusing_capacity(
            &mut STATE.lock().status,
            "No USB Android device attached (enable USB debugging & plug in)",
        );
        bump_rev();
        return;
    }
    let id = ensure_identity();
    let pub_hex = to_hex(&id.public_key());
    {
        assign_str_reusing_capacity(
            &mut STATE.lock().status,
            "Launching CranDesk host over bare-metal USB ADB...",
        );
    }
    bump_rev();

    let cmd = build_android_shell_host_cmd(&pub_hex, CRANDESK_PORT);
    match adb::shell(&cmd, 12_000) {
        Ok(out) => match parse_android_shell_launch_output(&out) {
            Ok((model, Some(ip))) => {
                let now = cpu::now_nanos();
                {
                    let mut st = STATE.lock();
                    if let Some(existing) = st.peers.iter_mut().find(|p| p.ip == ip) {
                        assign_str_reusing_capacity(&mut existing.name, &model);
                        existing.port = CRANDESK_PORT;
                        existing.last_seen_ns = now;
                    } else if st.peers.len() < MAX_PEERS {
                        st.peers.push(DiscoveredPeer {
                            name: model.clone(),
                            ip,
                            port: CRANDESK_PORT,
                            fingerprint: [0; 8],
                            path_kind: PathKind::classify_ipv4(ip),
                            last_seen_ns: now,
                        });
                    }
                    st.peers_arc = Some(Arc::from(st.peers.as_slice()));
                    write_crandesk_usb_active_status_into(
                        &mut st.status,
                        &model,
                        ip,
                        CRANDESK_PORT,
                    );
                }
                bump_rev();
                start_connect(ip, CRANDESK_PORT, model);
            }
            Ok((model, None)) => {
                write_crandesk_usb_started_status_into(
                    &mut STATE.lock().status,
                    &model,
                    CRANDESK_PORT,
                );
                bump_rev();
                execute_scan();
            }
            Err(err) => {
                write_crandesk_prefixed_status_into(
                    &mut STATE.lock().status,
                    "USB Android launch failed: ",
                    &err,
                );
                bump_rev();
            }
        },
        Err(err) => {
            write_crandesk_prefixed_status_into(&mut STATE.lock().status, "USB ADB failed: ", &err);
            bump_rev();
        }
    }
}

fn enqueue_sealed_control(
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

fn enqueue_sealed_datagram(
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

fn flush_tcp_tx(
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
                    && let SessionPhase::Active {
                        ref mut tcp_tx,
                        ready: true,
                        ..
                    } = sess.phase
                {
                    let pbuf = pbuf.get_or_insert_with(PacketBuf::new);
                    let body = pbuf.begin(KIND_CONTROL);
                    body.push(7); // ControlMsg::RequestKeyFrame
                    if let Ok(framed) = tcp_tx.seal(pbuf) {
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

fn poll_discovery() {
    let (sub_id, mut incoming) = {
        let mut st = STATE.lock();
        if st.udp_sub.is_none() {
            match net::subscribe_udp(CRANDESK_PORT, true) {
                Ok(id) => st.udp_sub = Some(id),
                Err(_) => return,
            }
        }
        let Some(id) = st.udp_sub else {
            return;
        };
        (id, core::mem::take(&mut st.udp_rx_scratch))
    };

    incoming.clear();
    net::drain_udp(sub_id, &mut incoming);
    if incoming.is_empty() {
        STATE.lock().udp_rx_scratch = incoming;
        return;
    }

    let now = cpu::now_nanos();
    let self_fp = self_fingerprint();
    let local_ip = net::primary_ipv4().unwrap_or([0; 4]);
    let mut replies: Vec<DiscoveryReply>;
    let mut changed = false;

    {
        let mut guard = STATE.lock();
        let CranDeskState {
            sharing,
            scan_nonce,
            gossip_nonce,
            last_queries_answered,
            peers,
            peers_arc,
            status,
            session,
            udp_rx_scratch,
            disc_replies_scratch,
            pkt_pool,
            wire_scratch,
            disc_ans_scratch,
            disc_hints_scratch,
            ..
        } = &mut *guard;
        replies = core::mem::take(disc_replies_scratch);
        replies.clear();
        let mut peers_changed = false;
        let scan_nonce = *scan_nonce;
        let gossip_nonce = *gossip_nonce;
        let ans = disc_ans_scratch.get_or_insert_with(|| DiscoveryAnswer {
            port: 0,
            fingerprint: [0; 8],
            caps: 0,
            name: String::new(),
            candidates_v4: Vec::with_capacity(4),
        });
        for pkt in incoming.drain(..) {
            if pkt.payload.len() < 15 || pkt.payload[0..4] != MAGIC {
                continue;
            }
            match pkt.payload[4] {
                KIND_DISC_QUERY if *sharing => {
                    let nonce = u64::from_le_bytes([
                        pkt.payload[7],
                        pkt.payload[8],
                        pkt.payload[9],
                        pkt.payload[10],
                        pkt.payload[11],
                        pkt.payload[12],
                        pkt.payload[13],
                        pkt.payload[14],
                    ]);
                    encode_discovery_answer_into(
                        nonce,
                        pkt.local_ip,
                        CRANDESK_PORT,
                        self_fp,
                        "CranOS",
                        wire_scratch,
                    );
                    replies.push((
                        Some(pkt.iface),
                        pkt.src_ip,
                        Some(pkt.src_mac),
                        pkt.src_port,
                        pkt_pool.take_copy(wire_scratch),
                    ));
                    *last_queries_answered = last_queries_answered.wrapping_add(1);
                    changed = true;
                }
                KIND_DISC_ANSWER => {
                    if decode_discovery_answer_into(&pkt.payload, scan_nonce, ans) {
                        if ans.fingerprint == self_fp || pkt.src_ip == local_ip {
                            continue;
                        }
                        let mut best_ip = pkt.src_ip;
                        let mut best_port = ans.port;
                        let mut best_kind = PathKind::classify_ipv4(pkt.src_ip);
                        for cand in &ans.candidates_v4 {
                            if cand.ip != local_ip && (cand.kind as u8) < (best_kind as u8) {
                                best_ip = cand.ip;
                                best_port = cand.port;
                                best_kind = cand.kind;
                            }
                        }
                        let is_new_lan_host = !peers
                            .iter()
                            .any(|p| p.fingerprint == ans.fingerprint && p.fingerprint != [0; 8]);
                        if let Some(existing) = peers.iter_mut().find(|p| {
                            (p.fingerprint != [0; 8] && p.fingerprint == ans.fingerprint)
                                || p.ip == best_ip
                        }) {
                            assign_str_reusing_capacity(&mut existing.name, &ans.name);
                            existing.ip = best_ip;
                            existing.port = best_port;
                            existing.fingerprint = ans.fingerprint;
                            existing.path_kind = best_kind;
                            existing.last_seen_ns = now;
                            peers_changed = true;
                        } else if peers.len() < MAX_PEERS {
                            peers.push(DiscoveredPeer {
                                name: ans.name.clone(),
                                ip: best_ip,
                                port: best_port,
                                fingerprint: ans.fingerprint,
                                path_kind: best_kind,
                                last_seen_ns: now,
                            });
                            peers_changed = true;
                        }
                        // Ask LAN-discovered hosts for cross-subnet/Tailscale peer hints via gossip.
                        if is_new_lan_host && gossip_nonce != 0 {
                            let pq = encode_peers_query(gossip_nonce);
                            replies.push((
                                Some(pkt.iface),
                                pkt.src_ip,
                                Some(pkt.src_mac),
                                ans.port,
                                pkt_pool.take_copy(&pq),
                            ));
                        }
                        if session.is_none() {
                            write_crandesk_found_hosts_status_into(status, peers.len());
                        }
                        changed = true;
                    }
                }
                KIND_DISC_PEERS_ANSWER => {
                    if decode_peers_answer_into(&pkt.payload, gossip_nonce, disc_hints_scratch) {
                        for h in disc_hints_scratch.iter() {
                            if h.ip == local_ip || peers.iter().any(|p| p.ip == h.ip) {
                                continue;
                            }
                            let q = encode_discovery_query(scan_nonce);
                            replies.push((
                                None,
                                h.ip,
                                None,
                                h.port,
                                pkt_pool.take_copy(&q),
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
        if peers_changed {
            *peers_arc = Some(Arc::from(peers.as_slice()));
        }
        *udp_rx_scratch = incoming;
    }

    if !replies.is_empty() {
        for (iface, dst_ip, dst_mac, dst_port, payload) in &replies {
            let _ = net::udp_send_batch(
                *iface,
                *dst_ip,
                *dst_mac,
                CRANDESK_PORT,
                *dst_port,
                core::slice::from_ref(payload),
            );
        }
        let mut guard = STATE.lock();
        for (_, _, _, _, payload) in replies.drain(..) {
            guard.pkt_pool.recycle(payload);
        }
        guard.disc_replies_scratch = replies;
    } else {
        STATE.lock().disc_replies_scratch = replies;
    }
    if changed {
        bump_rev();
    }
}

fn poll_session() {
    // Step A: Poll async TCP connect future outside STATE lock (avoids STATE -> NET_STATE nesting).
    let maybe_fut = STATE.lock().connect_fut.take();
    if let Some(mut fut) = maybe_fut {
        let mut cx = Context::from_waker(Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            Poll::Pending => {
                STATE.lock().connect_fut = Some(fut);
                return;
            }
            Poll::Ready(Err(err)) => {
                let mut msg = String::with_capacity(16 + err.len());
                write_crandesk_prefixed_status_into(&mut msg, "Connect failed: ", &err);
                tear_down_session(Some(Cow::Owned(msg)));
                return;
            }
            Poll::Ready(Ok(stream)) => {
                let mut guard = STATE.lock();
                let st = &mut *guard;
                if let Some(ref mut sess) = st.session {
                    sess.phase = SessionPhase::HandshakePreamble {
                        stream,
                        rx_buf: Vec::with_capacity(8192),
                    };
                    st.pending_tcp_tx
                        .push_back(st.pkt_pool.take_copy(&make_preamble()));
                    write_crandesk_auth_status_into(&mut st.status, sess.host_name.as_str());
                }
                bump_rev();
            }
        }
    }

    // Step B: Advance handshake or active session (temporarily take session out of STATE so
    // AsyncTcpStream & net UDP calls never nest inside STATE lock!).
    let (
        mut sess,
        mut pending_tcp,
        mut pending_udp,
        mut pending_inputs,
        mut udp_rx_scratch,
        mut pkt_pool,
        mut wire_scratch,
        mut pbuf,
        win_w,
        win_h,
    ) = {
        let mut st = STATE.lock();
        let Some(sess) = st.session.take() else {
            return;
        };
        let mut pool = ByteBufPool::new(128, 8192);
        core::mem::swap(&mut pool, &mut st.pkt_pool);
        (
            sess,
            core::mem::take(&mut st.pending_tcp_tx),
            core::mem::take(&mut st.pending_udp_tx),
            core::mem::take(&mut st.pending_inputs),
            core::mem::take(&mut st.udp_rx_scratch),
            pool,
            core::mem::take(&mut st.wire_scratch),
            st.pbuf.take().unwrap_or_else(PacketBuf::new),
            st.window_w,
            st.window_h,
        )
    };

    let now = cpu::now_nanos();
    let mut ui_dirty = false;
    let mut new_status: Option<String> = None;
    let mut fatal_err: Option<Cow<'static, str>> = None;

    match &mut sess.phase {
        SessionPhase::Connecting => {}
        SessionPhase::HandshakePreamble { stream, rx_buf } => {
            if let Err(e) = flush_tcp_tx(stream, &mut pending_tcp, &mut pkt_pool) {
                fatal_err = Some(Cow::Borrowed(e));
            } else {
                let mut tmp = [0u8; 64];
                match stream.try_read_nonblocking(&mut tmp) {
                    Ok(Some(0)) => fatal_err = Some(Cow::Borrowed("peer closed during preamble")),
                    Ok(Some(n)) => rx_buf.extend_from_slice(&tmp[..n]),
                    Ok(None) => {}
                    Err(e) => fatal_err = Some(Cow::Borrowed(e)),
                }
                if fatal_err.is_none() && rx_buf.len() >= PREAMBLE_LEN {
                    let mut peer_preamble = [0u8; PREAMBLE_LEN];
                    peer_preamble.copy_from_slice(&rx_buf[..PREAMBLE_LEN]);
                    rx_buf.drain(..PREAMBLE_LEN);
                    if let Err(e) = validate_preamble(&peer_preamble) {
                        fatal_err = Some(Cow::Borrowed(e));
                    } else if let Ok(eph) = Ephemeral::new() {
                        let pub_eph = eph.public();
                        let mut pkt = pkt_pool.take_empty();
                        pkt.extend_from_slice(&((1 + pub_eph.len()) as u32).to_le_bytes());
                        pkt.push(KIND_HANDSHAKE);
                        pkt.extend_from_slice(&pub_eph);
                        pending_tcp.push_back(pkt);
                        let leftover = core::mem::take(rx_buf);
                        let dummy = core::mem::replace(
                            &mut sess.phase,
                            SessionPhase::Connecting,
                        );
                        if let SessionPhase::HandshakePreamble { stream, .. } = dummy {
                            sess.phase = SessionPhase::HandshakeHostHello {
                                stream,
                                eph,
                                my_preamble: make_preamble(),
                                peer_preamble,
                                rx_buf: leftover,
                            };
                        }
                    } else {
                        fatal_err = Some(Cow::Borrowed("X25519 key generation failed"));
                    }
                }
            }
        }
        SessionPhase::HandshakeHostHello {
            stream,
            eph,
            my_preamble,
            peer_preamble,
            rx_buf,
        } => {
            if let Err(e) = flush_tcp_tx(stream, &mut pending_tcp, &mut pkt_pool) {
                fatal_err = Some(Cow::Borrowed(e));
            } else {
                let mut tmp = [0u8; 512];
                loop {
                    match stream.try_read_nonblocking(&mut tmp) {
                        Ok(Some(0)) => {
                            fatal_err = Some(Cow::Borrowed("peer closed during handshake"));
                            break;
                        }
                        Ok(Some(n)) => {
                            rx_buf.extend_from_slice(&tmp[..n]);
                            if rx_buf.len() > MAX_HANDSHAKE_LEN + 4 {
                                fatal_err = Some(Cow::Borrowed("oversized handshake packet"));
                                break;
                            }
                        }
                        Ok(None) => break,
                        Err(e) => {
                            fatal_err = Some(Cow::Borrowed(e));
                            break;
                        }
                    }
                }
                if fatal_err.is_none() && rx_buf.len() >= 4 {
                    let pkt_len =
                        u32::from_le_bytes([rx_buf[0], rx_buf[1], rx_buf[2], rx_buf[3]]) as usize;
                    if pkt_len == 0 || pkt_len > MAX_HANDSHAKE_LEN {
                        fatal_err = Some(Cow::Borrowed("invalid handshake length"));
                    } else if rx_buf.len() >= 4 + pkt_len {
                        let parsed = {
                            let body = &rx_buf[4..4 + pkt_len];
                            if body.first().copied() != Some(KIND_HANDSHAKE) {
                                Err("missing HostHello")
                            } else {
                                HostHello::parse(&body[1..]).map_err(|_| "malformed HostHello")
                            }
                        };
                        rx_buf.drain(..4 + pkt_len);
                        match parsed {
                            Err(msg) => fatal_err = Some(Cow::Borrowed(msg)),
                            Ok(host_hello) => {
                                let transcript = secure::transcript_hash(
                                    my_preamble,
                                    peer_preamble,
                                    &eph.public(),
                                    &host_hello.ephemeral,
                                    &host_hello.key,
                                );
                                if !secure::verify_host(
                                    &host_hello.key,
                                    &transcript,
                                    &host_hello.signature,
                                ) {
                                    fatal_err = Some(Cow::Borrowed("invalid host signature"));
                                } else {
                                    match eph.agree(&host_hello.ephemeral) {
                                        Err(_) => {
                                            fatal_err =
                                                Some(Cow::Borrowed("X25519 agreement failed"))
                                        }
                                        Ok(shared) => {
                                            let identity = ensure_identity();
                                            let mut ch = secure::derive(
                                                Role::Client,
                                                &shared,
                                                &transcript,
                                            );
                                            // Flight 3: Sealed ClientAuth.
                                            let sig =
                                                secure::sign_as_client(&identity, &transcript);
                                            let ab = pbuf.begin(KIND_HANDSHAKE);
                                            ab.extend_from_slice(&identity.public_key());
                                            ab.extend_from_slice(&sig);
                                            if let Ok(framed) = ch.tcp_tx.seal(&mut pbuf) {
                                                pending_tcp.push_back(pkt_pool.take_copy(framed));
                                            }
                                            // ControlMsg::ClientHello requesting CodecMode::Tiles.
                                            let local_ip = net::primary_ipv4().unwrap_or([0; 4]);
                                            let cand_arr = [CandidateV4 {
                                                ip: local_ip,
                                                port: sess.media_udp_port,
                                                kind: PathKind::Lan,
                                            }];
                                            let cands: &[CandidateV4] = if local_ip != [0; 4] {
                                                &cand_arr
                                            } else {
                                                &[]
                                            };
                                            let nonce = random_nonce_32();
                                            encode_client_hello_into(
                                                "CranOS",
                                                cranos_runtime::crandesk_wire::CRANOS_CAPS,
                                                cands,
                                                CodecMode::Tiles,
                                                60,
                                                30_000_000,
                                                &nonce,
                                                &mut wire_scratch,
                                            );
                                            enqueue_sealed_control(
                                                &mut pbuf,
                                                &mut ch.tcp_tx,
                                                &mut pending_tcp,
                                                &mut pkt_pool,
                                                &wire_scratch,
                                            );
                                            let leftover = core::mem::take(rx_buf);
                                            let dummy = core::mem::replace(
                                                &mut sess.phase,
                                                SessionPhase::Connecting,
                                            );
                                            if let SessionPhase::HandshakeHostHello {
                                                stream,
                                                ..
                                            } = dummy
                                            {
                                                sess.phase = SessionPhase::Active {
                                                    stream,
                                                    tcp_tx: ch.tcp_tx,
                                                    tcp_rx: ch.tcp_rx,
                                                    udp_tx: ch.udp_tx,
                                                    udp_rx: ch.udp_rx,
                                                    rx_buf: leftover,
                                                    ready: false,
                                                    awaiting_approval: false,
                                                };
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        SessionPhase::Active {
            stream,
            tcp_tx,
            tcp_rx,
            udp_tx,
            udp_rx,
            rx_buf,
            ready,
            awaiting_approval,
        } => {
            // Drain incoming TCP control stream.
            let mut tmp = [0u8; 4096];
            for _ in 0..8 {
                match stream.try_read_nonblocking(&mut tmp) {
                    Ok(Some(0)) => {
                        fatal_err = Some(Cow::Borrowed("host closed connection"));
                        break;
                    }
                    Ok(Some(n)) => rx_buf.extend_from_slice(&tmp[..n]),
                    Ok(None) => break,
                    Err(e) => {
                        fatal_err = Some(Cow::Borrowed(e));
                        break;
                    }
                }
            }

            // Parse complete sealed TCP control frames in place with a single trailing consume.
            let mut cursor = 0usize;
            while fatal_err.is_none() && rx_buf.len().saturating_sub(cursor) >= 4 {
                let frame_len = u32::from_le_bytes([
                    rx_buf[cursor],
                    rx_buf[cursor + 1],
                    rx_buf[cursor + 2],
                    rx_buf[cursor + 3],
                ]) as usize;
                if frame_len == 0 || frame_len > MAX_CONTROL_LEN {
                    fatal_err = Some(Cow::Borrowed("invalid control packet length"));
                    break;
                }
                if rx_buf.len().saturating_sub(cursor + 4) < frame_len {
                    break;
                }
                let record = &mut rx_buf[cursor + 4..cursor + 4 + frame_len];
                cursor += 4 + frame_len;
                match tcp_rx.open(record) {
                    Err(_) => {
                        fatal_err = Some(Cow::Borrowed("control channel decrypt error"));
                        break;
                    }
                    Ok(content) => {
                        if content.first().copied() != Some(KIND_CONTROL) {
                            continue;
                        }
                        if let Some(ev) = decode_host_control(&content[1..]) {
                            match ev {
                                HostControlEvent::HostWelcome {
                                    host_name,
                                    displays,
                                    active_display,
                                    requires_approval,
                                    ..
                                } => {
                                    sess.host_name.set(&host_name);
                                    if let Some(d) = displays
                                        .iter()
                                        .find(|d| d.index == active_display)
                                        .or_else(|| displays.first())
                                    {
                                        sess.display_w = d.width.max(1);
                                        sess.display_h = d.height.max(1);
                                    }
                                    *awaiting_approval = requires_approval;
                                    let mut msg = String::with_capacity(host_name.len() + 36);
                                    if requires_approval {
                                        write_crandesk_approve_status_into(&mut msg, &host_name);
                                    } else {
                                        write_crandesk_connected_status_into(&mut msg, &host_name);
                                    }
                                    new_status = Some(msg);
                                    ui_dirty = true;
                                }
                                HostControlEvent::SessionReady { .. } => {
                                    *ready = true;
                                    *awaiting_approval = false;
                                    let hname = sess.host_name.as_str();
                                    let mut msg = String::with_capacity(hname.len() + 24);
                                    write_crandesk_streaming_status_into(&mut msg, hname);
                                    new_status = Some(msg);
                                    // Immediately probe host UDP endpoint and request keyframe + viewport size.
                                    sess.probe_seq = sess.probe_seq.wrapping_add(1);
                                    let probe = encode_probe(sess.probe_seq, 0, now);
                                    enqueue_sealed_datagram(
                                        &mut pbuf,
                                        udp_tx,
                                        &mut pending_udp,
                                        &mut pkt_pool,
                                        &probe,
                                    );
                                    sess.last_probe_ns = now;
                                    let (vw, vh) = crandesk_clamp_viewport(
                                        win_w,
                                        win_h,
                                        HEADER_H,
                                        VIEWER_HEADER_H,
                                    );
                                    sess.last_viewport_sent = (vw, vh);
                                    encode_viewport_size_into(vw, vh, &mut wire_scratch);
                                    enqueue_sealed_control(
                                        &mut pbuf,
                                        tcp_tx,
                                        &mut pending_tcp,
                                        &mut pkt_pool,
                                        &wire_scratch,
                                    );
                                    enqueue_sealed_control(
                                        &mut pbuf,
                                        tcp_tx,
                                        &mut pending_tcp,
                                        &mut pkt_pool,
                                        &[7],
                                    );
                                    ui_dirty = true;
                                }
                                HostControlEvent::Rejected { reason } => {
                                    let mut msg = String::with_capacity(reason.len() + 28);
                                    write_crandesk_prefixed_status_into(
                                        &mut msg,
                                        "Host rejected connection: ",
                                        &reason,
                                    );
                                    fatal_err = Some(Cow::Owned(msg));
                                    break;
                                }
                                HostControlEvent::Displays(displays) => {
                                    if let Some(d) = displays.first() {
                                        sess.display_w = d.width.max(1);
                                        sess.display_h = d.height.max(1);
                                        ui_dirty = true;
                                    }
                                }
                                HostControlEvent::Ping { seq, t0_ns } => {
                                    encode_pong_into(seq, t0_ns, now, cpu::now_nanos(), &mut wire_scratch);
                                    enqueue_sealed_control(
                                        &mut pbuf,
                                        tcp_tx,
                                        &mut pending_tcp,
                                        &mut pkt_pool,
                                        &wire_scratch,
                                    );
                                }
                                HostControlEvent::Bye => {
                                    fatal_err = Some(Cow::Borrowed("Host ended session"));
                                    break;
                                }
                                HostControlEvent::Other(_) => {}
                            }
                        }
                    }
                }
            }
            if cursor >= rx_buf.len() {
                rx_buf.clear();
                if rx_buf.capacity() > 64 * 1024 {
                    rx_buf.shrink_to(64 * 1024);
                }
            } else if cursor > 0 {
                rx_buf.drain(..cursor);
            }

            if fatal_err.is_none() && *ready {
                // Periodically probe host UDP path so host knows our UDP port & tracks RTT.
                if now.saturating_sub(sess.last_probe_ns) >= PROBE_INTERVAL_NS {
                    sess.probe_seq = sess.probe_seq.wrapping_add(1);
                    let probe = encode_probe(sess.probe_seq, 0, now);
                    enqueue_sealed_datagram(
                        &mut pbuf,
                        udp_tx,
                        &mut pending_udp,
                        &mut pkt_pool,
                        &probe,
                    );
                    sess.last_probe_ns = now;
                }

                // Update remote viewport hint when CranDesk window is resized.
                let cur_vp = crandesk_clamp_viewport(win_w, win_h, HEADER_H, VIEWER_HEADER_H);
                if cur_vp != sess.last_viewport_sent {
                    sess.last_viewport_sent = cur_vp;
                    encode_viewport_size_into(cur_vp.0, cur_vp.1, &mut wire_scratch);
                    enqueue_sealed_control(
                        &mut pbuf,
                        tcp_tx,
                        &mut pending_tcp,
                        &mut pkt_pool,
                        &wire_scratch,
                    );
                }

                // Forward queued user inputs over sealed UDP (plus ReliableInput over TCP for
                // discrete clicks/key transitions so nothing ever sticks).
                while let Some((action, reliable)) = pending_inputs.pop_front() {
                    sess.input_seq = sess.input_seq.wrapping_add(1);
                    encode_input_datagram_into(sess.input_seq, now, &action, &mut wire_scratch);
                    enqueue_sealed_datagram(
                        &mut pbuf,
                        udp_tx,
                        &mut pending_udp,
                        &mut pkt_pool,
                        &wire_scratch,
                    );
                    if reliable {
                        encode_reliable_input_into(sess.input_seq, now, &action, &mut wire_scratch);
                        enqueue_sealed_control(
                            &mut pbuf,
                            tcp_tx,
                            &mut pending_tcp,
                            &mut pkt_pool,
                            &wire_scratch,
                        );
                    }
                }

                // Drain incoming sealed UDP media datagrams (Tiles, Cursor, ProbeAck).
                if let Some(sub) = sess.media_udp_sub {
                    udp_rx_scratch.clear();
                    net::drain_udp(sub, &mut udp_rx_scratch);
                    let mut saw_frame_end = false;
                    let mut tile_error = false;
                    for mut dg in udp_rx_scratch.drain(..) {
                        let Ok(content) = udp_rx.open(&mut dg.payload) else {
                            continue;
                        };
                        if content.len() < 2 || content[0] != KIND_DATAGRAM {
                            continue;
                        }
                        let inner = &content[1..];
                        match inner[0] {
                            KIND_PROBE_ACK => {
                                if let Some(ack) = decode_probe_ack(inner) {
                                    let rtt_ns = now.saturating_sub(ack.t0_ns);
                                    sess.rtt_us = Some((rtt_ns / 1_000).min(u32::MAX as u64) as u32);
                                    ui_dirty = true;
                                }
                            }
                            KIND_CURSOR => {
                                if let Some(c) = decode_cursor_pos(inner) {
                                    sess.cursor_x = c.x;
                                    sess.cursor_y = c.y;
                                    sess.cursor_visible = c.visible;
                                    ui_dirty = true;
                                }
                            }
                            KIND_TILE => match sess.tiles.push_tile_datagram(inner) {
                                Ok(Some(frame_end)) => {
                                    sess.bitmap_dirty = true;
                                    if frame_end {
                                        saw_frame_end = true;
                                    }
                                }
                                Ok(None) => {}
                                Err(_) => {
                                    tile_error = true;
                                }
                            },
                            _ => {}
                        }
                    }
                    if tile_error {
                        let fb_pkt = encode_feedback(0, true, 1);
                        enqueue_sealed_datagram(
                            &mut pbuf,
                            udp_tx,
                            &mut pending_udp,
                            &mut pkt_pool,
                            &fb_pkt,
                        );
                    }
                    if sess.bitmap_dirty
                        && sess.tiles.width > 0
                        && sess.tiles.height > 0
                        && (saw_frame_end
                            || now.saturating_sub(sess.last_bitmap_ns) >= BITMAP_MIN_INTERVAL_NS)
                    {
                        if let Ok(bmp) = ImageBitmap::from_rgba8(
                            sess.tiles.width,
                            sess.tiles.height,
                            sess.tiles.rgba.clone(),
                        ) {
                            sess.bitmap = Some(bmp);
                            sess.bitmap_dirty = false;
                            sess.last_bitmap_ns = now;
                            sess.frames_in_window = sess.frames_in_window.saturating_add(1);
                            if now.saturating_sub(sess.fps_window_ns) >= 1_000_000_000 {
                                sess.fps = sess.frames_in_window;
                                sess.frames_in_window = 0;
                                sess.fps_window_ns = now;
                            }
                            ui_dirty = true;
                        }
                    }
                }
            }

            if fatal_err.is_none()
                && let Err(e) = flush_tcp_tx(stream, &mut pending_tcp, &mut pkt_pool)
            {
                fatal_err = Some(Cow::Borrowed(e));
            }
        }
    }

    // Flush sealed UDP datagrams outside STATE lock directly from pending_udp and recycle buffers.
    if !pending_udp.is_empty() && fatal_err.is_none() {
        let _ = net::udp_send_batch(
            None,
            sess.peer_ip,
            None,
            sess.media_udp_port,
            sess.peer_port,
            &pending_udp,
        );
    }
    for buf in pending_udp.drain(..) {
        pkt_pool.recycle(buf);
    }

    if let Some(err) = fatal_err {
        if let Some(sub) = sess.media_udp_sub.take() {
            let _ = net::unsubscribe_udp(sub);
        }
        let mut st = STATE.lock();
        assign_str_reusing_capacity(&mut st.status, &err);
        st.pending_inputs.clear();
        while let Some(buf) = st.pending_tcp_tx.pop_front() {
            pkt_pool.recycle(buf);
        }
        while let Some(buf) = pending_tcp.pop_front() {
            pkt_pool.recycle(buf);
        }
        for buf in st.pending_udp_tx.drain(..) {
            pkt_pool.recycle(buf);
        }
        st.pkt_pool = pkt_pool;
        st.wire_scratch = wire_scratch;
        st.pbuf = Some(pbuf);
        st.udp_rx_scratch = udp_rx_scratch;
        bump_rev();
        return;
    }

    {
        let mut st = STATE.lock();
        if let Some(msg) = new_status {
            st.status = msg;
        }
        st.session = Some(sess);
        st.pending_tcp_tx = pending_tcp;
        st.pending_udp_tx = pending_udp;
        st.pkt_pool = pkt_pool;
        st.wire_scratch = wire_scratch;
        st.pbuf = Some(pbuf);
        st.udp_rx_scratch = udp_rx_scratch;
        // Preserve any new inputs queued during this poll while placing leftovers back.
        for item in pending_inputs.into_iter().rev() {
            st.pending_inputs.push_front(item);
        }
    }
    if ui_dirty {
        bump_rev();
    }
}

fn map_mouse_button(btn: PointerButton) -> MouseButton {
    match btn {
        PointerButton::Primary => MouseButton::Left,
        PointerButton::Secondary => MouseButton::Right,
        PointerButton::Middle => MouseButton::Middle,
        PointerButton::Back => MouseButton::Back,
        PointerButton::Forward => MouseButton::Forward,
    }
}

fn map_key(key: Key) -> Option<WireKey> {
    match key {
        Key::A => Some(WireKey::Char(b'a')),
        Key::B => Some(WireKey::Char(b'b')),
        Key::C => Some(WireKey::Char(b'c')),
        Key::D => Some(WireKey::Char(b'd')),
        Key::E => Some(WireKey::Char(b'e')),
        Key::F => Some(WireKey::Char(b'f')),
        Key::G => Some(WireKey::Char(b'g')),
        Key::H => Some(WireKey::Char(b'h')),
        Key::I => Some(WireKey::Char(b'i')),
        Key::J => Some(WireKey::Char(b'j')),
        Key::K => Some(WireKey::Char(b'k')),
        Key::L => Some(WireKey::Char(b'l')),
        Key::M => Some(WireKey::Char(b'm')),
        Key::N => Some(WireKey::Char(b'n')),
        Key::O => Some(WireKey::Char(b'o')),
        Key::P => Some(WireKey::Char(b'p')),
        Key::Q => Some(WireKey::Char(b'q')),
        Key::R => Some(WireKey::Char(b'r')),
        Key::S => Some(WireKey::Char(b's')),
        Key::T => Some(WireKey::Char(b't')),
        Key::U => Some(WireKey::Char(b'u')),
        Key::V => Some(WireKey::Char(b'v')),
        Key::W => Some(WireKey::Char(b'w')),
        Key::X => Some(WireKey::Char(b'x')),
        Key::Y => Some(WireKey::Char(b'y')),
        Key::Z => Some(WireKey::Char(b'z')),
        Key::One => Some(WireKey::Char(b'1')),
        Key::Two => Some(WireKey::Char(b'2')),
        Key::Three => Some(WireKey::Char(b'3')),
        Key::Four => Some(WireKey::Char(b'4')),
        Key::Five => Some(WireKey::Char(b'5')),
        Key::Six => Some(WireKey::Char(b'6')),
        Key::Seven => Some(WireKey::Char(b'7')),
        Key::Eight => Some(WireKey::Char(b'8')),
        Key::Nine => Some(WireKey::Char(b'9')),
        Key::Zero => Some(WireKey::Char(b'0')),
        Key::Enter => Some(WireKey::Enter),
        Key::Escape => Some(WireKey::Escape),
        Key::Backspace => Some(WireKey::Backspace),
        Key::Tab => Some(WireKey::Tab),
        Key::Spacebar => Some(WireKey::Space),
        Key::Delete => Some(WireKey::Delete),
        Key::MoveHome => Some(WireKey::Home),
        Key::MoveEnd => Some(WireKey::End),
        Key::PageUp => Some(WireKey::PageUp),
        Key::PageDown => Some(WireKey::PageDown),
        Key::DirectionLeft => Some(WireKey::Left),
        Key::DirectionRight => Some(WireKey::Right),
        Key::DirectionUp => Some(WireKey::Up),
        Key::DirectionDown => Some(WireKey::Down),
        _ => None,
    }
}

fn forward_key_event(ev: &KeyEvent) -> bool {
    let m = ev.modifiers();
    let mods = crandesk_input_modifiers(m.shift, m.ctrl, m.alt, m.meta);
    let pressed = ev.is_key_down();
    let text = ev.text();
    let mapped = map_key(ev.key());
    if pressed && !text.is_empty() && !m.ctrl && !m.alt && !m.meta {
        let mut chars = text.chars();
        if let Some(ch) = chars.next()
            && chars.next().is_none()
            && !ch.is_control()
        {
            if ch.is_ascii()
                && let Some(wk) = mapped
            {
                queue_input(
                    InputAction::Key {
                        key: wk,
                        pressed: true,
                        modifiers: mods,
                    },
                    true,
                );
                return true;
            }
            queue_input(
                InputAction::Text {
                    text: String::from(text),
                },
                true,
            );
            return true;
        }
    }
    if let Some(wk) = mapped {
        queue_input(
            InputAction::Key {
                key: wk,
                pressed,
                modifiers: mods,
            },
            true,
        );
        return true;
    }
    false
}

fn style(size: f32, color: Color, bold: bool) -> TextStyle {
    TextStyle {
        span_style: SpanStyle {
            color: Some(color),
            font_size: TextUnit::Sp(size),
            font_weight: bold.then_some(FontWeight::BOLD),
            ..Default::default()
        },
        ..Default::default()
    }
}

struct ViewerSnapshot {
    host_name: Option<Arc<str>>,
    ip: [u8; 4],
    port: u16,
    bitmap: Option<ImageBitmap>,
    frame_w: u32,
    frame_h: u32,
    display_w: u32,
    display_h: u32,
    cursor_x: i32,
    cursor_y: i32,
    cursor_visible: bool,
    fps: u32,
    rtt_us: Option<u32>,
}

#[derive(Default)]
struct CranDeskMountCache {
    detail: CachedString,
    hud_line: CachedString,
    lan_sub: CachedString,
    usb_label: CachedString,
}

fn mount() {
    let _rev = REVISION.load(Ordering::Acquire);
    let (sharing, peers, status, answered, win_w, win_h, viewer) = {
        let mut st = STATE.lock();
        if !st.window_open {
            return;
        }
        let viewer = st.session.as_ref().map(|s| ViewerSnapshot {
            host_name: s.host_name.snapshot(),
            ip: s.peer_ip,
            port: s.peer_port,
            bitmap: s.bitmap.clone(),
            frame_w: s.tiles.width,
            frame_h: s.tiles.height,
            display_w: s.display_w,
            display_h: s.display_h,
            cursor_x: s.cursor_x,
            cursor_y: s.cursor_y,
            cursor_visible: s.cursor_visible,
            fps: s.fps,
            rtt_us: s.rtt_us,
        });
        let peers = if viewer.is_none() {
            st.peers_arc.as_ref().map(Arc::clone)
        } else {
            None
        };
        let status = if viewer.as_ref().is_none_or(|v| v.bitmap.is_none()) {
            let CranDeskState {
                status,
                status_arc,
                ..
            } = &mut *st;
            status_arc.sync_from(status)
        } else {
            None
        };
        (
            st.sharing,
            peers,
            status,
            st.last_queries_answered,
            st.window_w,
            st.window_h,
            viewer,
        )
    };

    let (ip, usb_adb_attached) = if viewer.is_none() {
        (net::ip_string(), crate::xhci::adb_info())
    } else {
        (String::new(), None)
    };
    let card_bg = Color::rgba(0.11, 0.125, 0.16, 1.0);
    let green = Color::rgba(0.16, 0.72, 0.42, 1.0);
    let blue = Color::rgba(0.20, 0.48, 0.92, 1.0);
    let red = Color::rgba(0.76, 0.22, 0.24, 1.0);
    let muted = Color::rgba(0.62, 0.66, 0.74, 1.0);
    let btn_bg = Color::rgba(0.20, 0.23, 0.29, 1.0);

    cranpose::key(0x4352_444b_0000_0001u64, move || {
        let win_state = rememberWindowStateAt(120.0, 72.0, 960.0, 640.0);
        let focus = remember(FocusRequester::new).with(Clone::clone);
        let cache = remember(|| Rc::new(RefCell::new(CranDeskMountCache::default())))
            .with(|c| Rc::clone(c));
        let has_viewer = viewer.is_some();
        let detail = {
            let mut c = cache.borrow_mut();
            let mut h = UiFingerprintHasher::new();
            match &viewer {
                Some(v) => {
                    let hname = v.host_name.as_deref().unwrap_or("");
                    h.write_u64(1);
                    h.write_str(hname);
                    h.write_bytes(&v.ip);
                    h.write_u64(u64::from(v.port));
                    String::from(c.detail.get_or_write(h.finish(), |buf| {
                        write_crandesk_detail_into(buf, hname, v.ip, v.port);
                    }))
                }
                None => {
                    h.write_u64(0);
                    h.write_str(&ip);
                    h.write_u64(u64::from(CRANDESK_PORT));
                    String::from(c.detail.get_or_write(h.finish(), |buf| {
                        write_crandesk_host_port_into(buf, &ip, CRANDESK_PORT);
                    }))
                }
            }
        };
        let win = AppWindow {
            id: String::from("crandesk"),
            title: String::from("CranDesk"),
            detail,
            state: win_state,
            active: true,
            limits: Some(Limits {
                min: Size::new(420.0, 300.0),
                max: Size::new(1920.0, 1200.0),
            }),
            on_close: Action::new(close_window),
            on_resized: Rc::new(|w, h| {
                let mut st = STATE.lock();
                st.window_w = w.max(420.0);
                st.window_h = h.max(300.0);
                bump_rev();
            }),
            inset: 48.0,
        };
        let key_mod = Modifier::empty().on_preview_key_event(move |ev| {
            if has_viewer {
                forward_key_event(ev)
            } else {
                false
            }
        });
        let status = status.clone();
        AppWindow(
            win,
            key_mod,
            || {},
            move || {
                if let Some(ref v) = viewer {
                    let (canvas_w, canvas_h) =
                        crandesk_canvas_size(win_w, win_h, HEADER_H, VIEWER_HEADER_H);
                    let fw = if v.frame_w > 0 { v.frame_w } else { v.display_w };
                    let fh = if v.frame_h > 0 { v.frame_h } else { v.display_h };
                    let hud_cache = Rc::clone(&cache);
                    {
                        let mut c = hud_cache.borrow_mut();
                        let hname = v.host_name.as_deref().unwrap_or("");
                        let mut h = UiFingerprintHasher::new();
                        h.write_str(hname);
                        h.write_u64(u64::from(fw));
                        h.write_u64(u64::from(fh));
                        h.write_u64(u64::from(v.fps));
                        h.write_opt_u64(v.rtt_us.map(u64::from));
                        c.hud_line.get_or_write(h.finish(), |buf| {
                            write_crandesk_hud_line_into(
                                buf,
                                hname,
                                fw,
                                fh,
                                v.fps,
                                v.rtt_us,
                            );
                        });
                    }
                    let bmp_outer = v.bitmap.clone();
                    let waiting = bmp_outer.is_none();
                    let cur_vis = v.cursor_visible;
                    let cur_nx = crandesk_normalize_cursor(v.cursor_x, v.display_w);
                    let cur_ny = crandesk_normalize_cursor(v.cursor_y, v.display_h);
                    let focus_outer = focus.clone();
                    let status_outer = status.clone();

                    Column(
                        Modifier::empty()
                            .fill_max_size()
                            .background(Color::rgba(0.04, 0.05, 0.07, 1.0)),
                        ColumnSpec::new()
                            .vertical_arrangement(LinearArrangement::spaced_by(0.0))
                            .horizontal_alignment(HorizontalAlignment::Start),
                        move || {
                            let hud_cache = Rc::clone(&hud_cache);
                            Row(
                                Modifier::empty()
                                    .fill_max_width()
                                    .height(VIEWER_HEADER_H)
                                    .background(Color::rgba(0.09, 0.10, 0.13, 1.0))
                                    .padding_symmetric(10.0, 4.0),
                                RowSpec::new()
                                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    Text(
                                        String::from(hud_cache.borrow().hud_line.as_str()),
                                        Modifier::empty(),
                                        style(12.0, Color::WHITE, false),
                                    );
                                    Row(
                                        Modifier::empty(),
                                        RowSpec::new()
                                            .horizontal_arrangement(
                                                LinearArrangement::spaced_by(6.0),
                                            )
                                            .vertical_alignment(
                                                VerticalAlignment::CenterVertically,
                                            ),
                                        move || {
                                            Box(
                                                Modifier::empty()
                                                    .background(btn_bg)
                                                    .rounded_corners(5.0)
                                                    .padding_symmetric(8.0, 4.0)
                                                    .clickable(|_| {
                                                        queue_action(
                                                            PendingAction::RequestKeyframe,
                                                        )
                                                    }),
                                                BoxSpec::new()
                                                    .content_alignment(Alignment::CENTER),
                                                || {
                                                    Text(
                                                        "Refresh",
                                                        Modifier::empty(),
                                                        style(11.0, Color::WHITE, false),
                                                    );
                                                },
                                            );
                                            Box(
                                                Modifier::empty()
                                                    .background(red)
                                                    .rounded_corners(5.0)
                                                    .padding_symmetric(8.0, 4.0)
                                                    .clickable(|_| disconnect()),
                                                BoxSpec::new()
                                                    .content_alignment(Alignment::CENTER),
                                                || {
                                                    Text(
                                                        "Disconnect",
                                                        Modifier::empty(),
                                                        style(11.0, Color::WHITE, true),
                                                    );
                                                },
                                            );
                                        },
                                    );
                                },
                            );

                            let bmp = bmp_outer.clone();
                            let click_focus = focus_outer.clone();
                            let status_wait = status_outer.clone();
                            Box(
                                Modifier::empty()
                                    .focus_requester(&focus_outer)
                                    .focus_target()
                                    .size_points(canvas_w, canvas_h)
                                    .clip_to_bounds()
                                    .background(Color::BLACK)
                                    .draw_behind(move |scope| {
                                        if let Some(ref img) = bmp {
                                            let (ox, oy, dw, dh) = crandesk_fit_rect(
                                                scope.size().width,
                                                scope.size().height,
                                                img.width(),
                                                img.height(),
                                            );
                                            let rect = Rect {
                                                x: ox,
                                                y: oy,
                                                width: dw,
                                                height: dh,
                                            };
                                            scope.draw_image_at_sampled(
                                                rect,
                                                img.clone(),
                                                1.0,
                                                None,
                                                ImageSampling::Linear,
                                            );
                                            if cur_vis {
                                                let cx = ox + cur_nx * dw;
                                                let cy = oy + cur_ny * dh;
                                                scope.draw_rect_at(
                                                    Rect {
                                                        x: cx - 4.0,
                                                        y: cy - 4.0,
                                                        width: 8.0,
                                                        height: 8.0,
                                                    },
                                                    cranpose_ui::Brush::solid(Color::rgba(
                                                        0.0, 0.0, 0.0, 0.8,
                                                    )),
                                                );
                                                scope.draw_rect_at(
                                                    Rect {
                                                        x: cx - 3.0,
                                                        y: cy - 3.0,
                                                        width: 6.0,
                                                        height: 6.0,
                                                    },
                                                    cranpose_ui::Brush::solid(Color::rgba(
                                                        1.0, 1.0, 1.0, 0.95,
                                                    )),
                                                );
                                            }
                                        }
                                    })
                                    .pointer_input(0x4352_444b_u64, move |scope| {
                                        let focus = click_focus.clone();
                                        async move {
                                            scope
                                                .await_pointer_event_scope(|events| async move {
                                                    loop {
                                                        let ev = events.await_pointer_event().await;
                                                        let (nx, ny) = crandesk_pointer_norm(
                                                            ev.position.x,
                                                            ev.position.y,
                                                            canvas_w,
                                                            canvas_h,
                                                            fw,
                                                            fh,
                                                        );
                                                        match ev.kind {
                                                            PointerEventKind::Move => {
                                                                queue_input(
                                                                    InputAction::PointerMoveAbs {
                                                                        x: nx,
                                                                        y: ny,
                                                                    },
                                                                    false,
                                                                );
                                                            }
                                                            PointerEventKind::Down => {
                                                                let _ = focus.request_focus();
                                                                queue_input(
                                                                    InputAction::PointerButton {
                                                                        button: MouseButton::Left,
                                                                        pressed: true,
                                                                        x: nx,
                                                                        y: ny,
                                                                    },
                                                                    true,
                                                                );
                                                            }
                                                            PointerEventKind::Up
                                                            | PointerEventKind::Cancel => {
                                                                queue_input(
                                                                    InputAction::PointerButton {
                                                                        button: MouseButton::Left,
                                                                        pressed: false,
                                                                        x: nx,
                                                                        y: ny,
                                                                    },
                                                                    true,
                                                                );
                                                            }
                                                            PointerEventKind::ButtonDown(btn) => {
                                                                let _ = focus.request_focus();
                                                                queue_input(
                                                                    InputAction::PointerButton {
                                                                        button: map_mouse_button(
                                                                            btn,
                                                                        ),
                                                                        pressed: true,
                                                                        x: nx,
                                                                        y: ny,
                                                                    },
                                                                    true,
                                                                );
                                                            }
                                                            PointerEventKind::ButtonUp(btn) => {
                                                                queue_input(
                                                                    InputAction::PointerButton {
                                                                        button: map_mouse_button(
                                                                            btn,
                                                                        ),
                                                                        pressed: false,
                                                                        x: nx,
                                                                        y: ny,
                                                                    },
                                                                    true,
                                                                );
                                                            }
                                                            PointerEventKind::Scroll => {
                                                                queue_input(
                                                                    InputAction::Scroll {
                                                                        dx: ev.scroll_delta.x,
                                                                        dy: ev.scroll_delta.y,
                                                                    },
                                                                    false,
                                                                );
                                                            }
                                                            _ => {}
                                                        }
                                                    }
                                                })
                                                .await;
                                        }
                                    }),
                                BoxSpec::new().content_alignment(Alignment::CENTER),
                                move || {
                                    if waiting {
                                        Text(
                                            String::from(status_wait.as_deref().unwrap_or("")),
                                            Modifier::empty(),
                                            style(14.0, muted, false),
                                        );
                                    }
                                },
                            );
                        },
                    );
                    return;
                }

                // Lobby view (discovery + USB Android ADB launcher).
                let has_usb_serial = {
                    let mut c = cache.borrow_mut();
                    let mut h_lan = UiFingerprintHasher::new();
                    h_lan.write_str(&ip);
                    h_lan.write_u64(u64::from(CRANDESK_PORT));
                    h_lan.write_u64(answered);
                    c.lan_sub.get_or_write(h_lan.finish(), |buf| {
                        write_crandesk_lan_subtitle_into(buf, &ip, CRANDESK_PORT, answered);
                    });
                    match &usb_adb_attached {
                        Some(info) if !info.serial.is_empty() => {
                            let mut h_usb = UiFingerprintHasher::new();
                            h_usb.write_str(&info.serial);
                            c.usb_label.get_or_write(h_usb.finish(), |buf| {
                                write_crandesk_usb_label_into(buf, Some(&info.serial));
                            });
                            true
                        }
                        _ => false,
                    }
                };
                let usb_static: &'static str = match &usb_adb_attached {
                    Some(_) => "USB Android (Ready)",
                    None => "USB Android",
                };
                let usb_bg = if usb_adb_attached.is_some() {
                    blue
                } else {
                    btn_bg
                };

                Column(
                    Modifier::empty()
                        .fill_max_size()
                        .background(Color::rgba(0.06, 0.07, 0.09, 1.0))
                        .padding(16.0),
                    ColumnSpec::new()
                        .vertical_arrangement(LinearArrangement::spaced_by(12.0))
                        .horizontal_alignment(HorizontalAlignment::Start),
                    {
                        let cache_col = Rc::clone(&cache);
                        let status = status.clone();
                        let peers = peers.clone();
                        move || {
                            Row(
                                Modifier::empty().fill_max_width(),
                                RowSpec::new()
                                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                {
                                    let cache_row = Rc::clone(&cache_col);
                                    move || {
                                        Column(
                                            Modifier::empty(),
                                            ColumnSpec::new()
                                                .vertical_arrangement(
                                                    LinearArrangement::spaced_by(2.0),
                                                )
                                                .horizontal_alignment(HorizontalAlignment::Start),
                                            {
                                                let cache_lan = Rc::clone(&cache_row);
                                                move || {
                                                    Text(
                                                        "CranDesk (Native)",
                                                        Modifier::empty(),
                                                        style(18.0, Color::WHITE, true),
                                                    );
                                                    Text(
                                                        String::from(
                                                            cache_lan.borrow().lan_sub.as_str(),
                                                        ),
                                                        Modifier::empty(),
                                                        style(12.0, muted, false),
                                                    );
                                                }
                                            },
                                        );
                                        Row(
                                            Modifier::empty(),
                                            RowSpec::new()
                                                .horizontal_arrangement(
                                                    LinearArrangement::spaced_by(8.0),
                                                )
                                                .vertical_alignment(
                                                    VerticalAlignment::CenterVertically,
                                                ),
                                            {
                                                let cache_usb = Rc::clone(&cache_row);
                                                move || {
                                                    Box(
                                                        Modifier::empty()
                                                            .background(usb_bg)
                                                            .rounded_corners(6.0)
                                                            .padding_symmetric(10.0, 6.0)
                                                            .clickable(|_| launch_usb_android()),
                                                        BoxSpec::new()
                                                            .content_alignment(Alignment::CENTER),
                                                        {
                                                            let cache_usb = Rc::clone(&cache_usb);
                                                            move || {
                                                                if has_usb_serial {
                                                                    Text(
                                                                        String::from(
                                                                            cache_usb
                                                                                .borrow()
                                                                                .usb_label
                                                                                .as_str(),
                                                                        ),
                                                                        Modifier::empty(),
                                                                        style(
                                                                            12.0,
                                                                            Color::WHITE,
                                                                            true,
                                                                        ),
                                                                    );
                                                                } else {
                                                                    Text(
                                                                        usb_static,
                                                                        Modifier::empty(),
                                                                        style(
                                                                            12.0,
                                                                            Color::WHITE,
                                                                            true,
                                                                        ),
                                                                    );
                                                                }
                                                            }
                                                        },
                                                    );
                                                    let label = if sharing {
                                                        "Sharing: ON"
                                                    } else {
                                                        "Paused"
                                                    };
                                                    let bg = if sharing { green } else { btn_bg };
                                                    Box(
                                                        Modifier::empty()
                                                            .background(bg)
                                                            .rounded_corners(6.0)
                                                            .padding_symmetric(10.0, 6.0)
                                                            .clickable(|_| toggle_sharing()),
                                                        BoxSpec::new()
                                                            .content_alignment(Alignment::CENTER),
                                                        move || {
                                                            Text(
                                                                label,
                                                                Modifier::empty(),
                                                                style(12.0, Color::WHITE, true),
                                                            );
                                                        },
                                                    );
                                                    Box(
                                                        Modifier::empty()
                                                            .background(btn_bg)
                                                            .rounded_corners(6.0)
                                                            .padding_symmetric(10.0, 6.0)
                                                            .clickable(|_| trigger_scan()),
                                                        BoxSpec::new()
                                                            .content_alignment(Alignment::CENTER),
                                                        || {
                                                            Text(
                                                                "Scan",
                                                                Modifier::empty(),
                                                                style(12.0, Color::WHITE, false),
                                                            );
                                                        },
                                                    );
                                                }
                                            },
                                        );
                                    }
                                },
                            );

                            Text(
                                String::from(status.as_deref().unwrap_or("")),
                                Modifier::empty(),
                                style(12.0, muted, false),
                            );

                            if let Some(ref peer_list) = peers {
                                for idx in 0..peer_list.len() {
                                    let peers_click = Arc::clone(peer_list);
                                    let peers_row = Arc::clone(peer_list);
                                    Box(
                                        Modifier::empty()
                                            .fill_max_width()
                                            .background(card_bg)
                                            .rounded_corners(8.0)
                                            .padding(10.0)
                                            .clickable(move |_| {
                                                if let Some(p) = peers_click.get(idx) {
                                                    connect_peer(p.ip, p.port, p.name.clone());
                                                }
                                            }),
                                        BoxSpec::new().content_alignment(Alignment::CENTER_START),
                                        move || {
                                            let peers_row = Arc::clone(&peers_row);
                                            Row(
                                                Modifier::empty().fill_max_width(),
                                                RowSpec::new()
                                                    .horizontal_arrangement(
                                                        LinearArrangement::SpaceBetween,
                                                    )
                                                    .vertical_alignment(
                                                        VerticalAlignment::CenterVertically,
                                                    ),
                                                move || {
                                                    if let Some(p) = peers_row.get(idx) {
                                                        let badge = p.path_kind.label();
                                                        let mut label = String::with_capacity(
                                                            badge.len() + p.name.len() + 32,
                                                        );
                                                        write_crandesk_peer_label_into(
                                                            &mut label,
                                                            badge,
                                                            &p.name,
                                                            p.ip,
                                                            p.port,
                                                        );
                                                        Text(
                                                            label,
                                                            Modifier::empty(),
                                                            style(13.0, Color::WHITE, false),
                                                        );
                                                    }
                                                    Text(
                                                        "Connect →",
                                                        Modifier::empty(),
                                                        style(12.0, green, true),
                                                    );
                                                },
                                            );
                                        },
                                    );
                                }
                            }
                        }
                    },
                );
            },
        );
    });
}
