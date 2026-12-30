use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::crandesk_wire::{DiscoveryAnswer, InputAction, PeerHintV4};
use cranos_runtime::kernel_60hz_pass4_ui_clone_hotpath::SharedArcStrSlot;
use cranos_runtime::net_iface::{UdpDatagram, UdpSubId};
use cranos_runtime::vr_host_hotpath::ByteBufPool;
use cranvr_proto::identity::{Identity, fingerprint};
use cranvr_proto::wire::PacketBuf;

use crate::cpu;
use crate::sync::SpinMutex;
use crate::vr_captures;

use super::types::{ConnectFut, DiscoveredPeer, DiscoveryReply, PendingAction, ViewerSession};

pub(in crate::crandesk_app) struct CranDeskState {
    pub(in crate::crandesk_app) identity: Option<Identity>,
    pub(in crate::crandesk_app) udp_sub: Option<UdpSubId>,
    pub(in crate::crandesk_app) window_open: bool,
    pub(in crate::crandesk_app) window_w: f32,
    pub(in crate::crandesk_app) window_h: f32,
    pub(in crate::crandesk_app) sharing: bool,
    pub(in crate::crandesk_app) scan_nonce: u64,
    pub(in crate::crandesk_app) gossip_nonce: u64,
    pub(in crate::crandesk_app) last_queries_answered: u64,
    pub(in crate::crandesk_app) peers: Vec<DiscoveredPeer>,
    pub(in crate::crandesk_app) peers_arc: Option<Arc<[DiscoveredPeer]>>,
    pub(in crate::crandesk_app) status: String,
    pub(in crate::crandesk_app) status_arc: SharedArcStrSlot,
    pub(in crate::crandesk_app) pending_actions: VecDeque<PendingAction>,
    pub(in crate::crandesk_app) pending_inputs: VecDeque<(InputAction, bool)>,
    pub(in crate::crandesk_app) pending_tcp_tx: VecDeque<Vec<u8>>,
    pub(in crate::crandesk_app) pending_udp_tx: Vec<Vec<u8>>,
    pub(in crate::crandesk_app) udp_rx_scratch: Vec<UdpDatagram>,
    pub(in crate::crandesk_app) disc_replies_scratch: Vec<DiscoveryReply>,
    pub(in crate::crandesk_app) pkt_pool: ByteBufPool,
    pub(in crate::crandesk_app) wire_scratch: Vec<u8>,
    pub(in crate::crandesk_app) pbuf: Option<PacketBuf>,
    pub(in crate::crandesk_app) disc_ans_scratch: Option<DiscoveryAnswer>,
    pub(in crate::crandesk_app) disc_hints_scratch: Vec<PeerHintV4>,
    pub(in crate::crandesk_app) session: Option<ViewerSession>,
    pub(in crate::crandesk_app) connect_fut: Option<ConnectFut>,
    pub(in crate::crandesk_app) media_port_cursor: u16,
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

pub(in crate::crandesk_app) static STATE: SpinMutex<CranDeskState> =
    SpinMutex::new(CranDeskState::new());
pub(in crate::crandesk_app) static REVISION: AtomicU64 = AtomicU64::new(1);

pub(in crate::crandesk_app) fn bump_rev() {
    REVISION.fetch_add(1, Ordering::Release);
}

pub(in crate::crandesk_app) fn ensure_identity() -> Identity {
    if let Some(id) = STATE.lock().identity.clone() {
        return id;
    }
    let id = vr_captures::load_or_create_identity();
    STATE.lock().identity.get_or_insert(id).clone()
}

pub(in crate::crandesk_app) fn self_fingerprint() -> [u8; 8] {
    if let Some(id) = STATE.lock().identity.as_ref() {
        return fingerprint(&id.public_key());
    }
    let id = vr_captures::load_or_create_identity();
    let fp = fingerprint(&id.public_key());
    let _ = STATE.lock().identity.get_or_insert(id);
    fp
}

pub(in crate::crandesk_app) fn random_nonce_32() -> [u8; 32] {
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
