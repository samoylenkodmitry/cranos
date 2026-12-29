use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use cranos_net::device::{BdfRegistry, MAX_TCP_CONNS, VrNetEvent};
use cranos_net::engine::{EngineEvent, NetEngine};
use cranos_runtime::session_end::Goal;

use crate::sync::SpinMutex;

use super::super::api_server::PendingHttpAction;
use super::super::client;
use super::super::listener::{self, ApiConn};

pub(in crate::net) struct NetStack {
    pub(in crate::net) engine: NetEngine,
    pub(in crate::net) auth_token: String,
    pub(in crate::net) vnc_disabled: bool,
    pub(in crate::net) api_conns: [ApiConn; MAX_TCP_CONNS],
    pub(in crate::net) pending_api_prompt: Option<(usize, crate::openai::OpenAiChatRequest)>,
    pub(in crate::net) pending_http_actions: Vec<PendingHttpAction>,
    pub(in crate::net) active_model_name: String,
    pub(in crate::net) inference: Option<crate::llm_session::InferenceInfo>,
    pub(in crate::net) api_requests_served: u64,
    pub(in crate::net) receive: listener::ReceiveStats,
    pub(in crate::net) pending_end: Option<(u64, Goal)>,
    pub(in crate::net) pending_sleep: Option<u64>,
    pub(in crate::net) client: client::ClientPool,
    pub(in crate::net) next_vr_conn_id: u32,
    pub(in crate::net) vr_events: VecDeque<VrNetEvent>,
    pub(in crate::net) api_req_scratch: String,
    pub(in crate::net) api_body_scratch: String,
    pub(in crate::net) api_json_scratch: String,
    pub(super) engine_events_scratch: Vec<EngineEvent>,
}

pub(super) static NET_READY: AtomicBool = AtomicBool::new(false);
pub(super) static NET_IRQ_CAPABLE: AtomicBool = AtomicBool::new(false);
pub(super) static NET_IRQ_ARMED: AtomicBool = AtomicBool::new(false);
pub(super) static AIRGAP_MODE: AtomicBool = AtomicBool::new(false);
pub(in crate::net) static LAST_REMOTE_ACTIVITY_NS: AtomicU64 = AtomicU64::new(0);
pub(in crate::net) static WATCHDOG_LEFT_S: AtomicU32 = AtomicU32::new(0);
pub(super) static CLAIMED_NIC_BDFS: BdfRegistry = BdfRegistry::new();
pub(in crate::net) static NET_STATE: SpinMutex<Option<NetStack>> = SpinMutex::new(None);
pub(super) static NET_IFACE_REV: AtomicU64 = AtomicU64::new(1);
pub(super) static PRIMARY_IPV4_BITS: AtomicU32 = AtomicU32::new(0);

pub fn is_airgap() -> bool {
    AIRGAP_MODE.load(Ordering::Acquire)
}

pub fn is_ready() -> bool {
    NET_READY.load(Ordering::Acquire)
}

pub fn last_remote_activity_ns() -> u64 {
    LAST_REMOTE_ACTIVITY_NS.load(Ordering::Acquire)
}

pub fn set_watchdog_left_s(secs: u32) {
    WATCHDOG_LEFT_S.store(secs, Ordering::Release);
}

/// Returns the active primary IPv4 address without acquiring `NET_STATE`.
pub fn primary_ipv4() -> Option<[u8; 4]> {
    let bits = PRIMARY_IPV4_BITS.load(Ordering::Acquire);
    (bits != 0).then(|| bits.to_be_bytes())
}

pub fn interfaces_revision() -> u64 {
    NET_IFACE_REV.load(Ordering::Acquire)
}

/// Returns PCI `(bus, dev, func)` locations claimed by active kernel network interfaces.
/// Lock-free so it is safe to query from synchronous HTTP API handlers holding `NET_STATE`.
pub fn claimed_pci_bdfs() -> Vec<(u8, u8, u8)> {
    CLAIMED_NIC_BDFS.list()
}
