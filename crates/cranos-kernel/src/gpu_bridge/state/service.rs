use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::bar1_console::{ConsoleGeometry, grantable_bar1_excluding_console};
use cranos_runtime::card_link::CardLink;
use cranos_runtime::gpu_protocol::FrameDecoder;
use cranos_runtime::gpu_service::{ClientGrant, RevocationId};
use cranos_runtime::host_nvenc::HostNvencPool;
use cranos_runtime::nvenc_bridge::{LiveResourceInfo, NvencBridge};
use cranos_runtime::surface::Binding;
use cranos_runtime::venus_bridge::{CardToken, RendererDrain, VenusBridge};
use cranos_runtime::vr_bus::{Codec as BusCodec, VrBus};

use crate::vr_captures::ParameterSets;

use super::super::leases::DisplayCancel;
use super::telemetry::TelemetryState;

/// Guest physical base of each Venus app guest's VirtIO 1.2 `SHM` host-visible blob aperture.
/// Placed at 16 GiB (well above 8 GiB max split app RAM, `0xD000_0000` MMIO, and `0xF800_0000` ECAM).
pub const VENUS_SHM_GUEST_BASE: u64 = 0x4_0000_0000;
/// Size of each Venus app guest's host-visible `SHM` aperture (4 GiB).
pub const VENUS_SHM_BYTES: u64 = 4096 << 20;
/// Per-client blob allocation quota (4 GiB, covering both VRAM and host-visible blobs).
pub const VENUS_CLIENT_QUOTA_BYTES: u64 = 4096 << 20;
/// Maximum parallel Venus app guests served by one GPU-service micro-VM.
pub const MAX_VENUS_CLIENTS: usize = 8;

/// Per-guest Venus + opt-in side-channel flags passed to VM execution loops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VenusGuestInfo {
    pub grant: ClientGrant,
    pub nvenc: bool,
    pub vrbus: bool,
    /// The guest starts from a copy that still has this card.
    pub kept: bool,
}

pub(in crate::gpu_bridge) struct VrBusPeerState {
    pub(in crate::gpu_bridge) grant: ClientGrant,
    pub(in crate::gpu_bridge) hello_seen: bool,
    pub(in crate::gpu_bridge) attached_codec: Option<BusCodec>,
    pub(in crate::gpu_bridge) attached_eye_size: Option<[u32; 2]>,
    pub(in crate::gpu_bridge) last_session_epoch: u64,
    pub(in crate::gpu_bridge) last_tracking_epoch: u64,
    pub(in crate::gpu_bridge) last_input_hold_epoch: u64,
    pub(in crate::gpu_bridge) last_views_epoch: u64,
    pub(in crate::gpu_bridge) last_recenter_epoch: u64,
    pub(in crate::gpu_bridge) last_floor_epoch: u64,
    pub(in crate::gpu_bridge) annex_b_params: ParameterSets,
    pub(in crate::gpu_bridge) annex_b_scratch: Vec<u8>,
}

impl VrBusPeerState {
    pub(in crate::gpu_bridge) fn new(grant: ClientGrant) -> Self {
        Self {
            grant,
            hello_seen: false,
            attached_codec: None,
            attached_eye_size: None,
            last_session_epoch: 0,
            last_tracking_epoch: 0,
            last_input_hold_epoch: 0,
            last_views_epoch: 0,
            last_recenter_epoch: 0,
            last_floor_epoch: 0,
            annex_b_params: ParameterSets::default(),
            annex_b_scratch: Vec::new(),
        }
    }
}

pub(in crate::gpu_bridge) struct ActiveService {
    pub(in crate::gpu_bridge) instance_id: u64,
    pub(in crate::gpu_bridge) bar1_generation: Option<u64>,
    pub(in crate::gpu_bridge) bridge: Option<VenusBridge>,
    pub(in crate::gpu_bridge) nvenc: NvencBridge,
    pub(in crate::gpu_bridge) host_nvenc: HostNvencPool,
    pub(in crate::gpu_bridge) card_link: CardLink,
    pub(in crate::gpu_bridge) telemetry: TelemetryState,
    pub(in crate::gpu_bridge) vr_bus: VrBus,
    pub(in crate::gpu_bridge) vr_bus_peers: Vec<VrBusPeerState>,
    pub(in crate::gpu_bridge) vr_bus_attached: Option<ClientGrant>,
    pub(in crate::gpu_bridge) console_geom: Option<ConsoleGeometry>,
    pub(in crate::gpu_bridge) raw_bar1: Option<(Range<u64>, u64)>,
    pub(in crate::gpu_bridge) pending_bar1_changed: Option<Option<(Range<u64>, u64)>>,
    pub(in crate::gpu_bridge) pending_bar1_verify: Option<Option<(Range<u64>, u64)>>,
    pub(in crate::gpu_bridge) client_bindings: Vec<(Binding, ClientGrant)>,
    pub(in crate::gpu_bridge) client_slots: [Option<ClientGrant>; MAX_VENUS_CLIENTS],
    pub(in crate::gpu_bridge) client_slots_overflow: bool,
    // The guests that end now and leave their card for the next start.
    pub(in crate::gpu_bridge) keeping: Vec<(ClientGrant, CardToken)>,
    pub(in crate::gpu_bridge) last_unmap_cancel: Option<(Binding, RevocationId)>,
    pub(in crate::gpu_bridge) last_display_cancel: Option<DisplayCancel>,
    pub(in crate::gpu_bridge) service_rx_decoder: FrameDecoder,
    pub(in crate::gpu_bridge) service_tx_buf: VecDeque<u8>,
    pub(in crate::gpu_bridge) invalidated_scratch: Vec<(ClientGrant, u32)>,
    pub(in crate::gpu_bridge) venus_tx_mid_frame: bool,
    pub(in crate::gpu_bridge) service_tx_epoch: u64,
    pub(in crate::gpu_bridge) guest_reply_epoch: u64,
    pub(in crate::gpu_bridge) host_vr_refs: usize,
    pub(in crate::gpu_bridge) card_ref_held: bool,
    pub(in crate::gpu_bridge) host_teardown_start_ns: Option<u64>,
    pub(in crate::gpu_bridge) refcount: usize,
    pub(in crate::gpu_bridge) stopping: bool,
    pub(in crate::gpu_bridge) service_vm_alive: bool,
    pub(in crate::gpu_bridge) failed: Option<String>,
}

static NEXT_SERVICE_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_service_instance_id() -> u64 {
    NEXT_SERVICE_INSTANCE_ID.fetch_add(1, Ordering::Relaxed)
}

impl ActiveService {
    pub(in crate::gpu_bridge) fn new() -> Self {
        Self {
            instance_id: next_service_instance_id(),
            bar1_generation: None,
            bridge: None,
            nvenc: NvencBridge::new(false),
            host_nvenc: HostNvencPool::new(),
            card_link: CardLink::new(),
            telemetry: TelemetryState::new(),
            vr_bus: VrBus::new(),
            vr_bus_peers: Vec::new(),
            vr_bus_attached: None,
            console_geom: None,
            raw_bar1: None,
            pending_bar1_changed: None,
            pending_bar1_verify: None,
            client_bindings: Vec::new(),
            client_slots: [None; MAX_VENUS_CLIENTS],
            client_slots_overflow: false,
            keeping: Vec::new(),
            last_unmap_cancel: None,
            last_display_cancel: None,
            service_rx_decoder: FrameDecoder::new(),
            service_tx_buf: VecDeque::new(),
            invalidated_scratch: Vec::new(),
            venus_tx_mid_frame: false,
            service_tx_epoch: 0,
            guest_reply_epoch: 0,
            host_vr_refs: 0,
            card_ref_held: false,
            host_teardown_start_ns: None,
            refcount: 1,
            stopping: false,
            service_vm_alive: true,
            failed: None,
        }
    }
}

pub(in crate::gpu_bridge) enum ServiceState {
    Idle,
    Active(Box<ActiveService>),
}

pub(in crate::gpu_bridge) fn grantable_service_bar1(
    raw_bar1: Option<(Range<u64>, u64)>,
    console_geom: Option<ConsoleGeometry>,
) -> Option<(Range<u64>, u64)> {
    grantable_bar1_excluding_console(raw_bar1, console_geom)
}

pub(in crate::gpu_bridge) fn live_nvenc_resource(
    bridge: Option<&VenusBridge>,
    grant: ClientGrant,
    resource_id: u32,
) -> Option<LiveResourceInfo> {
    let info = bridge?.live_resource_info(grant, resource_id)?;
    Some(LiveResourceInfo {
        incarnation: info.incarnation,
        size: info.size,
    })
}

pub(in crate::gpu_bridge) fn drain_venus_invalidations(svc: &mut ActiveService) {
    let Some(bridge) = svc.bridge.as_mut() else {
        return;
    };
    bridge.drain_invalidated_resources_into(&mut svc.invalidated_scratch);
    for &(grant, resource_id) in &svc.invalidated_scratch {
        svc.nvenc.invalidate_resource(grant, resource_id);
    }
    svc.invalidated_scratch.clear();
}

pub(in crate::gpu_bridge) fn refill_service_tx_buf(svc: &mut ActiveService) {
    if !svc.service_tx_buf.is_empty() {
        return;
    }
    // Drain already-queued whole host/guest NVENC and card-link frames ahead of queued Venus
    // frames so all channels share 0xD000_5000 without mid-frame interleaving.
    if let Some(frame) = svc.card_link.message()
        && frame.encode_into(&mut svc.service_tx_buf).is_ok()
    {
        return;
    }
    if svc
        .host_nvenc
        .write_next_service_tx_to_deque(&mut svc.service_tx_buf)
    {
        return;
    }
    if svc
        .nvenc
        .write_next_service_tx_to_deque(&mut svc.service_tx_buf)
    {
        return;
    }
    if let Some(frame) = svc.telemetry.tx_frame.take() {
        let _ = frame.encode_into(&mut svc.service_tx_buf);
    }
}

pub(in crate::gpu_bridge) fn maybe_begin_renderer_drain(svc: &mut ActiveService) -> bool {
    if svc.stopping
        && svc.service_vm_alive
        && !svc.host_nvenc.has_any_live_state()
        && svc.card_link.is_closed()
        && let Some(bridge) = svc.bridge.as_mut()
        && bridge.renderer_drain() == RendererDrain::Available
    {
        bridge.begin_renderer_drain(crate::cpu::now_nanos());
        svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
        return true;
    }
    false
}
