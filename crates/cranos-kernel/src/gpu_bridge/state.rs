use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::{Deref, DerefMut, Range};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use cranos_runtime::bar1_console::{ConsoleGeometry, grantable_bar1_excluding_console};
use cranos_runtime::card_link::CardLink;
use cranos_runtime::gpu_protocol::{Frame, FrameDecoder, FrameRef, GpuTelemetry, WireStatus};
use cranos_runtime::gpu_service::{ClientGrant, RevocationId};
use cranos_runtime::host_nvenc::HostNvencPool;
use cranos_runtime::live_surface_batch::{GpuTelemetryJsonRow, write_gpu_telemetry_json};
use cranos_runtime::nvenc_bridge::{LiveResourceInfo, NvencBridge};
use cranos_runtime::surface::Binding;
use cranos_runtime::venus_bridge::{CardToken, RendererDrain, VenusBridge};
use cranos_runtime::vr_bus::{Codec as BusCodec, VrBus};

use crate::sync::{SpinMutex, SpinMutexGuard};
use crate::vr_captures::ParameterSets;

use super::leases::*;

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

pub(super) struct VrBusPeerState {
    pub(super) grant: ClientGrant,
    pub(super) hello_seen: bool,
    pub(super) attached_codec: Option<BusCodec>,
    pub(super) attached_eye_size: Option<[u32; 2]>,
    pub(super) last_session_epoch: u64,
    pub(super) last_tracking_epoch: u64,
    pub(super) last_input_hold_epoch: u64,
    pub(super) last_views_epoch: u64,
    pub(super) last_recenter_epoch: u64,
    pub(super) last_floor_epoch: u64,
    pub(super) annex_b_params: ParameterSets,
    pub(super) annex_b_scratch: Vec<u8>,
}

impl VrBusPeerState {
    pub(super) fn new(grant: ClientGrant) -> Self {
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

// Minimum interval between on-demand `OP_GPU_TELEMETRY` NVML queries when `/gpu/service/status`
// is polled repeatedly (e.g. 6 Hz probes). Zero requests are sent when status is not read.
pub(super) const TELEMETRY_MIN_REFRESH_NS: u64 = 250_000_000;
// Timeout after which an unanswered `OP_GPU_TELEMETRY` request is cleared so a later read retries.
pub(super) const TELEMETRY_TIMEOUT_NS: u64 = 2_000_000_000;

pub(super) struct TelemetryState {
    pub(super) next_seq: u64,
    pub(super) pending_seq: u64,
    pub(super) sent_ns: u64,
    pub(super) tx_frame: Option<Frame>,
    pub(super) last_sample: Option<(GpuTelemetry, u64)>,
    pub(super) unsupported: bool,
}

impl TelemetryState {
    pub(super) const fn new() -> Self {
        Self {
            next_seq: 1,
            pending_seq: 0,
            sent_ns: 0,
            tx_frame: None,
            last_sample: None,
            unsupported: false,
        }
    }

    pub(super) fn clear_inflight(&mut self) {
        self.pending_seq = 0;
        self.tx_frame = None;
    }

    pub(super) fn has_tx(&self) -> bool {
        self.tx_frame.is_some()
    }

    pub(super) fn has_pending(&self) -> bool {
        self.tx_frame.is_some() || self.pending_seq != 0
    }

    pub(super) fn maybe_enqueue(&mut self, now_ns: u64) -> bool {
        if self.unsupported {
            return false;
        }
        if self.pending_seq != 0 && now_ns.saturating_sub(self.sent_ns) >= TELEMETRY_TIMEOUT_NS {
            self.clear_inflight();
        }
        if self.pending_seq != 0 {
            return false;
        }
        let stale = match self.last_sample {
            Some((_, sample_ns)) => now_ns.saturating_sub(sample_ns) >= TELEMETRY_MIN_REFRESH_NS,
            None => true,
        };
        if !stale {
            return false;
        }
        let seq = self.next_seq;
        self.next_seq = seq.checked_add(1).unwrap_or(1);
        let Ok(frame) = Frame::gpu_telemetry(seq) else {
            return false;
        };
        self.pending_seq = seq;
        self.sent_ns = now_ns;
        self.tx_frame = Some(frame);
        true
    }

    pub(super) fn handle_reply_ref(
        &mut self,
        frame: FrameRef<'_>,
        now_ns: u64,
    ) -> Result<(), String> {
        if frame.header.seq == 0 || frame.header.seq != self.pending_seq {
            return Ok(());
        }
        self.pending_seq = 0;
        match WireStatus::from_u32(frame.header.status_or_flags) {
            Some(WireStatus::Ok) => {
                let sample = GpuTelemetry::decode(frame.payload)?;
                self.last_sample = Some((sample, now_ns));
            }
            Some(WireStatus::Unsupported) => {
                self.unsupported = true;
                self.last_sample = None;
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn state_label(&self) -> &'static str {
        if self.unsupported {
            "unsupported"
        } else if self.last_sample.is_some() {
            "ready"
        } else if self.pending_seq != 0 {
            "pending"
        } else {
            "idle"
        }
    }

    pub(super) fn write_json(&self, now_ns: u64, out: &mut String) {
        let Some((t, sample_ns)) = self.last_sample else {
            out.push_str("null");
            return;
        };
        let (gpu_util_pct, mem_util_pct) = match t.util {
            Some(u) => (Some(u.gpu_pct), Some(u.mem_pct)),
            None => (None, None),
        };
        let row = GpuTelemetryJsonRow {
            age_ms: now_ns.saturating_sub(sample_ns) / 1_000_000,
            pstate: t.pstate,
            power_mw: t.power_mw,
            temp_c: t.temp_c,
            gpu_util_pct,
            mem_util_pct,
            vram_mib: t
                .vram
                .map(|v| (v.used_bytes >> 20, v.free_bytes >> 20, v.total_bytes >> 20)),
        };
        write_gpu_telemetry_json(out, Some(&row));
    }
}

pub(super) struct ActiveService {
    pub(super) instance_id: u64,
    pub(super) bar1_generation: Option<u64>,
    pub(super) bridge: Option<VenusBridge>,
    pub(super) nvenc: NvencBridge,
    pub(super) host_nvenc: HostNvencPool,
    pub(super) card_link: CardLink,
    pub(super) telemetry: TelemetryState,
    pub(super) vr_bus: VrBus,
    pub(super) vr_bus_peers: Vec<VrBusPeerState>,
    pub(super) vr_bus_attached: Option<ClientGrant>,
    pub(super) console_geom: Option<ConsoleGeometry>,
    pub(super) raw_bar1: Option<(Range<u64>, u64)>,
    pub(super) pending_bar1_changed: Option<Option<(Range<u64>, u64)>>,
    pub(super) pending_bar1_verify: Option<Option<(Range<u64>, u64)>>,
    pub(super) client_bindings: Vec<(Binding, ClientGrant)>,
    pub(super) client_slots: [Option<ClientGrant>; MAX_VENUS_CLIENTS],
    pub(super) client_slots_overflow: bool,
    // The guests that end now and leave their card for the next start.
    pub(super) keeping: Vec<(ClientGrant, CardToken)>,
    pub(super) last_unmap_cancel: Option<(Binding, RevocationId)>,
    pub(super) last_display_cancel: Option<DisplayCancel>,
    pub(super) service_rx_decoder: FrameDecoder,
    pub(super) service_tx_buf: VecDeque<u8>,
    pub(super) invalidated_scratch: Vec<(ClientGrant, u32)>,
    pub(super) venus_tx_mid_frame: bool,
    pub(super) service_tx_epoch: u64,
    pub(super) guest_reply_epoch: u64,
    pub(super) host_vr_refs: usize,
    pub(super) card_ref_held: bool,
    pub(super) host_teardown_start_ns: Option<u64>,
    pub(super) refcount: usize,
    pub(super) stopping: bool,
    pub(super) service_vm_alive: bool,
    pub(super) failed: Option<String>,
}

pub(super) static NEXT_SERVICE_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(super) fn next_service_instance_id() -> u64 {
    NEXT_SERVICE_INSTANCE_ID.fetch_add(1, Ordering::Relaxed)
}

impl ActiveService {
    pub(super) fn new() -> Self {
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

pub(super) fn grantable_service_bar1(
    raw_bar1: Option<(Range<u64>, u64)>,
    console_geom: Option<ConsoleGeometry>,
) -> Option<(Range<u64>, u64)> {
    grantable_bar1_excluding_console(raw_bar1, console_geom)
}

pub(super) fn live_nvenc_resource(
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

pub(super) fn drain_venus_invalidations(svc: &mut ActiveService) {
    let Some(bridge) = svc.bridge.as_mut() else {
        return;
    };
    bridge.drain_invalidated_resources_into(&mut svc.invalidated_scratch);
    for &(grant, resource_id) in &svc.invalidated_scratch {
        svc.nvenc.invalidate_resource(grant, resource_id);
    }
    svc.invalidated_scratch.clear();
}

pub(super) fn refill_service_tx_buf(svc: &mut ActiveService) {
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

pub(super) fn maybe_begin_renderer_drain(svc: &mut ActiveService) -> bool {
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

pub(super) enum ServiceState {
    Idle,
    Active(Box<ActiveService>),
}

pub(super) static GPU_SERVICE: SpinMutex<ServiceState> = SpinMutex::new(ServiceState::Idle);
pub(super) static LAST_RENDERER_DRAIN: SpinMutex<&'static str> = SpinMutex::new("none");
pub(super) static SERVICE_DEDICATED_AP: AtomicBool = AtomicBool::new(false);
pub(super) static SERVICE_WAKE_APIC: AtomicU32 = AtomicU32::new(u32::MAX);
pub(super) static SERVICE_POLLING: AtomicBool = AtomicBool::new(false);
pub(super) static SERVICE_IPI_SKIPPED: AtomicU64 = AtomicU64::new(0);
pub(super) static PENDING_FB_UPDATES_HINT: AtomicBool = AtomicBool::new(false);
pub(super) struct SmpClientSlot {
    wake_apic: AtomicU32,
    grant: AtomicU64,
    polling: AtomicBool,
}

impl SmpClientSlot {
    fn new() -> Self {
        Self {
            wake_apic: AtomicU32::new(u32::MAX),
            grant: AtomicU64::new(0),
            polling: AtomicBool::new(false),
        }
    }
}

pub(super) static SMP_CLIENTS: crate::svm_smp::ChunkedSlab<
    SmpClientSlot,
    { cranos_runtime::guest_memory::SLOT_CHUNK_SIZE },
    { cranos_runtime::guest_memory::MAX_SLOT_CHUNKS },
> = crate::svm_smp::ChunkedSlab::new();
pub(super) static SERVICE_READY_HINT: AtomicBool = AtomicBool::new(false);
pub(super) static SERVICE_TX_HINT: AtomicBool = AtomicBool::new(false);
pub(super) static SERVICE_HC_ACTIVE: AtomicBool = AtomicBool::new(false);
pub(super) static SERVICE_HC_WAKE_ARMED: AtomicBool = AtomicBool::new(false);
pub(super) static SERVICE_WAITING_FENCES_HINT: AtomicBool = AtomicBool::new(false);
pub(super) static SERVICE_STOPPING_HINT: AtomicBool = AtomicBool::new(false);
pub(super) static SERVICE_ACTIVE_CLIENTS_HINT: AtomicBool = AtomicBool::new(false);
pub(super) static SERVICE_VENUS_CLIENT_COUNT: AtomicUsize = AtomicUsize::new(0);
pub(super) static SERVICE_GEN_HINT: AtomicU64 = AtomicU64::new(0);
pub(super) static GUEST_VENUS_READY_GENS: [AtomicU64; MAX_VENUS_CLIENTS] =
    [const { AtomicU64::new(0) }; MAX_VENUS_CLIENTS];
pub(super) static GUEST_NVENC_READY_GENS: [AtomicU64; MAX_VENUS_CLIENTS] =
    [const { AtomicU64::new(0) }; MAX_VENUS_CLIENTS];
pub(super) static GUEST_VR_BUS_READY_GENS: [AtomicU64; MAX_VENUS_CLIENTS] =
    [const { AtomicU64::new(0) }; MAX_VENUS_CLIENTS];
pub(super) static VR_BUS_CLIENT_COUNT: AtomicU32 = AtomicU32::new(0);
pub(super) static GUEST_HINTS_OVERFLOW: AtomicBool = AtomicBool::new(false);
pub(super) static FENCE_POLL_QUIET_UNTIL_NS: AtomicU64 = AtomicU64::new(0);
pub(super) type DirectBar1Range = Option<(Range<u64>, u64)>;

pub(super) static DIRECT_GPU_OWNER: SpinMutex<Option<Binding>> = SpinMutex::new(None);
pub(super) static PENDING_DIRECT_BAR1: SpinMutex<Option<DirectBar1Range>> = SpinMutex::new(None);
pub(super) static PENDING_DIRECT_BAR1_HINT: AtomicBool = AtomicBool::new(false);
pub(super) static HOST_SLOT_ACTIVE_WRITERS: AtomicU32 = AtomicU32::new(0);

// Write guard over [`GPU_SERVICE`] that unconditionally refreshes all lock-free atomic hints
// under the spinlock before releasing it, preventing hint drift by construction.
pub(super) struct ServiceWriteGuard(SpinMutexGuard<'static, ServiceState>);

impl Deref for ServiceWriteGuard {
    type Target = ServiceState;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for ServiceWriteGuard {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for ServiceWriteGuard {
    #[inline]
    fn drop(&mut self) {
        sync_atomic_hints(&self.0);
    }
}

#[inline]
pub(super) fn store_u64_if_changed(atom: &AtomicU64, val: u64, ord: Ordering) {
    if atom.load(Ordering::Relaxed) != val {
        atom.store(val, ord);
    }
}

#[inline]
pub(super) fn store_bool_if_changed(atom: &AtomicBool, val: bool, ord: Ordering) {
    if atom.load(Ordering::Relaxed) != val {
        atom.store(val, ord);
    }
}

pub(super) fn sync_atomic_hints(state: &ServiceState) {
    match state {
        ServiceState::Idle => {
            for i in 0..MAX_VENUS_CLIENTS {
                store_u64_if_changed(&GUEST_VENUS_READY_GENS[i], 0, Ordering::SeqCst);
                store_u64_if_changed(&GUEST_NVENC_READY_GENS[i], 0, Ordering::SeqCst);
                store_u64_if_changed(&GUEST_VR_BUS_READY_GENS[i], 0, Ordering::SeqCst);
            }
            VR_BUS_CLIENT_COUNT.store(0, Ordering::Release);
            store_u64_if_changed(&SERVICE_GEN_HINT, 0, Ordering::Release);
            store_bool_if_changed(&GUEST_HINTS_OVERFLOW, false, Ordering::Release);
            store_u64_if_changed(&FENCE_POLL_QUIET_UNTIL_NS, 0, Ordering::Release);
            store_bool_if_changed(&SERVICE_READY_HINT, false, Ordering::Release);
            store_bool_if_changed(&SERVICE_WAITING_FENCES_HINT, false, Ordering::Release);
            store_bool_if_changed(&PENDING_FB_UPDATES_HINT, false, Ordering::Release);
            store_bool_if_changed(&SERVICE_HC_ACTIVE, false, Ordering::Release);
            store_bool_if_changed(&SERVICE_HC_WAKE_ARMED, false, Ordering::SeqCst);
            store_bool_if_changed(&SERVICE_TX_HINT, false, Ordering::SeqCst);
            store_bool_if_changed(&SERVICE_STOPPING_HINT, false, Ordering::SeqCst);
            store_bool_if_changed(&SERVICE_ACTIVE_CLIENTS_HINT, false, Ordering::Release);
            SERVICE_VENUS_CLIENT_COUNT.store(0, Ordering::Release);
        }
        ServiceState::Active(svc) => {
            let ready = svc.service_vm_alive
                && svc
                    .bridge
                    .as_ref()
                    .is_some_and(VenusBridge::is_service_ready);
            let has_tx = !svc.service_tx_buf.is_empty()
                || svc.card_link.pending_message()
                || svc.host_nvenc.has_service_tx()
                || svc.nvenc.has_service_tx()
                || svc.telemetry.has_tx()
                || svc.bridge.as_ref().is_some_and(VenusBridge::has_service_tx);
            let waiting_fences = svc.service_vm_alive
                && !svc.stopping
                && svc
                    .bridge
                    .as_ref()
                    .is_some_and(VenusBridge::has_waiting_fences);
            let sgen = svc
                .client_slots
                .iter()
                .flatten()
                .next()
                .map_or(0, |g| g.service_generation);
            if sgen != 0 {
                store_u64_if_changed(&SERVICE_GEN_HINT, sgen, Ordering::Release);
            }
            for i in 0..MAX_VENUS_CLIENTS {
                let (vgen, ngen, bgen) = match svc.client_slots[i] {
                    Some(g) => (
                        if svc
                            .bridge
                            .as_ref()
                            .is_some_and(|b| b.has_guest_ready_completions(g))
                        {
                            g.client_generation
                        } else {
                            0
                        },
                        if svc.nvenc.has_guest_tx(g) {
                            g.client_generation
                        } else {
                            0
                        },
                        if svc.vr_bus.has_guest_tx(g) {
                            g.client_generation
                        } else {
                            0
                        },
                    ),
                    None => (0, 0, 0),
                };
                store_u64_if_changed(&GUEST_VENUS_READY_GENS[i], vgen, Ordering::SeqCst);
                store_u64_if_changed(&GUEST_NVENC_READY_GENS[i], ngen, Ordering::SeqCst);
                store_u64_if_changed(&GUEST_VR_BUS_READY_GENS[i], bgen, Ordering::SeqCst);
            }
            let vr_cnt = svc.vr_bus_peers.len() as u32;
            if VR_BUS_CLIENT_COUNT.load(Ordering::Relaxed) != vr_cnt {
                VR_BUS_CLIENT_COUNT.store(vr_cnt, Ordering::Release);
            }
            if sgen == 0 {
                store_u64_if_changed(&SERVICE_GEN_HINT, 0, Ordering::Release);
            }
            store_bool_if_changed(
                &GUEST_HINTS_OVERFLOW,
                svc.client_slots_overflow,
                Ordering::Release,
            );
            if ready && !SERVICE_READY_HINT.load(Ordering::Acquire) {
                // A program with the card could not be prepared before.
                crate::prepare::look_again();
            }
            store_bool_if_changed(&SERVICE_READY_HINT, ready, Ordering::Release);
            store_bool_if_changed(
                &SERVICE_WAITING_FENCES_HINT,
                waiting_fences,
                Ordering::Release,
            );
            store_bool_if_changed(
                &PENDING_FB_UPDATES_HINT,
                svc.pending_bar1_changed.is_some() || svc.pending_bar1_verify.is_some(),
                Ordering::Release,
            );
            store_bool_if_changed(&SERVICE_TX_HINT, has_tx, Ordering::SeqCst);
            store_bool_if_changed(&SERVICE_STOPPING_HINT, svc.stopping, Ordering::SeqCst);
            // A parked client asks for nothing, though its renderer worker still retains VRAM.
            let parked = svc.bridge.as_ref().map_or(0, VenusBridge::parked_count);
            let venus_clients = if svc.service_vm_alive && !svc.stopping {
                svc.bridge
                    .as_ref()
                    .map_or(0, VenusBridge::active_client_count)
            } else {
                0
            };
            SERVICE_VENUS_CLIENT_COUNT.store(venus_clients, Ordering::Release);
            store_bool_if_changed(
                &SERVICE_ACTIVE_CLIENTS_HINT,
                svc.service_vm_alive && !svc.stopping && svc.refcount > parked,
                Ordering::Release,
            );
        }
    }
}

#[inline]
pub(super) fn guest_slot_ready(table: &[AtomicU64; MAX_VENUS_CLIENTS], grant: ClientGrant) -> bool {
    let want = grant.client_generation;
    if want == 0 {
        return false;
    }
    for slot in table {
        if slot.load(Ordering::SeqCst) == want {
            return SERVICE_GEN_HINT.load(Ordering::Acquire) == grant.service_generation;
        }
    }
    false
}

/// RAII lease granting one app VM exclusive bare-metal ownership of the physical RTX GPU.
/// Mutually exclusive with the shared Venus `gpu_service` micro-VM.
pub struct DirectGpuLease {
    pub(super) binding: Binding,
}

impl Drop for DirectGpuLease {
    fn drop(&mut self) {
        let mut owner = DIRECT_GPU_OWNER.lock();
        if *owner == Some(self.binding) {
            *owner = None;
        }
        let mut pending = PENDING_DIRECT_BAR1.lock();
        *pending = None;
        PENDING_DIRECT_BAR1_HINT.store(false, Ordering::Release);
    }
}

/// Ends the prepared programs that hold the service, and waits for the end of a service without a client.
pub async fn leave_direct_gpu() {
    crate::kept_cards::end_prepared();
    let end = crate::cpu::now_nanos() + 5_000_000_000;
    while SERVICE_STOPPING_HINT.load(Ordering::SeqCst) && crate::cpu::now_nanos() < end {
        cranos_runtime::checkpoint().await;
    }
}

/// Acquires exclusive ownership of the physical GPU for a `render=direct` guest app.
pub fn acquire_direct_gpu(binding: Binding) -> Result<DirectGpuLease, String> {
    let svc_guard = lock_state_ro();
    if matches!(&*svc_guard, ServiceState::Active(svc) if svc.service_vm_alive)
        || crate::tools::is_gpu_service_slot_busy()
    {
        drop(svc_guard);
        return Err(crate::kept_cards::text().unwrap_or_else(|| {
            String::from("physical GPU is in use by shared Venus apps; close them first")
        }));
    }
    if crate::fb::is_bar1_teardown_suspended() {
        return Err(String::from(
            "display BAR1 remains suspended after prior GPU teardown",
        ));
    }
    let mut owner = DIRECT_GPU_OWNER.lock();
    if owner.is_some() {
        return Err(String::from(
            "physical GPU is already owned exclusively by another direct-GPU app",
        ));
    }
    *owner = Some(binding);
    Ok(DirectGpuLease { binding })
}

/// Registers or clears the physical APIC ID (and optional Venus client generation) of an SMP
/// guest's vCPU 0 for `slot_idx` so `gpu_service` wakes only clients with ready replies.
pub fn set_smp_client_wake_apic(slot_idx: usize, apic_id: Option<u32>) {
    set_smp_client_wake_target(slot_idx, apic_id, 0);
}

pub fn set_smp_client_wake_target(slot_idx: usize, apic_id: Option<u32>, client_gen: u64) {
    if apic_id.is_none() {
        let Some(slot) = SMP_CLIENTS.get(slot_idx) else {
            return;
        };
        slot.polling.store(false, Ordering::Release);
        slot.grant.store(0, Ordering::Release);
        slot.wake_apic.store(u32::MAX, Ordering::Release);
        return;
    }
    let Some(slot) = SMP_CLIENTS.get_or_init(slot_idx, SmpClientSlot::new) else {
        return;
    };
    slot.grant.store(client_gen, Ordering::Release);
    slot.wake_apic
        .store(apic_id.unwrap_or(u32::MAX), Ordering::Release);
}

/// Announces whether SMP app `slot_idx`'s vCPU 0 is currently halt-polling lock-free hints.
#[inline]
pub fn set_smp_client_polling(slot_idx: usize, polling: bool) {
    let Some(slot) = SMP_CLIENTS.get(slot_idx) else {
        return;
    };
    slot.polling.store(
        polling,
        if polling {
            Ordering::Release
        } else {
            Ordering::SeqCst
        },
    );
}

#[inline]
pub(super) fn has_any_smp_client_apic() -> bool {
    SMP_CLIENTS
        .find_allocated(|_, slot| slot.wake_apic.load(Ordering::Acquire) != u32::MAX)
        .is_some()
}

#[inline]
pub(super) fn slot_has_ready_reply_hint(client_gen: u64) -> bool {
    if client_gen == 0 || GUEST_HINTS_OVERFLOW.load(Ordering::Acquire) {
        return true;
    }
    for i in 0..MAX_VENUS_CLIENTS {
        if GUEST_VENUS_READY_GENS[i].load(Ordering::SeqCst) == client_gen
            || GUEST_NVENC_READY_GENS[i].load(Ordering::SeqCst) == client_gen
            || GUEST_VR_BUS_READY_GENS[i].load(Ordering::SeqCst) == client_gen
        {
            return true;
        }
    }
    false
}

#[inline]
pub(super) fn wake_smp_client_slot(i: usize, slot: &SmpClientSlot, apic: u32) {
    if slot.polling.load(Ordering::SeqCst) {
        crate::svm_smp::record_ipi_skipped();
    } else if !crate::svm_smp::wake_app_vcpu0(i) {
        crate::smp::wake_ap(apic);
    }
}

// Wakes ONLY SMP Venus containers whose client generation currently has ready completions/replies,
// eliminating cross-container broadcast IPI storms when multiple Linux containers run concurrently.
#[inline]
pub(super) fn notify_smp_clients_with_ready_work() {
    SMP_CLIENTS.for_each_allocated(|i, slot| {
        let apic = slot.wake_apic.load(Ordering::Acquire);
        if apic != u32::MAX {
            let cgen = slot.grant.load(Ordering::Acquire);
            if slot_has_ready_reply_hint(cgen) {
                wake_smp_client_slot(i, slot, apic);
            }
        }
    });
}

#[inline]
pub(super) fn notify_smp_client_reply_ready() {
    SMP_CLIENTS.for_each_allocated(|i, slot| {
        let apic = slot.wake_apic.load(Ordering::Acquire);
        if apic != u32::MAX {
            wake_smp_client_slot(i, slot, apic);
        }
    });
}

/// Immediately wakes a halted SMP app guest's vCPU 0 (for example when fresh mouse/keyboard
/// input or a live open-file inbox item arrives from the host desktop).
#[inline]
pub fn wake_smp_client_vcpu() {
    notify_smp_client_reply_ready();
}

/// Returns `true` if `instance_id` is no longer the active, live, non-stopping service instance.
pub fn is_service_stopping_for(instance_id: u64) -> bool {
    !matches!(
        &*lock_state_ro(),
        ServiceState::Active(svc)
            if svc.instance_id == instance_id && svc.service_vm_alive && !svc.stopping
    )
}

/// Associates a newly acquired display BAR1 probe `generation` with the active non-stopping
/// GPU-service instance. Returns `false` if the service was already cancelled/stopping so the
/// caller immediately cancels the BAR1 probe without touching IOMMU or PCIe FLR.
pub fn record_active_service_bar1_generation(generation: u64) -> bool {
    let mut guard = lock_state();
    match &mut *guard {
        ServiceState::Active(svc) if svc.service_vm_alive && !svc.stopping => {
            svc.bar1_generation = Some(generation);
            true
        }
        _ => false,
    }
}

/// Pre-warms the on-demand GPU-service micro-VM when idle (e.g. while Ethernet DHCP finishes for
/// a `Boot on start` Venus container), overlapping NVIDIA + virglrenderer boot with DHCP.
pub fn prewarm_service_if_idle() -> bool {
    if crate::iommu::is_quarantined()
        || !crate::smp::lapic_timer_ready()
        || crate::iommu::probe_ivrs().is_err()
        || crate::ext4::OpenFile::open(crate::svm::GRAPHICS_IMAGE).is_err()
        || crate::tools::is_gpu_service_slot_busy()
        || crate::fb::is_bar1_teardown_suspended()
    {
        return false;
    }
    let instance_id = {
        let mut guard = lock_state();
        if DIRECT_GPU_OWNER.lock().is_some()
            || crate::tools::is_gpu_service_slot_busy()
            || crate::fb::is_bar1_teardown_suspended()
        {
            return false;
        }
        if !matches!(&*guard, ServiceState::Idle) {
            return false;
        }
        let mut svc = ActiveService::new();
        let id = svc.instance_id;
        svc.refcount = 0;
        *guard = ServiceState::Active(Box::new(svc));
        id
    };
    if let Err(err) = crate::tools::start_gpu_service_vm(instance_id) {
        notify_service_vm_exited_for(instance_id, Some(err));
        return false;
    }
    crate::kprintln!(
        "[gpu-service] Pre-warming GPU-service micro-VM at {}ms",
        crate::cpu::now_nanos() / 1_000_000
    );
    true
}

/// Returns `true` when `info.grant` has pending Venus completions, NVENC replies, or VR-bus bytes.
#[inline]
pub fn has_guest_work_for_grant(info: VenusGuestInfo) -> bool {
    if !GUEST_HINTS_OVERFLOW.load(Ordering::Acquire) {
        return guest_slot_ready(&GUEST_VENUS_READY_GENS, info.grant)
            || (info.nvenc && guest_slot_ready(&GUEST_NVENC_READY_GENS, info.grant))
            || (info.vrbus && guest_slot_ready(&GUEST_VR_BUS_READY_GENS, info.grant));
    }
    let guard = lock_state_ro();
    let ServiceState::Active(svc) = &*guard else {
        return false;
    };
    let venus_ready = svc
        .bridge
        .as_ref()
        .is_some_and(|b| b.has_guest_ready_completions(info.grant));
    let nvenc_ready = info.nvenc && svc.nvenc.has_guest_tx(info.grant);
    let vrbus_ready = info.vrbus && svc.vr_bus.has_guest_tx(info.grant);
    venus_ready || nvenc_ready || vrbus_ready
}

/// Returns `true` while an app VM owns the physical GPU in exclusive `render=direct` mode.
pub fn is_direct_gpu_active() -> bool {
    DIRECT_GPU_OWNER.lock().is_some()
}

/// Records a BAR1 remap from an exclusive `render=direct` guest; executes on BSP or defers.
pub fn update_direct_gpu_bar1(raw_bar1: Option<(Range<u64>, u64)>, on_bsp: bool) {
    if on_bsp {
        crate::fb::on_service_bar1_changed(raw_bar1.clone());
        crate::fb::try_verify_service_bar1_console(raw_bar1);
    } else {
        let mut pending = PENDING_DIRECT_BAR1.lock();
        *pending = Some(raw_bar1);
        PENDING_DIRECT_BAR1_HINT.store(true, Ordering::Release);
        drop(pending);
        crate::smp::wake_bsp();
    }
}

#[inline]
pub(super) fn lock_state() -> ServiceWriteGuard {
    ServiceWriteGuard(GPU_SERVICE.lock())
}

#[inline]
pub(super) fn lock_state_ro() -> SpinMutexGuard<'static, ServiceState> {
    GPU_SERVICE.lock()
}

pub fn set_service_dedicated_ap(active: bool) {
    if !active {
        SERVICE_POLLING.store(false, Ordering::Release);
        SERVICE_WAKE_APIC.store(u32::MAX, Ordering::Release);
    }
    SERVICE_DEDICATED_AP.store(active, Ordering::Release);
}

/// Registers or clears the physical APIC ID of an SMP `gpu_service` micro-VM's vCPU 0 so app
/// guests wake it directly via IPI when Venus/NVENC requests arrive.
pub fn set_service_wake_apic(apic_id: Option<u32>) {
    if apic_id.is_none() {
        SERVICE_POLLING.store(false, Ordering::Release);
    }
    SERVICE_WAKE_APIC.store(apic_id.unwrap_or(u32::MAX), Ordering::Release);
}

pub fn has_pending_fb_updates() -> bool {
    PENDING_FB_UPDATES_HINT.load(Ordering::Acquire)
}

pub fn is_service_dedicated_ap() -> bool {
    SERVICE_DEDICATED_AP.load(Ordering::Acquire)
}

/// Announces whether the dedicated GPU-service AP is currently halt-polling lock-free hints.
#[inline]
pub fn set_service_polling(polling: bool) {
    SERVICE_POLLING.store(
        polling,
        if polling {
            Ordering::Release
        } else {
            Ordering::SeqCst
        },
    );
}

pub fn reset_service_ipi_skipped() {
    SERVICE_IPI_SKIPPED.store(0, Ordering::Relaxed);
}

pub fn service_ipi_skipped() -> u64 {
    SERVICE_IPI_SKIPPED.load(Ordering::Relaxed)
}

#[inline]
pub(super) fn notify_service_tx_ready() {
    if is_service_dedicated_ap() {
        if SERVICE_HC_ACTIVE.load(Ordering::Acquire)
            && !SERVICE_HC_WAKE_ARMED.load(Ordering::SeqCst)
        {
            SERVICE_IPI_SKIPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if SERVICE_POLLING.load(Ordering::SeqCst) {
            SERVICE_IPI_SKIPPED.fetch_add(1, Ordering::Relaxed);
        } else {
            let apic = SERVICE_WAKE_APIC.load(Ordering::Acquire);
            if apic != u32::MAX {
                crate::smp::wake_ap(apic);
            } else {
                crate::smp::wake_dedicated_ap();
            }
        }
    }
}

/// Switches the active GPU-service VM onto the direct `VMMCALL` control data plane.
#[inline]
pub fn enable_service_hypercall() {
    SERVICE_HC_ACTIVE.store(true, Ordering::Release);
}

/// Returns `true` while the active GPU-service VM transfers frames via direct `VMMCALL`.
#[inline]
pub fn is_service_hypercall_active() -> bool {
    SERVICE_HC_ACTIVE.load(Ordering::Acquire)
}

/// Arms the one-shot `/dev/hvc0` wakeup ping before `cranos_gpu_service` sleeps in `poll()`.
/// Returns `true` if armed cleanly, or `false` if host->service bytes are already ready.
pub fn arm_service_hypercall_wake() -> bool {
    if service_port_ready() {
        return false;
    }
    SERVICE_HC_WAKE_ARMED.store(true, Ordering::SeqCst);
    if service_port_ready() {
        SERVICE_HC_WAKE_ARMED.store(false, Ordering::Release);
        return false;
    }
    true
}

/// Returns `true` when `cranos_gpu_service` armed an idle wake and host->service work is ready.
#[inline]
pub fn has_service_hypercall_wake() -> bool {
    SERVICE_HC_WAKE_ARMED.load(Ordering::SeqCst) && service_port_ready()
}

/// Clears the armed `/dev/hvc0` wakeup ping once the wake byte is queued into RX queue 0.
#[inline]
pub fn clear_service_hypercall_wake() {
    SERVICE_HC_WAKE_ARMED.store(false, Ordering::Release);
}

/// Returns `true` when `gpu_service` vCPU 0 should wake from `HLT` for host->service TX.
#[inline]
pub fn service_vcpu0_needs_wake() -> bool {
    if SERVICE_HC_ACTIVE.load(Ordering::Acquire) {
        SERVICE_HC_WAKE_ARMED.load(Ordering::SeqCst) && SERVICE_TX_HINT.load(Ordering::SeqCst)
    } else {
        SERVICE_TX_HINT.load(Ordering::SeqCst)
    }
}

/// Drains deferred host BAR1/console updates produced by the GPU-service or direct-GPU VM on BSP.
pub fn drain_pending_fb_updates() {
    let (changed, verify) = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => (
                svc.pending_bar1_changed.take(),
                svc.pending_bar1_verify.take(),
            ),
            ServiceState::Idle => (None, None),
        }
    };
    if let Some(raw_bar1) = changed {
        crate::fb::on_service_bar1_changed(raw_bar1);
    }
    if let Some(raw_bar1) = verify {
        crate::fb::try_verify_service_bar1_console(raw_bar1);
    }
    if PENDING_DIRECT_BAR1_HINT.load(Ordering::Acquire) {
        let taken = {
            let mut pending = PENDING_DIRECT_BAR1.lock();
            PENDING_DIRECT_BAR1_HINT.store(false, Ordering::Release);
            pending.take()
        };
        if let Some(raw_bar1) = taken {
            crate::fb::on_service_bar1_changed(raw_bar1.clone());
            crate::fb::try_verify_service_bar1_console(raw_bar1);
        }
    }
}
