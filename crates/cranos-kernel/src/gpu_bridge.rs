//! On-demand GPU-service micro-VM lifecycle manager and multi-client Venus bridge coordinator
//! (Option A, Milestone 4b).
//!
//! Zero Linux runs at rest. When the first Venus-enabled Linux app launches:
//! 1. CranOS verifies AMD-Vi is not quarantined, probes IVRS, unloads bare-metal GSP/Qwen4 state,
//!    and boots the single on-demand Linux GPU-service micro-VM in the reserved 4th arena slot.
//! 2. Once the GPU-service VM brings up NVIDIA + `cranos_gpu_service` on `0xD000_5000` (IRQ 3)
//!    and completes `OP_HELLO`, each parallel app guest acquires an isolated [`ClientGrant`]
//!    (`OP_CLIENT_OPEN` forks an isolated `virglrenderer` worker per app guest).
//! 3. When the last Venus app guest exits (or is cancelled), all app-guest NPT blob mappings are
//!    retired before signalling the GPU-service micro-VM to exit and run AMD-Vi DMA drain + FLR,
//!    restoring bare-metal GPU ownership with zero Linux left running.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::num::NonZeroU64;
use core::ops::{Deref, DerefMut, Range};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use cranos_runtime::bar1_console::{ConsoleGeometry, grantable_bar1_excluding_console};
use cranos_runtime::card_link::{
    CardAnswer, CardError, CardLink, CardMemory, MemoryKind as CardMemoryKind, OpenCard,
    PageOp as CardPageOp,
};
use cranos_runtime::gpu_protocol::{
    Frame, FrameDecoder, FrameRef, GpuTelemetry, NvencInitReq, Opcode, ServiceBackingRegions,
    WireStatus,
};
use cranos_runtime::gpu_service::{ClientGrant, RevocationId, ShmWindow};
use cranos_runtime::host_nvenc::{
    HostNvencEvent, HostNvencPool, HostPageOp, write_scatter_gather_rows,
};
use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::{
    GpuServiceActiveHeaderView, GpuServiceActiveMetricsView, write_gpu_service_active_metrics_into,
    write_gpu_service_active_prefix_into, write_gpu_service_fence_tail_into,
};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_display_err;
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    gpu_bridge_is_vr_keyframe, gpu_bridge_parked_age_secs, gpu_bridge_resident_idle,
    gpu_bridge_resolve_vr_eye_dims, gpu_bridge_should_pump_wait, gpu_bridge_wait_deadline_ns,
};
use cranos_runtime::live_surface_batch::{
    Bar1ConsoleJsonFields, DisplayClientJsonRow, FenceClientJsonRow, GpuTelemetryJsonRow,
    MAX_RETAINED_SG_RANGES, ParkedCardJsonRow, ScatterGatherIndex, write_bar1_fields_json,
    write_display_client_json, write_fence_client_json, write_gpu_telemetry_json,
    write_parked_card_json,
};
use cranos_runtime::npt_plan::NptDiff;
use cranos_runtime::nvenc_bridge::{LiveResourceInfo, NvencBridge};
use cranos_runtime::service_log::ServiceSerialRing;
use cranos_runtime::surface::Binding;
use cranos_runtime::venus_bridge::{
    CancelHit, CardToken, Container, GuestCompletion, GuestNptAction, RENDERER_DRAIN_TIMEOUT_NS,
    RendererDrain, VenusBridge,
};
use cranos_runtime::vr_bus::{
    AudioFormat as BusAudioFormat, Codec as BusCodec, GameAttach as BusGameAttach,
    GuestEvent as BusGuestEvent, Message as BusMessage, VrBus,
};
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    DisplayCancelJsonView, write_display_cancel_json_into, write_invalid_connector_err_into,
};

use crate::npt::NptTable;
use crate::sync::{SpinMutex, SpinMutexGuard};
use crate::vr_captures::{ParameterSets, inspect_annex_b};
use crate::vr_runtime::{self, SubmittedEyeFrame};

pub mod parking;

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

struct VrBusPeerState {
    grant: ClientGrant,
    hello_seen: bool,
    attached_codec: Option<BusCodec>,
    attached_eye_size: Option<[u32; 2]>,
    last_session_epoch: u64,
    last_tracking_epoch: u64,
    last_input_hold_epoch: u64,
    last_views_epoch: u64,
    last_recenter_epoch: u64,
    last_floor_epoch: u64,
    annex_b_params: ParameterSets,
    annex_b_scratch: Vec<u8>,
}

impl VrBusPeerState {
    fn new(grant: ClientGrant) -> Self {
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
const TELEMETRY_MIN_REFRESH_NS: u64 = 250_000_000;
// Timeout after which an unanswered `OP_GPU_TELEMETRY` request is cleared so a later read retries.
const TELEMETRY_TIMEOUT_NS: u64 = 2_000_000_000;

struct TelemetryState {
    next_seq: u64,
    pending_seq: u64,
    sent_ns: u64,
    tx_frame: Option<Frame>,
    last_sample: Option<(GpuTelemetry, u64)>,
    unsupported: bool,
}

impl TelemetryState {
    const fn new() -> Self {
        Self {
            next_seq: 1,
            pending_seq: 0,
            sent_ns: 0,
            tx_frame: None,
            last_sample: None,
            unsupported: false,
        }
    }

    fn clear_inflight(&mut self) {
        self.pending_seq = 0;
        self.tx_frame = None;
    }

    fn has_tx(&self) -> bool {
        self.tx_frame.is_some()
    }

    fn has_pending(&self) -> bool {
        self.tx_frame.is_some() || self.pending_seq != 0
    }

    fn maybe_enqueue(&mut self, now_ns: u64) -> bool {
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

    fn handle_reply_ref(&mut self, frame: FrameRef<'_>, now_ns: u64) -> Result<(), String> {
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

    fn state_label(&self) -> &'static str {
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

    fn write_json(&self, now_ns: u64, out: &mut String) {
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

struct ActiveService {
    instance_id: u64,
    bar1_generation: Option<u64>,
    bridge: Option<VenusBridge>,
    nvenc: NvencBridge,
    host_nvenc: HostNvencPool,
    card_link: CardLink,
    telemetry: TelemetryState,
    vr_bus: VrBus,
    vr_bus_peers: Vec<VrBusPeerState>,
    vr_bus_attached: Option<ClientGrant>,
    console_geom: Option<ConsoleGeometry>,
    raw_bar1: Option<(Range<u64>, u64)>,
    pending_bar1_changed: Option<Option<(Range<u64>, u64)>>,
    pending_bar1_verify: Option<Option<(Range<u64>, u64)>>,
    client_bindings: Vec<(Binding, ClientGrant)>,
    client_slots: [Option<ClientGrant>; MAX_VENUS_CLIENTS],
    client_slots_overflow: bool,
    // The guests that end now and leave their card for the next start.
    keeping: Vec<(ClientGrant, CardToken)>,
    last_unmap_cancel: Option<(Binding, RevocationId)>,
    last_display_cancel: Option<DisplayCancel>,
    service_rx_decoder: FrameDecoder,
    service_tx_buf: VecDeque<u8>,
    invalidated_scratch: Vec<(ClientGrant, u32)>,
    venus_tx_mid_frame: bool,
    service_tx_epoch: u64,
    guest_reply_epoch: u64,
    host_vr_refs: usize,
    card_ref_held: bool,
    host_teardown_start_ns: Option<u64>,
    refcount: usize,
    stopping: bool,
    service_vm_alive: bool,
    failed: Option<String>,
}

static NEXT_SERVICE_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_service_instance_id() -> u64 {
    NEXT_SERVICE_INSTANCE_ID.fetch_add(1, Ordering::Relaxed)
}

impl ActiveService {
    fn new() -> Self {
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

fn grantable_service_bar1(
    raw_bar1: Option<(Range<u64>, u64)>,
    console_geom: Option<ConsoleGeometry>,
) -> Option<(Range<u64>, u64)> {
    grantable_bar1_excluding_console(raw_bar1, console_geom)
}

fn live_nvenc_resource(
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

fn drain_venus_invalidations(svc: &mut ActiveService) {
    let Some(bridge) = svc.bridge.as_mut() else {
        return;
    };
    bridge.drain_invalidated_resources_into(&mut svc.invalidated_scratch);
    for &(grant, resource_id) in &svc.invalidated_scratch {
        svc.nvenc.invalidate_resource(grant, resource_id);
    }
    svc.invalidated_scratch.clear();
}

fn refill_service_tx_buf(svc: &mut ActiveService) {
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

fn maybe_begin_renderer_drain(svc: &mut ActiveService) -> bool {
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

enum ServiceState {
    Idle,
    Active(Box<ActiveService>),
}

static GPU_SERVICE: SpinMutex<ServiceState> = SpinMutex::new(ServiceState::Idle);
static LAST_RENDERER_DRAIN: SpinMutex<&'static str> = SpinMutex::new("none");
static SERVICE_DEDICATED_AP: AtomicBool = AtomicBool::new(false);
static SERVICE_WAKE_APIC: AtomicU32 = AtomicU32::new(u32::MAX);
static SERVICE_POLLING: AtomicBool = AtomicBool::new(false);
static SERVICE_IPI_SKIPPED: AtomicU64 = AtomicU64::new(0);
static PENDING_FB_UPDATES_HINT: AtomicBool = AtomicBool::new(false);
static SMP_CLIENT_WAKE_APICS: [AtomicU32; crate::svm_smp::MAX_SMP_APP_SLOTS] =
    [const { AtomicU32::new(u32::MAX) }; crate::svm_smp::MAX_SMP_APP_SLOTS];
static SMP_CLIENT_GRANTS: [AtomicU64; crate::svm_smp::MAX_SMP_APP_SLOTS] =
    [const { AtomicU64::new(0) }; crate::svm_smp::MAX_SMP_APP_SLOTS];
static SMP_CLIENT_POLLING: [AtomicBool; crate::svm_smp::MAX_SMP_APP_SLOTS] =
    [const { AtomicBool::new(false) }; crate::svm_smp::MAX_SMP_APP_SLOTS];
static SERVICE_READY_HINT: AtomicBool = AtomicBool::new(false);
static SERVICE_TX_HINT: AtomicBool = AtomicBool::new(false);
static SERVICE_HC_ACTIVE: AtomicBool = AtomicBool::new(false);
static SERVICE_HC_WAKE_ARMED: AtomicBool = AtomicBool::new(false);
static SERVICE_WAITING_FENCES_HINT: AtomicBool = AtomicBool::new(false);
static SERVICE_STOPPING_HINT: AtomicBool = AtomicBool::new(false);
static SERVICE_ACTIVE_CLIENTS_HINT: AtomicBool = AtomicBool::new(false);
static SERVICE_VENUS_CLIENT_COUNT: AtomicUsize = AtomicUsize::new(0);
static SERVICE_GEN_HINT: AtomicU64 = AtomicU64::new(0);
static GUEST_VENUS_READY_GENS: [AtomicU64; MAX_VENUS_CLIENTS] =
    [const { AtomicU64::new(0) }; MAX_VENUS_CLIENTS];
static GUEST_NVENC_READY_GENS: [AtomicU64; MAX_VENUS_CLIENTS] =
    [const { AtomicU64::new(0) }; MAX_VENUS_CLIENTS];
static GUEST_VR_BUS_READY_GENS: [AtomicU64; MAX_VENUS_CLIENTS] =
    [const { AtomicU64::new(0) }; MAX_VENUS_CLIENTS];
static VR_BUS_CLIENT_COUNT: AtomicU32 = AtomicU32::new(0);
static GUEST_HINTS_OVERFLOW: AtomicBool = AtomicBool::new(false);
static FENCE_POLL_QUIET_UNTIL_NS: AtomicU64 = AtomicU64::new(0);
type DirectBar1Range = Option<(Range<u64>, u64)>;

static DIRECT_GPU_OWNER: SpinMutex<Option<Binding>> = SpinMutex::new(None);
static PENDING_DIRECT_BAR1: SpinMutex<Option<DirectBar1Range>> = SpinMutex::new(None);
static PENDING_DIRECT_BAR1_HINT: AtomicBool = AtomicBool::new(false);
static HOST_SLOT_ACTIVE_WRITERS: AtomicU32 = AtomicU32::new(0);

// Write guard over [`GPU_SERVICE`] that unconditionally refreshes all lock-free atomic hints
// under the spinlock before releasing it, preventing hint drift by construction.
struct ServiceWriteGuard(SpinMutexGuard<'static, ServiceState>);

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
fn store_u64_if_changed(atom: &AtomicU64, val: u64, ord: Ordering) {
    if atom.load(Ordering::Relaxed) != val {
        atom.store(val, ord);
    }
}

#[inline]
fn store_bool_if_changed(atom: &AtomicBool, val: bool, ord: Ordering) {
    if atom.load(Ordering::Relaxed) != val {
        atom.store(val, ord);
    }
}

fn sync_atomic_hints(state: &ServiceState) {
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
fn guest_slot_ready(table: &[AtomicU64; MAX_VENUS_CLIENTS], grant: ClientGrant) -> bool {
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
    binding: Binding,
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
    if slot_idx >= crate::svm_smp::MAX_SMP_APP_SLOTS {
        return;
    }
    if apic_id.is_none() {
        SMP_CLIENT_POLLING[slot_idx].store(false, Ordering::Release);
        SMP_CLIENT_GRANTS[slot_idx].store(0, Ordering::Release);
    } else {
        SMP_CLIENT_GRANTS[slot_idx].store(client_gen, Ordering::Release);
    }
    SMP_CLIENT_WAKE_APICS[slot_idx].store(apic_id.unwrap_or(u32::MAX), Ordering::Release);
}

/// Announces whether SMP app `slot_idx`'s vCPU 0 is currently halt-polling lock-free hints.
#[inline]
pub fn set_smp_client_polling(slot_idx: usize, polling: bool) {
    if slot_idx >= crate::svm_smp::MAX_SMP_APP_SLOTS {
        return;
    }
    SMP_CLIENT_POLLING[slot_idx].store(
        polling,
        if polling {
            Ordering::Release
        } else {
            Ordering::SeqCst
        },
    );
}

#[inline]
fn has_any_smp_client_apic() -> bool {
    SMP_CLIENT_WAKE_APICS
        .iter()
        .any(|slot| slot.load(Ordering::Acquire) != u32::MAX)
}

#[inline]
fn slot_has_ready_reply_hint(client_gen: u64) -> bool {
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
fn wake_smp_client_slot(i: usize, apic: u32) {
    if SMP_CLIENT_POLLING[i].load(Ordering::SeqCst) {
        crate::svm_smp::record_ipi_skipped();
    } else if !crate::svm_smp::wake_app_vcpu0(i) {
        crate::smp::wake_ap(apic);
    }
}

// Wakes ONLY SMP Venus containers whose client generation currently has ready completions/replies,
// eliminating cross-container broadcast IPI storms when multiple Linux containers run concurrently.
#[inline]
fn notify_smp_clients_with_ready_work() {
    for (i, slot) in SMP_CLIENT_WAKE_APICS.iter().enumerate() {
        let apic = slot.load(Ordering::Acquire);
        if apic != u32::MAX {
            let cgen = SMP_CLIENT_GRANTS[i].load(Ordering::Acquire);
            if slot_has_ready_reply_hint(cgen) {
                wake_smp_client_slot(i, apic);
            }
        }
    }
}

#[inline]
fn notify_smp_client_reply_ready() {
    for (i, slot) in SMP_CLIENT_WAKE_APICS.iter().enumerate() {
        let apic = slot.load(Ordering::Acquire);
        if apic != u32::MAX {
            wake_smp_client_slot(i, apic);
        }
    }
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
fn lock_state() -> ServiceWriteGuard {
    ServiceWriteGuard(GPU_SERVICE.lock())
}

#[inline]
fn lock_state_ro() -> SpinMutexGuard<'static, ServiceState> {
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
fn notify_service_tx_ready() {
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

/// RAII lease representing one isolated Linux app guest connected to the GPU-service micro-VM.
///
/// Must be declared BEFORE the app guest's `NptTable` so even if the guest future is cancelled
/// mid-flight, its `NptTable` drops first (guaranteeing the guest can never re-enter `VMRUN`)
/// before [`VenusClientLease::drop`] closes the client and decrements the service refcount.
pub struct VenusClientLease {
    grant: ClientGrant,
    instance_id: u64,
    shm: ShmWindow,
    nvenc: bool,
    vrbus: bool,
    kept: bool,
    detached: bool,
}

impl VenusClientLease {
    pub const fn grant(&self) -> ClientGrant {
        self.grant
    }

    pub const fn shm(&self) -> ShmWindow {
        self.shm
    }

    pub const fn nvenc_enabled(&self) -> bool {
        self.nvenc
    }

    pub const fn vrbus_enabled(&self) -> bool {
        self.vrbus
    }

    pub const fn guest_info(&self) -> VenusGuestInfo {
        VenusGuestInfo {
            grant: self.grant,
            nvenc: self.nvenc,
            vrbus: self.vrbus,
            kept: self.kept,
        }
    }

    /// Explicitly unmaps all active Venus blobs from `npt`, flushes the guest TLB, confirms (or
    /// quarantines) every revocation, closes the client in the GPU-service VM, and decrements the
    /// active client refcount (stopping the GPU-service VM when the last client exits).
    pub fn detach_with_npt(&mut self, npt: &mut NptTable, mut flush_tlb: impl FnMut()) {
        if self.detached {
            return;
        }
        self.detached = true;
        let (unmaps, stays) = parking::leave(self.grant);
        let mut diff: Option<NptDiff> = None;
        for action in unmaps {
            if let GuestNptAction::Unmap {
                revocation_id,
                guest_range,
            } = action
            {
                let d = diff.get_or_insert_with(|| NptDiff {
                    unmap_guest_ranges: Vec::with_capacity(1),
                    map_spans: Vec::new(),
                });
                d.unmap_guest_ranges.clear();
                d.unmap_guest_ranges.push(guest_range);
                if npt.apply_diff(d, &mut flush_tlb).is_ok() {
                    confirm_guest_npt_unmapped(revocation_id);
                } else {
                    quarantine_guest_npt_unmap(revocation_id);
                }
            }
        }
        if !stays {
            release_client_ref_for(self.instance_id);
        }
    }
}

impl Drop for VenusClientLease {
    fn drop(&mut self) {
        if self.detached {
            return;
        }
        self.detached = true;
        // Cancellation path: guest NptTable has already dropped while guest is halted.
        let (unmaps, stays) = parking::leave(self.grant);
        for action in unmaps {
            if let GuestNptAction::Unmap { revocation_id, .. } = action {
                confirm_guest_npt_unmapped(revocation_id);
            }
        }
        if !stays {
            release_client_ref_for(self.instance_id);
        }
    }
}

struct AcquireGuard {
    active: bool,
    instance_id: u64,
    grant: Option<ClientGrant>,
}

impl AcquireGuard {
    fn disarm(&mut self) {
        self.active = false;
        self.grant = None;
    }
}

impl Drop for AcquireGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        if let Some(grant) = self.grant.take() {
            let unmaps = close_client_actions(grant);
            for action in unmaps {
                if let GuestNptAction::Unmap { revocation_id, .. } = action {
                    confirm_guest_npt_unmapped(revocation_id);
                }
            }
        }
        release_client_ref_for(self.instance_id);
    }
}

fn has_all_clients() -> bool {
    matches!(&*lock_state_ro(), ServiceState::Active(svc)
        if svc.bridge.as_ref().is_some_and(|b| b.active_client_count() >= MAX_VENUS_CLIENTS))
}

static CONTAINERS: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());
static READY_SHADERS: SpinMutex<Vec<(NonZeroU64, Vec<u8>)>> = SpinMutex::new(Vec::new());

fn container_number(name: &str) -> Option<NonZeroU64> {
    let mut names = CONTAINERS.lock();
    let place = names
        .iter()
        .position(|known| known == name)
        .unwrap_or_else(|| {
            names.push(String::from(name));
            names.len() - 1
        });
    NonZeroU64::new(place as u64 + 1)
}

/// Forgets the numbers of all other containers.
pub fn retain_containers(keeps: impl Fn(&str) -> bool) {
    CONTAINERS
        .lock()
        .iter_mut()
        .filter(|name| !keeps(name))
        .for_each(String::clear);
}

/// The compiled shaders that a container left in the service.
pub fn take_ready_shaders() -> Option<(String, Vec<u8>)> {
    let (number, set) = READY_SHADERS.lock().pop()?;
    let names = CONTAINERS.lock();
    let name = usize::try_from(number.get() - 1)
        .ok()
        .and_then(|place| names.get(place));
    // A container that is gone has an empty name.
    Some((name.cloned().unwrap_or_default(), set))
}

/// A container runs or its compiled shaders are on their way. A service that ends sends them first.
pub fn waits_for_shaders() -> bool {
    let comes = matches!(&*lock_state_ro(), ServiceState::Active(svc)
        if svc.service_vm_alive && svc.failed.is_none()
            && svc.bridge.as_ref().is_some_and(VenusBridge::waits_for_shaders));
    comes || !READY_SHADERS.lock().is_empty()
}

/// Acquires an isolated Venus client grant, booting the on-demand GPU-service micro-VM first if
/// it is not already running. When `nvenc` is `true`, also registers the guest on `0xD000_5000`;
/// when `vrbus` is `true`, also registers it on the `0xD000_6000` `"CVRB"` VR session bus.
/// The service keeps compiled shaders for the next start of `container`. A temporary start has no name here.
pub async fn acquire_venus_client(
    binding: Binding,
    container: Option<&str>,
    scanout_w: u32,
    scanout_h: u32,
    nvenc: bool,
    vrbus: bool,
) -> Result<VenusClientLease, String> {
    let shm = ShmWindow::new(VENUS_SHM_GUEST_BASE, VENUS_SHM_BYTES)?;

    // Wait cooperatively if a prior GPU-service instance is finishing its FLR teardown or slot
    // exit, then reserve a client refcount under the SAME write lock so no concurrent
    // `release_client_ref_for()` can transition the service to `stopping` + `TeardownSuspended`
    // in between and no spawn can race with `BAR1` still in `TeardownSuspended`.
    let (need_spawn, instance_id) = loop {
        let decision = {
            let mut guard = lock_state();
            if DIRECT_GPU_OWNER.lock().is_some() {
                return Err(String::from(
                    "physical GPU is owned exclusively by a direct-GPU app; close it first",
                ));
            }
            match &mut *guard {
                ServiceState::Active(svc) if svc.stopping && svc.service_vm_alive => None,
                ServiceState::Active(svc) if svc.service_vm_alive => {
                    if crate::fb::is_bar1_teardown_suspended() {
                        None
                    } else {
                        svc.refcount += 1;
                        Some((false, svc.instance_id))
                    }
                }
                _ => {
                    if crate::tools::is_gpu_service_slot_busy() {
                        None
                    } else if crate::fb::is_bar1_teardown_suspended() {
                        return Err(String::from(
                            "display BAR1 remains suspended after prior GPU teardown",
                        ));
                    } else {
                        let fresh = ActiveService::new();
                        let id = fresh.instance_id;
                        *guard = ServiceState::Active(Box::new(fresh));
                        Some((true, id))
                    }
                }
            }
        };
        if let Some(res) = decision {
            break res;
        }
        cranos_runtime::checkpoint().await;
    };

    let mut rollback = AcquireGuard {
        active: true,
        instance_id,
        grant: None,
    };

    if need_spawn && let Err(err) = crate::tools::start_gpu_service_vm(instance_id) {
        notify_service_vm_exited_for(instance_id, Some(err.clone()));
        return Err(err);
    }

    // Wait cooperatively for the GPU-service VM to finish OP_HELLO.
    loop {
        let ready = {
            let guard = lock_state_ro();
            match &*guard {
                ServiceState::Active(svc) => {
                    if svc.instance_id != instance_id {
                        return Err(String::from(
                            "GPU-service micro-VM instance replaced during startup",
                        ));
                    }
                    if let Some(err) = &svc.failed {
                        return Err(err.clone());
                    }
                    if !svc.service_vm_alive {
                        return Err(String::from("GPU-service micro-VM exited before handshake"));
                    }
                    svc.bridge
                        .as_ref()
                        .is_some_and(VenusBridge::is_service_ready)
                }
                ServiceState::Idle => {
                    return Err(String::from(
                        "GPU-service micro-VM became idle during startup",
                    ));
                }
            }
        };
        if ready {
            break;
        }
        cranos_runtime::checkpoint().await;
    }
    crate::kept_cards::make_place(has_all_clients).await;
    let (number, shaders) = match container {
        Some(name) => (
            container_number(name),
            crate::compiled_shaders::of(name).await,
        ),
        None => (None, None),
    };

    // Register isolated client worker (OP_CLIENT_OPEN) and opt-in NVENC side channel.
    let grant = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let bridge = svc
                    .bridge
                    .as_mut()
                    .ok_or_else(|| String::from("GPU-service bridge missing"))?;
                if let (Some(name), Some(number), Some(set)) = (container, number, &shaders)
                    && !bridge.knows_container(number)
                {
                    crate::kprintln!(
                        "[shaders] '{name}' gets back {} KiB of compiled shaders",
                        set.len() >> 10
                    );
                }
                let grant = bridge.register_container(
                    shm,
                    VENUS_CLIENT_QUOTA_BYTES,
                    scanout_w,
                    scanout_h,
                    number.map(|number| Container {
                        number,
                        shaders: shaders.as_deref(),
                    }),
                )?;
                if nvenc && let Err(err) = svc.nvenc.register_client(grant) {
                    let _ = bridge.close_client(grant);
                    return Err(err);
                }
                if vrbus {
                    if let Err(err) = svc.vr_bus.register_client(grant) {
                        if nvenc {
                            svc.nvenc.close_client(grant);
                        }
                        let _ = bridge.close_client(grant);
                        return Err(format_display_err("VR bus registration failed: ", &err));
                    }
                    svc.vr_bus_peers.push(VrBusPeerState::new(grant));
                }
                svc.client_bindings.retain(|&(b, _)| b != binding);
                svc.client_bindings.push((binding, grant));
                if let Some(slot) = svc.client_slots.iter_mut().find(|s| s.is_none()) {
                    *slot = Some(grant);
                } else {
                    svc.client_slots_overflow = true;
                }
                grant
            }
            ServiceState::Idle => return Err(String::from("GPU-service micro-VM unavailable")),
        }
    };
    notify_service_tx_ready();
    rollback.grant = Some(grant);

    // Wait cooperatively for isolated client worker fork + Venus renderer init.
    loop {
        let ready = {
            let guard = lock_state_ro();
            match &*guard {
                ServiceState::Active(svc) => {
                    if let Some(err) = &svc.failed {
                        return Err(err.clone());
                    }
                    if !svc.service_vm_alive {
                        return Err(String::from(
                            "GPU-service micro-VM exited during client open",
                        ));
                    }
                    let Some(bridge) = svc.bridge.as_ref() else {
                        return Err(String::from("GPU-service bridge missing"));
                    };
                    if bridge.is_client_dead(grant) {
                        return Err(String::from(
                            "GPU-service Venus worker failed to initialize",
                        ));
                    }
                    bridge.is_client_ready(grant)
                }
                ServiceState::Idle => return Err(String::from("GPU-service micro-VM unavailable")),
            }
        };
        if ready {
            break;
        }
        cranos_runtime::checkpoint().await;
    }

    rollback.disarm();
    Ok(VenusClientLease {
        grant,
        instance_id,
        shm,
        nvenc,
        vrbus,
        kept: false,
        detached: false,
    })
}

/// RAII lease keeping the on-demand GPU-service micro-VM alive for bare-metal host NVENC
/// encoding even when zero Linux app guests are running.
pub struct HostVrServiceLease {
    active: bool,
    instance_id: u64,
}

impl Drop for HostVrServiceLease {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        release_host_vr_ref_for(self.instance_id);
    }
}

/// Acquires a host-only VR lease on the stateless GPU-service NVENC co-processor, booting the
/// on-demand GPU-service micro-VM if idle and waiting until `OP_HELLO` confirms NVENC is ready.
pub async fn acquire_host_vr_service() -> Result<HostVrServiceLease, String> {
    // Wait for any stopping service, draining host-NVENC session, or finishing VM slot / BAR1
    // teardown and acquire the lease under the SAME write lock so CranVR can never re-attach to
    // a stopping service whose BAR1 is `TeardownSuspended`.
    let (need_spawn, instance_id) = loop {
        let decision = {
            let mut guard = lock_state();
            if DIRECT_GPU_OWNER.lock().is_some() {
                return Err(String::from(
                    "physical GPU is owned exclusively by a direct-GPU app; close it first",
                ));
            }
            match &mut *guard {
                ServiceState::Active(svc)
                    if (svc.stopping && svc.service_vm_alive)
                        || (svc.service_vm_alive
                            && svc.host_nvenc.is_draining()
                            && svc.host_nvenc.has_any_live_state()) =>
                {
                    None
                }
                ServiceState::Active(svc) if svc.service_vm_alive => {
                    if crate::fb::is_bar1_teardown_suspended() {
                        None
                    } else {
                        if svc.host_nvenc.is_draining() {
                            svc.host_nvenc.resume_after_idle_teardown()?;
                        }
                        svc.refcount += 1;
                        svc.host_vr_refs += 1;
                        Some((false, svc.instance_id))
                    }
                }
                _ => {
                    if crate::tools::is_gpu_service_slot_busy() {
                        None
                    } else if crate::fb::is_bar1_teardown_suspended() {
                        return Err(String::from(
                            "display BAR1 remains suspended after prior GPU teardown",
                        ));
                    } else {
                        let mut fresh = ActiveService::new();
                        let id = fresh.instance_id;
                        fresh.host_vr_refs = 1;
                        *guard = ServiceState::Active(Box::new(fresh));
                        Some((true, id))
                    }
                }
            }
        };
        if let Some(res) = decision {
            break res;
        }
        cranos_runtime::checkpoint().await;
    };

    struct HostAcquireRollback {
        active: bool,
        instance_id: u64,
    }
    impl Drop for HostAcquireRollback {
        fn drop(&mut self) {
            if self.active {
                release_host_vr_ref_for(self.instance_id);
            }
        }
    }
    let mut rollback = HostAcquireRollback {
        active: true,
        instance_id,
    };

    if need_spawn && let Err(err) = crate::tools::start_gpu_service_vm(instance_id) {
        notify_service_vm_exited_for(instance_id, Some(err.clone()));
        return Err(err);
    }

    loop {
        let ready = {
            let guard = lock_state_ro();
            match &*guard {
                ServiceState::Active(svc) => {
                    if svc.instance_id != instance_id {
                        return Err(String::from(
                            "GPU-service micro-VM instance replaced during startup",
                        ));
                    }
                    if let Some(err) = &svc.failed {
                        return Err(err.clone());
                    }
                    if !svc.service_vm_alive {
                        return Err(String::from("GPU-service micro-VM exited before handshake"));
                    }
                    if svc
                        .bridge
                        .as_ref()
                        .is_some_and(VenusBridge::is_service_ready)
                    {
                        if !svc.host_nvenc.is_nvenc_available() {
                            return Err(String::from(
                                "GPU-service micro-VM reported hardware NVENC unavailable",
                            ));
                        }
                        true
                    } else {
                        false
                    }
                }
                ServiceState::Idle => {
                    return Err(String::from(
                        "GPU-service micro-VM became idle during startup",
                    ));
                }
            }
        };
        if ready {
            break;
        }
        cranos_runtime::checkpoint().await;
    }

    rollback.active = false;
    Ok(HostVrServiceLease {
        active: true,
        instance_id,
    })
}

/// Initializes one of the 4 independent host-only NVENC channels (`0..4`).
pub fn host_nvenc_init(channel: usize, req: NvencInitReq) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.host_nvenc.service_tx_count();
                let res = svc.host_nvenc.init_channel(channel, req);
                if svc.host_nvenc.service_tx_count() > before {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    wake = true;
                }
                res
            }
            ServiceState::Idle => Err(String::from("GPU-service micro-VM not active")),
        }
    };
    if wake {
        FENCE_POLL_QUIET_UNTIL_NS.store(0, Ordering::Release);
        notify_service_tx_ready();
    }
    res
}

/// Requests a long-term pinned shrink-sealed host-RAM pixel slot (`0` or `1`) on `channel`.
pub fn host_nvenc_alloc_slot(channel: usize, slot_id: u32, pitch_bytes: u32) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.host_nvenc.service_tx_count();
                let res = svc.host_nvenc.alloc_slot(channel, slot_id, pitch_bytes);
                if svc.host_nvenc.service_tx_count() > before {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    wake = true;
                }
                res
            }
            ServiceState::Idle => Err(String::from("GPU-service micro-VM not active")),
        }
    };
    if wake {
        FENCE_POLL_QUIET_UNTIL_NS.store(0, Ordering::Release);
        notify_service_tx_ready();
    }
    res
}

/// Copies packed linear pixel rows into a pinned WB host NVENC slot without holding `GPU_SERVICE`
/// during the copy, guaranteeing writer revocation before `FREE_HOST_SLOT` and before VM RAM
/// reclamation.
pub fn host_nvenc_write_slot_rows(
    channel: usize,
    slot_id: u32,
    src_row_bytes: usize,
    src_stride: usize,
    src: &[u8],
) -> Result<(), String> {
    let mapping = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) if svc.service_vm_alive && !svc.stopping => {
                let mapping = svc.host_nvenc.begin_slot_write(channel, slot_id)?;
                HOST_SLOT_ACTIVE_WRITERS.fetch_add(1, Ordering::SeqCst);
                mapping
            }
            _ => {
                return Err(String::from(
                    "GPU-service micro-VM unavailable for host slot write",
                ));
            }
        }
    };

    struct WriterReleaseGuard {
        channel: usize,
        slot_id: u32,
        slot_generation: u64,
    }
    impl Drop for WriterReleaseGuard {
        fn drop(&mut self) {
            if let ServiceState::Active(svc) = &mut *lock_state() {
                svc.host_nvenc
                    .end_slot_write(self.channel, self.slot_id, self.slot_generation);
            }
            HOST_SLOT_ACTIVE_WRITERS.fetch_sub(1, Ordering::Release);
        }
    }
    let _release = WriterReleaseGuard {
        channel: mapping.channel,
        slot_id: mapping.slot_id,
        slot_generation: mapping.slot_generation,
    };

    write_scatter_gather_rows(
        &mapping.host_ranges,
        mapping.pitch_bytes,
        mapping.height,
        src_row_bytes,
        src_stride,
        src,
        |phys_addr, chunk| {
            // SAFETY: `validate_host_slot_pfn_runs` verified every range lies inside identity-mapped
            // WB GPU-service RAM, `_release` keeps `HOST_SLOT_ACTIVE_WRITERS >= 1` so VM RAM cannot
            // be reclaimed until this copy completes, and `begin_slot_write` enforces exclusive
            // write access while no encode/free is active on this slot.
            unsafe {
                core::ptr::copy_nonoverlapping(chunk.as_ptr(), phys_addr as *mut u8, chunk.len());
            }
        },
    )
}

/// Submits a ready host NVENC slot (`0` or `1`) on `channel` for hardware encoding.
pub fn host_nvenc_encode_slot(
    channel: usize,
    slot_id: u32,
    frame_index: u64,
    force_idr: bool,
) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.host_nvenc.service_tx_count();
                let res = svc
                    .host_nvenc
                    .encode_slot(channel, slot_id, frame_index, force_idr);
                if svc.host_nvenc.service_tx_count() > before {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    crate::power::note_guest_activity(true);
                    wake = true;
                }
                res
            }
            ServiceState::Idle => Err(String::from("GPU-service micro-VM not active")),
        }
    };
    if wake {
        FENCE_POLL_QUIET_UNTIL_NS.store(0, Ordering::Release);
        notify_service_tx_ready();
    }
    res
}

/// Explicitly frees a ready or orphan pinned host NVENC slot (`0` or `1`) after all writers stop.
pub fn host_nvenc_free_slot(channel: usize, slot_id: u32) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.host_nvenc.service_tx_count();
                let res = svc.host_nvenc.free_slot(channel, slot_id);
                if svc.host_nvenc.service_tx_count() > before {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    wake = true;
                }
                res
            }
            ServiceState::Idle => Err(String::from("GPU-service micro-VM not active")),
        }
    };
    if wake {
        FENCE_POLL_QUIET_UNTIL_NS.store(0, Ordering::Release);
        notify_service_tx_ready();
    }
    res
}

/// Shuts down one host NVENC channel (`0..4`). Allocated slots remain pinned as orphans until freed.
pub fn host_nvenc_shutdown(channel: usize) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.host_nvenc.service_tx_count();
                let res = svc.host_nvenc.shutdown_channel(channel);
                if svc.host_nvenc.service_tx_count() > before {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    wake = true;
                }
                res
            }
            ServiceState::Idle => Err(String::from("GPU-service micro-VM not active")),
        }
    };
    if wake {
        FENCE_POLL_QUIET_UNTIL_NS.store(0, Ordering::Release);
        notify_service_tx_ready();
    }
    res
}

/// Pops the oldest completion event across host NVENC channels.
pub fn pop_host_nvenc_event() -> Option<HostNvencEvent> {
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.host_nvenc.pop_event(),
        ServiceState::Idle => None,
    }
}

/// Pops the oldest completion event for a specific host NVENC channel (or `ServiceLost`).
#[expect(dead_code)]
pub fn pop_host_nvenc_channel_event(channel: usize) -> Option<HostNvencEvent> {
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.host_nvenc.pop_channel_event(channel),
        ServiceState::Idle => None,
    }
}

/// Returns `true` when host NVENC channels are ready for bare-metal encoding.
pub fn is_host_nvenc_available() -> bool {
    matches!(
        &*lock_state_ro(),
        ServiceState::Active(svc) if svc.service_vm_alive && svc.host_nvenc.is_nvenc_available()
    )
}

/// RAII guard bound to the GPU-service VM's `GuestRam` lifetime.
///
/// Must be declared AFTER `ram` so dropping it invalidates every host NVENC slot handle and
/// confirms zero active CPU writers BEFORE `ram` is returned to the VM arena.
pub struct ServiceBackingGuard {
    active: bool,
}

impl Drop for ServiceBackingGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        invalidate_service_backing();
    }
}

fn invalidate_service_backing() {
    let card_held = {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard {
            let held = svc.card_link.service_dead();
            svc.host_nvenc.mark_service_dead();
            svc.telemetry.clear_inflight();
            if let Some(bridge) = svc.bridge.as_mut() {
                bridge.release_all_host_slot_spans();
            }
            svc.service_tx_buf.clear();
            held
        } else {
            Vec::new()
        }
    };
    while HOST_SLOT_ACTIVE_WRITERS.load(Ordering::Acquire) != 0
        || card_held.iter().any(|m| !m.is_free())
    {
        core::hint::spin_loop();
    }
}

/// Initializes the [`VenusBridge`], [`HostNvencPool`], and [`CardLink`] backing once the GPU-service VM has
/// allocated its guest RAM and BAR1, returning an RAII guard that invalidates all host handles
/// before VM RAM is reclaimed.
pub fn attach_service_backing(
    service_ram_hpa: u64,
    service_ram_bytes: u64,
    gpu_bar1: Option<(Range<u64>, u64)>,
) -> Result<ServiceBackingGuard, String> {
    let console_geom = crate::fb::console_geometry();
    let regions = ServiceBackingRegions {
        service_ram_hpa,
        service_ram_bytes,
        gpu_bar1: grantable_service_bar1(gpu_bar1.clone(), console_geom),
    };
    let host_regions = regions.clone();
    let card_regions = regions.clone();
    let mut bridge = VenusBridge::new(regions, MAX_VENUS_CLIENTS)?;
    bridge.set_fence_clock(crate::cpu::now_nanos);
    let service_generation = bridge.service_generation();
    let mut guard = lock_state();
    match &mut *guard {
        ServiceState::Active(svc) => {
            svc.console_geom = console_geom;
            svc.raw_bar1 = gpu_bar1;
            svc.host_nvenc
                .attach_backing(host_regions, service_generation);
            svc.card_link.attach(card_regions);
            svc.bridge = Some(bridge);
            crate::nvgpu_card::clear_shared_card_unsupported();
            Ok(ServiceBackingGuard { active: true })
        }
        ServiceState::Idle => Err(String::from("GPU-service state idle during backing attach")),
    }
}

/// Updates the GPU-service VM's live BAR1 mapping after guest PCI BAR enumeration/relocation.
pub fn update_service_bar1(gpu_bar1: Option<(Range<u64>, u64)>) {
    let run_on_bsp = !is_service_dedicated_ap();
    {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard {
            let grantable = grantable_service_bar1(gpu_bar1.clone(), svc.console_geom);
            svc.raw_bar1 = gpu_bar1.clone();
            if let Some(bridge) = svc.bridge.as_mut() {
                bridge.set_gpu_bar1(grantable);
            }
            if !run_on_bsp {
                svc.pending_bar1_changed = Some(gpu_bar1);
                drop(guard);
                crate::smp::wake_bsp();
                return;
            }
        }
    }
    if run_on_bsp {
        crate::fb::on_service_bar1_changed(gpu_bar1);
    } else {
        crate::smp::wake_bsp();
    }
}

/// Called when the GPU-service micro-VM `instance_id` exits (clean shutdown or fault).
/// Ignores stale exit notifications from an earlier instance and suspends BAR1 atomically
/// inside `GPU_SERVICE -> BAR1_CONSOLE` lock order.
pub fn notify_service_vm_exited_for(instance_id: u64, error: Option<String>) {
    let mut detached_vr_game = false;
    {
        let mut guard = lock_state();
        let should_reset = match &mut *guard {
            ServiceState::Active(svc) if svc.instance_id == instance_id => {
                if svc.service_vm_alive
                    && let Some(generation) = svc
                        .bar1_generation
                        .or_else(crate::fb::active_service_bar1_generation)
                {
                    crate::fb::suspend_bar1_for_teardown_generation(generation);
                }
                svc.service_vm_alive = false;
                svc.stopping = true;
                svc.raw_bar1 = None;
                if let Some(err) = error {
                    svc.failed = Some(err);
                }
                if let Some(bridge) = svc.bridge.as_mut() {
                    bridge.release_all_host_slot_spans();
                    bridge.mark_service_dead();
                }
                parking::service_ended(svc);
                let outcome = match svc.bridge.as_ref().map(VenusBridge::renderer_drain) {
                    Some(RendererDrain::Confirmed) => "confirmed",
                    Some(RendererDrain::Rejected) => "rejected",
                    Some(RendererDrain::TimedOut) => "timeout",
                    Some(RendererDrain::Legacy) => "legacy",
                    _ => "interrupted",
                };
                *LAST_RENDERER_DRAIN.lock() = outcome;
                let _ = svc.card_link.service_dead();
                if svc.card_ref_held {
                    svc.card_ref_held = false;
                    svc.refcount = svc.refcount.saturating_sub(1);
                }
                svc.host_nvenc.mark_service_dead();
                svc.nvenc.mark_service_dead();
                svc.telemetry.clear_inflight();
                if svc.vr_bus_attached.take().is_some() {
                    detached_vr_game = true;
                }
                for peer in svc.vr_bus_peers.drain(..) {
                    svc.vr_bus.close_client(peer.grant);
                }
                svc.client_bindings.clear();
                svc.service_tx_buf.clear();
                svc.invalidated_scratch.clear();
                svc.refcount == 0
            }
            _ => false,
        };
        if should_reset {
            reset_drm_scanout_state();
            *guard = ServiceState::Idle;
        }
    }
    crate::nvgpu_card::clear_shared_card_unsupported();
    if detached_vr_game {
        vr_runtime::on_game_detached();
    }
}

/// Read the service and its client count under the same lock. A reservation
/// alone does not mean the worker has completed the HELLO handshake.
pub fn desktop_status() -> crate::gpu_status::GpuStatus {
    use crate::gpu_status::GpuStatus;

    let guard = lock_state_ro();
    if crate::iommu::is_quarantined() {
        return GpuStatus::Quarantined;
    }
    match &*guard {
        ServiceState::Idle if crate::nvgpu::is_ready() => GpuStatus::Native,
        ServiceState::Idle => GpuStatus::Idle,
        ServiceState::Active(svc) => GpuStatus::service(
            svc.service_vm_alive,
            svc.failed.is_some(),
            svc.stopping,
            svc.bridge
                .as_ref()
                .filter(|b| b.is_service_ready())
                .map(|b| b.active_client_count() - b.parked_count()),
        ),
    }
}

/// Returns `true` once the GPU-service VM completed its `OP_HELLO` handshake.
#[inline]
pub fn is_service_ready() -> bool {
    SERVICE_READY_HINT.load(Ordering::Acquire)
}

/// The number of programs that can still get the graphics card. A service that does not run has no place.
pub fn free_client_places() -> usize {
    let guard = lock_state_ro();
    match &*guard {
        ServiceState::Active(svc) if is_service_ready() && !svc.stopping => {
            // The model holds the service, not a place.
            MAX_VENUS_CLIENTS.saturating_sub(svc.refcount - usize::from(svc.card_ref_held))
        }
        _ => 0,
    }
}

/// Returns `true` while the GPU-service VM has at least one active Venus or host-VR lease.
#[inline]
pub fn has_active_clients() -> bool {
    SERVICE_ACTIVE_CLIENTS_HINT.load(Ordering::Acquire)
}

/// Lock-free count of currently open Venus graphics clients (including parked renderer workers
/// that still hold VRAM, excluding the LLM compute worker itself).
#[inline]
pub fn active_venus_client_count() -> usize {
    SERVICE_VENUS_CLIENT_COUNT.load(Ordering::Acquire)
}

/// The dedicated GPU VM reads this port on VM exits, including timer wakes
/// from HLT. It can issue a due poll itself while the desktop is drawing.
/// No wake IPI is needed here. This CPU is about to consume the request.
pub fn service_port_ready() -> bool {
    if SERVICE_TX_HINT.load(Ordering::SeqCst) {
        return true;
    }
    if !SERVICE_WAITING_FENCES_HINT.load(Ordering::Acquire) {
        return false;
    }
    let now_ns = crate::cpu::now_nanos();
    let quiet_until = FENCE_POLL_QUIET_UNTIL_NS.load(Ordering::Acquire);
    if quiet_until != 0 && now_ns < quiet_until {
        return false;
    }
    let mut guard = lock_state();
    let ServiceState::Active(svc) = &mut *guard else {
        return false;
    };
    if !svc.service_tx_buf.is_empty()
        || svc.card_link.has_message()
        || svc.host_nvenc.has_service_tx()
        || svc.nvenc.has_service_tx()
        || svc.telemetry.has_tx()
    {
        return true;
    }
    let Some(bridge) = svc.bridge.as_mut() else {
        return false;
    };
    if svc.service_vm_alive
        && !svc.stopping
        && is_service_dedicated_ap()
        && bridge.has_waiting_fences()
    {
        let ready = bridge
            .prepare_service_read(now_ns)
            .unwrap_or_else(|_| bridge.has_service_tx());
        if !ready {
            FENCE_POLL_QUIET_UNTIL_NS.store(now_ns.saturating_add(100_000), Ordering::Release);
        }
        return ready;
    }
    bridge.has_service_tx()
}

/// Returns `true` when framed request bytes are queued for the GPU-service VM (`0xD000_5000`).
#[inline]
pub fn has_service_tx() -> bool {
    SERVICE_TX_HINT.load(Ordering::SeqCst)
}

/// Returns `true` when the GPU-service VM has queued RPC requests or teardown work waiting.
pub fn has_urgent_service_work() -> bool {
    matches!(
        &*lock_state_ro(),
        ServiceState::Active(svc)
            if svc.service_vm_alive
                && (svc.stopping
                    || !svc.service_tx_buf.is_empty()
                    || svc.card_link.pending_message()
                    || svc.host_nvenc.has_service_tx()
                    || svc.nvenc.has_service_tx()
                    || svc.telemetry.has_tx()
                    || svc.bridge.as_ref().is_some_and(VenusBridge::has_service_tx))
    )
}

/// Monotonic counter bumped whenever an app guest enqueues new GPU/NVENC service work.
pub fn service_tx_epoch() -> u64 {
    match &*lock_state_ro() {
        ServiceState::Active(svc) => svc.service_tx_epoch,
        ServiceState::Idle => 0,
    }
}

/// Monotonic counter bumped whenever the GPU-service VM delivers a ready Venus or NVENC reply.
pub fn guest_reply_epoch() -> u64 {
    match &*lock_state_ro() {
        ServiceState::Active(svc) => svc.guest_reply_epoch,
        ServiceState::Idle => 0,
    }
}

/// Returns `true` when the app guest bound to `binding` must not idle-sleep because it has
/// ready Venus completions, queued NVENC reply bytes, or an active hardware NVENC session.
pub fn guest_needs_wakeup(binding: Binding) -> bool {
    let guard = lock_state_ro();
    let ServiceState::Active(svc) = &*guard else {
        return false;
    };
    let Some(&(_, grant)) = svc.client_bindings.iter().find(|&&(b, _)| b == binding) else {
        return false;
    };
    svc.bridge
        .as_ref()
        .is_some_and(|b| b.has_guest_ready_completions(grant))
        || svc.nvenc.has_guest_tx(grant)
        || svc.nvenc.has_active_session(grant)
}

/// Returns `(has_active_session, completed_frames)` for an opt-in NVENC app guest.
pub fn nvenc_budget_state(grant: ClientGrant) -> (bool, u64) {
    let guard = lock_state_ro();
    let ServiceState::Active(svc) = &*guard else {
        return (false, 0);
    };
    (
        svc.nvenc.has_active_session(grant),
        svc.nvenc.completed_frames(grant),
    )
}

#[derive(Clone, Copy, Debug)]
struct DisplayCancel {
    id: Binding,
    generation: u64,
    seq: u64,
    copies: u64,
    renderer_pending: bool,
}

/// The guest cannot nominate another instance or supply a grant.
pub fn arm_cancel_probe(binding: Binding, display: bool) -> bool {
    let mut guard = lock_state();
    let ServiceState::Active(svc) = &mut *guard else {
        return false;
    };
    let Some(&(_, grant)) = svc.client_bindings.iter().find(|&&(b, _)| b == binding) else {
        return false;
    };
    svc.bridge.as_mut().is_some_and(|b| {
        if display {
            b.arm_display_probe(grant)
        } else {
            b.arm_unmap_probe(grant)
        }
    })
}

/// Return a snapshot. Dropping the guest re-enters this lock to close the client.
pub fn pending_cancel_probe(instance: u64) -> Option<(Binding, ClientGrant, CancelHit)> {
    let guard = lock_state_ro();
    let ServiceState::Active(svc) = &*guard else {
        return None;
    };
    let &(id, grant) = svc
        .client_bindings
        .iter()
        .find(|&&(id, _)| id.instance == instance)?;
    Some((id, grant, svc.bridge.as_ref()?.pending_probe(grant)?))
}

pub fn record_probe_cancel((id, grant, hit): (Binding, ClientGrant, CancelHit)) {
    if let ServiceState::Active(svc) = &mut *lock_state() {
        match hit {
            CancelHit::Unmap(rev) => svc.last_unmap_cancel = Some((id, rev)),
            CancelHit::Display {
                seq,
                copies,
                renderer_pending,
            } => {
                svc.last_display_cancel = Some(DisplayCancel {
                    id,
                    generation: grant.client_generation,
                    seq,
                    copies,
                    renderer_pending,
                });
            }
        }
    }
}

/// Returns `true` when the app guest running `instance` has a completed Venus or NVENC reply ready.
pub fn guest_has_ready_reply_for_instance(instance: u64) -> bool {
    let guard = lock_state_ro();
    let ServiceState::Active(svc) = &*guard else {
        return false;
    };
    svc.client_bindings
        .iter()
        .filter(|&&(b, _)| b.instance == instance)
        .any(|&(_, grant)| {
            svc.bridge
                .as_ref()
                .is_some_and(|b| b.has_guest_ready_completions(grant))
                || svc.nvenc.has_guest_tx(grant)
        })
}

/// Stop VMRUN only after host NVENC pins free and the negotiated renderer drain or its deadline.
/// The stopping flag already excludes new leases during this interval.
#[inline]
pub fn is_service_stopping() -> bool {
    if !SERVICE_STOPPING_HINT.load(Ordering::SeqCst) {
        return false;
    }
    let now_ns = crate::cpu::now_nanos();
    let mut guard = lock_state();
    let ServiceState::Active(svc) = &mut *guard else {
        return false;
    };
    if !svc.stopping {
        return false;
    }
    if svc.host_nvenc.has_any_live_state() || !svc.card_link.is_closed() {
        if svc.host_nvenc.has_any_live_state() {
            svc.host_nvenc.advance_teardown();
        }
        if !svc.card_link.is_closed() {
            svc.card_link.leave();
            let _ = svc.card_link.has_message();
        }
        let start = *svc.host_teardown_start_ns.get_or_insert(now_ns);
        return now_ns.saturating_sub(start) >= RENDERER_DRAIN_TIMEOUT_NS;
    }
    if svc.service_vm_alive
        && let Some(bridge) = svc.bridge.as_mut()
    {
        if bridge.renderer_drain() == RendererDrain::Available {
            bridge.begin_renderer_drain(now_ns);
            svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
        }
        return !bridge.waiting_for_renderers(now_ns);
    }
    true
}

/// Returns `true` when the GPU-service VM should receive priority scheduling ticks.
///
/// Any live Venus client (`active_client_count() > 0`) communicates with `virgl_render_server`
/// through lockless shared-memory rings (`active_spans > 0`) without touching `0xD000_5000`, so
/// the GPU-service VM must alternate turns with app guests whenever clients are attached. When
/// idle, its `VMEXIT_HLT` handler yields back immediately.
pub fn service_needs_poll() -> bool {
    match &*lock_state_ro() {
        ServiceState::Active(svc) if svc.service_vm_alive => {
            svc.stopping
                || !svc.service_tx_buf.is_empty()
                || svc.card_link.has_pending_ops()
                || svc.host_nvenc.has_pending_ops()
                || svc.nvenc.has_pending_service_ops()
                || (!svc.stopping && svc.telemetry.has_pending())
                || svc
                    .bridge
                    .as_ref()
                    .is_none_or(VenusBridge::needs_service_poll)
        }
        _ => false,
    }
}

/// Cooperatively enqueues `OP_POLL_FENCES` for live clients with pending GPU fences.
pub fn poll_waiting_fences() {
    let now_ns = crate::cpu::now_nanos();
    let enqueued = if let ServiceState::Active(svc) = &mut *lock_state()
        && svc.service_vm_alive
        && !svc.stopping
        && let Some(bridge) = svc.bridge.as_mut()
    {
        bridge
            .poll_waiting_fences_paced(now_ns, cranos_runtime::venus_bridge::FENCE_POLL_INTERVAL_NS)
            .unwrap_or(0)
            > 0
    } else {
        false
    };
    if enqueued {
        notify_service_tx_ready();
    }
}

fn drain_service_tx_locked(svc: &mut ActiveService, dst: &mut [u8]) -> usize {
    let mut copied = 0usize;
    while copied < dst.len() {
        if svc.service_tx_buf.is_empty() && !svc.venus_tx_mid_frame {
            refill_service_tx_buf(svc);
        }
        if svc.service_tx_buf.is_empty() {
            if let Some(bridge) = svc.bridge.as_mut()
                && bridge.has_service_tx()
            {
                let n = bridge.drain_service_tx_into(&mut dst[copied..]);
                copied += n;
                svc.venus_tx_mid_frame = bridge.has_service_tx();
                if n == 0 {
                    break;
                }
                continue;
            }
            svc.venus_tx_mid_frame = false;
            break;
        }
        let rem = dst.len() - copied;
        let (front, back) = svc.service_tx_buf.as_slices();
        let take1 = front.len().min(rem);
        dst[copied..copied + take1].copy_from_slice(&front[..take1]);
        copied += take1;
        let take2 = back.len().min(rem - take1);
        if take2 > 0 {
            dst[copied..copied + take2].copy_from_slice(&back[..take2]);
            copied += take2;
        }
        svc.service_tx_buf.drain(..take1 + take2);
    }
    copied
}

/// Drains up to `dst.len()` bytes of framed requests destined for the GPU-service VM
/// (`0xD000_5000` RX) directly into `dst` without heap allocation, returning bytes written.
pub fn drain_service_tx_into(dst: &mut [u8]) -> usize {
    if dst.is_empty() {
        return 0;
    }
    let mut guard = lock_state();
    let ServiceState::Active(svc) = &mut *guard else {
        return 0;
    };
    drain_service_tx_locked(svc, dst)
}

/// Drains queued host->service frames into validated guest host-RAM segments `(host_addr, len)`
/// under a single lock acquisition for the direct `HC_GPU_SVC_RECV` hypercall path.
///
/// # Safety
/// Every `(host, len)` entry must point to writable guest RAM owned by the stopped calling vCPU.
pub unsafe fn drain_service_tx_into_raw(segs: &[(usize, usize)]) -> usize {
    if segs.is_empty() || !is_service_ready() || !service_port_ready() {
        return 0;
    }
    let mut guard = lock_state();
    let ServiceState::Active(svc) = &mut *guard else {
        return 0;
    };
    let mut total = 0usize;
    for &(host, len) in segs {
        if len == 0 {
            continue;
        }
        let dst = unsafe { core::slice::from_raw_parts_mut(host as *mut u8, len) };
        let n = drain_service_tx_locked(svc, dst);
        total += n;
        if n < len {
            break;
        }
    }
    if total > 0 {
        SERVICE_HC_WAKE_ARMED.store(false, Ordering::Release);
    }
    total
}

/// Feeds incoming reply bytes from the GPU-service VM (`0xD000_5000` TX) into [`VenusBridge`]
/// and [`NvencBridge`], routing each decoded frame by its disjoint opcode/sequence namespace.
pub fn push_service_rx(bytes: &[u8]) -> Result<(), String> {
    if bytes.is_empty() {
        return Ok(());
    }
    unsafe { push_service_rx_raw(&[(bytes.as_ptr() as usize, bytes.len())]) }
}

/// Feeds one or more validated guest-memory reply segments under a single lock acquisition
/// for both `virtio-console` TX and the direct `HC_GPU_SVC_SEND` hypercall path.
///
/// # Safety
/// Every `(host, len)` entry must point to readable memory valid for the duration of the call.
pub unsafe fn push_service_rx_raw(segs: &[(usize, usize)]) -> Result<(), String> {
    if segs.is_empty() {
        return Ok(());
    }
    let mut guard = lock_state();
    let ServiceState::Active(svc) = &mut *guard else {
        return Ok(());
    };
    let before_ready = svc
        .bridge
        .as_ref()
        .map_or(0, VenusBridge::ready_completion_count);
    let before_nvenc_tx = svc.nvenc.total_guest_tx_bytes();
    let before_host_events = svc.host_nvenc.event_count();
    let mut first_err: Option<String> = None;
    let mut verify_bar1_after_unlock: Option<Option<(Range<u64>, u64)>> = None;
    let mut wake_service_after_rx = false;
    let mut woke_card = false;
    let mut dec = core::mem::take(&mut svc.service_rx_decoder);
    let rx_res = (|| -> Result<(), String> {
        for &(host, len) in segs {
            if len > 0 {
                let bytes = unsafe { core::slice::from_raw_parts(host as *const u8, len) };
                dec.push_bytes(bytes)?;
            }
        }
        while let Some(()) = dec.try_next_frame(|frame| {
            if CardLink::is_card_frame(&frame.header) {
                let had_msg = svc.card_link.pending_message();
                let ActiveService {
                    bridge, card_link, ..
                } = &mut **svc;
                let res = card_link.handle_ref(frame, |op| match op {
                    CardPageOp::Reserve(id, ranges) => match bridge.as_mut() {
                        Some(b) => b.card_spans(id, Some(ranges)),
                        None => Err(String::from("GPU-service bridge missing for card pin")),
                    },
                    CardPageOp::Release(id) => {
                        if let Some(b) = bridge.as_mut() {
                            let _ = b.card_spans(id, None);
                        }
                        Ok(())
                    }
                });
                woke_card = true;
                if let Err(err) = res
                    && first_err.is_none()
                {
                    first_err = Some(err);
                }
                if !had_msg && svc.card_link.has_message() {
                    wake_service_after_rx = true;
                }
                if maybe_begin_renderer_drain(svc) {
                    wake_service_after_rx = true;
                }
                return Ok(());
            }
            if HostNvencPool::is_host_nvenc_frame(&frame.header) {
                let before_tx = svc.host_nvenc.service_tx_count();
                let ActiveService {
                    bridge, host_nvenc, ..
                } = &mut **svc;
                let res = host_nvenc.handle_service_frame_ref(frame, |op| match op {
                    HostPageOp::Reserve {
                        channel,
                        slot_id,
                        slot_generation,
                        host_ranges,
                    } => match bridge.as_mut() {
                        Some(b) => b.reserve_host_slot_spans(
                            channel,
                            slot_id,
                            slot_generation,
                            host_ranges,
                        ),
                        None => Err(String::from("GPU-service bridge missing for host slot pin")),
                    },
                    HostPageOp::Release {
                        channel,
                        slot_id,
                        slot_generation,
                    } => {
                        if let Some(b) = bridge.as_mut() {
                            b.release_host_slot_spans(channel, slot_id, slot_generation);
                        }
                        Ok(())
                    }
                });
                if let Err(err) = res
                    && first_err.is_none()
                {
                    first_err = Some(err);
                }
                if svc.host_nvenc.service_tx_count() > before_tx {
                    wake_service_after_rx = true;
                }
                if maybe_begin_renderer_drain(svc) {
                    wake_service_after_rx = true;
                }
                return Ok(());
            }
            if NvencBridge::is_nvenc_service_frame(frame.header.opcode, frame.header.seq) {
                let bridge_ref = svc.bridge.as_ref();
                if let Err(err) = svc
                    .nvenc
                    .handle_service_frame_ref(frame, |g, rh| live_nvenc_resource(bridge_ref, g, rh))
                    && first_err.is_none()
                {
                    first_err = Some(err);
                }
                return Ok(());
            }
            if frame.header.opcode == Opcode::GpuTelemetry && frame.header.client_generation == 0 {
                if let Err(err) = svc
                    .telemetry
                    .handle_reply_ref(frame, crate::cpu::now_nanos())
                    && first_err.is_none()
                {
                    first_err = Some(err);
                }
                return Ok(());
            }
            let is_hello = frame.header.opcode == Opcode::Hello;
            let is_drain = frame.header.opcode == Opcode::RendererDrain;
            let is_shaders = frame.header.opcode == Opcode::ShadersTake;
            if is_shaders {
                // The service waits for the request for the next part.
                wake_service_after_rx = true;
            }
            if let Some(bridge) = svc.bridge.as_mut() {
                let was_ready = bridge.is_service_ready();
                let had_display_query = is_hello && bridge.has_pending_display_query();
                if is_drain {
                    bridge.waiting_for_renderers(crate::cpu::now_nanos());
                }
                if let Err(err) = bridge.handle_service_frame_ref(frame)
                    && first_err.is_none()
                {
                    first_err = Some(err);
                }
                if is_shaders && let Some(set) = bridge.take_ready_shaders() {
                    READY_SHADERS.lock().push(set);
                }
                if had_display_query
                    && !bridge.has_pending_display_query()
                    && bridge.displays().is_some()
                {
                    DISPLAY_INVENTORY_EPOCH.fetch_add(1, Ordering::Release);
                }
                if is_hello && let Some(hello) = bridge.hello() {
                    svc.nvenc.set_nvenc_available(hello.nvenc_available);
                    svc.host_nvenc.set_nvenc_available(hello.nvenc_available);
                    if !was_ready
                        && bridge.is_service_ready()
                        && !svc.stopping
                        && svc.service_vm_alive
                    {
                        verify_bar1_after_unlock = Some(svc.raw_bar1.clone());
                    }
                }
            }
            drain_venus_invalidations(svc);
            Ok(())
        })? {}
        Ok(())
    })();
    svc.service_rx_decoder = dec;
    rx_res?;
    let after_ready = svc
        .bridge
        .as_ref()
        .map_or(0, VenusBridge::ready_completion_count);
    let after_nvenc_tx = svc.nvenc.total_guest_tx_bytes();
    let woke_host_vr = woke_card
        || svc.host_nvenc.event_count() > before_host_events
        || (!svc.vr_bus_peers.is_empty() && after_nvenc_tx > before_nvenc_tx);
    let woke_guest = after_ready > before_ready || after_nvenc_tx > before_nvenc_tx;
    if woke_guest {
        svc.guest_reply_epoch = svc.guest_reply_epoch.wrapping_add(1);
    }
    let run_on_bsp = !is_service_dedicated_ap();
    if let Some(raw_bar1) = verify_bar1_after_unlock {
        if run_on_bsp {
            drop(guard);
            crate::fb::try_verify_service_bar1_console(raw_bar1);
        } else {
            if let ServiceState::Active(svc) = &mut *guard {
                svc.pending_bar1_verify = Some(raw_bar1);
            }
            drop(guard);
            crate::smp::wake_bsp();
        }
    } else {
        drop(guard);
    }
    FENCE_POLL_QUIET_UNTIL_NS.store(0, Ordering::Release);
    if wake_service_after_rx {
        notify_service_tx_ready();
    }
    if woke_host_vr && is_service_dedicated_ap() {
        crate::smp::wake_bsp();
    }
    if woke_guest {
        notify_smp_clients_with_ready_work();
    }
    if let Some(err) = first_err {
        Err(err)
    } else {
        Ok(())
    }
}

/// Returns `true` when reply bytes are queued for opt-in VR guest `grant`'s `0xD000_5000` RX ring.
#[inline]
pub fn has_guest_nvenc_tx(grant: ClientGrant) -> bool {
    if !GUEST_HINTS_OVERFLOW.load(Ordering::Acquire) {
        return guest_slot_ready(&GUEST_NVENC_READY_GENS, grant);
    }
    matches!(
        &*lock_state_ro(),
        ServiceState::Active(svc) if svc.nvenc.has_guest_tx(grant)
    )
}

/// Drains up to `dst.len()` bytes of `"CNVG"` reply bytes directly into opt-in VR guest `grant`
/// without heap allocation, returning bytes written.
pub fn drain_guest_nvenc_tx_into(grant: ClientGrant, dst: &mut [u8]) -> usize {
    if dst.is_empty() {
        return 0;
    }
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.nvenc.drain_guest_tx_into(grant, dst),
        ServiceState::Idle => 0,
    }
}

/// Feeds incoming `"CNVG"` request bytes from opt-in VR guest `grant`'s `0xD000_5000` TX queue.
pub fn push_guest_nvenc_rx(grant: ClientGrant, bytes: &[u8]) -> Result<(), String> {
    if bytes.is_empty() {
        return Ok(());
    }
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.nvenc.service_tx_count();
                let bridge_ref = svc.bridge.as_ref();
                let res = svc
                    .nvenc
                    .push_guest_rx(grant, bytes, |g, rh| live_nvenc_resource(bridge_ref, g, rh));
                if svc.nvenc.service_tx_count() > before {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    crate::power::note_guest_activity(true);
                    wake = true;
                }
                res
            }
            ServiceState::Idle => Err(String::from("GPU-service micro-VM not active")),
        }
    };
    if wake {
        FENCE_POLL_QUIET_UNTIL_NS.store(0, Ordering::Release);
        notify_service_tx_ready();
    }
    res
}

/// Returns `true` when at least one opt-in VR app guest is attached to `0xD000_6000`.
#[inline]
pub fn has_vr_bus_clients() -> bool {
    VR_BUS_CLIENT_COUNT.load(Ordering::Acquire) > 0
}

/// Returns `true` when `"CVRB"` host->guest bytes are queued for opt-in VR guest `grant`.
#[inline]
pub fn has_guest_vr_bus_tx(grant: ClientGrant) -> bool {
    if !GUEST_HINTS_OVERFLOW.load(Ordering::Acquire) {
        return guest_slot_ready(&GUEST_VR_BUS_READY_GENS, grant);
    }
    matches!(
        &*lock_state_ro(),
        ServiceState::Active(svc) if svc.vr_bus.has_guest_tx(grant)
    )
}

/// Drains up to `dst.len()` bytes of `"CVRB"` host->guest bytes directly into `grant` without
/// heap allocation, returning bytes written.
pub fn drain_guest_vr_bus_tx_into(grant: ClientGrant, dst: &mut [u8]) -> usize {
    if dst.is_empty() {
        return 0;
    }
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.vr_bus.drain_guest_tx_into(grant, dst),
        ServiceState::Idle => 0,
    }
}

/// Feeds incoming `"CVRB"` bytes from opt-in VR guest `grant`'s `0xD000_6000` TX queue.
/// Any malformed or overflowing frame immediately revokes `CNVG` op 7 authorization for `grant`.
pub fn push_guest_vr_bus_rx(grant: ClientGrant, bytes: &[u8]) -> Result<(), String> {
    if bytes.is_empty() {
        return Ok(());
    }
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => match svc.vr_bus.push_guest_rx(grant, bytes) {
                Ok(()) => Ok(()),
                Err(err) => {
                    let _ = svc.nvenc.set_vr_bus_enabled(grant, false);
                    Err(format_display_err("", &err))
                }
            },
            ServiceState::Idle => Err(String::from("GPU-service micro-VM not active")),
        }
    };
    if has_any_smp_client_apic() {
        crate::smp::wake_bsp();
    }
    res
}

enum HostVrAction {
    GameAttach(BusGameAttach, Option<Binding>),
    GameDetach,
    EyeConfig(cranvr_proto::wire::Codec, Vec<u8>),
    EyeFrame(SubmittedEyeFrame),
    RequestEyeIdr,
    GameAudio(Vec<u8>),
    Haptic(cranvr_proto::message::Haptics),
    GameScreen(Option<cranvr_proto::message::GameScreen>),
    MicWanted(bool),
    TrackingWish(cranvr_proto::tracking::Features),
}

fn bus_codec_to_proto(codec: BusCodec) -> cranvr_proto::wire::Codec {
    match codec {
        BusCodec::Hevc => cranvr_proto::wire::Codec::Hevc,
        BusCodec::H264 => cranvr_proto::wire::Codec::H264,
    }
}

fn pose_from_bus(arr: [f32; 7]) -> cranvr_proto::wire::Pose {
    cranvr_proto::wire::Pose {
        orientation: [arr[0], arr[1], arr[2], arr[3]],
        position: [arr[4], arr[5], arr[6]],
    }
}

static DRM_SCANOUT_SG_SCRATCH: SpinMutex<ScatterGatherIndex> =
    SpinMutex::new(ScatterGatherIndex::new());

struct VrBusPumpScratch {
    tracking: Vec<u8>,
    input_hold: Vec<u8>,
    views: Vec<u8>,
    recenter: Vec<u8>,
    actions: Vec<HostVrAction>,
}

impl VrBusPumpScratch {
    const fn new() -> Self {
        Self {
            tracking: Vec::new(),
            input_hold: Vec::new(),
            views: Vec::new(),
            recenter: Vec::new(),
            actions: Vec::new(),
        }
    }

    fn take(&mut self) -> Self {
        core::mem::replace(self, Self::new())
    }

    fn put(&mut self, mut returned: Self) {
        const MAX_BUF_CAP: usize = 4096;
        const MAX_ACTIONS_CAP: usize = 32;
        returned.tracking.clear();
        returned.input_hold.clear();
        returned.views.clear();
        returned.recenter.clear();
        returned.actions.clear();
        if returned.tracking.capacity() > MAX_BUF_CAP {
            returned.tracking.shrink_to(MAX_BUF_CAP);
        }
        if returned.input_hold.capacity() > MAX_BUF_CAP {
            returned.input_hold.shrink_to(MAX_BUF_CAP);
        }
        if returned.views.capacity() > MAX_BUF_CAP {
            returned.views.shrink_to(MAX_BUF_CAP);
        }
        if returned.recenter.capacity() > MAX_BUF_CAP {
            returned.recenter.shrink_to(MAX_BUF_CAP);
        }
        if returned.actions.capacity() > MAX_ACTIONS_CAP {
            returned.actions.shrink_to(MAX_ACTIONS_CAP);
        }
        if self.actions.capacity() <= returned.actions.capacity() {
            *self = returned;
        }
    }
}

static VR_BUS_PUMP_SCRATCH: SpinMutex<VrBusPumpScratch> = SpinMutex::new(VrBusPumpScratch::new());

/// Pumps the opt-in `0xD000_6000` `"CVRB"` VR session bus and drains zero-detour `CNVG` op 7
/// RTX 2070 stereo eye frames directly into `vr_runtime`.
///
/// Lock order: never holds `VR_RUNTIME` and `GPU_SERVICE` at the same time. Fast-exits in one
/// atomic load when no VR-bus guest is active.
pub fn pump_vr_bus(now_ns: u64) {
    if VR_BUS_CLIENT_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let snap = vr_runtime::snapshot_for_bus();
    let mut scratch = VR_BUS_PUMP_SCRATCH.lock().take();
    let mut tracking_state: Option<bool> = None;
    let mut input_hold_state: Option<bool> = None;
    let mut views_state: Option<bool> = None;
    let mut recenter_state: Option<bool> = None;

    macro_rules! cached_encode {
        ($state:expr, $buf:expr, $val:expr) => {{
            if $state.is_none() {
                $buf.clear();
                $state = Some(cranvr_proto::wire::encode($val, &mut $buf).is_ok());
            }
            if $state == Some(true) {
                Some($buf.as_slice())
            } else {
                None
            }
        }};
    }

    scratch.actions.clear();
    let mut woke_guest = false;

    {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard {
            let had_tx_before = svc.vr_bus.has_any_guest_tx();
            let mut pushed_any_tx = false;

            // If the headset disconnected, revoke the active grant and GameRuns immediately even
            // if the guest never sends GameDetach; keep the VrBus peer intact so a subsequent
            // GameDetach from the guest still completes cleanly.
            if !snap.connected
                && let Some(active) = svc.vr_bus_attached.take()
            {
                let _ = svc.nvenc.set_vr_bus_enabled(active, false);
                for peer in &mut svc.vr_bus_peers {
                    if peer.grant == active {
                        peer.attached_codec = None;
                        peer.attached_eye_size = None;
                    }
                    peer.last_session_epoch = 0;
                }
                scratch.actions.push(HostVrAction::GameDetach);
            }

            for peer_idx in 0..svc.vr_bus_peers.len() {
                let grant = svc.vr_bus_peers[peer_idx].grant;
                while let Some(ev) = svc.vr_bus.pop_event(grant) {
                    match ev {
                        BusGuestEvent::Hello => {
                            let busy_other =
                                svc.vr_bus_attached.is_some_and(|active| active != grant);
                            let peer = &mut svc.vr_bus_peers[peer_idx];
                            peer.hello_seen = true;
                            peer.last_session_epoch = snap.session_epoch;
                            peer.last_tracking_epoch = 0;
                            peer.last_input_hold_epoch = 0;
                            peer.last_views_epoch = 0;
                            peer.last_recenter_epoch = 0;
                            peer.last_floor_epoch = 0;
                            let hello_state = if busy_other {
                                cranos_runtime::vr_bus::SessionState {
                                    connected: false,
                                    ..snap.session_state
                                }
                            } else {
                                snap.session_state
                            };
                            if svc
                                .vr_bus
                                .send(grant, BusMessage::SessionState(hello_state))
                                .is_ok()
                            {
                                pushed_any_tx = true;
                            }
                            if snap.connected {
                                if let Some((ep, ref v)) = snap.views
                                    && let Some(b) = cached_encode!(views_state, scratch.views, v)
                                    && svc.vr_bus.send(grant, BusMessage::Views(b)).is_ok()
                                {
                                    peer.last_views_epoch = ep;
                                    pushed_any_tx = true;
                                }
                                if let Some((ep, y)) = snap.floor
                                    && svc.vr_bus.send(grant, BusMessage::Floor(y)).is_ok()
                                {
                                    peer.last_floor_epoch = ep;
                                    pushed_any_tx = true;
                                }
                                if let Some((ep, ref r)) = snap.recenter
                                    && let Some(b) =
                                        cached_encode!(recenter_state, scratch.recenter, r)
                                    && svc.vr_bus.send(grant, BusMessage::Recenter(b)).is_ok()
                                {
                                    peer.last_recenter_epoch = ep;
                                    pushed_any_tx = true;
                                }
                            }
                        }
                        BusGuestEvent::GameAttach(attach) => {
                            let busy_other =
                                svc.vr_bus_attached.is_some_and(|active| active != grant);
                            if snap.connected && !busy_other {
                                if svc.nvenc.set_vr_bus_enabled(grant, true).is_ok() {
                                    svc.vr_bus_attached = Some(grant);
                                    let peer = &mut svc.vr_bus_peers[peer_idx];
                                    peer.attached_codec = Some(attach.codec);
                                    peer.attached_eye_size = Some([attach.eye_w, attach.eye_h]);
                                    peer.annex_b_params = ParameterSets::default();
                                    peer.last_session_epoch = snap.session_epoch;
                                    peer.last_tracking_epoch = 0;
                                    peer.last_input_hold_epoch = 0;
                                    // Explicit SessionState echo after enabling op 7 eliminates
                                    // the cross-device race between hvc2 GameAttach and hvc1 op 7.
                                    let _ = svc
                                        .vr_bus
                                        .send(grant, BusMessage::SessionState(snap.session_state));
                                    let _ = svc.vr_bus.send(grant, BusMessage::RequestIdr);
                                    pushed_any_tx = true;
                                    let owner = svc
                                        .client_bindings
                                        .iter()
                                        .find(|(_, g)| *g == grant)
                                        .map(|(b, _)| *b);
                                    scratch
                                        .actions
                                        .push(HostVrAction::GameAttach(attach, owner));
                                } else {
                                    let _ = svc.vr_bus.send(
                                        grant,
                                        BusMessage::SessionState(
                                            cranos_runtime::vr_bus::SessionState {
                                                connected: false,
                                                ..snap.session_state
                                            },
                                        ),
                                    );
                                    pushed_any_tx = true;
                                }
                            } else {
                                let _ = svc.nvenc.set_vr_bus_enabled(grant, false);
                                let _ = svc.vr_bus.send(
                                    grant,
                                    BusMessage::SessionState(
                                        cranos_runtime::vr_bus::SessionState {
                                            connected: false,
                                            ..snap.session_state
                                        },
                                    ),
                                );
                                pushed_any_tx = true;
                            }
                        }
                        BusGuestEvent::GameDetach => {
                            let _ = svc.nvenc.set_vr_bus_enabled(grant, false);
                            svc.vr_bus_peers[peer_idx].attached_codec = None;
                            svc.vr_bus_peers[peer_idx].attached_eye_size = None;
                            if svc.vr_bus_attached == Some(grant) {
                                svc.vr_bus_attached = None;
                                // Wake any waiting peers with the live SessionState on release.
                                for other in &mut svc.vr_bus_peers {
                                    if other.grant != grant {
                                        other.last_session_epoch = 0;
                                    }
                                }
                                scratch.actions.push(HostVrAction::GameDetach);
                            }
                        }
                        BusGuestEvent::DecoderConfig(cfg) => {
                            if svc.vr_bus_attached == Some(grant) {
                                let codec = bus_codec_to_proto(
                                    svc.vr_bus_peers[peer_idx]
                                        .attached_codec
                                        .unwrap_or(BusCodec::Hevc),
                                );
                                scratch.actions.push(HostVrAction::EyeConfig(codec, cfg));
                            }
                        }
                        BusGuestEvent::GameAudio {
                            format,
                            sequence: _,
                            data,
                        } => {
                            if svc.vr_bus_attached == Some(grant) && format == BusAudioFormat::Pcm16
                            {
                                scratch.actions.push(HostVrAction::GameAudio(data));
                            }
                        }
                        BusGuestEvent::Haptic {
                            hand,
                            duration_s,
                            freq,
                            amplitude,
                        } => {
                            if svc.vr_bus_attached == Some(grant) {
                                scratch.actions.push(HostVrAction::Haptic(
                                    cranvr_proto::message::Haptics {
                                        hand,
                                        duration_ns: (duration_s.max(0.0) * 1_000_000_000.0) as u64,
                                        frequency: freq,
                                        amplitude,
                                    },
                                ));
                            }
                        }
                        BusGuestEvent::GameScreen(bytes) => {
                            if svc.vr_bus_attached == Some(grant) {
                                let screen = if bytes.is_empty() {
                                    None
                                } else {
                                    cranvr_proto::wire::decode::<cranvr_proto::message::GameScreen>(
                                        &bytes,
                                    )
                                    .ok()
                                };
                                scratch.actions.push(HostVrAction::GameScreen(screen));
                            }
                        }
                        BusGuestEvent::MicWanted(wanted) => {
                            if svc.vr_bus_attached == Some(grant) {
                                scratch.actions.push(HostVrAction::MicWanted(wanted));
                            }
                        }
                        BusGuestEvent::TrackingWish(bits) => {
                            if svc.vr_bus_attached == Some(grant) {
                                scratch.actions.push(HostVrAction::TrackingWish(
                                    cranvr_proto::tracking::Features(bits as u8).known(),
                                ));
                            }
                        }
                    }
                }
            }

            // Pass 2: sync host session changes, focus-gated tracking/inputs, and eye-frame drain
            // across all peers so a GameDetach in pass 1 wakes waiting peers on the same poll.
            for peer_idx in 0..svc.vr_bus_peers.len() {
                let grant = svc.vr_bus_peers[peer_idx].grant;
                let busy_other = svc.vr_bus_attached.is_some_and(|active| active != grant);
                let peer = &mut svc.vr_bus_peers[peer_idx];
                if peer.hello_seen {
                    if peer.last_session_epoch != snap.session_epoch {
                        peer.last_session_epoch = snap.session_epoch;
                        let peer_state = if busy_other {
                            cranos_runtime::vr_bus::SessionState {
                                connected: false,
                                ..snap.session_state
                            }
                        } else {
                            snap.session_state
                        };
                        if svc
                            .vr_bus
                            .send(grant, BusMessage::SessionState(peer_state))
                            .is_ok()
                        {
                            pushed_any_tx = true;
                        }
                        if snap.connected {
                            if let Some((ep, ref v)) = snap.views
                                && let Some(b) = cached_encode!(views_state, scratch.views, v)
                                && svc.vr_bus.send(grant, BusMessage::Views(b)).is_ok()
                            {
                                peer.last_views_epoch = ep;
                                pushed_any_tx = true;
                            }
                            if let Some((ep, y)) = snap.floor
                                && svc.vr_bus.send(grant, BusMessage::Floor(y)).is_ok()
                            {
                                peer.last_floor_epoch = ep;
                                pushed_any_tx = true;
                            }
                        }
                    }
                    if snap.connected {
                        if let Some((ep, ref v)) = snap.views
                            && ep != peer.last_views_epoch
                            && let Some(b) = cached_encode!(views_state, scratch.views, v)
                            && svc.vr_bus.send(grant, BusMessage::Views(b)).is_ok()
                        {
                            peer.last_views_epoch = ep;
                            pushed_any_tx = true;
                        }
                        if let Some((ep, ref r)) = snap.recenter
                            && ep != peer.last_recenter_epoch
                            && let Some(b) = cached_encode!(recenter_state, scratch.recenter, r)
                            && svc.vr_bus.send(grant, BusMessage::Recenter(b)).is_ok()
                        {
                            peer.last_recenter_epoch = ep;
                            pushed_any_tx = true;
                        }
                        if let Some((ep, y)) = snap.floor
                            && ep != peer.last_floor_epoch
                            && svc.vr_bus.send(grant, BusMessage::Floor(y)).is_ok()
                        {
                            peer.last_floor_epoch = ep;
                            pushed_any_tx = true;
                        }
                        if svc.vr_bus_attached == Some(grant) {
                            if snap.session_state.focus {
                                if let Some((ep, ref t)) = snap.tracking
                                    && ep != peer.last_tracking_epoch
                                    && let Some(b) =
                                        cached_encode!(tracking_state, scratch.tracking, t)
                                    && svc.vr_bus.send(grant, BusMessage::Tracking(b)).is_ok()
                                {
                                    peer.last_tracking_epoch = ep;
                                    pushed_any_tx = true;
                                }
                                if let Some((ep, ref ih)) = snap.input_hold
                                    && ep != peer.last_input_hold_epoch
                                    && let Some(b) =
                                        cached_encode!(input_hold_state, scratch.input_hold, ih)
                                    && svc.vr_bus.send(grant, BusMessage::InputHold(b)).is_ok()
                                {
                                    peer.last_input_hold_epoch = ep;
                                    pushed_any_tx = true;
                                }
                            }
                            if snap.request_idr
                                && svc.vr_bus.send(grant, BusMessage::RequestIdr).is_ok()
                            {
                                pushed_any_tx = true;
                            }
                            for mic in &snap.mic_chunks {
                                if svc.vr_bus.send(grant, BusMessage::MicAudio(mic)).is_ok() {
                                    pushed_any_tx = true;
                                }
                            }
                        }
                    }
                }

                // Drain completed zero-detour RTX 2070 stereo eye frames directly into host RAM.
                while let Some(frame) = svc.nvenc.pop_vr_eye_frame(grant) {
                    if svc.vr_bus_attached != Some(grant) || !snap.connected {
                        continue;
                    }
                    let peer = &mut svc.vr_bus_peers[peer_idx];
                    let codec = bus_codec_to_proto(peer.attached_codec.unwrap_or(BusCodec::Hevc));
                    let info = inspect_annex_b(
                        codec,
                        &frame.bitstream,
                        &mut peer.annex_b_params,
                        &mut peer.annex_b_scratch,
                    );
                    let is_key = gpu_bridge_is_vr_keyframe(info.keyframe, frame.picture_type);
                    if (info.params_changed || is_key) && !peer.annex_b_params.is_empty() {
                        scratch.actions.push(HostVrAction::EyeConfig(
                            codec,
                            peer.annex_b_params.as_bytes().to_vec(),
                        ));
                    }
                    let eye_poses = match frame.eye_poses {
                        Some([l, r]) => [pose_from_bus(l), pose_from_bus(r)],
                        None => [cranvr_proto::wire::Pose::IDENTITY; 2],
                    };
                    let Some((w, h)) = gpu_bridge_resolve_vr_eye_dims(
                        frame.width,
                        frame.height,
                        peer.attached_eye_size,
                    ) else {
                        scratch.actions.push(HostVrAction::RequestEyeIdr);
                        continue;
                    };
                    let meta = cranvr_proto::media::FrameMeta {
                        stream: 0,
                        frame: frame.frame_index as u32,
                        slice: 0,
                        key: is_key,
                        tracking_sample: frame.pose_seq,
                        // Game-paced frames are not scheduled by DisplayLock; setting target_display
                        // to an older headset display timestamp makes the compositor flag them late.
                        target_display: 0,
                        sent: now_ns,
                        eye_poses,
                        slices: alloc::vec![cranvr_proto::wire::Rect { x: 0, y: 0, w, h }],
                    };
                    scratch
                        .actions
                        .push(HostVrAction::EyeFrame(SubmittedEyeFrame {
                            meta,
                            bitstream: frame.bitstream,
                        }));
                }
            }
            if svc.vr_bus.has_any_guest_tx() && (!had_tx_before || pushed_any_tx) {
                woke_guest = true;
            }
        }
    }

    if woke_guest {
        notify_smp_clients_with_ready_work();
    }

    for action in scratch.actions.drain(..) {
        match action {
            HostVrAction::GameAttach(attach, owner) => {
                vr_runtime::on_game_attached(
                    attach.name,
                    attach.eye_w,
                    attach.eye_h,
                    attach.fps,
                    bus_codec_to_proto(attach.codec),
                    owner,
                );
            }
            HostVrAction::GameDetach => vr_runtime::on_game_detached(),
            HostVrAction::EyeConfig(codec, cfg) => {
                vr_runtime::submit_eye_config_if_changed(codec, cfg);
            }
            HostVrAction::EyeFrame(eye) => vr_runtime::submit_eye_frame(eye.meta, eye.bitstream),
            HostVrAction::RequestEyeIdr => vr_runtime::request_eye_keyframe(),
            HostVrAction::GameAudio(pcm) => vr_runtime::submit_game_audio_pcm(pcm, now_ns),
            HostVrAction::Haptic(h) => vr_runtime::submit_haptics(h),
            HostVrAction::GameScreen(s) => vr_runtime::set_game_screen(s),
            HostVrAction::MicWanted(w) => vr_runtime::set_mic_wanted(w),
            HostVrAction::TrackingWish(f) => vr_runtime::set_tracking_wish(f),
        }
    }
    VR_BUS_PUMP_SCRATCH.lock().put(scratch);
}

static LAST_VENUS_ACTIVITY_NS: AtomicU64 = AtomicU64::new(0);

/// Nanosecond timestamp of the most recent Venus guest frame or Vulkan command submission.
/// Background LLM GPU re-upload yields while programs actively draw ("windows go first").
pub fn last_venus_present_ns() -> u64 {
    LAST_VENUS_ACTIVITY_NS.load(Ordering::Relaxed)
}

#[inline]
fn record_venus_activity() {
    LAST_VENUS_ACTIVITY_NS.store(crate::cpu::now_nanos(), Ordering::Relaxed);
}

/// Copy an already fenced transfer buffer into private host memory. No
/// guest pointer escapes this VM exit. The bridge lock pins the service
/// arena and excludes revocation through the last read.
pub fn copy_frame(
    grant: ClientGrant,
    address: u64,
    output: &mut [u8],
    translate: impl FnMut(u64) -> Option<(u64, u64)>,
) -> bool {
    let guard = lock_state_ro();
    let ServiceState::Active(svc) = &*guard else {
        return false;
    };
    if !svc.service_vm_alive || svc.stopping {
        return false;
    }
    let Some(ranges) = svc
        .bridge
        .as_ref()
        .and_then(|b| b.mapped_ram(grant, address, output.len(), translate))
    else {
        return false;
    };
    let mut remaining = output;
    for range in ranges {
        let len = (range.end - range.start) as usize;
        let (part, rest) = remaining.split_at_mut(len);
        // Only live, identity-mapped service RAM passed mapped_ram. The
        // private destination cannot alias the guest arena.
        unsafe { core::ptr::copy_nonoverlapping(range.start as *const u8, part.as_mut_ptr(), len) };
        remaining = rest;
    }
    let ok = remaining.is_empty();
    if ok {
        record_venus_activity();
    }
    ok
}

/// Submits one VirtIO-GPU `controlq` request from an isolated Venus app guest.
pub fn submit_guest_cmd(
    grant: ClientGrant,
    token: u16,
    req_bytes: &[u8],
    resp_cap: usize,
) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let (res, grew) = {
                    let bridge = svc
                        .bridge
                        .as_mut()
                        .ok_or_else(|| String::from("GPU-service bridge not initialized"))?;
                    let before = bridge.service_tx_len();
                    let res = bridge.submit_guest_cmd(grant, token, req_bytes, resp_cap);
                    (res, bridge.service_tx_len() > before)
                };
                if grew {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    record_venus_activity();
                    crate::power::note_guest_activity(true);
                    wake = true;
                }
                drain_venus_invalidations(svc);
                res
            }
            ServiceState::Idle => Err(String::from("GPU-service micro-VM not active")),
        }
    };
    if wake {
        FENCE_POLL_QUIET_UNTIL_NS.store(0, Ordering::Release);
        notify_service_tx_ready();
    }
    res
}

/// Takes the most recent bridge-level service error detail for kernel diagnostics.
pub fn take_last_error() -> Option<String> {
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.bridge.as_mut()?.take_last_error(),
        ServiceState::Idle => None,
    }
}

/// Pops the next completed VirtIO-GPU response or forced NPT unmap action for `grant`.
#[expect(dead_code)]
pub fn pop_guest_completion(grant: ClientGrant) -> Option<GuestCompletion> {
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.bridge.as_mut()?.pop_guest_completion(grant),
        ServiceState::Idle => None,
    }
}

/// Pops the next completed VirtIO-GPU response into caller buffer `dst` without allocating.
pub fn pop_guest_completion_into(
    grant: ClientGrant,
    dst: &mut [u8],
) -> Option<(u16, usize, Option<GuestNptAction>)> {
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.bridge.as_mut()?.pop_guest_completion_into(grant, dst),
        ServiceState::Idle => None,
    }
}

/// Pops the next completed VirtIO-GPU response into caller-owned `reply_dst` (reusing its
/// buffer capacity for zero steady-state allocations), returning `(token, npt_action)`.
pub fn pop_guest_completion_into_vec(
    grant: ClientGrant,
    reply_dst: &mut Vec<u8>,
) -> Option<(u16, Option<GuestNptAction>)> {
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc
            .bridge
            .as_mut()?
            .pop_guest_completion_vec(grant, reply_dst),
        ServiceState::Idle => None,
    }
}

/// Confirms guest NPT unmap + TLB flush so the supervisor can release its pinned blob.
pub fn confirm_guest_npt_unmapped(rev_id: RevocationId) {
    let mut wake = false;
    if let ServiceState::Active(svc) = &mut *lock_state()
        && let Some(bridge) = svc.bridge.as_mut()
    {
        let before = bridge.service_tx_len();
        let _ = bridge.confirm_guest_npt_unmapped(rev_id);
        wake = bridge.service_tx_len() > before;
    }
    if wake {
        notify_service_tx_ready();
    }
}

/// Permanently quarantines host physical pages if guest NPT unmap failed.
pub fn quarantine_guest_npt_unmap(rev_id: RevocationId) {
    if let ServiceState::Active(svc) = &mut *lock_state()
        && let Some(bridge) = svc.bridge.as_mut()
    {
        bridge.quarantine_guest_npt_unmap(rev_id);
    }
}

/// Returns an owned snapshot of the GPU service's physical DRM display connectors, if active.
///
/// Callers cache this snapshot on explicit refresh/open rather than invoking it during UI repaints.
pub fn display_outputs_snapshot() -> Option<cranos_runtime::gpu_protocol::displays::DisplayInventory>
{
    let guard = lock_state_ro();
    match &*guard {
        ServiceState::Active(svc) => svc
            .bridge
            .as_ref()
            .and_then(|bridge| bridge.displays().cloned()),
        ServiceState::Idle => None,
    }
}

static DISPLAY_INVENTORY_EPOCH: AtomicU64 = AtomicU64::new(0);
static DRM_SCANOUT_ACTIVE: AtomicBool = AtomicBool::new(false);
static LAST_DRM_BLIT_NS: AtomicU64 = AtomicU64::new(0);
static LAST_DRM_CONTENT_SEQ: AtomicU64 = AtomicU64::new(u64::MAX);
static LAST_DRM_CURSOR_SEQ: AtomicU64 = AtomicU64::new(u64::MAX);

/// Monotonic counter incremented whenever the GPU service publishes fresh display inventory.
pub fn display_inventory_epoch() -> u64 {
    DISPLAY_INVENTORY_EPOCH.load(Ordering::Acquire)
}

/// Enqueues a non-blocking live display inventory refresh (`HELLO` with `DISPLAY_QUERY`) on
/// the active GPU service so hotplugged monitors and unprobed connectors populate fresh modes.
pub fn request_display_refresh() -> bool {
    let mut wake = false;
    {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard
            && svc.service_vm_alive
            && !svc.stopping
            && let Some(bridge) = svc.bridge.as_mut()
            && bridge.is_service_ready()
        {
            let before = bridge.service_tx_len();
            if matches!(bridge.request_display_refresh(), Ok(true))
                && bridge.service_tx_len() > before
            {
                svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                wake = true;
            }
        }
    }
    if wake {
        notify_service_tx_ready();
    }
    wake
}

fn reset_drm_scanout_state() {
    DRM_SCANOUT_ACTIVE.store(false, Ordering::Release);
    LAST_DRM_BLIT_NS.store(0, Ordering::Release);
    LAST_DRM_CONTENT_SEQ.store(u64::MAX, Ordering::Release);
    LAST_DRM_CURSOR_SEQ.store(u64::MAX, Ordering::Release);
}

fn write_scatter_gather_pixel_indexed(sg: &ScatterGatherIndex, byte_offset: usize, px: u32) {
    if let Some(phys) = sg.resolve_span(byte_offset, 4) {
        let dst = phys as *mut u8;
        // SAFETY: `sg` ranges were validated by `validate_host_slot_pfn_runs` as WB
        // GPU-service RAM and `HOST_SLOT_ACTIVE_WRITERS` pins VM RAM across the write.
        unsafe {
            core::ptr::copy_nonoverlapping(px.to_le_bytes().as_ptr(), dst, 4);
        }
    }
}

/// Enqueues a non-blocking DRM/KMS mode change on the active GPU service (`OP_DISPLAY_SET_MODE`).
pub fn request_display_mode(
    name: &str,
    enabled: bool,
    width: u32,
    height: u32,
    millihz: u32,
    layout: cranos_runtime::system_config::DisplayLayout,
) -> Result<(), String> {
    let (conn_type, conn_index) =
        cranos_runtime::gpu_protocol::displays::parse_connector_name(name).ok_or_else(|| {
            let mut err = String::with_capacity(36 + name.len());
            write_invalid_connector_err_into(&mut err, name);
            err
        })?;
    let (gw, gh) = crate::fb::screen_dims();
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                if !svc.service_vm_alive || svc.stopping {
                    Err(String::from("GPU service is stopping"))
                } else if let Some(bridge) = svc.bridge.as_mut() {
                    if !bridge.is_service_ready() {
                        Err(String::from("GPU service is still initializing"))
                    } else {
                        let before = bridge.service_tx_len();
                        if enabled
                            && gw > 0
                            && gh > 0
                            && bridge.display_scanout_ready().is_none()
                            && !bridge.display_scanout_setup_inflight()
                        {
                            let _ = bridge.request_display_scanout_setup(gw, gh, gw * 4);
                        }
                        let r = bridge.request_display_set_mode(
                            conn_type,
                            conn_index,
                            width,
                            height,
                            millihz,
                            enabled,
                            layout.wire_bits(),
                        );
                        if bridge.service_tx_len() > before {
                            svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                            wake = true;
                        }
                        r.map(|_| ())
                    }
                } else {
                    Err(String::from("GPU bridge unavailable"))
                }
            }
            ServiceState::Idle => Err(String::from(
                "GPU service is idle — click Refresh Displays to start it first",
            )),
        }
    };
    if wake {
        notify_service_tx_ready();
    }
    res
}

/// Drains the completed `OP_DISPLAY_SET_MODE` reply from the GPU service, if ready.
pub fn take_display_mode_result()
-> Option<Result<Option<cranos_runtime::gpu_protocol::displays::DisplayInventory>, String>> {
    let res = match &mut *lock_state() {
        ServiceState::Active(svc) => svc.bridge.as_mut()?.take_display_modeset_result(),
        ServiceState::Idle => None,
    };
    if let Some(Ok(Some(ref inv))) = res {
        let any_active = inv.items.iter().any(|o| o.crtc != 0);
        DRM_SCANOUT_ACTIVE.store(any_active, Ordering::Release);
        LAST_DRM_CONTENT_SEQ.store(u64::MAX, Ordering::Release);
        LAST_DRM_CURSOR_SEQ.store(u64::MAX, Ordering::Release);
        if any_active {
            LAST_DRM_BLIT_NS.store(0, Ordering::Release);
            present_drm_displays_if_active(0);
        }
    }
    res
}

/// Streams the live CranOS desktop shadow framebuffer into the pinned GPU-service DRM scanout
/// buffer and triggers a non-blocking `OP_DISPLAY_SCANOUT_BLIT` to every active CRTC (`eDP-1` +
/// external HDMI/DP outputs). Zero-cost atomic early-out when DRM KMS scanout is inactive or
/// when neither desktop pixels nor cursor state changed since the last scanout blit.
pub fn present_drm_displays_if_active(now_ns: u64) {
    if !DRM_SCANOUT_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let content_seq = crate::fb::content_seq();
    let cursor_seq = crate::fb::cursor_snapshot().seq;
    if now_ns != 0 {
        if content_seq == LAST_DRM_CONTENT_SEQ.load(Ordering::Acquire)
            && cursor_seq == LAST_DRM_CURSOR_SEQ.load(Ordering::Acquire)
        {
            return;
        }
        let prev = LAST_DRM_BLIT_NS.load(Ordering::Acquire);
        if now_ns.saturating_sub(prev) < 16_000_000 {
            return;
        }
    }
    let mut sg = core::mem::take(&mut *DRM_SCANOUT_SG_SCRATCH.lock());
    let dims = {
        let guard = lock_state_ro();
        match &*guard {
            ServiceState::Active(svc) if svc.service_vm_alive && !svc.stopping => {
                if let Some(bridge) = svc.bridge.as_ref()
                    && !bridge.display_scanout_blit_inflight()
                    && let Some(((w, h, pitch), ranges)) = bridge.display_scanout_ready()
                    && sg.rebuild_from(ranges)
                {
                    HOST_SLOT_ACTIVE_WRITERS.fetch_add(1, Ordering::SeqCst);
                    Some((w, h, pitch))
                } else {
                    None
                }
            }
            _ => None,
        }
    };
    let Some((dst_w, dst_h, dst_pitch)) = dims else {
        sg.clear_and_trim(MAX_RETAINED_SG_RANGES);
        *DRM_SCANOUT_SG_SCRATCH.lock() = sg;
        return;
    };
    struct ScanoutWriterGuard;
    impl Drop for ScanoutWriterGuard {
        fn drop(&mut self) {
            HOST_SLOT_ACTIVE_WRITERS.fetch_sub(1, Ordering::SeqCst);
        }
    }
    let _writer_guard = ScanoutWriterGuard;
    let copied = crate::fb::with_shadow_bytes(|sw, sh, sstride, sbytes| {
        if sw != dst_w || sh != dst_h {
            return false;
        }
        write_scatter_gather_rows(
            sg.ranges(),
            dst_pitch,
            dst_h,
            (sw as usize) * 4,
            sstride,
            sbytes,
            |phys_addr, chunk| {
                // SAFETY: `validate_host_slot_pfn_runs` verified every range lies in WB
                // GPU-service RAM and `_writer_guard` prevents VM RAM reclamation during copy.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        chunk.as_ptr(),
                        phys_addr as *mut u8,
                        chunk.len(),
                    );
                }
            },
        )
        .is_ok()
    })
    .unwrap_or(false);
    if copied {
        let pitch_usize = dst_pitch as usize;
        crate::fb::for_each_cursor_pixel(|px, py, color| {
            if px < dst_w && py < dst_h {
                let off = (py as usize)
                    .saturating_mul(pitch_usize)
                    .saturating_add((px as usize).saturating_mul(4));
                write_scatter_gather_pixel_indexed(&sg, off, color);
            }
        });
    }
    drop(_writer_guard);
    sg.clear_and_trim(MAX_RETAINED_SG_RANGES);
    *DRM_SCANOUT_SG_SCRATCH.lock() = sg;
    if !copied {
        return;
    }
    let mut wake = false;
    {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard
            && svc.service_vm_alive
            && !svc.stopping
            && let Some(bridge) = svc.bridge.as_mut()
        {
            let before = bridge.service_tx_len();
            if bridge.request_display_scanout_blit().is_ok() && bridge.service_tx_len() > before {
                svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                wake = true;
            }
        }
    }
    if wake {
        LAST_DRM_CONTENT_SEQ.store(content_seq, Ordering::Release);
        LAST_DRM_CURSOR_SEQ.store(cursor_seq, Ordering::Release);
        LAST_DRM_BLIT_NS.store(
            if now_ns != 0 {
                now_ns
            } else {
                crate::cpu::now_nanos()
            },
            Ordering::Release,
        );
        notify_service_tx_ready();
    }
}

/// JSON diagnostic summary of the on-demand GPU-service micro-VM and Venus bridge.
pub fn status_json() -> String {
    let bar1 = crate::fb::bar1_console_diag();
    let dedicated_ap = is_service_dedicated_ap();
    let direct_gpu = is_direct_gpu_active();
    let drain = *LAST_RENDERER_DRAIN.lock();
    let bar1_fields = Bar1ConsoleJsonFields {
        dedicated_ap,
        direct_gpu,
        last_renderer_drain: drain,
        writes_allowed: bar1.writes_allowed,
        shift_bytes: bar1.shift_bytes,
        top_shadow: bar1.top_shadow,
        top_pixel: bar1.top_pixel,
        mid_shadow: bar1.mid_shadow,
        mid_pixel: bar1.mid_pixel,
    };
    let mut out = String::with_capacity(1024);
    let mut wake_service = false;
    let prepared = crate::kept_cards::prepared();
    {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Idle => {
                out.push_str(
                    r#"{"active":false,"ready":false,"resident_idle":false,"clients":0,"active_spans":0,"pending_unmaps":0,"display_outputs":null,"gpu_telemetry_state":"idle","gpu_telemetry":null"#,
                );
                write_bar1_fields_json(&mut out, &bar1_fields);
                out.push('}');
            }
            ServiceState::Active(svc) => {
                let notifications = svc
                    .bridge
                    .as_ref()
                    .map_or(0, VenusBridge::fence_notifications);
                let service_polls = svc
                    .bridge
                    .as_ref()
                    .map_or(0, VenusBridge::service_fence_polls);
                let display_copies = svc.bridge.as_ref().map_or(0, VenusBridge::display_copies);
                let (
                    ready,
                    clients,
                    spans,
                    unmaps,
                    waiting_fences,
                    inflight,
                    queued,
                    tx_bytes,
                    ready_completions,
                ) = match svc.bridge.as_ref() {
                    Some(b) => (
                        b.is_service_ready(),
                        b.active_client_count(),
                        b.active_page_span_count(),
                        b.pending_unmap_span_count(),
                        b.has_waiting_fences(),
                        b.inflight_op_count(),
                        b.queued_cmd_count(),
                        b.service_tx_len() + svc.service_tx_buf.len(),
                        b.ready_completion_count(),
                    ),
                    None => (false, 0, 0, 0, false, 0, 0, svc.service_tx_buf.len(), 0),
                };
                let host_nvenc_pins = svc.host_nvenc.pinned_span_count();
                let host_nvenc_frames = svc.host_nvenc.total_completed_frames();
                let card_open = !svc.card_link.is_closed();
                let card_lost = svc.card_link.is_lost();
                let resident_idle =
                    gpu_bridge_resident_idle(svc.service_vm_alive, svc.stopping, svc.refcount);
                let now = crate::cpu::now_nanos();
                if svc.service_vm_alive
                    && !svc.stopping
                    && ready
                    && svc.telemetry.maybe_enqueue(now)
                {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    wake_service = true;
                }
                let telemetry_state = svc.telemetry.state_label();
                write_gpu_service_active_prefix_into(
                    &mut out,
                    &GpuServiceActiveHeaderView {
                        alive: svc.service_vm_alive,
                        stopping: svc.stopping,
                        ready,
                        resident_idle,
                        nvenc_available: svc.nvenc.is_nvenc_available(),
                        host_vr_refs: svc.host_vr_refs,
                        host_nvenc_pins,
                        host_nvenc_frames,
                        card_open,
                        card_lost,
                        refcount: svc.refcount,
                        clients,
                    },
                );
                if let Some(bridge) = svc.bridge.as_ref() {
                    let mut first = true;
                    for card in bridge.parked() {
                        if !first {
                            out.push(',');
                        }
                        first = false;
                        write_parked_card_json(
                            &mut out,
                            &ParkedCardJsonRow {
                                program: &card.program,
                                seconds: gpu_bridge_parked_age_secs(now, card.since_ns),
                                blob_bytes: card.blob_bytes,
                                prepared: prepared.contains(&card.program),
                            },
                        );
                    }
                }
                write_gpu_service_active_metrics_into(
                    &mut out,
                    &GpuServiceActiveMetricsView {
                        active_spans: spans,
                        pending_unmaps: unmaps,
                        waiting_fences,
                        inflight,
                        queued,
                        tx_bytes,
                        ready_completions,
                        display_copies,
                    },
                );
                if let Some(outputs) = svc.bridge.as_ref().and_then(|bridge| bridge.displays()) {
                    outputs.append_json_into(&mut out);
                } else {
                    out.push_str("null");
                }
                out.push_str(r#","display_clients":["#);
                if let Some(bridge) = svc.bridge.as_ref() {
                    let mut first = true;
                    for &(id, grant) in &svc.client_bindings {
                        if let Some(copies) = bridge.client_display_copies(grant) {
                            if !first {
                                out.push(',');
                            }
                            first = false;
                            write_display_client_json(
                                &mut out,
                                &DisplayClientJsonRow {
                                    instance: id.instance,
                                    surface_id: id.surface,
                                    generation: grant.client_generation,
                                    copies,
                                },
                            );
                        }
                    }
                }
                out.push_str(r#"],"last_display_cancel":"#);
                let display_cancel = svc.last_display_cancel.map(|hit| DisplayCancelJsonView {
                    instance: hit.id.instance,
                    surface_id: hit.id.surface,
                    generation: hit.generation,
                    seq: hit.seq,
                    copies: hit.copies,
                    renderer_pending: hit.renderer_pending,
                });
                write_display_cancel_json_into(&mut out, display_cancel.as_ref());
                out.push_str(r#","fence_clients":["#);
                if let Some(bridge) = svc.bridge.as_ref() {
                    let mut first = true;
                    for &(_, grant) in &svc.client_bindings {
                        if let Some(f) = bridge.fence_stats(grant) {
                            if !first {
                                out.push(',');
                            }
                            first = false;
                            write_fence_client_json(
                                &mut out,
                                &FenceClientJsonRow {
                                    generation: grant.client_generation,
                                    fused: f.fused,
                                    split: f.split,
                                    empty: f.empty,
                                    polls: f.polls,
                                    notifications: f.notifications,
                                    acks: f.acknowledgements,
                                    ack_ns: f.ack_ns,
                                    retired: f.retired,
                                    retire_ns: f.retire_ns,
                                    max_retire_ns: f.max_retire_ns,
                                    dequeued: f.dequeued,
                                    dequeue_ns: f.dequeue_ns,
                                    max_dequeue_ns: f.max_dequeue_ns,
                                },
                            );
                        }
                    }
                }
                write_gpu_service_fence_tail_into(
                    &mut out,
                    service_polls,
                    notifications,
                    svc.last_unmap_cancel
                        .map(|(id, rev)| (id.instance, id.surface, rev.0)),
                    telemetry_state,
                );
                svc.telemetry.write_json(now, &mut out);
                write_bar1_fields_json(&mut out, &bar1_fields);
                out.push('}');
            }
        }
    }
    if wake_service {
        notify_service_tx_ready();
    }
    out
}

/// Runs the in-kernel `GpuServiceBar1Coordinator` teardown/re-attach race selftest and verifies
/// live host framebuffer BAR1 scanout parity for `POST /gpu/service/bar1_race_selftest`.
pub fn bar1_race_selftest_json() -> String {
    use core::fmt::Write as _;

    let report = cranos_runtime::bar1_console::run_bar1_teardown_race_selftest();
    let bar1 = crate::fb::bar1_console_diag();
    let teardown_suspended = crate::fb::is_bar1_teardown_suspended();
    let slot_busy = crate::tools::is_gpu_service_slot_busy();
    let service_resident_alive = matches!(
        &*lock_state(),
        ServiceState::Active(svc) if svc.service_vm_alive && !svc.stopping && svc.failed.is_none()
    );
    let verdict = cranos_runtime::bar1_console::evaluate_bar1_selftest_live_health(
        &cranos_runtime::bar1_console::Bar1SelftestLiveProbe {
            selftest_ok: report.ok,
            writes_allowed: bar1.writes_allowed,
            teardown_suspended,
            slot_busy,
            service_resident_alive,
            shift_bytes: bar1.shift_bytes,
            top_shadow: bar1.top_shadow,
            top_pixel: bar1.top_pixel,
            mid_shadow: bar1.mid_shadow,
            mid_pixel: bar1.mid_pixel,
        },
    );
    let mut out = String::with_capacity(416);
    let _ = write!(
        out,
        "{{\"ok\":{},\"selftest_ok\":{},\"directed_cases_passed\":{},\"interleaving_steps\":{},\"spawn_cycles\":{},\"stale_releases_ignored\":{},\"wait_yields_enforced\":{},\"stranded_teardown_count\":{},\"bar1_writes_allowed\":{},\"bar1_teardown_suspended\":{},\"bar1_shift_bytes\":{},\"slot_busy\":{},\"service_alive\":{},\"pixels_match\":{}}}",
        verdict.ok,
        report.ok,
        report.directed_cases_passed,
        report.interleaving_steps,
        report.spawn_cycles,
        report.stale_releases_ignored,
        report.wait_yields_enforced,
        report.stranded_teardown_count,
        bar1.writes_allowed,
        teardown_suspended,
        bar1.shift_bytes,
        slot_busy,
        service_resident_alive,
        verdict.pixels_match,
    );
    out
}

fn close_client_actions(grant: ClientGrant) -> Vec<GuestNptAction> {
    let mut detached_vr_game = false;
    let actions = match &mut *lock_state() {
        ServiceState::Active(svc) => {
            svc.client_bindings.retain(|&(_, g)| g != grant);
            for slot in &mut svc.client_slots {
                if *slot == Some(grant) {
                    *slot = None;
                }
            }
            svc.nvenc.close_client(grant);
            svc.vr_bus.close_client(grant);
            svc.vr_bus_peers.retain(|p| p.grant != grant);
            if svc.vr_bus_attached == Some(grant) {
                svc.vr_bus_attached = None;
                for other in &mut svc.vr_bus_peers {
                    other.last_session_epoch = 0;
                }
                detached_vr_game = true;
            }
            let actions = svc
                .bridge
                .as_mut()
                .and_then(|b| b.close_client(grant).ok())
                .unwrap_or_default();
            drain_venus_invalidations(svc);
            actions
        }
        ServiceState::Idle => Vec::new(),
    };
    crate::nvgpu_card::clear_shared_card_unsupported();
    if detached_vr_game {
        vr_runtime::on_game_detached();
    }
    notify_service_tx_ready();
    actions
}

fn release_host_vr_ref_for(instance_id: u64) {
    let mut wake_tx = false;
    let mut started_stopping = false;
    {
        let mut guard = lock_state();
        let should_reset = match &mut *guard {
            ServiceState::Active(svc) if svc.instance_id == instance_id => {
                svc.host_vr_refs = svc.host_vr_refs.saturating_sub(1);
                if svc.host_vr_refs == 0
                    && svc.service_vm_alive
                    && svc.host_nvenc.has_any_live_state()
                {
                    let before = svc.host_nvenc.service_tx_count();
                    svc.host_nvenc.begin_teardown_all();
                    if svc.host_nvenc.service_tx_count() > before {
                        svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                        wake_tx = true;
                    }
                }
                let (started, reset) = release_ref_locked(svc);
                started_stopping = started;
                reset
            }
            _ => false,
        };
        if should_reset {
            reset_drm_scanout_state();
            *guard = ServiceState::Idle;
        }
    }
    if wake_tx || started_stopping {
        notify_service_tx_ready();
    }
}

fn begin_service_stop(svc: &mut ActiveService) -> bool {
    if svc.stopping {
        return false;
    }
    let now_ns = crate::cpu::now_nanos();
    svc.host_teardown_start_ns = Some(now_ns);
    if svc.service_vm_alive {
        if let Some(generation) = svc
            .bar1_generation
            .or_else(crate::fb::active_service_bar1_generation)
        {
            crate::fb::suspend_bar1_for_teardown_generation(generation);
        }
        if svc.host_nvenc.has_any_live_state() || !svc.card_link.is_closed() {
            if svc.host_nvenc.has_any_live_state() {
                svc.host_nvenc.begin_teardown_all();
            }
            if !svc.card_link.is_closed() {
                svc.card_link.leave();
                let _ = svc.card_link.has_message();
            }
            svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
        } else if let Some(bridge) = svc.bridge.as_mut() {
            bridge.begin_renderer_drain(now_ns);
            svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
        }
    }
    svc.stopping = true;
    true
}

fn release_ref_locked(svc: &mut ActiveService) -> (bool, bool) {
    svc.refcount = svc.refcount.saturating_sub(1);
    let mut started_stopping = false;
    if svc.refcount == 0 {
        // Keep a healthy GPU-service VM resident whenever it owns the host's physical
        // display GPU — including during `ProbingSuspended` before `OP_HELLO` or BSP
        // BAR1 verification completes! Stopping and running PCIe FLR on Turing resets
        // PDISP (eDP/HDMI scanout) and leaves the physical panel permanently dark even
        // after GFW devinit restores CPU BAR1 writes. Keeping it resident lets startup
        // finish cleanly, restores live BAR1 scanout, and eliminates cold GPU start.
        let keep_resident = svc.service_vm_alive
            && svc.failed.is_none()
            && crate::fb::service_owns_physical_display();
        if !keep_resident {
            started_stopping = begin_service_stop(svc);
        }
    }
    (started_stopping, svc.refcount == 0 && !svc.service_vm_alive)
}

/// Explicitly stops an idle resident GPU-service micro-VM when zero clients remain attached.
/// Refuses to stop a healthy display-owning GPU-service unless `force` is `true`, because
/// tearing it down runs PCIe FLR on Turing and resets `PDISP` (blanking eDP/HDMI until reboot).
/// With `force` the closed programs lose the card that they keep, so they start new.
pub fn stop_idle_service(force: bool) -> Result<bool, String> {
    crate::kept_cards::end_prepared();
    let started_stopping = {
        let mut guard = lock_state();
        let (started, should_reset) = match &mut *guard {
            ServiceState::Idle => return Ok(false),
            ServiceState::Active(svc) => {
                let kept = svc.bridge.as_ref().map_or(0, VenusBridge::parked_count);
                if svc.refcount > kept {
                    return Err(String::from(
                        "GPU service has active clients; close them first",
                    ));
                }
                if !force && kept > 0 {
                    return Err(String::from(
                        "closed programs keep the graphics card; end them first, or pass force=true to start them new",
                    ));
                }
                if !force
                    && svc.service_vm_alive
                    && svc.failed.is_none()
                    && crate::fb::service_owns_physical_display()
                {
                    return Err(String::from(
                        "refusing to stop display-owning GPU-service (PCIe FLR blanks physical panel); pass force=true to override",
                    ));
                }
                let started = begin_service_stop(svc);
                (started, !svc.service_vm_alive)
            }
        };
        if should_reset {
            reset_drm_scanout_state();
            *guard = ServiceState::Idle;
        }
        started
    };
    if started_stopping {
        notify_service_tx_ready();
    }
    Ok(started_stopping)
}

fn release_client_ref_for(instance_id: u64) {
    let mut started_stopping = false;
    {
        let mut guard = lock_state();
        let should_reset = match &mut *guard {
            ServiceState::Active(svc) if svc.instance_id == instance_id => {
                let (started, reset) = release_ref_locked(svc);
                started_stopping = started;
                reset
            }
            _ => false,
        };
        if should_reset {
            reset_drm_scanout_state();
            *guard = ServiceState::Idle;
        }
    }
    if started_stopping {
        notify_service_tx_ready();
    }
}

/// Returns `true` when a healthy GPU-service micro-VM is ready for compute-worker RPCs.
pub fn is_card_service_ready() -> bool {
    matches!(
        &*lock_state_ro(),
        ServiceState::Active(svc)
            if svc.service_vm_alive
                && !svc.stopping
                && svc.bridge.as_ref().is_some_and(VenusBridge::is_service_ready)
    )
}

/// Returns `true` when the compute-worker card link is currently open and usable.
pub fn is_card_link_open() -> bool {
    matches!(
        &*lock_state_ro(),
        ServiceState::Active(svc) if svc.service_vm_alive && svc.card_link.is_open()
    )
}

/// Returns `true` when no service is active or the compute-worker card link was lost.
pub fn card_is_lost() -> bool {
    match &*lock_state_ro() {
        ServiceState::Idle => true,
        ServiceState::Active(svc) => !svc.service_vm_alive || svc.card_link.is_lost(),
    }
}

/// Returns `true` when no service is active or the compute-worker card link is fully closed.
pub fn is_card_link_closed() -> bool {
    match &*lock_state_ro() {
        ServiceState::Idle => true,
        ServiceState::Active(svc) => !svc.service_vm_alive || svc.card_link.is_closed(),
    }
}

/// Polls once for a pending compute-worker `CardLink` answer without blocking Core 0.
/// Returns `None` while the worker has not yet replied and `deadline_ns` has not passed.
pub fn card_poll_answer(deadline_ns: u64) -> Option<Result<CardAnswer, CardError>> {
    let step = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                if let Some(ans) = svc.card_link.answer() {
                    Some(ans)
                } else if !svc.service_vm_alive {
                    Some(Err(CardError::Lost))
                } else {
                    let _ = svc.card_link.has_message();
                    None
                }
            }
            ServiceState::Idle => Some(Err(CardError::Lost)),
        }
    };
    if step.is_some() {
        return step;
    }
    if crate::cpu::now_nanos() >= deadline_ns {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard {
            svc.card_link.timed_out();
        }
        return Some(Err(CardError::Lost));
    }
    None
}

fn wait_card_answer(timeout_ms: u64) -> Result<CardAnswer, CardError> {
    let now0 = crate::cpu::now_nanos();
    let deadline = gpu_bridge_wait_deadline_ns(now0, timeout_ms);
    let mut last_pump = now0;
    loop {
        if let Some(ans) = card_poll_answer(deadline) {
            return ans;
        }
        let now = crate::cpu::now_nanos();
        if gpu_bridge_should_pump_wait(now, last_pump, 4_000_000) {
            crate::fb::pump_live_without_net();
            crate::input::poll_serial();
            last_pump = now;
        }
        crate::tools::tick_gpu_service_once();
        core::hint::spin_loop();
    }
}

/// Starts an asynchronous `CardOpen` RPC on the active GPU-service micro-VM without blocking
/// Core 0. Poll completion with [`card_poll_answer`]; on failure or early abort call
/// [`card_leave_start`] / [`card_leave_poll`] (or [`card_leave`]) to release the service ref.
pub fn card_open_start() -> Result<(), CardError> {
    crate::kept_cards::end_prepared();
    {
        let mut guard = lock_state();
        let ServiceState::Active(svc) = &mut *guard else {
            return Err(CardError::Lost);
        };
        if !svc.service_vm_alive
            || svc.stopping
            || crate::fb::is_bar1_teardown_suspended()
            || !svc
                .bridge
                .as_ref()
                .is_some_and(VenusBridge::is_service_ready)
        {
            return Err(CardError::Lost);
        }
        if !svc.card_link.is_closed() {
            return Err(CardError::Busy);
        }
        svc.card_link.open()?;
        if !svc.card_ref_held {
            svc.card_ref_held = true;
            svc.refcount += 1;
        }
        svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
    }
    notify_service_tx_ready();
    Ok(())
}

/// Opens a compute-worker card session on the active GPU-service micro-VM, holding a service
/// reference until [`card_leave`] completes so closing the last Venus app cannot stop the VM.
pub fn card_open(timeout_ms: u64) -> Result<OpenCard, CardError> {
    card_open_start()?;
    match wait_card_answer(timeout_ms) {
        Ok(CardAnswer::Open(card)) => Ok(card),
        Ok(_) => {
            card_leave(2_000);
            Err(CardError::Lost)
        }
        Err(err) => {
            card_leave(2_000);
            Err(err)
        }
    }
}

/// Starts an asynchronous `CardTake` RPC without blocking Core 0; poll via [`card_poll_answer`].
pub fn card_take_start(kind: CardMemoryKind, bytes: u64) -> Result<(), CardError> {
    {
        let mut guard = lock_state();
        let ServiceState::Active(svc) = &mut *guard else {
            return Err(CardError::Lost);
        };
        if !svc.service_vm_alive {
            return Err(CardError::Lost);
        }
        svc.card_link.take(kind, bytes)?;
        svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
    }
    notify_service_tx_ready();
    Ok(())
}

/// Requests a card VRAM or shared-RAM allocation from the active compute worker.
pub fn card_take(
    kind: CardMemoryKind,
    bytes: u64,
    timeout_ms: u64,
) -> Result<CardMemory, CardError> {
    card_take_start(kind, bytes)?;
    match wait_card_answer(timeout_ms) {
        Ok(CardAnswer::Taken(mem)) => Ok(mem),
        Ok(_) => Err(CardError::Lost),
        Err(err) => Err(err),
    }
}

/// Starts an asynchronous `CardGive` RPC without blocking Core 0; poll via [`card_poll_answer`].
pub fn card_give_start(id: u32) -> Result<(), CardError> {
    {
        let mut guard = lock_state();
        let ServiceState::Active(svc) = &mut *guard else {
            return Err(CardError::Lost);
        };
        if !svc.service_vm_alive {
            return Err(CardError::Lost);
        }
        svc.card_link.give(id)?;
        svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
    }
    notify_service_tx_ready();
    Ok(())
}

/// Returns a previously allocated card or shared-RAM block to the active compute worker.
pub fn card_give(id: u32, timeout_ms: u64) -> Result<(), CardError> {
    card_give_start(id)?;
    match wait_card_answer(timeout_ms) {
        Ok(CardAnswer::Given) => Ok(()),
        Ok(_) => Err(CardError::Lost),
        Err(err) => Err(err),
    }
}

/// Begins non-blocking `CardClose` teardown; poll completion with [`card_leave_poll`].
pub fn card_leave_start() {
    let mut wake = false;
    {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard {
            svc.card_link.leave();
            if svc.card_link.has_message() {
                svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                wake = true;
            }
        }
    }
    if wake {
        notify_service_tx_ready();
    }
}

/// Advances non-blocking `CardClose` teardown; returns [`CardLeavePoll::Confirmed`] once the
/// GPU service confirms worker close (or exits/idles), [`CardLeavePoll::TimedOut`] if
/// `deadline_ns` expires before confirmation, or [`CardLeavePoll::Pending`] while still draining.
/// Releases the GPU-service reference once teardown reaches a terminal state.
pub fn card_leave_poll(deadline_ns: u64) -> cranos_runtime::model_arena_reclaim::CardLeavePoll {
    use cranos_runtime::model_arena_reclaim::CardLeavePoll;
    let mut wake_now = false;
    let confirmed = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let had = svc.card_link.pending_message();
                if svc.card_link.is_closed() || !svc.service_vm_alive {
                    true
                } else {
                    if !had && svc.card_link.has_message() {
                        svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                        wake_now = true;
                    }
                    false
                }
            }
            ServiceState::Idle => true,
        }
    };
    if wake_now {
        notify_service_tx_ready();
    }
    let outcome = if confirmed {
        CardLeavePoll::Confirmed
    } else if crate::cpu::now_nanos() >= deadline_ns {
        CardLeavePoll::TimedOut
    } else {
        return CardLeavePoll::Pending;
    };
    let (released, started_stopping) = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) if svc.card_ref_held => {
                svc.card_ref_held = false;
                let (started, should_reset) = release_ref_locked(svc);
                if should_reset {
                    reset_drm_scanout_state();
                    *guard = ServiceState::Idle;
                }
                (true, started)
            }
            _ => (false, false),
        }
    };
    if started_stopping {
        notify_service_tx_ready();
    }
    if released {
        crate::prepare::look_again();
    }
    outcome
}

static SERVICE_SERIAL: SpinMutex<ServiceSerialRing> = SpinMutex::new(ServiceSerialRing::new());

/// Clears the GPU-service serial ring at the start of a fresh micro-VM boot.
pub fn reset_service_serial() {
    SERVICE_SERIAL.lock().reset();
}

/// Feeds raw UART bytes emitted by the running GPU-service micro-VM, echoing critical
/// kernel alerts (such as `NVRM: Xid` MMU faults) immediately to CranOS's console log.
pub fn push_service_serial(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    let mut alerts = Vec::new();
    {
        let mut ring = SERVICE_SERIAL.lock();
        ring.push_bytes(bytes, &mut alerts);
    }
    for line in alerts {
        crate::kprintln!("[gpu-service/dmesg] {line}");
    }
}

/// Returns recent completed console lines emitted by the GPU-service micro-VM.
pub fn recent_service_serial_lines() -> Vec<String> {
    SERVICE_SERIAL.lock().recent_lines()
}

/// Closes the active compute-worker session, waiting for all shared memory uses to end and
/// `CardClose` to complete before releasing the GPU-service reference.
pub fn card_leave(timeout_ms: u64) -> cranos_runtime::model_arena_reclaim::CardLeavePoll {
    card_leave_start();
    let now0 = crate::cpu::now_nanos();
    let deadline = gpu_bridge_wait_deadline_ns(now0, timeout_ms);
    let mut last_pump = now0;
    loop {
        let outcome = card_leave_poll(deadline);
        if outcome.is_done() {
            return outcome;
        }
        let now = crate::cpu::now_nanos();
        if gpu_bridge_should_pump_wait(now, last_pump, 4_000_000) {
            crate::fb::pump_live_without_net();
            crate::input::poll_serial();
            last_pump = now;
        }
        crate::tools::tick_gpu_service_once();
        core::hint::spin_loop();
    }
}
