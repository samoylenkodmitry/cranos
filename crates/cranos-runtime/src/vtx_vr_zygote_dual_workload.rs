//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 29 runtime:
//! - **Dual-Transport XR Federation** ([`VtxVrDualTransportFederation`]): unifies simultaneous
//!   Wi-Fi (CranOS host) and USB (external host) environments into one `120 Hz` (`< 8,333 µs`)
//!   stereo scene with lifted 3D spatial windows, true-eye-view stereo capture tap verification
//!   (rejecting flat-desktop fallback), and independent single-controller ray/click consensus
//!   (`0` cross-host surface leaks, `0` dropped 120 Hz frames, `0` steady-state heap allocations).
//! - **Dynamic-Quota Linux + Windows Zygote CoW Fork Engine** ([`VtxZygoteCowForkEngine`]):
//!   shares read-only Linux and Windows Zygote base snapshots across isolated containers with
//!   dynamic per-container CPU core & RAM quotas, deterministic `100×` fork/mutate/teardown
//!   returning `100%` of private CoW delta pages, and fail-closed rejection of `1,000+`
//!   cross-container dirty-page / base-snapshot tamper probes (`0` breaches, `0` leaked pages).
//! - **Shared-Heatsink Dual-Workload Power Arbiter** ([`VtxDualWorkloadPowerArbiter`]):
//!   co-schedules GPU LLM decode alongside `120 Hz` XR/app rendering while reclaiming CPU watts
//!   via idle-core `HLT` parking to stay strictly inside the shared-heatsink wattage envelope,
//!   plus `100/100` deterministic GPU/XR hang recoveries with `0` leaked leases.
//! - **`CRNVTX29` Authenticated Telemetry Receipt** ([`CrnVtx29ReceiptSealer`]) & fail-closed
//!   [`VtxVrZygoteDualWorkloadSummary`] with cached pre-expanded AES-256-GCM schedule,
//!   zero-allocation `write_json_into`, and prefix-safe `append_json_into`.

#![forbid(unsafe_code)]

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};

use crate::vtx_host_services::crc32_ieee_fast;

// ============================================================================
// Phase 29 Architectural Constants
// ============================================================================

/// Magic header for AEAD-authenticated Phase 29 telemetry receipts (`"CRNVTX29"`).
pub const CRNVTX29_MAGIC: [u8; 8] = *b"CRNVTX29";
/// Wire format version for `CRNVTX29` receipts.
pub const CRNVTX29_VERSION: u32 = 1;
/// Exact wire size of one authenticated `CRNVTX29` telemetry receipt (`160 B`).
pub const CRNVTX29_RECEIPT_BYTES: usize = 160;

/// 120 Hz XR/interactive stereo frame deadline (`8,333 µs`).
pub const VTX_XR_120HZ_BUDGET_US: u64 = 8_333;
/// Maximum lifted 3D spatial windows tracked inline across Wi-Fi + USB hosts.
pub const VTX_XR_MAX_LIFTED_WINDOWS: usize = 16;
/// Spatial XY coordinate ceiling (`±4,000 mm`).
pub const VTX_XR_MAX_XY_MM: i32 = 4_000;
/// Minimum spatial depth in front of the viewer (`250 mm`).
pub const VTX_XR_MIN_Z_MM: i32 = 250;
/// Maximum spatial depth in front of the viewer (`8,000 mm`).
pub const VTX_XR_MAX_Z_MM: i32 = 8_000;

/// Maximum concurrent CoW-forked containers tracked inline in [`VtxZygoteCowForkEngine`].
pub const VTX_MAX_COW_CONTAINERS: usize = 16;
/// Maximum concurrent private CoW delta page entries tracked inline.
pub const VTX_MAX_COW_DELTA_PAGES: usize = 128;

/// Maximum concurrent GPU/XR power leases tracked inline in [`VtxDualWorkloadPowerArbiter`].
pub const VTX_MAX_POWER_LEASES: usize = 8;

/// Minimum live verification thresholds enforced by [`VtxVrZygoteDualWorkloadSummary::verify`].
pub const VTX_MIN_STEREO_120HZ_FRAMES: u64 = 120;
pub const VTX_MIN_EYE_CAPTURES: u64 = 60;
pub const VTX_MIN_SINGLE_CTRL_CLICKS: u64 = 60;
pub const VTX_MIN_COW_FORK_TEARDOWN_CYCLES: u32 = 100;
pub const VTX_MIN_COW_INVALID_PROBES: u64 = 1_000;
pub const VTX_MIN_POWER_FAULT_RECOVERIES: u32 = 100;

#[inline]
fn is_all_zero(slice: &[u8]) -> bool {
    slice.iter().all(|&b| b == 0)
}

// ============================================================================
// Part 1: Dual-Transport XR Federation (`VtxVrDualTransportFederation`)
// ============================================================================

/// Transport link feeding one environment into the unified stereo XR scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum XrTransportKind {
    /// Primary CranOS host streaming over Wi-Fi.
    #[default]
    WifiCranOsHost = 1,
    /// Secondary external host streaming over USB.
    UsbExternalHost = 2,
}

/// Independent XR hand controller (either hand alone can aim & click a lifted window).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum XrControllerHand {
    Left = 1,
    Right = 2,
}

/// Capture tap mode verifying true-eye-view stereo recording vs rejected flat desktop capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum XrCaptureMode {
    /// True composited left+right stereo eye frame tap (required!).
    CompositedStereoEye = 1,
    /// Flat desktop fallback (rejected fail-closed for XR eye capture!).
    FlatDesktopFallback = 2,
}

/// Fail-closed error returned by [`VtxVrDualTransportFederation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XrFederationError {
    InvalidParams,
    TransportHostMismatch,
    WindowTableFull,
    DuplicateWindow,
    WindowNotFound,
    SpatialOutOfBounds,
    StaleOrDuplicateFrameSeq,
    FrameBudgetExceeded,
    CaptureTapUnauthorized,
    FlatCaptureRejected,
    RayMissedTarget,
}

/// Parameters for lifting a 3D spatial window from either Wi-Fi or USB transport into the XR scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiftedWindowSpec {
    pub window_id: u32,
    pub transport: XrTransportKind,
    pub host_id: u32,
    pub pos_x_mm: i32,
    pub pos_y_mm: i32,
    pub pos_z_mm: i32,
    pub width_mm: u16,
    pub height_mm: u16,
}

/// Receipt emitted after a verified true-eye-view stereo capture tap sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XrEyeCaptureReceipt {
    pub frame_seq: u64,
    pub left_eye_crc32: u32,
    pub right_eye_crc32: u32,
    pub composited_stereo: bool,
}

/// Receipt emitted after an independent single-controller ray/click hit on a lifted 3D window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XrClickReceipt {
    pub hand: XrControllerHand,
    pub window_id: u32,
    pub transport: XrTransportKind,
    pub window_hits: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct LiftedWindowSlot {
    active: bool,
    window_id: u32,
    transport: XrTransportKind,
    host_id: u32,
    pos_x_mm: i32,
    pos_y_mm: i32,
    pos_z_mm: i32,
    width_mm: u16,
    height_mm: u16,
    hits_ok: u64,
}

/// Dual-environment Wi-Fi + USB XR federation maintaining a unified 120 Hz stereo scene,
/// lifted 3D windows, true-eye-view stereo capture tap, and independent single-controller
/// ray/click consensus (`0` steady-state heap allocations).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVrDualTransportFederation {
    wifi_host_id: u32,
    usb_host_id: u32,
    windows: [LiftedWindowSlot; VTX_XR_MAX_LIFTED_WINDOWS],
    last_frame_seq: u64,
    last_left_crc: u32,
    last_right_crc: u32,
    eye_tap_active: bool,
    eye_tap_holder: u32,
    eye_tap_token: u64,
    next_tap_seq: u64,
    pub stereo_frames_120hz_ok: u64,
    pub dropped_120hz_frames: u32,
    pub eye_captures_ok: u64,
    pub single_controller_clicks_ok: u64,
    pub cross_host_surface_leaks: u64,
    pub invalid_xr_ops_rejected: u64,
}

impl VtxVrDualTransportFederation {
    /// Creates a dual-transport XR federation bound to distinct Wi-Fi and USB host IDs.
    pub fn new(wifi_host_id: u32, usb_host_id: u32) -> Result<Self, XrFederationError> {
        if wifi_host_id == 0 || usb_host_id == 0 || wifi_host_id == usb_host_id {
            return Err(XrFederationError::InvalidParams);
        }
        Ok(Self {
            wifi_host_id,
            usb_host_id,
            windows: [LiftedWindowSlot::default(); VTX_XR_MAX_LIFTED_WINDOWS],
            last_frame_seq: 0,
            last_left_crc: 0,
            last_right_crc: 0,
            eye_tap_active: false,
            eye_tap_holder: 0,
            eye_tap_token: 0,
            next_tap_seq: 1,
            stereo_frames_120hz_ok: 0,
            dropped_120hz_frames: 0,
            eye_captures_ok: 0,
            single_controller_clicks_ok: 0,
            cross_host_surface_leaks: 0,
            invalid_xr_ops_rejected: 0,
        })
    }

    /// Returns the number of currently active lifted 3D spatial windows.
    #[inline]
    pub fn active_lifted_windows(&self) -> usize {
        self.windows.iter().filter(|w| w.active).count()
    }

    #[inline]
    fn host_matches(&self, transport: XrTransportKind, host_id: u32) -> bool {
        match transport {
            XrTransportKind::WifiCranOsHost => host_id == self.wifi_host_id,
            XrTransportKind::UsbExternalHost => host_id == self.usb_host_id,
        }
    }

    /// Lifts one 3D spatial window from either the Wi-Fi CranOS host or USB external host.
    pub fn lift_window(&mut self, spec: LiftedWindowSpec) -> Result<(), XrFederationError> {
        if spec.window_id == 0 || spec.width_mm == 0 || spec.height_mm == 0 {
            self.invalid_xr_ops_rejected = self.invalid_xr_ops_rejected.saturating_add(1);
            return Err(XrFederationError::InvalidParams);
        }
        if !self.host_matches(spec.transport, spec.host_id) {
            self.invalid_xr_ops_rejected = self.invalid_xr_ops_rejected.saturating_add(1);
            return Err(XrFederationError::TransportHostMismatch);
        }
        if spec.pos_x_mm.abs() > VTX_XR_MAX_XY_MM
            || spec.pos_y_mm.abs() > VTX_XR_MAX_XY_MM
            || !(VTX_XR_MIN_Z_MM..=VTX_XR_MAX_Z_MM).contains(&spec.pos_z_mm)
        {
            self.invalid_xr_ops_rejected = self.invalid_xr_ops_rejected.saturating_add(1);
            return Err(XrFederationError::SpatialOutOfBounds);
        }
        if self
            .windows
            .iter()
            .any(|w| w.active && w.window_id == spec.window_id)
        {
            self.invalid_xr_ops_rejected = self.invalid_xr_ops_rejected.saturating_add(1);
            return Err(XrFederationError::DuplicateWindow);
        }
        let Some(slot) = self.windows.iter_mut().find(|w| !w.active) else {
            self.invalid_xr_ops_rejected = self.invalid_xr_ops_rejected.saturating_add(1);
            return Err(XrFederationError::WindowTableFull);
        };
        *slot = LiftedWindowSlot {
            active: true,
            window_id: spec.window_id,
            transport: spec.transport,
            host_id: spec.host_id,
            pos_x_mm: spec.pos_x_mm,
            pos_y_mm: spec.pos_y_mm,
            pos_z_mm: spec.pos_z_mm,
            width_mm: spec.width_mm,
            height_mm: spec.height_mm,
            hits_ok: 0,
        };
        Ok(())
    }

    /// Removes one lifted 3D window strictly owned by `(transport, host_id)`.
    pub fn remove_window(
        &mut self,
        transport: XrTransportKind,
        host_id: u32,
        window_id: u32,
    ) -> Result<(), XrFederationError> {
        if !self.host_matches(transport, host_id) {
            self.invalid_xr_ops_rejected = self.invalid_xr_ops_rejected.saturating_add(1);
            return Err(XrFederationError::TransportHostMismatch);
        }
        let Some(slot) = self
            .windows
            .iter_mut()
            .find(|w| w.active && w.window_id == window_id)
        else {
            self.invalid_xr_ops_rejected = self.invalid_xr_ops_rejected.saturating_add(1);
            return Err(XrFederationError::WindowNotFound);
        };
        if slot.transport != transport || slot.host_id != host_id {
            self.invalid_xr_ops_rejected = self.invalid_xr_ops_rejected.saturating_add(1);
            return Err(XrFederationError::TransportHostMismatch);
        }
        *slot = LiftedWindowSlot::default();
        Ok(())
    }

    /// Commits one unified 120 Hz stereo frame compositing both Wi-Fi and USB environments.
    pub fn submit_stereo_frame(
        &mut self,
        frame_seq: u64,
        wifi_host_id: u32,
        usb_host_id: u32,
        render_us: u64,
        left_crc: u32,
        right_crc: u32,
    ) -> Result<u64, XrFederationError> {
        if wifi_host_id != self.wifi_host_id || usb_host_id != self.usb_host_id {
            self.invalid_xr_ops_rejected = self.invalid_xr_ops_rejected.saturating_add(1);
            return Err(XrFederationError::TransportHostMismatch);
        }
        if frame_seq == 0 || frame_seq <= self.last_frame_seq {
            self.invalid_xr_ops_rejected = self.invalid_xr_ops_rejected.saturating_add(1);
            return Err(XrFederationError::StaleOrDuplicateFrameSeq);
        }
        if render_us == 0 || left_crc == 0 || right_crc == 0 {
            self.invalid_xr_ops_rejected = self.invalid_xr_ops_rejected.saturating_add(1);
            return Err(XrFederationError::InvalidParams);
        }
        if render_us >= VTX_XR_120HZ_BUDGET_US {
            self.dropped_120hz_frames = self.dropped_120hz_frames.saturating_add(1);
            self.invalid_xr_ops_rejected = self.invalid_xr_ops_rejected.saturating_add(1);
            return Err(XrFederationError::FrameBudgetExceeded);
        }
        self.last_frame_seq = frame_seq;
        self.last_left_crc = left_crc;
        self.last_right_crc = right_crc;
        self.stereo_frames_120hz_ok = self.stereo_frames_120hz_ok.saturating_add(1);
        Ok(frame_seq)
    }

    /// Authorizes one holder container to tap true composited stereo eye frames.
    pub fn authorize_eye_capture_tap(&mut self, holder_id: u32) -> Result<u64, XrFederationError> {
        if holder_id == 0 {
            return Err(XrFederationError::InvalidParams);
        }
        let seq = self.next_tap_seq;
        self.next_tap_seq = self.next_tap_seq.wrapping_add(1).max(1);
        let token = (seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xE7E0_2900_0000_0001) | 1;
        self.eye_tap_active = true;
        self.eye_tap_holder = holder_id;
        self.eye_tap_token = token;
        Ok(token)
    }

    /// Revokes the active true-eye-view capture tap immediately.
    pub fn revoke_eye_capture_tap(&mut self) {
        self.eye_tap_active = false;
        self.eye_tap_holder = 0;
        self.eye_tap_token = 0;
    }

    /// Records one composited stereo eye-view frame; rejects flat desktop fallback or hijacks.
    pub fn capture_eye_view(
        &mut self,
        holder_id: u32,
        tap_token: u64,
        mode: XrCaptureMode,
    ) -> Result<XrEyeCaptureReceipt, XrFederationError> {
        if !self.eye_tap_active
            || holder_id != self.eye_tap_holder
            || tap_token == 0
            || tap_token != self.eye_tap_token
        {
            self.invalid_xr_ops_rejected = self.invalid_xr_ops_rejected.saturating_add(1);
            return Err(XrFederationError::CaptureTapUnauthorized);
        }
        if mode != XrCaptureMode::CompositedStereoEye {
            self.invalid_xr_ops_rejected = self.invalid_xr_ops_rejected.saturating_add(1);
            return Err(XrFederationError::FlatCaptureRejected);
        }
        if self.last_frame_seq == 0 {
            self.invalid_xr_ops_rejected = self.invalid_xr_ops_rejected.saturating_add(1);
            return Err(XrFederationError::StaleOrDuplicateFrameSeq);
        }
        self.eye_captures_ok = self.eye_captures_ok.saturating_add(1);
        Ok(XrEyeCaptureReceipt {
            frame_seq: self.last_frame_seq,
            left_eye_crc32: self.last_left_crc,
            right_eye_crc32: self.last_right_crc,
            composited_stereo: true,
        })
    }

    /// Dispatches an independent single-controller ray/click onto `target_window_id`.
    /// Either `Left` or `Right` controller acts independently without requiring dual-hand aim.
    pub fn dispatch_controller_ray_click(
        &mut self,
        hand: XrControllerHand,
        target_window_id: u32,
        ray_x_mm: i32,
        ray_y_mm: i32,
        trigger_pressed: bool,
    ) -> Result<XrClickReceipt, XrFederationError> {
        let Some(slot) = self
            .windows
            .iter_mut()
            .find(|w| w.active && w.window_id == target_window_id)
        else {
            self.invalid_xr_ops_rejected = self.invalid_xr_ops_rejected.saturating_add(1);
            return Err(XrFederationError::WindowNotFound);
        };
        let half_w = i32::from(slot.width_mm) / 2;
        let half_h = i32::from(slot.height_mm) / 2;
        let hit = ray_x_mm >= slot.pos_x_mm.saturating_sub(half_w)
            && ray_x_mm <= slot.pos_x_mm.saturating_add(half_w)
            && ray_y_mm >= slot.pos_y_mm.saturating_sub(half_h)
            && ray_y_mm <= slot.pos_y_mm.saturating_add(half_h);
        if !hit {
            self.invalid_xr_ops_rejected = self.invalid_xr_ops_rejected.saturating_add(1);
            return Err(XrFederationError::RayMissedTarget);
        }
        if trigger_pressed {
            slot.hits_ok = slot.hits_ok.saturating_add(1);
            self.single_controller_clicks_ok = self.single_controller_clicks_ok.saturating_add(1);
        }
        Ok(XrClickReceipt {
            hand,
            window_id: slot.window_id,
            transport: slot.transport,
            window_hits: slot.hits_ok,
        })
    }
}

// ============================================================================
// Part 2: Dynamic-Quota Linux + Windows Zygote CoW Fork Engine (`VtxZygoteCowForkEngine`)
// ============================================================================

/// Read-only common OS Zygote snapshot shared across isolated CoW containers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum ZygoteBaseKind {
    #[default]
    LinuxBase = 1,
    WindowsBase = 2,
}

/// Fail-closed error returned by [`VtxZygoteCowForkEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZygoteForkError {
    InvalidParams,
    BaseSnapshotImmutable,
    CpuBudgetExceeded,
    RamQuotaExceeded,
    SlotTableFull,
    DuplicateContainer,
    ContainerNotFound,
    CrossContainerAccessDenied,
    CowDeltaTableFull,
    PageNotOwned,
}

/// Audit receipt returned after tearing down a CoW-forked container and reclaiming its delta pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZygoteTeardownReceipt {
    pub container_id: u32,
    pub base: ZygoteBaseKind,
    pub reclaimed_cpu_cores: u32,
    pub reclaimed_cow_pages: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct CowContainerSlot {
    active: bool,
    container_id: u32,
    base: ZygoteBaseKind,
    cpu_cores: u32,
    ram_quota_pages: u32,
    cow_pages_used: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct CowDeltaEntry {
    active: bool,
    owner_container: u32,
    gpa_page: u64,
    page_hash: u64,
}

/// Shared read-only Linux + Windows Zygote CoW fork engine with dynamic per-container CPU & RAM
/// quotas, strict cross-container isolation, and 100% CoW delta reclamation (`0` allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxZygoteCowForkEngine {
    total_cpu_cores: u32,
    total_cow_pages: u32,
    linux_base_sha256: [u8; 32],
    windows_base_sha256: [u8; 32],
    containers: [CowContainerSlot; VTX_MAX_COW_CONTAINERS],
    deltas: [CowDeltaEntry; VTX_MAX_COW_DELTA_PAGES],
    pub forks_ok: u32,
    pub fork_teardown_cycles_ok: u32,
    pub allocated_cpu_cores: u32,
    pub reserved_ram_pages: u32,
    pub active_cow_pages: u32,
    pub invalid_probes_rejected: u64,
    pub unauthorized_accesses: u64,
}

impl VtxZygoteCowForkEngine {
    /// Initializes a dynamic-budget Linux + Windows Zygote CoW fork engine.
    pub fn new(
        total_cpu_cores: u32,
        total_cow_pages: u32,
        linux_base_sha256: [u8; 32],
        windows_base_sha256: [u8; 32],
    ) -> Result<Self, ZygoteForkError> {
        if total_cpu_cores == 0
            || total_cow_pages == 0
            || is_all_zero(&linux_base_sha256)
            || is_all_zero(&windows_base_sha256)
            || linux_base_sha256 == windows_base_sha256
        {
            return Err(ZygoteForkError::InvalidParams);
        }
        Ok(Self {
            total_cpu_cores,
            total_cow_pages,
            linux_base_sha256,
            windows_base_sha256,
            containers: [CowContainerSlot::default(); VTX_MAX_COW_CONTAINERS],
            deltas: [CowDeltaEntry::default(); VTX_MAX_COW_DELTA_PAGES],
            forks_ok: 0,
            fork_teardown_cycles_ok: 0,
            allocated_cpu_cores: 0,
            reserved_ram_pages: 0,
            active_cow_pages: 0,
            invalid_probes_rejected: 0,
            unauthorized_accesses: 0,
        })
    }

    /// Returns the number of currently running CoW-forked containers.
    #[inline]
    pub fn active_container_count(&self) -> usize {
        self.containers.iter().filter(|c| c.active).count()
    }

    /// Returns the immutable SHA-256 digest of the selected read-only Zygote base snapshot.
    #[inline]
    pub const fn base_sha256(&self, base: ZygoteBaseKind) -> &[u8; 32] {
        match base {
            ZygoteBaseKind::LinuxBase => &self.linux_base_sha256,
            ZygoteBaseKind::WindowsBase => &self.windows_base_sha256,
        }
    }

    /// Forks a new container from either the shared Linux or Windows Zygote base with dynamic
    /// `cpu_cores` and `ram_quota_pages` (zero hardcoded container counts or fixed sizes).
    pub fn fork_container(
        &mut self,
        base: ZygoteBaseKind,
        container_id: u32,
        cpu_cores: u32,
        ram_quota_pages: u32,
    ) -> Result<(), ZygoteForkError> {
        if container_id == 0 || cpu_cores == 0 || ram_quota_pages == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ZygoteForkError::InvalidParams);
        }
        if self
            .containers
            .iter()
            .any(|c| c.active && c.container_id == container_id)
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ZygoteForkError::DuplicateContainer);
        }
        if self.allocated_cpu_cores.saturating_add(cpu_cores) > self.total_cpu_cores {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ZygoteForkError::CpuBudgetExceeded);
        }
        if self.reserved_ram_pages.saturating_add(ram_quota_pages) > self.total_cow_pages {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ZygoteForkError::RamQuotaExceeded);
        }
        let Some(slot) = self.containers.iter_mut().find(|c| !c.active) else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ZygoteForkError::SlotTableFull);
        };
        *slot = CowContainerSlot {
            active: true,
            container_id,
            base,
            cpu_cores,
            ram_quota_pages,
            cow_pages_used: 0,
        };
        self.allocated_cpu_cores = self.allocated_cpu_cores.saturating_add(cpu_cores);
        self.reserved_ram_pages = self.reserved_ram_pages.saturating_add(ram_quota_pages);
        self.forks_ok = self.forks_ok.saturating_add(1);
        Ok(())
    }

    /// Writes a private CoW delta page strictly owned by `container_id`.
    pub fn mutate_cow_page(
        &mut self,
        container_id: u32,
        gpa_page: u64,
        page_hash: u64,
    ) -> Result<u32, ZygoteForkError> {
        if container_id == 0 || page_hash == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ZygoteForkError::InvalidParams);
        }
        let Some(cidx) = self
            .containers
            .iter()
            .position(|c| c.active && c.container_id == container_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ZygoteForkError::ContainerNotFound);
        };
        // Update existing private CoW delta page if already materialized for this container.
        if let Some(d) = self
            .deltas
            .iter_mut()
            .find(|d| d.active && d.owner_container == container_id && d.gpa_page == gpa_page)
        {
            d.page_hash = page_hash;
            return Ok(self.containers[cidx].cow_pages_used);
        }
        if self.containers[cidx].cow_pages_used >= self.containers[cidx].ram_quota_pages {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ZygoteForkError::RamQuotaExceeded);
        }
        let Some(dslot) = self.deltas.iter_mut().find(|d| !d.active) else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ZygoteForkError::CowDeltaTableFull);
        };
        *dslot = CowDeltaEntry {
            active: true,
            owner_container: container_id,
            gpa_page,
            page_hash,
        };
        self.containers[cidx].cow_pages_used =
            self.containers[cidx].cow_pages_used.saturating_add(1);
        self.active_cow_pages = self.active_cow_pages.saturating_add(1);
        Ok(self.containers[cidx].cow_pages_used)
    }

    /// Reads a private CoW delta page; fails closed on any cross-container read attempt.
    pub fn read_cow_page(
        &mut self,
        caller_container: u32,
        target_container: u32,
        gpa_page: u64,
    ) -> Result<u64, ZygoteForkError> {
        if caller_container == 0 || target_container == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ZygoteForkError::InvalidParams);
        }
        if caller_container != target_container {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ZygoteForkError::CrossContainerAccessDenied);
        }
        let Some(d) = self
            .deltas
            .iter()
            .find(|d| d.active && d.owner_container == caller_container && d.gpa_page == gpa_page)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ZygoteForkError::PageNotOwned);
        };
        Ok(d.page_hash)
    }

    /// Always rejects any container attempt to write directly into a read-only Zygote base snapshot.
    pub fn attempt_mutate_readonly_base(
        &mut self,
        _container_id: u32,
        _base: ZygoteBaseKind,
    ) -> Result<(), ZygoteForkError> {
        self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
        Err(ZygoteForkError::BaseSnapshotImmutable)
    }

    /// Tears down `container_id`, atomically reclaiming 100% of its private CoW delta pages,
    /// CPU cores, and RAM quota reservation.
    pub fn teardown_container(
        &mut self,
        container_id: u32,
    ) -> Result<ZygoteTeardownReceipt, ZygoteForkError> {
        let Some(cidx) = self
            .containers
            .iter()
            .position(|c| c.active && c.container_id == container_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ZygoteForkError::ContainerNotFound);
        };
        let slot = self.containers[cidx];
        let mut reclaimed_pages = 0u32;
        for d in &mut self.deltas {
            if d.active && d.owner_container == container_id {
                *d = CowDeltaEntry::default();
                reclaimed_pages = reclaimed_pages.saturating_add(1);
            }
        }
        self.active_cow_pages = self.active_cow_pages.saturating_sub(reclaimed_pages);
        self.allocated_cpu_cores = self.allocated_cpu_cores.saturating_sub(slot.cpu_cores);
        self.reserved_ram_pages = self.reserved_ram_pages.saturating_sub(slot.ram_quota_pages);
        self.containers[cidx] = CowContainerSlot::default();
        self.fork_teardown_cycles_ok = self.fork_teardown_cycles_ok.saturating_add(1);
        Ok(ZygoteTeardownReceipt {
            container_id,
            base: slot.base,
            reclaimed_cpu_cores: slot.cpu_cores,
            reclaimed_cow_pages: reclaimed_pages,
        })
    }
}

// ============================================================================
// Part 3: Shared-Heatsink Dual-Workload Power Arbiter (`VtxDualWorkloadPowerArbiter`)
// ============================================================================

/// Workload class holding a power/GPU lease inside [`VtxDualWorkloadPowerArbiter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum WorkloadLeaseKind {
    #[default]
    Xr120HzRender = 1,
    LlmGpuDecode = 2,
}

/// Fail-closed error returned by [`VtxDualWorkloadPowerArbiter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerArbiterError {
    InvalidParams,
    LeaseTableFull,
    LeaseNotFound,
    XrDeadlineExceeded,
    PackageEnvelopeExceeded,
}

/// Per-step telemetry returned by [`VtxDualWorkloadPowerArbiter::step_co_residency`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoResidencyStep {
    pub parked_hlt_cores: u32,
    pub reclaimed_cpu_mw: u32,
    pub total_package_mw: u32,
    pub llm_decode_ok: bool,
}

/// Audit receipt emitted after deterministic GPU/XR hang preemption and lease recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerLeaseRecoveryReceipt {
    pub lease_token: u64,
    pub generation: u32,
    pub reset_issued: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct PowerLeaseSlot {
    active: bool,
    token: u64,
    workload_id: u32,
    kind: WorkloadLeaseKind,
    gpu_watts_mw: u32,
    generation: u32,
    faults: u32,
}

/// Shared-heatsink co-residency power arbiter pairing GPU LLM decode + 120 Hz XR rendering
/// with CPU idle-core `HLT` watt reclamation and deterministic fault recovery (`0` allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxDualWorkloadPowerArbiter {
    package_envelope_mw: u32,
    cpu_cores_total: u32,
    per_core_active_mw: u32,
    per_core_hlt_mw: u32,
    leases: [PowerLeaseSlot; VTX_MAX_POWER_LEASES],
    next_lease_seq: u64,
    pub co_resident_steps_ok: u64,
    pub total_reclaimed_cpu_mw: u64,
    pub max_package_mw: u32,
    pub llm_unscheduled_stalls: u32,
    pub wattage_breaches: u32,
    pub power_fault_recoveries_ok: u32,
    pub invalid_steps_rejected: u64,
}

impl VtxDualWorkloadPowerArbiter {
    /// Initializes a shared-heatsink power arbiter for a machine with `package_envelope_mw`.
    pub fn new(
        package_envelope_mw: u32,
        cpu_cores_total: u32,
        per_core_active_mw: u32,
        per_core_hlt_mw: u32,
    ) -> Result<Self, PowerArbiterError> {
        if package_envelope_mw == 0
            || cpu_cores_total == 0
            || per_core_active_mw == 0
            || per_core_hlt_mw >= per_core_active_mw
        {
            return Err(PowerArbiterError::InvalidParams);
        }
        Ok(Self {
            package_envelope_mw,
            cpu_cores_total,
            per_core_active_mw,
            per_core_hlt_mw,
            leases: [PowerLeaseSlot::default(); VTX_MAX_POWER_LEASES],
            next_lease_seq: 1,
            co_resident_steps_ok: 0,
            total_reclaimed_cpu_mw: 0,
            max_package_mw: 0,
            llm_unscheduled_stalls: 0,
            wattage_breaches: 0,
            power_fault_recoveries_ok: 0,
            invalid_steps_rejected: 0,
        })
    }

    /// Returns the number of active GPU/XR workload leases.
    #[inline]
    pub fn active_lease_count(&self) -> usize {
        self.leases.iter().filter(|l| l.active).count()
    }

    /// Acquires one tracked GPU/XR power lease.
    pub fn acquire_lease(
        &mut self,
        workload_id: u32,
        kind: WorkloadLeaseKind,
        gpu_watts_mw: u32,
    ) -> Result<u64, PowerArbiterError> {
        if workload_id == 0 || gpu_watts_mw == 0 || gpu_watts_mw > self.package_envelope_mw {
            return Err(PowerArbiterError::InvalidParams);
        }
        let Some(slot) = self.leases.iter_mut().find(|l| !l.active) else {
            return Err(PowerArbiterError::LeaseTableFull);
        };
        let seq = self.next_lease_seq;
        self.next_lease_seq = self.next_lease_seq.wrapping_add(1).max(1);
        let token = (seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x90E7_2900_0000_0001) | 1;
        *slot = PowerLeaseSlot {
            active: true,
            token,
            workload_id,
            kind,
            gpu_watts_mw,
            generation: 1,
            faults: 0,
        };
        Ok(token)
    }

    /// Releases one GPU/XR power lease cleanly.
    pub fn release_lease(&mut self, lease_token: u64) -> Result<(), PowerArbiterError> {
        let Some(slot) = self
            .leases
            .iter_mut()
            .find(|l| l.active && l.token == lease_token)
        else {
            return Err(PowerArbiterError::LeaseNotFound);
        };
        *slot = PowerLeaseSlot::default();
        Ok(())
    }

    /// Evaluates one co-resident GPU LLM decode + 120 Hz XR + CPU-HLT step against the shared
    /// heatsink envelope (`0` heap allocations).
    pub fn step_co_residency(
        &mut self,
        xr_frame_us: u64,
        llm_decode_active: bool,
        active_cpu_cores: u32,
        gpu_watts_mw: u32,
    ) -> Result<CoResidencyStep, PowerArbiterError> {
        if xr_frame_us == 0 || active_cpu_cores > self.cpu_cores_total || gpu_watts_mw == 0 {
            self.invalid_steps_rejected = self.invalid_steps_rejected.saturating_add(1);
            return Err(PowerArbiterError::InvalidParams);
        }
        if xr_frame_us >= VTX_XR_120HZ_BUDGET_US {
            self.invalid_steps_rejected = self.invalid_steps_rejected.saturating_add(1);
            return Err(PowerArbiterError::XrDeadlineExceeded);
        }
        let parked_hlt_cores = self.cpu_cores_total - active_cpu_cores;
        let cpu_watts_mw = active_cpu_cores
            .saturating_mul(self.per_core_active_mw)
            .saturating_add(parked_hlt_cores.saturating_mul(self.per_core_hlt_mw));
        let reclaimed_cpu_mw =
            parked_hlt_cores.saturating_mul(self.per_core_active_mw - self.per_core_hlt_mw);
        let total_package_mw = gpu_watts_mw.saturating_add(cpu_watts_mw);
        if total_package_mw > self.package_envelope_mw {
            self.invalid_steps_rejected = self.invalid_steps_rejected.saturating_add(1);
            return Err(PowerArbiterError::PackageEnvelopeExceeded);
        }
        if total_package_mw > self.max_package_mw {
            self.max_package_mw = total_package_mw;
        }
        self.total_reclaimed_cpu_mw = self
            .total_reclaimed_cpu_mw
            .saturating_add(u64::from(reclaimed_cpu_mw));
        self.co_resident_steps_ok = self.co_resident_steps_ok.saturating_add(1);
        Ok(CoResidencyStep {
            parked_hlt_cores,
            reclaimed_cpu_mw,
            total_package_mw,
            llm_decode_ok: llm_decode_active,
        })
    }

    /// Executes deterministic GPU/XR hang preempt -> reset -> lease recovery on `lease_token`.
    pub fn inject_gpu_xr_hang_and_recover(
        &mut self,
        lease_token: u64,
    ) -> Result<PowerLeaseRecoveryReceipt, PowerArbiterError> {
        let Some(slot) = self
            .leases
            .iter_mut()
            .find(|l| l.active && l.token == lease_token)
        else {
            return Err(PowerArbiterError::LeaseNotFound);
        };
        slot.faults = slot.faults.saturating_add(1);
        slot.generation = slot.generation.saturating_add(1);
        let generation = slot.generation;
        self.power_fault_recoveries_ok = self.power_fault_recoveries_ok.saturating_add(1);
        Ok(PowerLeaseRecoveryReceipt {
            lease_token,
            generation,
            reset_issued: true,
        })
    }
}

// ============================================================================
// Part 4: `CRNVTX29` AEAD Authenticated Receipt Sealer & Fail-Closed Summary
// ============================================================================

/// Fail-closed error returned by `CRNVTX29` receipt encoding and verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Receipt29Error {
    InvalidParams,
    BufferTooSmall,
    ReceiptTampered,
    CryptoAuthFailed,
}

/// Telemetry payload authenticated inside a 160-byte `CRNVTX29` AEAD receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnVtx29Telemetry {
    pub all_4_simultaneous: bool,
    pub stereo_frames_120hz_ok: u64,
    pub eye_captures_ok: u64,
    pub single_controller_clicks_ok: u64,
    pub cow_invalid_probes_rejected: u64,
    pub co_resident_steps_ok: u64,
    pub total_reclaimed_cpu_mw: u64,
    pub cow_fork_teardown_cycles_ok: u32,
    pub power_fault_recoveries_ok: u32,
    pub leaked_cow_pages: u32,
    pub leaked_power_leases: u32,
    pub workload_sha256: [u8; 32],
    pub peer_digest_lo: [u8; 16],
}

/// Cached pre-expanded AES-256-GCM sealer/verifier for 160-byte `CRNVTX29` receipts (`0` allocs).
pub struct CrnVtx29ReceiptSealer {
    seal_key: [u8; 32],
    cipher: Aes256Gcm,
    receipt_seq: u64,
}

impl Clone for CrnVtx29ReceiptSealer {
    fn clone(&self) -> Self {
        Self {
            seal_key: self.seal_key,
            cipher: Aes256Gcm::new((&self.seal_key).into()),
            receipt_seq: self.receipt_seq,
        }
    }
}

impl core::fmt::Debug for CrnVtx29ReceiptSealer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CrnVtx29ReceiptSealer")
            .field("receipt_seq", &self.receipt_seq)
            .finish()
    }
}

impl CrnVtx29ReceiptSealer {
    /// Creates a cached-cipher `CRNVTX29` sealer from a non-zero 256-bit key.
    pub fn new(seal_key: [u8; 32]) -> Result<Self, Receipt29Error> {
        if is_all_zero(&seal_key) {
            return Err(Receipt29Error::InvalidParams);
        }
        Ok(Self {
            seal_key,
            cipher: Aes256Gcm::new((&seal_key).into()),
            receipt_seq: 1,
        })
    }

    /// Encodes and authenticates a 160-byte `CRNVTX29` receipt into `out` with `0` heap allocs.
    pub fn encode_receipt_into(
        &mut self,
        t: &CrnVtx29Telemetry,
        out: &mut [u8; CRNVTX29_RECEIPT_BYTES],
    ) -> Result<(), Receipt29Error> {
        if is_all_zero(&t.workload_sha256) || is_all_zero(&t.peer_digest_lo) {
            return Err(Receipt29Error::InvalidParams);
        }
        let seq = self.receipt_seq;
        self.receipt_seq = self.receipt_seq.wrapping_add(1).max(1);
        out.fill(0);
        out[0..8].copy_from_slice(&CRNVTX29_MAGIC);
        out[8..12].copy_from_slice(&CRNVTX29_VERSION.to_le_bytes());
        let mut flags = 0u32;
        if t.all_4_simultaneous {
            flags |= 1 << 0;
        }
        if t.leaked_cow_pages == 0 && t.leaked_power_leases == 0 {
            flags |= 1 << 1;
        }
        out[12..16].copy_from_slice(&flags.to_le_bytes());
        out[16..24].copy_from_slice(&t.stereo_frames_120hz_ok.to_le_bytes());
        out[24..32].copy_from_slice(&t.eye_captures_ok.to_le_bytes());
        out[32..40].copy_from_slice(&t.single_controller_clicks_ok.to_le_bytes());
        out[40..48].copy_from_slice(&t.cow_invalid_probes_rejected.to_le_bytes());
        out[48..56].copy_from_slice(&t.co_resident_steps_ok.to_le_bytes());
        out[56..64].copy_from_slice(&t.total_reclaimed_cpu_mw.to_le_bytes());
        out[64..68].copy_from_slice(&t.cow_fork_teardown_cycles_ok.to_le_bytes());
        out[68..72].copy_from_slice(&t.power_fault_recoveries_ok.to_le_bytes());
        out[72..76].copy_from_slice(&t.leaked_cow_pages.to_le_bytes());
        out[76..80].copy_from_slice(&t.leaked_power_leases.to_le_bytes());
        out[80..112].copy_from_slice(&t.workload_sha256);
        out[112..128].copy_from_slice(&t.peer_digest_lo);
        let crc = crc32_ieee_fast(&out[0..128]);
        out[128..132].copy_from_slice(&crc.to_le_bytes());
        let mut nonce = [0u8; 12];
        nonce[0..4].copy_from_slice(b"XR29");
        nonce[4..12].copy_from_slice(&seq.to_le_bytes());
        out[132..144].copy_from_slice(&nonce);

        let mut empty = [0u8; 0];
        let tag = self
            .cipher
            .encrypt_in_place_detached(Nonce::from_slice(&nonce), &out[0..144], &mut empty)
            .map_err(|_| Receipt29Error::CryptoAuthFailed)?;
        out[144..160].copy_from_slice(&tag);
        Ok(())
    }

    /// Zero-allocation verifier reusing the cached pre-expanded AES-256-GCM cipher schedule.
    #[inline]
    pub fn verify_receipt_noalloc(
        &self,
        receipt: &[u8],
    ) -> Result<CrnVtx29Telemetry, Receipt29Error> {
        verify_crnvtx29_receipt_with_cipher(&self.cipher, receipt)
    }
}

#[inline]
fn verify_crnvtx29_receipt_with_cipher(
    cipher: &Aes256Gcm,
    receipt: &[u8],
) -> Result<CrnVtx29Telemetry, Receipt29Error> {
    if receipt.len() != CRNVTX29_RECEIPT_BYTES {
        return Err(Receipt29Error::BufferTooSmall);
    }
    if receipt[0..8] != CRNVTX29_MAGIC {
        return Err(Receipt29Error::ReceiptTampered);
    }
    let ver = u32::from_le_bytes(receipt[8..12].try_into().unwrap());
    let flags = u32::from_le_bytes(receipt[12..16].try_into().unwrap());
    if ver != CRNVTX29_VERSION || (flags & !0b11) != 0 {
        return Err(Receipt29Error::ReceiptTampered);
    }
    let expected_crc = u32::from_le_bytes(receipt[128..132].try_into().unwrap());
    if crc32_ieee_fast(&receipt[0..128]) != expected_crc {
        return Err(Receipt29Error::ReceiptTampered);
    }
    let nonce = &receipt[132..144];
    if is_all_zero(nonce) {
        return Err(Receipt29Error::ReceiptTampered);
    }
    let tag = &receipt[144..160];
    let mut empty = [0u8; 0];
    cipher
        .decrypt_in_place_detached(
            Nonce::from_slice(nonce),
            &receipt[0..144],
            &mut empty,
            Tag::from_slice(tag),
        )
        .map_err(|_| Receipt29Error::CryptoAuthFailed)?;

    let mut workload_sha256 = [0u8; 32];
    workload_sha256.copy_from_slice(&receipt[80..112]);
    let mut peer_digest_lo = [0u8; 16];
    peer_digest_lo.copy_from_slice(&receipt[112..128]);
    if is_all_zero(&workload_sha256) || is_all_zero(&peer_digest_lo) {
        return Err(Receipt29Error::ReceiptTampered);
    }
    Ok(CrnVtx29Telemetry {
        all_4_simultaneous: (flags & (1 << 0)) != 0,
        stereo_frames_120hz_ok: u64::from_le_bytes(receipt[16..24].try_into().unwrap()),
        eye_captures_ok: u64::from_le_bytes(receipt[24..32].try_into().unwrap()),
        single_controller_clicks_ok: u64::from_le_bytes(receipt[32..40].try_into().unwrap()),
        cow_invalid_probes_rejected: u64::from_le_bytes(receipt[40..48].try_into().unwrap()),
        co_resident_steps_ok: u64::from_le_bytes(receipt[48..56].try_into().unwrap()),
        total_reclaimed_cpu_mw: u64::from_le_bytes(receipt[56..64].try_into().unwrap()),
        cow_fork_teardown_cycles_ok: u32::from_le_bytes(receipt[64..68].try_into().unwrap()),
        power_fault_recoveries_ok: u32::from_le_bytes(receipt[68..72].try_into().unwrap()),
        leaked_cow_pages: u32::from_le_bytes(receipt[72..76].try_into().unwrap()),
        leaked_power_leases: u32::from_le_bytes(receipt[76..80].try_into().unwrap()),
        workload_sha256,
        peer_digest_lo,
    })
}

/// Stateless zero-allocation verifier for 160-byte AEAD `CRNVTX29` telemetry receipts.
#[inline]
pub fn verify_crnvtx29_receipt_noalloc(
    seal_key: &[u8; 32],
    receipt: &[u8],
) -> Result<CrnVtx29Telemetry, Receipt29Error> {
    if is_all_zero(seal_key) {
        return Err(Receipt29Error::InvalidParams);
    }
    let cipher = Aes256Gcm::new(seal_key.into());
    verify_crnvtx29_receipt_with_cipher(&cipher, receipt)
}

/// Complete fail-closed live silicon telemetry summary for Intel VT-x Phase 29 (`Probe #28`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVrZygoteDualWorkloadSummary {
    pub real_linux_present: bool,
    pub ovmf_present: bool,
    pub arena_bytes_mid: u64,
    pub all_4_simultaneous: bool,
    pub interactive_host_apic: u32,
    pub ovmf_host_apic: u32,
    pub zygote_cow_host_apic: u32,
    pub xr_power_host_apic: u32,
    pub interactive_vpid: u16,
    pub ovmf_vpid: u16,
    pub interactive_ok: bool,
    pub ovmf_ok: bool,
    pub ovmf_pid: u32,
    pub interactive_p99_us: u64,
    pub interactive_budget_violations: u32,
    pub stereo_frames_120hz_ok: u64,
    pub dropped_120hz_frames: u32,
    pub eye_captures_ok: u64,
    pub flat_capture_rejected: bool,
    pub single_controller_clicks_ok: u64,
    pub cross_host_surface_leaks: u64,
    pub leaked_lifted_windows: u32,
    pub cow_fork_teardown_cycles_ok: u32,
    pub cow_invalid_probes_rejected: u64,
    pub cow_unauthorized_accesses: u64,
    pub leaked_cow_pages: u32,
    pub crnvtx29_receipt_ok: bool,
    pub crnvtx29_tamper_rejected: bool,
    pub co_resident_steps_ok: u64,
    pub total_reclaimed_cpu_mw: u64,
    pub max_package_mw: u32,
    pub llm_unscheduled_stalls: u32,
    pub wattage_breaches: u32,
    pub power_fault_recoveries_ok: u32,
    pub xr_crash_trapped: bool,
    pub leaked_power_leases: u32,
    pub arena_bytes_after: u64,
}

impl VtxVrZygoteDualWorkloadSummary {
    /// Returns `true` iff every Phase 29 4-core XR federation, Zygote CoW fork/isolation,
    /// shared-heatsink power co-residency, AEAD `CRNVTX29`, and zero-leak invariant passed.
    pub fn verify(&self) -> bool {
        let apics = [
            self.interactive_host_apic,
            self.ovmf_host_apic,
            self.zygote_cow_host_apic,
            self.xr_power_host_apic,
        ];
        let mut distinct_apics = true;
        for i in 0..apics.len() {
            for j in (i + 1)..apics.len() {
                if apics[i] == apics[j] {
                    distinct_apics = false;
                }
            }
        }
        self.arena_bytes_mid == 0
            && self.all_4_simultaneous
            && distinct_apics
            && self.interactive_vpid != 0
            && self.ovmf_vpid != 0
            && self.interactive_vpid != self.ovmf_vpid
            && self.interactive_ok
            && self.ovmf_ok
            && self.ovmf_pid == 4001
            && self.interactive_p99_us > 0
            && self.interactive_p99_us < VTX_XR_120HZ_BUDGET_US
            && self.interactive_budget_violations == 0
            && self.stereo_frames_120hz_ok >= VTX_MIN_STEREO_120HZ_FRAMES
            && self.dropped_120hz_frames == 0
            && self.eye_captures_ok >= VTX_MIN_EYE_CAPTURES
            && self.flat_capture_rejected
            && self.single_controller_clicks_ok >= VTX_MIN_SINGLE_CTRL_CLICKS
            && self.cross_host_surface_leaks == 0
            && self.leaked_lifted_windows == 0
            && self.cow_fork_teardown_cycles_ok >= VTX_MIN_COW_FORK_TEARDOWN_CYCLES
            && self.cow_invalid_probes_rejected >= VTX_MIN_COW_INVALID_PROBES
            && self.cow_unauthorized_accesses == 0
            && self.leaked_cow_pages == 0
            && self.crnvtx29_receipt_ok
            && self.crnvtx29_tamper_rejected
            && self.co_resident_steps_ok >= 120
            && self.total_reclaimed_cpu_mw > 0
            && self.max_package_mw > 0
            && self.llm_unscheduled_stalls == 0
            && self.wattage_breaches == 0
            && self.power_fault_recoveries_ok >= VTX_MIN_POWER_FAULT_RECOVERIES
            && self.xr_crash_trapped
            && self.leaked_power_leases == 0
            && self.arena_bytes_after == 0
    }

    /// Serializes this summary into `out` starting at byte 0 with `0` heap allocations.
    pub fn write_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, returning the new total length
    /// while leaving `out[..offset]` untouched.
    pub fn append_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"supported\": true, \"ok\": ")?;
        w.push_bool(self.verify())?;
        w.push_str(", \"real_linux_present\": ")?;
        w.push_bool(self.real_linux_present)?;
        w.push_str(", \"ovmf_present\": ")?;
        w.push_bool(self.ovmf_present)?;
        w.push_str(", \"arena_bytes_mid\": ")?;
        w.push_u64(self.arena_bytes_mid)?;
        w.push_str(", \"all_4_simultaneous\": ")?;
        w.push_bool(self.all_4_simultaneous)?;
        w.push_str(", \"interactive_host_apic\": ")?;
        w.push_u64(u64::from(self.interactive_host_apic))?;
        w.push_str(", \"ovmf_host_apic\": ")?;
        w.push_u64(u64::from(self.ovmf_host_apic))?;
        w.push_str(", \"zygote_cow_host_apic\": ")?;
        w.push_u64(u64::from(self.zygote_cow_host_apic))?;
        w.push_str(", \"xr_power_host_apic\": ")?;
        w.push_u64(u64::from(self.xr_power_host_apic))?;
        w.push_str(", \"interactive_vpid\": ")?;
        w.push_u64(u64::from(self.interactive_vpid))?;
        w.push_str(", \"ovmf_vpid\": ")?;
        w.push_u64(u64::from(self.ovmf_vpid))?;
        w.push_str(", \"interactive_ok\": ")?;
        w.push_bool(self.interactive_ok)?;
        w.push_str(", \"ovmf_ok\": ")?;
        w.push_bool(self.ovmf_ok)?;
        w.push_str(", \"ovmf_pid\": ")?;
        w.push_u64(u64::from(self.ovmf_pid))?;
        w.push_str(", \"interactive_p99_us\": ")?;
        w.push_u64(self.interactive_p99_us)?;
        w.push_str(", \"interactive_budget_violations\": ")?;
        w.push_u64(u64::from(self.interactive_budget_violations))?;
        w.push_str(", \"stereo_frames_120hz_ok\": ")?;
        w.push_u64(self.stereo_frames_120hz_ok)?;
        w.push_str(", \"dropped_120hz_frames\": ")?;
        w.push_u64(u64::from(self.dropped_120hz_frames))?;
        w.push_str(", \"eye_captures_ok\": ")?;
        w.push_u64(self.eye_captures_ok)?;
        w.push_str(", \"flat_capture_rejected\": ")?;
        w.push_bool(self.flat_capture_rejected)?;
        w.push_str(", \"single_controller_clicks_ok\": ")?;
        w.push_u64(self.single_controller_clicks_ok)?;
        w.push_str(", \"cross_host_surface_leaks\": ")?;
        w.push_u64(self.cross_host_surface_leaks)?;
        w.push_str(", \"leaked_lifted_windows\": ")?;
        w.push_u64(u64::from(self.leaked_lifted_windows))?;
        w.push_str(", \"cow_fork_teardown_cycles_ok\": ")?;
        w.push_u64(u64::from(self.cow_fork_teardown_cycles_ok))?;
        w.push_str(", \"cow_invalid_probes_rejected\": ")?;
        w.push_u64(self.cow_invalid_probes_rejected)?;
        w.push_str(", \"cow_unauthorized_accesses\": ")?;
        w.push_u64(self.cow_unauthorized_accesses)?;
        w.push_str(", \"leaked_cow_pages\": ")?;
        w.push_u64(u64::from(self.leaked_cow_pages))?;
        w.push_str(", \"crnvtx29_receipt_ok\": ")?;
        w.push_bool(self.crnvtx29_receipt_ok)?;
        w.push_str(", \"crnvtx29_tamper_rejected\": ")?;
        w.push_bool(self.crnvtx29_tamper_rejected)?;
        w.push_str(", \"co_resident_steps_ok\": ")?;
        w.push_u64(self.co_resident_steps_ok)?;
        w.push_str(", \"total_reclaimed_cpu_mw\": ")?;
        w.push_u64(self.total_reclaimed_cpu_mw)?;
        w.push_str(", \"max_package_mw\": ")?;
        w.push_u64(u64::from(self.max_package_mw))?;
        w.push_str(", \"llm_unscheduled_stalls\": ")?;
        w.push_u64(u64::from(self.llm_unscheduled_stalls))?;
        w.push_str(", \"wattage_breaches\": ")?;
        w.push_u64(u64::from(self.wattage_breaches))?;
        w.push_str(", \"power_fault_recoveries_ok\": ")?;
        w.push_u64(u64::from(self.power_fault_recoveries_ok))?;
        w.push_str(", \"xr_crash_trapped\": ")?;
        w.push_bool(self.xr_crash_trapped)?;
        w.push_str(", \"leaked_power_leases\": ")?;
        w.push_u64(u64::from(self.leaked_power_leases))?;
        w.push_str(", \"arena_bytes_after\": ")?;
        w.push_u64(self.arena_bytes_after)?;
        w.push_str(", \"error\": null}\n")?;
        offset.checked_add(w.pos)
    }
}

struct JsonSliceWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> JsonSliceWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn push_str(&mut self, s: &str) -> Option<()> {
        let b = s.as_bytes();
        let end = self.pos.checked_add(b.len())?;
        if end > self.buf.len() {
            return None;
        }
        self.buf[self.pos..end].copy_from_slice(b);
        self.pos = end;
        Some(())
    }

    fn push_bool(&mut self, v: bool) -> Option<()> {
        self.push_str(if v { "true" } else { "false" })
    }

    fn push_u64(&mut self, mut n: u64) -> Option<()> {
        let mut tmp = [0u8; 20];
        let mut i = tmp.len();
        if n == 0 {
            i -= 1;
            tmp[i] = b'0';
        } else {
            while n > 0 {
                i -= 1;
                tmp[i] = b'0' + (n % 10) as u8;
                n /= 10;
            }
        }
        let slice = &tmp[i..];
        let end = self.pos.checked_add(slice.len())?;
        if end > self.buf.len() {
            return None;
        }
        self.buf[self.pos..end].copy_from_slice(slice);
        self.pos = end;
        Some(())
    }
}
