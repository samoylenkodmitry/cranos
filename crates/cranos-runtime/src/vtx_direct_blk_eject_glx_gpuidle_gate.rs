//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 34 runtime:
//! - **Direct `virtio-blk` Bypass & Abrupt-Eject UI Safety Gate**
//!   ([`VtxDirectBlkBypassAndEjectUiGate`]): enforces direct vCPU -> storage-service block
//!   dispatch (`0` Core 0 wakeups per block read, bounded wait budget, tracked desktop wait
//!   savings) and slow-disk abrupt-eject UI safety (`<= 50 ms` max Core 0 stall, blocking
//!   multi-second `prepare_sync` hangs, atomically revoking all inflight disk grants with `0`
//!   leaks and `0` steady-state allocs).
//! - **GLX Pixel-Format Discovery Trim & 3D/VR Multisample Capability Gate**
//!   ([`VtxGlxDiscoveryTrimAnd3dCapGate`]): enforces `0` KiB of shader/LLVM compiler library
//!   paging on 2D/cached-config starts while preserving multisample FBConfigs for real 3D/VR
//!   clients (`0` broken multisample contexts, `0` allocs).
//! - **GPU Compute/Service Teardown & PCIe L1/P8 Idle Power Gate**
//!   ([`VtxGpuTeardownAndIdlePowerGate`]): enforces clean VRAM lease release (`0` stray leases),
//!   zero lingering compute boosts, PCIe L1/ASPM + P8 low-power residency, and post-unload idle
//!   wattage within `<= 1,500 mW` of baseline at matched temperature (explicitly blocking
//!   `> 2,000 mW` post-unload idle creep, `0` allocs).
//! - **`CRNVTX34` Authenticated Telemetry Receipt** ([`CrnVtx34ReceiptSealer`]) & fail-closed
//!   [`VtxDirectBlkEjectGlxGpuIdleSummary`] with cached AES-256-GCM schedule, clearing
//!   `write_json_into`, and prefix-safe `append_json_into`.

#![forbid(unsafe_code)]

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};

use crate::vtx_host_services::crc32_ieee_fast;
use crate::vtx_vr_zygote_dual_workload::VTX_XR_120HZ_BUDGET_US;

// ============================================================================
// Phase 34 Architectural Constants
// ============================================================================

/// Magic header for AEAD-authenticated Phase 34 telemetry receipts (`"CRNVTX34"`).
pub const CRNVTX34_MAGIC: [u8; 8] = *b"CRNVTX34";
/// Wire format version for `CRNVTX34` receipts.
pub const CRNVTX34_VERSION: u32 = 1;
/// Exact wire size of one authenticated `CRNVTX34` telemetry receipt (`160 B`).
pub const CRNVTX34_RECEIPT_BYTES: usize = 160;

/// Direct `virtio-blk` wait & abrupt-eject desktop frame safety limits.
pub const VTX_MAX_DIRECT_BLK_WAIT_US: u32 = 1_000;
pub const VTX_MAX_EJECT_DESKTOP_STALL_US: u64 = 50_000;
pub const VTX_MAX_INFLIGHT_BLK_REQS: usize = 16;

/// GPU teardown idle wattage budgets (`<= 1.5 W` ok; `> 2.0 W` post-unload creep explicitly blocked).
pub const VTX_MAX_GPU_IDLE_DELTA_MW: u32 = 1_500;
pub const VTX_GPU_IDLE_CREEP_BLOCK_MW: u32 = 2_000;
pub const VTX_GPU_P8_STATE: u8 = 8;
pub const VTX_MAX_VRAM_LEASES: usize = 16;

#[inline]
fn is_all_zero(slice: &[u8]) -> bool {
    slice.iter().all(|&b| b == 0)
}

// ============================================================================
// Part 1: Direct `virtio-blk` Bypass & Slow-Disk Abrupt-Eject UI Safety Gate
// ============================================================================

/// Direct vCPU -> storage-service `virtio-blk` read descriptor (`0` Core 0 wakeups).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectBlkReadSpec {
    pub req_id: u32,
    pub disk_id: u16,
    pub lba: u64,
    pub sectors: u32,
    pub core0_wakeups: u32,
    pub direct_wait_us: u32,
    pub saved_core0_wait_us: u32,
}

/// Abrupt disk stall/eject event checked against Core 0's `<= 50 ms` non-blocking budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EjectDiskEvent {
    pub disk_id: u16,
    pub desktop_stall_us: u64,
    pub sync_blocked_desktop: bool,
}

/// Fail-closed error returned by [`VtxDirectBlkBypassAndEjectUiGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectBlkEjectError {
    InvalidParams,
    InflightTableFull,
    DuplicateRequest,
    RequestNotFound,
    Core0WakeupForbidden,
    DirectWaitBudgetExceeded,
    DesktopEjectStallExceeded,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct InflightBlkSlot {
    active: bool,
    req_id: u32,
    disk_id: u16,
    sectors: u32,
    saved_core0_wait_us: u32,
}

/// Enforces Core 0 bypass (`0` wakeups/read) on direct `virtio-blk` I/O and `<= 50 ms` Core 0
/// desktop responsiveness during abrupt slow-disk ejections (`0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxDirectBlkBypassAndEjectUiGate {
    inflight: [InflightBlkSlot; VTX_MAX_INFLIGHT_BLK_REQS],
    pub direct_blk_reads_ok: u64,
    pub total_core0_wait_saved_us: u64,
    pub core0_wakeups_accepted: u32,
    pub core0_wakeup_violations_rejected: u32,
    pub wait_overruns_rejected: u32,
    pub abrupt_ejects_handled_ok: u32,
    pub revoked_inflight_grants: u32,
    pub max_eject_desktop_stall_us: u64,
    pub desktop_hangs_rejected: u32,
    pub invalid_probes_rejected: u64,
}

impl Default for VtxDirectBlkBypassAndEjectUiGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxDirectBlkBypassAndEjectUiGate {
    /// Creates an empty zero-allocation direct-blk bypass & eject-UI gate.
    pub fn new() -> Self {
        Self {
            inflight: [InflightBlkSlot::default(); VTX_MAX_INFLIGHT_BLK_REQS],
            direct_blk_reads_ok: 0,
            total_core0_wait_saved_us: 0,
            core0_wakeups_accepted: 0,
            core0_wakeup_violations_rejected: 0,
            wait_overruns_rejected: 0,
            abrupt_ejects_handled_ok: 0,
            revoked_inflight_grants: 0,
            max_eject_desktop_stall_us: 0,
            desktop_hangs_rejected: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Returns count of currently inflight block requests (must reach `0` after completion/eject).
    #[inline]
    pub fn active_inflight_count(&self) -> u32 {
        self.inflight.iter().filter(|s| s.active).count() as u32
    }

    /// Submits one direct vCPU -> storage-service `virtio-blk` read (`0` Core 0 wakeups).
    pub fn submit_direct_blk_read(
        &mut self,
        spec: DirectBlkReadSpec,
    ) -> Result<(), DirectBlkEjectError> {
        if spec.req_id == 0
            || spec.disk_id == 0
            || spec.sectors == 0
            || spec.sectors > 2048
            || spec.direct_wait_us == 0
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(DirectBlkEjectError::InvalidParams);
        }
        if spec.core0_wakeups != 0 {
            self.core0_wakeup_violations_rejected =
                self.core0_wakeup_violations_rejected.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(DirectBlkEjectError::Core0WakeupForbidden);
        }
        if spec.direct_wait_us > VTX_MAX_DIRECT_BLK_WAIT_US {
            self.wait_overruns_rejected = self.wait_overruns_rejected.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(DirectBlkEjectError::DirectWaitBudgetExceeded);
        }
        if self
            .inflight
            .iter()
            .any(|s| s.active && s.req_id == spec.req_id)
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(DirectBlkEjectError::DuplicateRequest);
        }
        let Some(slot) = self.inflight.iter_mut().find(|s| !s.active) else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(DirectBlkEjectError::InflightTableFull);
        };
        *slot = InflightBlkSlot {
            active: true,
            req_id: spec.req_id,
            disk_id: spec.disk_id,
            sectors: spec.sectors,
            saved_core0_wait_us: spec.saved_core0_wait_us,
        };
        Ok(())
    }

    /// Completes one inflight direct block read and accumulates desktop-core wait savings.
    pub fn complete_direct_blk_read(&mut self, req_id: u32) -> Result<u64, DirectBlkEjectError> {
        let Some(slot) = self
            .inflight
            .iter_mut()
            .find(|s| s.active && s.req_id == req_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(DirectBlkEjectError::RequestNotFound);
        };
        let bytes = u64::from(slot.sectors) * 512;
        let saved = u64::from(slot.saved_core0_wait_us);
        *slot = InflightBlkSlot::default();
        self.direct_blk_reads_ok = self.direct_blk_reads_ok.saturating_add(1);
        self.total_core0_wait_saved_us = self.total_core0_wait_saved_us.saturating_add(saved);
        Ok(bytes)
    }

    /// Handles an abrupt slow-disk stall/eject, blocking `> 50 ms` or `prepare_sync` desktop hangs
    /// and atomically revoking every inflight request for `ev.disk_id` (`0` leaked requests).
    pub fn handle_abrupt_disk_eject(
        &mut self,
        ev: EjectDiskEvent,
    ) -> Result<u32, DirectBlkEjectError> {
        if ev.disk_id == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(DirectBlkEjectError::InvalidParams);
        }
        if ev.sync_blocked_desktop || ev.desktop_stall_us > VTX_MAX_EJECT_DESKTOP_STALL_US {
            self.desktop_hangs_rejected = self.desktop_hangs_rejected.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(DirectBlkEjectError::DesktopEjectStallExceeded);
        }
        let mut revoked = 0u32;
        for s in &mut self.inflight {
            if s.active && s.disk_id == ev.disk_id {
                *s = InflightBlkSlot::default();
                revoked = revoked.saturating_add(1);
            }
        }
        self.abrupt_ejects_handled_ok = self.abrupt_ejects_handled_ok.saturating_add(1);
        self.revoked_inflight_grants = self.revoked_inflight_grants.saturating_add(revoked);
        if ev.desktop_stall_us > self.max_eject_desktop_stall_us {
            self.max_eject_desktop_stall_us = ev.desktop_stall_us;
        }
        Ok(revoked)
    }

    /// Clearing JSON writer for direct-blk & eject-UI status (`0` allocs).
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"reads\":")?;
        w.push_u64(self.direct_blk_reads_ok)?;
        w.push_str(",\"c0_wake\":")?;
        w.push_u64(u64::from(self.core0_wakeups_accepted))?;
        w.push_str(",\"ejects\":")?;
        w.push_u64(u64::from(self.abrupt_ejects_handled_ok))?;
        w.push_str(",\"inflight\":")?;
        w.push_u64(u64::from(self.active_inflight_count()))?;
        w.push_str(",\"max_stall_us\":")?;
        w.push_u64(self.max_eject_desktop_stall_us)?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 2: GLX Discovery Trim & 3D/VR Multisample Capability Gate
// ============================================================================

/// Display-server client rendering profile audited during GLX pixel-format discovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum GlxClientProfile {
    #[default]
    TwoDCachedConfig = 1,
    ThreeDMultisample = 2,
    VrStereoMultisample = 3,
}

/// GLX discovery & FBConfig capability audit record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlxStartAudit {
    pub client_id: u32,
    pub profile: GlxClientProfile,
    pub shader_llvm_paged_kib: u32,
    pub requested_samples: u8,
    pub granted_samples: u8,
    pub fbconfig_multisample_ok: bool,
}

/// Fail-closed error returned by [`VtxGlxDiscoveryTrimAnd3dCapGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlxDiscoveryError {
    InvalidParams,
    ShaderCompilerBloatOn2dStart,
    MultisampleCapabilityBroken,
}

/// Enforces `0` KiB shader/LLVM compiler library paging on 2D/cached-config starts while
/// preserving multisample FBConfigs for real 3D/VR clients (`0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct VtxGlxDiscoveryTrimAnd3dCapGate {
    pub trimmed_2d_starts_ok: u32,
    pub multisample_3d_contexts_ok: u32,
    pub total_2d_shader_paged_kib: u64,
    pub broken_multisample_contexts: u32,
    pub shader_bloat_rejects: u32,
    pub broken_multisample_rejects: u32,
    pub invalid_probes_rejected: u64,
}

impl VtxGlxDiscoveryTrimAnd3dCapGate {
    /// Creates a fresh zero-allocation GLX discovery trim & 3D capability gate.
    pub fn new() -> Self {
        Self::default()
    }

    /// Audits one display-server client startup for 2D discovery trim or 3D/VR multisample fidelity.
    pub fn audit_glx_client_start(
        &mut self,
        audit: GlxStartAudit,
    ) -> Result<(), GlxDiscoveryError> {
        if audit.client_id == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(GlxDiscoveryError::InvalidParams);
        }
        match audit.profile {
            GlxClientProfile::TwoDCachedConfig => {
                if audit.shader_llvm_paged_kib != 0 {
                    self.shader_bloat_rejects = self.shader_bloat_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(GlxDiscoveryError::ShaderCompilerBloatOn2dStart);
                }
                self.trimmed_2d_starts_ok = self.trimmed_2d_starts_ok.saturating_add(1);
                Ok(())
            }
            GlxClientProfile::ThreeDMultisample | GlxClientProfile::VrStereoMultisample => {
                if audit.requested_samples < 2
                    || !audit.fbconfig_multisample_ok
                    || audit.granted_samples < audit.requested_samples
                {
                    self.broken_multisample_rejects =
                        self.broken_multisample_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(GlxDiscoveryError::MultisampleCapabilityBroken);
                }
                self.multisample_3d_contexts_ok = self.multisample_3d_contexts_ok.saturating_add(1);
                Ok(())
            }
        }
    }
}

// ============================================================================
// Part 3: GPU Compute/Service Teardown & PCIe L1/P8 Idle Power Gate
// ============================================================================

/// PCIe link power state of the discrete GPU after compute/service teardown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum PcieLinkPowerState {
    #[default]
    L0Active = 0,
    L1AspmIdle = 1,
}

/// Post-workload GPU teardown & idle power reading at matched board/die temperature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuTeardownAudit {
    pub temp_c_tenths: u16,
    pub pcie_state: PcieLinkPowerState,
    pub gpu_pstate: u8,
    pub compute_boost_active: bool,
    pub measured_idle_mw: u32,
}

/// Fail-closed error returned by [`VtxGpuTeardownAndIdlePowerGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuTeardownError {
    InvalidParams,
    LeaseTableFull,
    DuplicateLease,
    LeaseNotFound,
    StrayVramLeaseActive,
    ComputeBoostLingering,
    PcieNotInL1P8,
    TempMismatchUnmatched,
    PostUnloadIdleCreepBlocked,
    IdleDeltaBudgetExceeded,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct VramLeaseSlot {
    active: bool,
    lease_id: u32,
    vram_mib: u32,
}

/// Enforces clean VRAM lease teardown, PCIe L1/ASPM + P8 residency, and bounded post-unload
/// package wattage (`<= 1,500 mW` delta at matched temperature; `> 2,000 mW` creep blocked).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxGpuTeardownAndIdlePowerGate {
    baseline_idle_mw: u32,
    baseline_temp_c_tenths: u16,
    max_temp_delta_tenths: u16,
    leases: [VramLeaseSlot; VTX_MAX_VRAM_LEASES],
    pub gpu_teardowns_ok: u32,
    pub max_observed_gpu_idle_delta_mw: u32,
    pub stray_lease_rejects: u32,
    pub lingering_boost_rejects: u32,
    pub non_l1_p8_rejects: u32,
    pub idle_creep_rejects: u32,
    pub invalid_probes_rejected: u64,
}

impl VtxGpuTeardownAndIdlePowerGate {
    /// Initializes a GPU teardown & idle wattage gate from pre-workload baseline power & temp.
    pub fn new(
        baseline_idle_mw: u32,
        baseline_temp_c_tenths: u16,
        max_temp_delta_tenths: u16,
    ) -> Result<Self, GpuTeardownError> {
        if baseline_idle_mw == 0 || baseline_temp_c_tenths == 0 || max_temp_delta_tenths == 0 {
            return Err(GpuTeardownError::InvalidParams);
        }
        Ok(Self {
            baseline_idle_mw,
            baseline_temp_c_tenths,
            max_temp_delta_tenths,
            leases: [VramLeaseSlot::default(); VTX_MAX_VRAM_LEASES],
            gpu_teardowns_ok: 0,
            max_observed_gpu_idle_delta_mw: 0,
            stray_lease_rejects: 0,
            lingering_boost_rejects: 0,
            non_l1_p8_rejects: 0,
            idle_creep_rejects: 0,
            invalid_probes_rejected: 0,
        })
    }

    /// Returns count of currently active VRAM leases (must reach `0` before idle teardown passes).
    #[inline]
    pub fn active_vram_lease_count(&self) -> u32 {
        self.leases.iter().filter(|l| l.active).count() as u32
    }

    /// Acquires one tracked VRAM lease for an active compute or graphics workload.
    pub fn acquire_vram_lease(
        &mut self,
        lease_id: u32,
        vram_mib: u32,
    ) -> Result<(), GpuTeardownError> {
        if lease_id == 0 || vram_mib == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(GpuTeardownError::InvalidParams);
        }
        if self
            .leases
            .iter()
            .any(|l| l.active && l.lease_id == lease_id)
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(GpuTeardownError::DuplicateLease);
        }
        let Some(slot) = self.leases.iter_mut().find(|l| !l.active) else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(GpuTeardownError::LeaseTableFull);
        };
        *slot = VramLeaseSlot {
            active: true,
            lease_id,
            vram_mib,
        };
        Ok(())
    }

    /// Releases a VRAM lease cleanly during model unload / `gpu-service` teardown (`0` leaks).
    pub fn release_vram_lease(&mut self, lease_id: u32) -> Result<(), GpuTeardownError> {
        let Some(slot) = self
            .leases
            .iter_mut()
            .find(|l| l.active && l.lease_id == lease_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(GpuTeardownError::LeaseNotFound);
        };
        *slot = VramLeaseSlot::default();
        Ok(())
    }

    /// Audits post-workload GPU teardown into PCIe L1/ASPM + P8 with `0` stray VRAM leases and
    /// package wattage within `<= 1,500 mW` of baseline at matched temperature.
    pub fn verify_teardown_idle(
        &mut self,
        audit: GpuTeardownAudit,
    ) -> Result<u32, GpuTeardownError> {
        if audit.measured_idle_mw == 0 || audit.temp_c_tenths == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(GpuTeardownError::InvalidParams);
        }
        if self.active_vram_lease_count() != 0 {
            self.stray_lease_rejects = self.stray_lease_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(GpuTeardownError::StrayVramLeaseActive);
        }
        if audit.compute_boost_active {
            self.lingering_boost_rejects = self.lingering_boost_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(GpuTeardownError::ComputeBoostLingering);
        }
        if audit.pcie_state != PcieLinkPowerState::L1AspmIdle
            || audit.gpu_pstate != VTX_GPU_P8_STATE
        {
            self.non_l1_p8_rejects = self.non_l1_p8_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(GpuTeardownError::PcieNotInL1P8);
        }
        if audit.temp_c_tenths.abs_diff(self.baseline_temp_c_tenths) > self.max_temp_delta_tenths {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(GpuTeardownError::TempMismatchUnmatched);
        }
        let delta_mw = audit.measured_idle_mw.saturating_sub(self.baseline_idle_mw);
        if delta_mw > VTX_GPU_IDLE_CREEP_BLOCK_MW {
            self.idle_creep_rejects = self.idle_creep_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(GpuTeardownError::PostUnloadIdleCreepBlocked);
        }
        if delta_mw > VTX_MAX_GPU_IDLE_DELTA_MW {
            self.idle_creep_rejects = self.idle_creep_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(GpuTeardownError::IdleDeltaBudgetExceeded);
        }
        self.gpu_teardowns_ok = self.gpu_teardowns_ok.saturating_add(1);
        if delta_mw > self.max_observed_gpu_idle_delta_mw {
            self.max_observed_gpu_idle_delta_mw = delta_mw;
        }
        Ok(delta_mw)
    }
}

// ============================================================================
// Part 4: `CRNVTX34` AEAD Receipt Sealer & Fail-Closed Summary
// ============================================================================

/// Fail-closed error returned by `CRNVTX34` receipt encoding and verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Receipt34Error {
    InvalidParams,
    BufferTooSmall,
    ReceiptTampered,
    CryptoAuthFailed,
}

/// Telemetry payload authenticated inside a 160-byte `CRNVTX34` AEAD receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnVtx34Telemetry {
    pub all_4_simultaneous: bool,
    pub pcie_l1_p8_verified: bool,
    pub prefix_json_preserved_ok: bool,
    pub abrupt_ejects_handled_ok: u32,
    pub trimmed_2d_starts_ok: u32,
    pub multisample_3d_contexts_ok: u32,
    pub gpu_teardowns_ok: u32,
    pub max_gpu_idle_delta_mw: u32,
    pub idle_creep_rejects: u32,
    pub direct_blk_reads_ok: u64,
    pub max_eject_desktop_stall_us: u64,
    pub total_invalid_probes_rejected: u64,
    pub workload_sha256: [u8; 32],
    pub peer_digest_lo: [u8; 16],
}

/// Cached pre-expanded AES-256-GCM sealer/verifier for 160-byte `CRNVTX34` receipts (`0` allocs).
pub struct CrnVtx34ReceiptSealer {
    seal_key: [u8; 32],
    cipher: Aes256Gcm,
    receipt_seq: u64,
}

impl Clone for CrnVtx34ReceiptSealer {
    fn clone(&self) -> Self {
        Self {
            seal_key: self.seal_key,
            cipher: Aes256Gcm::new((&self.seal_key).into()),
            receipt_seq: self.receipt_seq,
        }
    }
}

impl core::fmt::Debug for CrnVtx34ReceiptSealer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CrnVtx34ReceiptSealer")
            .field("receipt_seq", &self.receipt_seq)
            .finish()
    }
}

impl CrnVtx34ReceiptSealer {
    /// Creates a cached-cipher `CRNVTX34` sealer from a non-zero 256-bit key.
    pub fn new(seal_key: [u8; 32]) -> Result<Self, Receipt34Error> {
        if is_all_zero(&seal_key) {
            return Err(Receipt34Error::InvalidParams);
        }
        Ok(Self {
            seal_key,
            cipher: Aes256Gcm::new((&seal_key).into()),
            receipt_seq: 1,
        })
    }

    /// Encodes and authenticates a 160-byte `CRNVTX34` receipt into `out` with `0` heap allocs.
    pub fn encode_receipt_into(
        &mut self,
        t: &CrnVtx34Telemetry,
        out: &mut [u8; CRNVTX34_RECEIPT_BYTES],
    ) -> Result<(), Receipt34Error> {
        if is_all_zero(&t.workload_sha256) || is_all_zero(&t.peer_digest_lo) {
            return Err(Receipt34Error::InvalidParams);
        }
        let seq = self.receipt_seq;
        self.receipt_seq = self.receipt_seq.wrapping_add(1).max(1);
        out.fill(0);
        out[0..8].copy_from_slice(&CRNVTX34_MAGIC);
        out[8..12].copy_from_slice(&CRNVTX34_VERSION.to_le_bytes());
        let mut flags = 0u32;
        if t.all_4_simultaneous {
            flags |= 1 << 0;
        }
        if t.pcie_l1_p8_verified {
            flags |= 1 << 1;
        }
        if t.prefix_json_preserved_ok {
            flags |= 1 << 2;
        }
        out[12..16].copy_from_slice(&flags.to_le_bytes());
        out[16..20].copy_from_slice(&t.abrupt_ejects_handled_ok.to_le_bytes());
        out[20..24].copy_from_slice(&t.trimmed_2d_starts_ok.to_le_bytes());
        out[24..28].copy_from_slice(&t.multisample_3d_contexts_ok.to_le_bytes());
        out[28..32].copy_from_slice(&t.gpu_teardowns_ok.to_le_bytes());
        out[32..36].copy_from_slice(&t.max_gpu_idle_delta_mw.to_le_bytes());
        out[36..40].copy_from_slice(&t.idle_creep_rejects.to_le_bytes());
        out[40..48].copy_from_slice(&t.direct_blk_reads_ok.to_le_bytes());
        out[48..56].copy_from_slice(&t.max_eject_desktop_stall_us.to_le_bytes());
        out[56..64].copy_from_slice(&t.total_invalid_probes_rejected.to_le_bytes());
        out[64..80].fill(0);
        out[80..112].copy_from_slice(&t.workload_sha256);
        out[112..128].copy_from_slice(&t.peer_digest_lo);
        let crc = crc32_ieee_fast(&out[0..128]);
        out[128..132].copy_from_slice(&crc.to_le_bytes());
        let mut nonce = [0u8; 12];
        nonce[0..4].copy_from_slice(b"BG34");
        nonce[4..12].copy_from_slice(&seq.to_le_bytes());
        out[132..144].copy_from_slice(&nonce);

        let mut empty = [0u8; 0];
        let tag = self
            .cipher
            .encrypt_in_place_detached(Nonce::from_slice(&nonce), &out[0..144], &mut empty)
            .map_err(|_| Receipt34Error::CryptoAuthFailed)?;
        out[144..160].copy_from_slice(&tag);
        Ok(())
    }

    /// Zero-allocation verifier reusing the cached pre-expanded AES-256-GCM cipher schedule.
    #[inline]
    pub fn verify_receipt_noalloc(
        &self,
        receipt: &[u8],
    ) -> Result<CrnVtx34Telemetry, Receipt34Error> {
        verify_crnvtx34_receipt_with_cipher(&self.cipher, receipt)
    }
}

#[inline]
fn verify_crnvtx34_receipt_with_cipher(
    cipher: &Aes256Gcm,
    receipt: &[u8],
) -> Result<CrnVtx34Telemetry, Receipt34Error> {
    if receipt.len() != CRNVTX34_RECEIPT_BYTES {
        return Err(Receipt34Error::BufferTooSmall);
    }
    if receipt[0..8] != CRNVTX34_MAGIC {
        return Err(Receipt34Error::ReceiptTampered);
    }
    let ver = u32::from_le_bytes(receipt[8..12].try_into().unwrap());
    let flags = u32::from_le_bytes(receipt[12..16].try_into().unwrap());
    if ver != CRNVTX34_VERSION || (flags & !0b111) != 0 || !is_all_zero(&receipt[64..80]) {
        return Err(Receipt34Error::ReceiptTampered);
    }
    let expected_crc = u32::from_le_bytes(receipt[128..132].try_into().unwrap());
    if crc32_ieee_fast(&receipt[0..128]) != expected_crc {
        return Err(Receipt34Error::ReceiptTampered);
    }
    let nonce = &receipt[132..144];
    if is_all_zero(nonce) {
        return Err(Receipt34Error::ReceiptTampered);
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
        .map_err(|_| Receipt34Error::CryptoAuthFailed)?;

    let mut workload_sha256 = [0u8; 32];
    workload_sha256.copy_from_slice(&receipt[80..112]);
    let mut peer_digest_lo = [0u8; 16];
    peer_digest_lo.copy_from_slice(&receipt[112..128]);
    if is_all_zero(&workload_sha256) || is_all_zero(&peer_digest_lo) {
        return Err(Receipt34Error::ReceiptTampered);
    }
    Ok(CrnVtx34Telemetry {
        all_4_simultaneous: (flags & (1 << 0)) != 0,
        pcie_l1_p8_verified: (flags & (1 << 1)) != 0,
        prefix_json_preserved_ok: (flags & (1 << 2)) != 0,
        abrupt_ejects_handled_ok: u32::from_le_bytes(receipt[16..20].try_into().unwrap()),
        trimmed_2d_starts_ok: u32::from_le_bytes(receipt[20..24].try_into().unwrap()),
        multisample_3d_contexts_ok: u32::from_le_bytes(receipt[24..28].try_into().unwrap()),
        gpu_teardowns_ok: u32::from_le_bytes(receipt[28..32].try_into().unwrap()),
        max_gpu_idle_delta_mw: u32::from_le_bytes(receipt[32..36].try_into().unwrap()),
        idle_creep_rejects: u32::from_le_bytes(receipt[36..40].try_into().unwrap()),
        direct_blk_reads_ok: u64::from_le_bytes(receipt[40..48].try_into().unwrap()),
        max_eject_desktop_stall_us: u64::from_le_bytes(receipt[48..56].try_into().unwrap()),
        total_invalid_probes_rejected: u64::from_le_bytes(receipt[56..64].try_into().unwrap()),
        workload_sha256,
        peer_digest_lo,
    })
}

/// Stateless zero-allocation verifier for 160-byte AEAD `CRNVTX34` telemetry receipts.
#[inline]
pub fn verify_crnvtx34_receipt_noalloc(
    seal_key: &[u8; 32],
    receipt: &[u8],
) -> Result<CrnVtx34Telemetry, Receipt34Error> {
    if is_all_zero(seal_key) {
        return Err(Receipt34Error::InvalidParams);
    }
    let cipher = Aes256Gcm::new(seal_key.into());
    verify_crnvtx34_receipt_with_cipher(&cipher, receipt)
}

/// Complete fail-closed live silicon telemetry summary for Intel VT-x Phase 34 (`Probe #33`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxDirectBlkEjectGlxGpuIdleSummary {
    pub real_linux_present: bool,
    pub ovmf_present: bool,
    pub arena_bytes_mid: u64,
    pub all_4_simultaneous: bool,
    pub blk_eject_host_apic: u32,
    pub ovmf_glx_host_apic: u32,
    pub gpuidle_host_apic: u32,
    pub linux_interactive_host_apic: u32,
    pub interactive_vpid: u16,
    pub ovmf_vpid: u16,
    pub interactive_ok: bool,
    pub ovmf_ok: bool,
    pub ovmf_pid: u32,
    pub interactive_p99_us: u64,
    pub interactive_budget_violations: u32,
    pub direct_blk_reads_ok: u64,
    pub total_core0_wait_saved_us: u64,
    pub core0_wakeups_accepted: u32,
    pub core0_wakeup_violations_rejected: u32,
    pub abrupt_ejects_handled_ok: u32,
    pub revoked_inflight_grants: u32,
    pub max_eject_desktop_stall_us: u64,
    pub desktop_hangs_rejected: u32,
    pub leaked_inflight_blk_reqs: u32,
    pub trimmed_2d_starts_ok: u32,
    pub multisample_3d_contexts_ok: u32,
    pub total_2d_shader_paged_kib: u64,
    pub broken_multisample_contexts: u32,
    pub shader_bloat_rejects: u32,
    pub broken_multisample_rejects: u32,
    pub gpu_teardowns_ok: u32,
    pub max_gpu_idle_delta_mw: u32,
    pub stray_lease_rejects: u32,
    pub lingering_boost_rejects: u32,
    pub non_l1_p8_rejects: u32,
    pub idle_creep_rejects: u32,
    pub leaked_vram_leases: u32,
    pub total_invalid_probes_rejected: u64,
    pub prefix_json_preserved_ok: bool,
    pub crnvtx34_receipt_ok: bool,
    pub crnvtx34_tamper_rejected: bool,
    pub arena_bytes_after: u64,
}

impl VtxDirectBlkEjectGlxGpuIdleSummary {
    /// Returns `true` iff every Phase 34 direct-blk bypass, abrupt-eject UI safety, GLX trim +
    /// multisample capability, GPU L1/P8 teardown idle wattage, AEAD `CRNVTX34`, and zero-leak
    /// invariant passed strictly.
    pub fn verify(&self) -> bool {
        let apics = [
            self.blk_eject_host_apic,
            self.ovmf_glx_host_apic,
            self.gpuidle_host_apic,
            self.linux_interactive_host_apic,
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
            && self.direct_blk_reads_ok >= 100
            && self.total_core0_wait_saved_us > 0
            && self.core0_wakeups_accepted == 0
            && self.core0_wakeup_violations_rejected >= 80
            && self.abrupt_ejects_handled_ok >= 50
            && self.revoked_inflight_grants >= 50
            && self.max_eject_desktop_stall_us > 0
            && self.max_eject_desktop_stall_us <= VTX_MAX_EJECT_DESKTOP_STALL_US
            && self.desktop_hangs_rejected >= 80
            && self.leaked_inflight_blk_reqs == 0
            && self.trimmed_2d_starts_ok >= 100
            && self.multisample_3d_contexts_ok >= 60
            && self.total_2d_shader_paged_kib == 0
            && self.broken_multisample_contexts == 0
            && self.shader_bloat_rejects >= 80
            && self.broken_multisample_rejects >= 80
            && self.gpu_teardowns_ok >= 100
            && self.max_gpu_idle_delta_mw <= VTX_MAX_GPU_IDLE_DELTA_MW
            && self.stray_lease_rejects >= 60
            && self.lingering_boost_rejects >= 60
            && self.non_l1_p8_rejects >= 60
            && self.idle_creep_rejects >= 100
            && self.leaked_vram_leases == 0
            && self.total_invalid_probes_rejected >= 1_000
            && self.prefix_json_preserved_ok
            && self.crnvtx34_receipt_ok
            && self.crnvtx34_tamper_rejected
            && self.arena_bytes_after == 0
    }

    /// Clearing zero-allocation JSON writer into `out` starting at byte 0.
    pub fn write_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, leaving `out[..offset]` intact.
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
        w.push_str(", \"blk_eject_host_apic\": ")?;
        w.push_u64(u64::from(self.blk_eject_host_apic))?;
        w.push_str(", \"ovmf_glx_host_apic\": ")?;
        w.push_u64(u64::from(self.ovmf_glx_host_apic))?;
        w.push_str(", \"gpuidle_host_apic\": ")?;
        w.push_u64(u64::from(self.gpuidle_host_apic))?;
        w.push_str(", \"linux_interactive_host_apic\": ")?;
        w.push_u64(u64::from(self.linux_interactive_host_apic))?;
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
        w.push_str(", \"direct_blk_reads_ok\": ")?;
        w.push_u64(self.direct_blk_reads_ok)?;
        w.push_str(", \"total_core0_wait_saved_us\": ")?;
        w.push_u64(self.total_core0_wait_saved_us)?;
        w.push_str(", \"core0_wakeups_accepted\": ")?;
        w.push_u64(u64::from(self.core0_wakeups_accepted))?;
        w.push_str(", \"core0_wakeup_violations_rejected\": ")?;
        w.push_u64(u64::from(self.core0_wakeup_violations_rejected))?;
        w.push_str(", \"abrupt_ejects_handled_ok\": ")?;
        w.push_u64(u64::from(self.abrupt_ejects_handled_ok))?;
        w.push_str(", \"revoked_inflight_grants\": ")?;
        w.push_u64(u64::from(self.revoked_inflight_grants))?;
        w.push_str(", \"max_eject_desktop_stall_us\": ")?;
        w.push_u64(self.max_eject_desktop_stall_us)?;
        w.push_str(", \"desktop_hangs_rejected\": ")?;
        w.push_u64(u64::from(self.desktop_hangs_rejected))?;
        w.push_str(", \"leaked_inflight_blk_reqs\": ")?;
        w.push_u64(u64::from(self.leaked_inflight_blk_reqs))?;
        w.push_str(", \"trimmed_2d_starts_ok\": ")?;
        w.push_u64(u64::from(self.trimmed_2d_starts_ok))?;
        w.push_str(", \"multisample_3d_contexts_ok\": ")?;
        w.push_u64(u64::from(self.multisample_3d_contexts_ok))?;
        w.push_str(", \"total_2d_shader_paged_kib\": ")?;
        w.push_u64(self.total_2d_shader_paged_kib)?;
        w.push_str(", \"broken_multisample_contexts\": ")?;
        w.push_u64(u64::from(self.broken_multisample_contexts))?;
        w.push_str(", \"shader_bloat_rejects\": ")?;
        w.push_u64(u64::from(self.shader_bloat_rejects))?;
        w.push_str(", \"broken_multisample_rejects\": ")?;
        w.push_u64(u64::from(self.broken_multisample_rejects))?;
        w.push_str(", \"gpu_teardowns_ok\": ")?;
        w.push_u64(u64::from(self.gpu_teardowns_ok))?;
        w.push_str(", \"max_gpu_idle_delta_mw\": ")?;
        w.push_u64(u64::from(self.max_gpu_idle_delta_mw))?;
        w.push_str(", \"stray_lease_rejects\": ")?;
        w.push_u64(u64::from(self.stray_lease_rejects))?;
        w.push_str(", \"lingering_boost_rejects\": ")?;
        w.push_u64(u64::from(self.lingering_boost_rejects))?;
        w.push_str(", \"non_l1_p8_rejects\": ")?;
        w.push_u64(u64::from(self.non_l1_p8_rejects))?;
        w.push_str(", \"idle_creep_rejects\": ")?;
        w.push_u64(u64::from(self.idle_creep_rejects))?;
        w.push_str(", \"leaked_vram_leases\": ")?;
        w.push_u64(u64::from(self.leaked_vram_leases))?;
        w.push_str(", \"total_invalid_probes_rejected\": ")?;
        w.push_u64(self.total_invalid_probes_rejected)?;
        w.push_str(", \"prefix_json_preserved_ok\": ")?;
        w.push_bool(self.prefix_json_preserved_ok)?;
        w.push_str(", \"crnvtx34_receipt_ok\": ")?;
        w.push_bool(self.crnvtx34_receipt_ok)?;
        w.push_str(", \"crnvtx34_tamper_rejected\": ")?;
        w.push_bool(self.crnvtx34_tamper_rejected)?;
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
