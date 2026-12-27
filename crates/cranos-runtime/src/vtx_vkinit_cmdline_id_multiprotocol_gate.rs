//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 37 runtime:
//! - **`wl_headless` / GPU-Service `vk_init` Startup Wait Attribution & Warm-Card Acceleration
//!   Gate** ([`VtxVkInitWarmCardGate`]): models cold-card (`<= 220 ms`) vs warm-card (`<= 140 ms`,
//!   strictly faster than cold baseline) Vulkan compositor startup (`vkCreateInstance` +
//!   `vkCreateDevice`) alongside direct X11 starts (`0 us` `vk_init` stall), rejecting
//!   unattributed `> 160 ms` compositor init stalls, warm-card regressions, and misattributed
//!   waits (`0` steady-state allocs).
//! - **Stored Linux Command-Line Identity & Invalidation Parity Gate**
//!   ([`VtxStoredBaseCmdlineIdentityGate`], [`compute_vtx_stored_base_identity_sha256`]): binds
//!   `(kernel_id, initrd, guest_tools, cmdline)` with length-prefixed SHA-256 so toggling
//!   `rcupdate.rcu_expedited=1` (or any boot flag) strictly invalidates stale snapshots and
//!   forces clean re-capture, rejecting cmdline-blind digest collisions, stale snapshot reuse,
//!   and forged `/sys/kernel/rcu_expedited == 0` claims (`0` allocs).
//! - **Multi-Container Cross-Protocol Launch Isolation Gate** ([`VtxMultiProtocolIsolationGate`]):
//!   enforces concurrent Wayland + X11 + Windows UEFI container memory, surface, and GPU lease
//!   isolation (`0` cross-container surface leaks, `0` stray GPU leases, desktop-core read wait
//!   `<= 15 ms`, rejecting `> 25 ms` starvation, `0` allocs).
//! - **`CRNVTX37` Authenticated Telemetry Receipt** ([`CrnVtx37ReceiptSealer`]) & fail-closed
//!   [`VtxVkInitCmdlineMultiProtoSummary`] with cached AES-256-GCM schedule, clearing
//!   `write_json_into`, and prefix-safe `append_json_into`.

#![forbid(unsafe_code)]

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};
use sha2::{Digest, Sha256};

use crate::vtx_host_services::crc32_ieee_fast;
use crate::vtx_vr_zygote_dual_workload::VTX_XR_120HZ_BUDGET_US;

// ============================================================================
// Phase 37 Architectural Constants
// ============================================================================

/// Magic header for AEAD-authenticated Phase 37 telemetry receipts (`"CRNVTX37"`).
pub const CRNVTX37_MAGIC: [u8; 8] = *b"CRNVTX37";
/// Wire format version for `CRNVTX37` receipts.
pub const CRNVTX37_VERSION: u32 = 1;
/// Exact wire size of one authenticated `CRNVTX37` telemetry receipt (`160 B`).
pub const CRNVTX37_RECEIPT_BYTES: usize = 160;

/// Maximum permitted cold-card `vk_init` compositor startup wait (`220,000 us`).
pub const VTX_MAX_COLD_VK_INIT_WAIT_US: u64 = 220_000;
/// Maximum permitted warm-card `vk_init` compositor startup wait (`140,000 us`).
pub const VTX_MAX_WARM_VK_INIT_WAIT_US: u64 = 140_000;
/// Unattributed compositor startup stall rejection threshold (`160,000 us`).
pub const VTX_MAX_UNATTRIBUTED_COMPOSITOR_WAIT_US: u64 = 160_000;

/// Required Linux command-line switch enabling expedited RCU mount grace periods.
pub const VTX_RCU_EXPEDITED_FLAG: &str = "rcupdate.rcu_expedited=1";

/// Maximum concurrent multi-protocol container slots in inline fixed storage.
pub const VTX_MAX_CONCURRENT_MULTI_PROTO_SLOTS: usize = 16;
/// Maximum permitted desktop-core read wait during multi-protocol launches (`15,000 us`).
pub const VTX_MAX_DESKTOP_READ_WAIT_US: u64 = 15_000;
/// Desktop-core read starvation rejection threshold (`25,000 us`).
pub const VTX_DESKTOP_READ_STARVATION_US: u64 = 25_000;

#[inline]
fn is_all_zero(slice: &[u8]) -> bool {
    slice.iter().all(|&b| b == 0)
}

/// Computes a length-prefixed SHA-256 stored-base identity digest binding
/// `(kernel_id, initrd, guest_tools, cmdline)` with zero heap allocations.
pub fn compute_vtx_stored_base_identity_sha256(
    kernel_id: &[u8],
    initrd: &[u8],
    guest_tools: &[u8],
    cmdline: &[u8],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"CRANOS_VTX_STORED_BASE_ID_V1\0");
    hasher.update((kernel_id.len() as u64).to_le_bytes());
    hasher.update(kernel_id);
    hasher.update((initrd.len() as u64).to_le_bytes());
    hasher.update(initrd);
    hasher.update((guest_tools.len() as u64).to_le_bytes());
    hasher.update(guest_tools);
    hasher.update((cmdline.len() as u64).to_le_bytes());
    hasher.update(cmdline);
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

// ============================================================================
// Part 1: `wl_headless` / GPU-Service `vk_init` Wait & Warm-Card Gate
// ============================================================================

/// Compositor startup path audited for `vk_init` wait attribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositorStartPath {
    /// Cold-card Wayland `wl_headless` Vulkan compositor start (`<= 220 ms`).
    WaylandVkColdCard,
    /// Warm-card Wayland `wl_headless` Vulkan compositor start (`<= 140 ms`, `< cold baseline`).
    WaylandVkWarmCard,
    /// Direct X11 start without `wl_headless` Vulkan initialization (`0 us` `vk_init` stall).
    X11DirectNoVk,
}

/// Startup wait-attribution sample for one compositor/client start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VkInitStartSample {
    /// Client/container identifier (non-zero).
    pub client_id: u32,
    /// Compositor path under audit.
    pub path: CompositorStartPath,
    /// Attributed `vkCreateInstance` handshake time in microseconds.
    pub vk_create_instance_us: u64,
    /// Attributed `vkCreateDevice` handshake time in microseconds.
    pub vk_create_device_us: u64,
    /// Unattributed compositor startup stall in microseconds (`<= 160 ms` budget).
    pub unattributed_compositor_wait_us: u64,
    /// Total observed `vk_init` wait reported by the launcher (must match `instance + device`).
    pub reported_total_vk_wait_us: u64,
}

/// Fail-closed error returned by [`VtxVkInitWarmCardGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VkInitGateError {
    /// Zero client ID or missing cold baseline before warm-card comparison.
    InvalidParams,
    /// Reported `vk_init` total does not match `vkCreateInstance + vkCreateDevice`, or X11 had non-zero `vk_init`.
    MisattributedWait,
    /// Unattributed compositor startup stall exceeded `160,000 us`.
    UnattributedCompositorStall,
    /// Cold-card Vulkan init exceeded `220,000 us`.
    ColdVkInitBudgetExceeded,
    /// Warm-card Vulkan init exceeded `140,000 us` or regressed (`>=` cold baseline).
    WarmCardRegression,
}

/// Enforces `wl_headless` / `gpu-service` `vk_init` startup wait attribution, warm-card
/// acceleration (`warm <= 140 ms < cold <= 220 ms`), and zero `vk_init` stall on direct X11
/// starts (`0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVkInitWarmCardGate {
    cold_baseline_us: u64,
    /// Passing cold-card Vulkan compositor starts (`<= 220 ms`).
    pub cold_vk_starts_ok: u32,
    /// Passing warm-card Vulkan compositor starts (`<= 140 ms`, strictly faster than cold).
    pub warm_vk_starts_ok: u32,
    /// Passing direct X11 starts with `0 us` `vk_init` stall.
    pub x11_direct_starts_ok: u32,
    /// Maximum accepted cold-card `vk_init` wait in microseconds (`<= 220,000 us`).
    pub max_cold_vk_wait_us: u64,
    /// Maximum accepted warm-card `vk_init` wait in microseconds (`<= 140,000 us`).
    pub max_warm_vk_wait_us: u64,
    /// Maximum observed X11 `vk_init` stall in microseconds (must stay `0`).
    pub max_x11_vk_stall_us: u64,
    /// Count of rejected unattributed `> 160 ms` compositor init stalls.
    pub unattributed_stall_rejects: u32,
    /// Count of rejected warm-card regressions (`> 140 ms` or `>= cold baseline`).
    pub warm_regression_rejects: u32,
    /// Count of rejected misattributed waits or X11 non-zero `vk_init` stalls.
    pub misattributed_wait_rejects: u32,
    /// Count of rejected `> 220 ms` cold-card `vk_init` overruns.
    pub cold_overrun_rejects: u32,
    /// Cumulative fail-closed rejections across all checks.
    pub invalid_probes_rejected: u64,
}

impl Default for VtxVkInitWarmCardGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxVkInitWarmCardGate {
    /// Creates an empty zero-allocation `vk_init` attribution & warm-card gate.
    pub fn new() -> Self {
        Self {
            cold_baseline_us: 0,
            cold_vk_starts_ok: 0,
            warm_vk_starts_ok: 0,
            x11_direct_starts_ok: 0,
            max_cold_vk_wait_us: 0,
            max_warm_vk_wait_us: 0,
            max_x11_vk_stall_us: 0,
            unattributed_stall_rejects: 0,
            warm_regression_rejects: 0,
            misattributed_wait_rejects: 0,
            cold_overrun_rejects: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Audits one compositor startup sample, returning total attributed `vk_init` microseconds.
    pub fn audit_compositor_start(
        &mut self,
        sample: VkInitStartSample,
    ) -> Result<u64, VkInitGateError> {
        if sample.client_id == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VkInitGateError::InvalidParams);
        }
        let Some(sum_vk) = sample
            .vk_create_instance_us
            .checked_add(sample.vk_create_device_us)
        else {
            self.misattributed_wait_rejects = self.misattributed_wait_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VkInitGateError::MisattributedWait);
        };
        if sum_vk != sample.reported_total_vk_wait_us {
            self.misattributed_wait_rejects = self.misattributed_wait_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VkInitGateError::MisattributedWait);
        }
        if sample.unattributed_compositor_wait_us > VTX_MAX_UNATTRIBUTED_COMPOSITOR_WAIT_US {
            self.unattributed_stall_rejects = self.unattributed_stall_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(VkInitGateError::UnattributedCompositorStall);
        }

        match sample.path {
            CompositorStartPath::WaylandVkColdCard => {
                if sum_vk == 0 {
                    self.misattributed_wait_rejects =
                        self.misattributed_wait_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(VkInitGateError::MisattributedWait);
                }
                if sum_vk > VTX_MAX_COLD_VK_INIT_WAIT_US {
                    self.cold_overrun_rejects = self.cold_overrun_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(VkInitGateError::ColdVkInitBudgetExceeded);
                }
                if self.cold_baseline_us == 0 || sum_vk < self.cold_baseline_us {
                    self.cold_baseline_us = sum_vk;
                }
                self.cold_vk_starts_ok = self.cold_vk_starts_ok.saturating_add(1);
                if sum_vk > self.max_cold_vk_wait_us {
                    self.max_cold_vk_wait_us = sum_vk;
                }
                Ok(sum_vk)
            }
            CompositorStartPath::WaylandVkWarmCard => {
                if self.cold_baseline_us == 0 {
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(VkInitGateError::InvalidParams);
                }
                if sum_vk == 0 {
                    self.misattributed_wait_rejects =
                        self.misattributed_wait_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(VkInitGateError::MisattributedWait);
                }
                if sum_vk > VTX_MAX_WARM_VK_INIT_WAIT_US || sum_vk >= self.cold_baseline_us {
                    self.warm_regression_rejects = self.warm_regression_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(VkInitGateError::WarmCardRegression);
                }
                self.warm_vk_starts_ok = self.warm_vk_starts_ok.saturating_add(1);
                if sum_vk > self.max_warm_vk_wait_us {
                    self.max_warm_vk_wait_us = sum_vk;
                }
                Ok(sum_vk)
            }
            CompositorStartPath::X11DirectNoVk => {
                if sum_vk != 0 {
                    self.misattributed_wait_rejects =
                        self.misattributed_wait_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(VkInitGateError::MisattributedWait);
                }
                self.x11_direct_starts_ok = self.x11_direct_starts_ok.saturating_add(1);
                Ok(0)
            }
        }
    }

    /// Clearing zero-allocation JSON writer for `vk_init` attribution gate status.
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"cold_ok\":")?;
        w.push_u64(u64::from(self.cold_vk_starts_ok))?;
        w.push_str(",\"warm_ok\":")?;
        w.push_u64(u64::from(self.warm_vk_starts_ok))?;
        w.push_str(",\"x11_ok\":")?;
        w.push_u64(u64::from(self.x11_direct_starts_ok))?;
        w.push_str(",\"max_warm_us\":")?;
        w.push_u64(self.max_warm_vk_wait_us)?;
        w.push_str(",\"x11_vk_us\":")?;
        w.push_u64(self.max_x11_vk_stall_us)?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 2: Stored Linux Command-Line Identity & Invalidation Parity Gate
// ============================================================================

/// Outcome returned when a stored-base identity check passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoredBaseDecision {
    /// Stored snapshot digest matched the active `(kernel, initrd, guest_tools, cmdline)` identity.
    CacheHitVerified,
    /// Cmdline or component change invalidated the stale digest and forced clean re-capture.
    InvalidatedRecaptureRequired,
}

/// Audit sample for stored-base cmdline identity and `/sys/kernel/rcu_expedited` parity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoredBaseIdentityAudit<'a> {
    /// Kernel identifier bytes.
    pub kernel_id: &'a [u8],
    /// Initramfs bytes or digest.
    pub initrd_bytes: &'a [u8],
    /// Guest tools bytes or digest.
    pub guest_tools_bytes: &'a [u8],
    /// Effective Linux command line of the active EFI build.
    pub active_cmdline: &'a str,
    /// Command line recorded in the previously stored snapshot (may be legacy).
    pub stored_cmdline: &'a str,
    /// Digest read from the stored snapshot metadata on disk.
    pub stored_digest: [u8; 32],
    /// Digest advertised by the caller for the active build (must match true SHA-256 binding).
    pub claimed_active_digest: [u8; 32],
    /// True if the loader chose to reuse the stored snapshot instead of re-capturing.
    pub reused_stored_snapshot: bool,
    /// Value observed in `/sys/kernel/rcu_expedited` inside the booted program guest (`0` or `1`).
    pub guest_sysfs_rcu_expedited: u8,
}

/// Fail-closed error returned by [`VtxStoredBaseCmdlineIdentityGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmdlineIdentityError {
    /// Empty kernel/cmdline input or invalid sysfs value.
    InvalidParams,
    /// Active digest ignored cmdline bytes (cmdline-blind digest collision / forgery).
    CmdlineBlindDigestCollision,
    /// Stale snapshot was reused across a command-line upgrade (e.g. adding `rcu_expedited=1`).
    StaleSnapshotReuseForbidden,
    /// Guest reported `/sys/kernel/rcu_expedited == 0` despite `rcupdate.rcu_expedited=1`.
    ForgedRcuExpeditedZero,
}

/// Verifies stored-base identity binding across `(kernel_id, initrd, guest_tools, cmdline)` and
/// `rcupdate.rcu_expedited=1` invalidation parity (`0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxStoredBaseCmdlineIdentityGate {
    /// Verified cache-hit audits with matching cmdline-bound digests and `rcu_expedited == 1`.
    pub identity_hits_ok: u32,
    /// Verified invalidations that forced clean re-capture across cmdline upgrades.
    pub invalidation_recaptures_ok: u32,
    /// Count of rejected cmdline-blind digest collisions / forged digests.
    pub cmdline_blind_collision_rejects: u32,
    /// Count of rejected stale-snapshot reuse attempts across cmdline upgrades.
    pub stale_reuse_rejects: u32,
    /// Count of rejected forged `/sys/kernel/rcu_expedited == 0` guest claims.
    pub forged_rcu_zero_rejects: u32,
    /// Cumulative fail-closed rejections across all checks.
    pub invalid_probes_rejected: u64,
}

impl Default for VtxStoredBaseCmdlineIdentityGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxStoredBaseCmdlineIdentityGate {
    /// Creates an empty zero-allocation stored-base cmdline identity gate.
    pub fn new() -> Self {
        Self {
            identity_hits_ok: 0,
            invalidation_recaptures_ok: 0,
            cmdline_blind_collision_rejects: 0,
            stale_reuse_rejects: 0,
            forged_rcu_zero_rejects: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Audits one stored-base lookup/re-capture decision with strict cmdline digest binding.
    pub fn audit_stored_base(
        &mut self,
        audit: StoredBaseIdentityAudit<'_>,
    ) -> Result<StoredBaseDecision, CmdlineIdentityError> {
        if audit.kernel_id.is_empty()
            || audit.active_cmdline.is_empty()
            || audit.stored_cmdline.is_empty()
            || audit.guest_sysfs_rcu_expedited > 1
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CmdlineIdentityError::InvalidParams);
        }

        let true_active = compute_vtx_stored_base_identity_sha256(
            audit.kernel_id,
            audit.initrd_bytes,
            audit.guest_tools_bytes,
            audit.active_cmdline.as_bytes(),
        );
        let true_stored = compute_vtx_stored_base_identity_sha256(
            audit.kernel_id,
            audit.initrd_bytes,
            audit.guest_tools_bytes,
            audit.stored_cmdline.as_bytes(),
        );
        if audit.claimed_active_digest != true_active {
            self.cmdline_blind_collision_rejects =
                self.cmdline_blind_collision_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CmdlineIdentityError::CmdlineBlindDigestCollision);
        }
        if audit.active_cmdline != audit.stored_cmdline && audit.stored_digest == true_active {
            self.cmdline_blind_collision_rejects =
                self.cmdline_blind_collision_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CmdlineIdentityError::CmdlineBlindDigestCollision);
        }

        let digest_matches =
            audit.stored_digest == true_active && audit.stored_digest == true_stored;
        if !digest_matches && audit.reused_stored_snapshot {
            self.stale_reuse_rejects = self.stale_reuse_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CmdlineIdentityError::StaleSnapshotReuseForbidden);
        }

        let expects_expedited = audit.active_cmdline.contains(VTX_RCU_EXPEDITED_FLAG);
        if expects_expedited && audit.guest_sysfs_rcu_expedited != 1 {
            self.forged_rcu_zero_rejects = self.forged_rcu_zero_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CmdlineIdentityError::ForgedRcuExpeditedZero);
        }

        if digest_matches && audit.reused_stored_snapshot {
            self.identity_hits_ok = self.identity_hits_ok.saturating_add(1);
            Ok(StoredBaseDecision::CacheHitVerified)
        } else {
            self.invalidation_recaptures_ok = self.invalidation_recaptures_ok.saturating_add(1);
            Ok(StoredBaseDecision::InvalidatedRecaptureRequired)
        }
    }

    /// Clearing zero-allocation JSON writer for stored-base cmdline identity status.
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"hits\":")?;
        w.push_u64(u64::from(self.identity_hits_ok))?;
        w.push_str(",\"recaptures\":")?;
        w.push_u64(u64::from(self.invalidation_recaptures_ok))?;
        w.push_str(",\"stale_rej\":")?;
        w.push_u64(u64::from(self.stale_reuse_rejects))?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 3: Multi-Container Cross-Protocol Launch Isolation Gate
// ============================================================================

/// Display/OS protocol class for concurrent multi-container launch isolation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContainerProtocolKind {
    /// Linux Wayland client container.
    Wayland,
    /// Linux X11 client container.
    X11,
    /// Windows UEFI guest container.
    WindowsUefi,
}

/// Launch descriptor for one concurrent container slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultiProtoLaunchSpec {
    /// Unique container identifier (non-zero).
    pub container_id: u32,
    /// Protocol class (`Wayland`, `X11`, or `WindowsUefi`).
    pub protocol: ContainerProtocolKind,
    /// Private host compositor surface ID (must be disjoint across active containers).
    pub surface_id: u32,
    /// Private GPU lease ID (must be disjoint and released on teardown).
    pub gpu_lease_id: u32,
    /// Private EPT/memory domain ID (must be disjoint across active containers).
    pub mem_domain_id: u32,
    /// Observed desktop-core read wait in microseconds (`<= 15,000 us`).
    pub desktop_read_wait_us: u64,
}

/// Fail-closed error returned by [`VtxMultiProtocolIsolationGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MultiProtoIsolationError {
    /// Zero identifier or missing container.
    InvalidParams,
    /// Concurrent container slot table full.
    SlotTableFull,
    /// Duplicate active container ID.
    DuplicateContainer,
    /// Attempted surface reuse or cross-protocol window/surface bleed.
    CrossProtocolSurfaceBleed,
    /// Overlapping memory domain across distinct containers.
    MemoryDomainOverlap,
    /// Overlapping or unreleased GPU lease across teardown.
    GpuLeaseViolation,
    /// Desktop-core read wait exceeded `15,000 us` (catches `> 25 ms` starvation).
    DesktopReadStarvation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct ProtoContainerSlot {
    active: bool,
    container_id: u32,
    protocol_tag: u8,
    surface_id: u32,
    gpu_lease_id: u32,
    mem_domain_id: u32,
}

/// Enforces concurrent Wayland + X11 + Windows UEFI container memory, surface, and GPU lease
/// isolation with bounded `<= 15 ms` desktop-core read wait (`0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxMultiProtocolIsolationGate {
    slots: [ProtoContainerSlot; VTX_MAX_CONCURRENT_MULTI_PROTO_SLOTS],
    /// Successful Wayland container launches.
    pub wayland_launches_ok: u32,
    /// Successful X11 container launches.
    pub x11_launches_ok: u32,
    /// Successful Windows UEFI container launches.
    pub windows_uefi_launches_ok: u32,
    /// Verified same-owner surface routing operations (`0` cross-protocol leaks).
    pub surface_routes_verified_ok: u32,
    /// Clean container teardowns releasing both surface and GPU lease (`0` leaks).
    pub clean_teardowns_ok: u32,
    /// Maximum accepted desktop-core read wait in microseconds (`<= 15,000 us`).
    pub max_desktop_read_wait_us: u64,
    /// Count of rejected cross-protocol surface bleed probes.
    pub surface_bleed_rejects: u32,
    /// Count of rejected GPU lease overlap or teardown leak probes.
    pub gpu_lease_rejects: u32,
    /// Count of rejected desktop-core read starvation (`> 15 ms` / `> 25 ms`) probes.
    pub read_starvation_rejects: u32,
    /// Count of rejected memory-domain overlap probes.
    pub mem_overlap_rejects: u32,
    /// Cumulative fail-closed rejections across all checks.
    pub invalid_probes_rejected: u64,
}

impl Default for VtxMultiProtocolIsolationGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxMultiProtocolIsolationGate {
    /// Creates an empty zero-allocation multi-protocol container isolation gate.
    pub fn new() -> Self {
        Self {
            slots: [ProtoContainerSlot::default(); VTX_MAX_CONCURRENT_MULTI_PROTO_SLOTS],
            wayland_launches_ok: 0,
            x11_launches_ok: 0,
            windows_uefi_launches_ok: 0,
            surface_routes_verified_ok: 0,
            clean_teardowns_ok: 0,
            max_desktop_read_wait_us: 0,
            surface_bleed_rejects: 0,
            gpu_lease_rejects: 0,
            read_starvation_rejects: 0,
            mem_overlap_rejects: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Returns count of currently active containers (must reach `0` after teardown).
    #[inline]
    pub fn active_containers(&self) -> u32 {
        self.slots.iter().filter(|s| s.active).count() as u32
    }

    /// Returns count of currently held GPU leases (must reach `0` after teardown).
    #[inline]
    pub fn active_gpu_leases(&self) -> u32 {
        self.slots
            .iter()
            .filter(|s| s.active && s.gpu_lease_id != 0)
            .count() as u32
    }

    /// Launches a concurrent container enforcing disjoint surface, memory domain, GPU lease,
    /// and bounded `<= 15 ms` desktop-core read wait.
    pub fn launch_container(
        &mut self,
        spec: MultiProtoLaunchSpec,
    ) -> Result<(), MultiProtoIsolationError> {
        if spec.container_id == 0
            || spec.surface_id == 0
            || spec.gpu_lease_id == 0
            || spec.mem_domain_id == 0
            || spec.desktop_read_wait_us == 0
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(MultiProtoIsolationError::InvalidParams);
        }
        if spec.desktop_read_wait_us > VTX_MAX_DESKTOP_READ_WAIT_US {
            self.read_starvation_rejects = self.read_starvation_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(MultiProtoIsolationError::DesktopReadStarvation);
        }
        for s in &self.slots {
            if !s.active {
                continue;
            }
            if s.container_id == spec.container_id {
                self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                return Err(MultiProtoIsolationError::DuplicateContainer);
            }
            if s.surface_id == spec.surface_id {
                self.surface_bleed_rejects = self.surface_bleed_rejects.saturating_add(1);
                self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                return Err(MultiProtoIsolationError::CrossProtocolSurfaceBleed);
            }
            if s.mem_domain_id == spec.mem_domain_id {
                self.mem_overlap_rejects = self.mem_overlap_rejects.saturating_add(1);
                self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                return Err(MultiProtoIsolationError::MemoryDomainOverlap);
            }
            if s.gpu_lease_id == spec.gpu_lease_id {
                self.gpu_lease_rejects = self.gpu_lease_rejects.saturating_add(1);
                self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                return Err(MultiProtoIsolationError::GpuLeaseViolation);
            }
        }
        let Some(slot) = self.slots.iter_mut().find(|s| !s.active) else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(MultiProtoIsolationError::SlotTableFull);
        };
        let protocol_tag = match spec.protocol {
            ContainerProtocolKind::Wayland => {
                self.wayland_launches_ok = self.wayland_launches_ok.saturating_add(1);
                1
            }
            ContainerProtocolKind::X11 => {
                self.x11_launches_ok = self.x11_launches_ok.saturating_add(1);
                2
            }
            ContainerProtocolKind::WindowsUefi => {
                self.windows_uefi_launches_ok = self.windows_uefi_launches_ok.saturating_add(1);
                3
            }
        };
        *slot = ProtoContainerSlot {
            active: true,
            container_id: spec.container_id,
            protocol_tag,
            surface_id: spec.surface_id,
            gpu_lease_id: spec.gpu_lease_id,
            mem_domain_id: spec.mem_domain_id,
        };
        if spec.desktop_read_wait_us > self.max_desktop_read_wait_us {
            self.max_desktop_read_wait_us = spec.desktop_read_wait_us;
        }
        Ok(())
    }

    /// Verifies that a surface present/input route targets strictly `container_id`'s own surface.
    pub fn verify_surface_route(
        &mut self,
        container_id: u32,
        target_surface_id: u32,
    ) -> Result<(), MultiProtoIsolationError> {
        let Some(slot) = self
            .slots
            .iter()
            .find(|s| s.active && s.container_id == container_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(MultiProtoIsolationError::InvalidParams);
        };
        if slot.surface_id != target_surface_id {
            self.surface_bleed_rejects = self.surface_bleed_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(MultiProtoIsolationError::CrossProtocolSurfaceBleed);
        }
        self.surface_routes_verified_ok = self.surface_routes_verified_ok.saturating_add(1);
        Ok(())
    }

    /// Tears down `container_id`, rejecting leaked GPU leases fail-closed.
    pub fn teardown_container(
        &mut self,
        container_id: u32,
        gpu_lease_released: bool,
    ) -> Result<(), MultiProtoIsolationError> {
        let Some(idx) = self
            .slots
            .iter()
            .position(|s| s.active && s.container_id == container_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(MultiProtoIsolationError::InvalidParams);
        };
        if !gpu_lease_released {
            self.gpu_lease_rejects = self.gpu_lease_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(MultiProtoIsolationError::GpuLeaseViolation);
        }
        self.slots[idx] = ProtoContainerSlot::default();
        self.clean_teardowns_ok = self.clean_teardowns_ok.saturating_add(1);
        Ok(())
    }

    /// Clearing zero-allocation JSON writer for multi-protocol isolation status.
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"wl\":")?;
        w.push_u64(u64::from(self.wayland_launches_ok))?;
        w.push_str(",\"x11\":")?;
        w.push_u64(u64::from(self.x11_launches_ok))?;
        w.push_str(",\"win\":")?;
        w.push_u64(u64::from(self.windows_uefi_launches_ok))?;
        w.push_str(",\"active\":")?;
        w.push_u64(u64::from(self.active_containers()))?;
        w.push_str(",\"leases\":")?;
        w.push_u64(u64::from(self.active_gpu_leases()))?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 4: `CRNVTX37` AEAD Receipt Sealer (160 B, Cached AES-256-GCM, 0 Allocs)
// ============================================================================

/// Telemetry payload sealed inside one 160-byte `CRNVTX37` AEAD receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnVtx37Telemetry {
    /// True when all 4 physical Intel cores passed the live simultaneous barrier.
    pub all_4_simultaneous: bool,
    /// True when live Intel `vtx.rs` cmdline carried `rcupdate.rcu_expedited=1` & cmdline-bound identity.
    pub vtx_rcu_expedited_parity_ok: bool,
    /// True when prefix-safe `append_json_into` preserved prior bytes intact.
    pub prefix_json_preserved_ok: bool,
    /// True when concurrent Wayland + X11 + Windows UEFI isolation held with 0 leaks.
    pub multiprotocol_isolated_ok: bool,
    /// Passing cold-card Vulkan starts.
    pub cold_vk_starts_ok: u32,
    /// Passing warm-card Vulkan starts.
    pub warm_vk_starts_ok: u32,
    /// Passing direct X11 starts (`0 us` `vk_init`).
    pub x11_direct_starts_ok: u32,
    /// Max warm-card `vk_init` wait in microseconds (`<= 140,000 us`).
    pub max_warm_vk_wait_us: u32,
    /// Verified stored-base cmdline identity hits.
    pub identity_hits_ok: u32,
    /// Verified cmdline-upgrade invalidations forcing clean re-capture.
    pub invalidation_recaptures_ok: u32,
    /// Verified multi-protocol surface routes.
    pub surface_routes_verified_ok: u32,
    /// Clean multi-protocol teardowns (`0` leaked GPU leases).
    pub clean_teardowns_ok: u32,
    /// Max desktop-core read wait in microseconds (`<= 15,000 us`).
    pub max_desktop_read_wait_us: u32,
    /// Real Linux 6.18.65 interactive p99 latency on Core 3 (`< 8,333 us`).
    pub interactive_p99_us: u64,
    /// Total fail-closed adversarial rejections across Cores 0–2.
    pub total_invalid_probes_rejected: u64,
    /// Cmdline-bound stored-base SHA-256 identity digest.
    pub base_identity_sha256: [u8; 32],
    /// Lower 16 bytes of the OVMF Zygote digest.
    pub peer_digest_lo: [u8; 16],
}

/// Fail-closed error returned by [`CrnVtx37ReceiptSealer`] and [`verify_crnvtx37_receipt_noalloc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Receipt37Error {
    /// All-zero encryption key rejected.
    InvalidKey,
    /// Caller buffer does not match `CRNVTX37_RECEIPT_BYTES` (`160 B`).
    InvalidBufferLen,
    /// Nonce counter reached saturation.
    NonceExhausted,
    /// Missing or mismatched `"CRNVTX37"` magic header.
    BadMagic,
    /// Unsupported wire version.
    UnsupportedVersion,
    /// AEAD authentication tag verification failed.
    AuthFailed,
    /// Inner CRC32 or reserved-field check failed after decryption.
    CorruptPayload,
}

/// Cached AES-256-GCM sealer & verifier for 160-byte `CRNVTX37` receipts (`0` steady-state allocs).
pub struct CrnVtx37ReceiptSealer {
    cipher: Aes256Gcm,
    nonce_seq: u64,
}

impl CrnVtx37ReceiptSealer {
    /// Initializes a cached AES-256-GCM receipt sealer, rejecting an all-zero key.
    pub fn new(key: [u8; 32]) -> Result<Self, Receipt37Error> {
        if is_all_zero(&key) {
            return Err(Receipt37Error::InvalidKey);
        }
        Ok(Self {
            cipher: Aes256Gcm::new_from_slice(&key).map_err(|_| Receipt37Error::InvalidKey)?,
            nonce_seq: 1,
        })
    }

    /// Seals `telem` into a 160-byte AEAD `CRNVTX37` receipt in place (`0` allocs).
    pub fn encode_receipt_into(
        &mut self,
        telem: &CrnVtx37Telemetry,
        out: &mut [u8],
    ) -> Result<usize, Receipt37Error> {
        if out.len() != CRNVTX37_RECEIPT_BYTES {
            return Err(Receipt37Error::InvalidBufferLen);
        }
        let seq = self.nonce_seq;
        self.nonce_seq = seq.checked_add(1).ok_or(Receipt37Error::NonceExhausted)?;

        out[0..8].copy_from_slice(&CRNVTX37_MAGIC);
        out[8..12].copy_from_slice(&CRNVTX37_VERSION.to_le_bytes());
        let mut nonce_bytes = [0u8; 12];
        nonce_bytes[0..8].copy_from_slice(&seq.to_le_bytes());
        nonce_bytes[8..12].copy_from_slice(b"VX37");
        out[12..24].copy_from_slice(&nonce_bytes);

        let mut plain = [0u8; 120];
        pack_telemetry(telem, &mut plain);
        let mut aad = [0u8; 24];
        aad.copy_from_slice(&out[0..24]);
        let nonce = Nonce::from_slice(&nonce_bytes);
        let tag = self
            .cipher
            .encrypt_in_place_detached(nonce, &aad, &mut plain)
            .map_err(|_| Receipt37Error::AuthFailed)?;
        out[24..144].copy_from_slice(&plain);
        out[144..160].copy_from_slice(tag.as_slice());
        Ok(CRNVTX37_RECEIPT_BYTES)
    }

    /// Authenticates and decodes a 160-byte `CRNVTX37` receipt using the cached schedule (`0` allocs).
    pub fn verify_receipt_noalloc(
        &self,
        receipt: &[u8],
    ) -> Result<CrnVtx37Telemetry, Receipt37Error> {
        verify_with_cipher(&self.cipher, receipt)
    }
}

/// One-shot cold verification of a 160-byte `CRNVTX37` AEAD receipt (`0` allocs).
pub fn verify_crnvtx37_receipt_noalloc(
    key: &[u8; 32],
    receipt: &[u8],
) -> Result<CrnVtx37Telemetry, Receipt37Error> {
    if is_all_zero(key) {
        return Err(Receipt37Error::InvalidKey);
    }
    let cipher = Aes256Gcm::new_from_slice(key).map_err(|_| Receipt37Error::InvalidKey)?;
    verify_with_cipher(&cipher, receipt)
}

fn pack_telemetry(t: &CrnVtx37Telemetry, plain: &mut [u8; 120]) {
    let flags = u8::from(t.all_4_simultaneous)
        | (u8::from(t.vtx_rcu_expedited_parity_ok) << 1)
        | (u8::from(t.prefix_json_preserved_ok) << 2)
        | (u8::from(t.multiprotocol_isolated_ok) << 3);
    plain[0] = flags;
    plain[1..4].fill(0);
    plain[4..8].copy_from_slice(&t.cold_vk_starts_ok.to_le_bytes());
    plain[8..12].copy_from_slice(&t.warm_vk_starts_ok.to_le_bytes());
    plain[12..16].copy_from_slice(&t.x11_direct_starts_ok.to_le_bytes());
    plain[16..20].copy_from_slice(&t.max_warm_vk_wait_us.to_le_bytes());
    plain[20..24].copy_from_slice(&t.identity_hits_ok.to_le_bytes());
    plain[24..28].copy_from_slice(&t.invalidation_recaptures_ok.to_le_bytes());
    plain[28..32].copy_from_slice(&t.surface_routes_verified_ok.to_le_bytes());
    plain[32..36].copy_from_slice(&t.clean_teardowns_ok.to_le_bytes());
    plain[36..40].copy_from_slice(&t.max_desktop_read_wait_us.to_le_bytes());
    plain[40..48].fill(0);
    plain[48..56].copy_from_slice(&t.interactive_p99_us.to_le_bytes());
    plain[56..64].copy_from_slice(&t.total_invalid_probes_rejected.to_le_bytes());
    plain[64..96].copy_from_slice(&t.base_identity_sha256);
    plain[96..112].copy_from_slice(&t.peer_digest_lo);
    plain[112..116].fill(0);
    let crc = crc32_ieee_fast(&plain[0..116]);
    plain[116..120].copy_from_slice(&crc.to_le_bytes());
}

fn verify_with_cipher(
    cipher: &Aes256Gcm,
    receipt: &[u8],
) -> Result<CrnVtx37Telemetry, Receipt37Error> {
    if receipt.len() != CRNVTX37_RECEIPT_BYTES {
        return Err(Receipt37Error::InvalidBufferLen);
    }
    if receipt[0..8] != CRNVTX37_MAGIC {
        return Err(Receipt37Error::BadMagic);
    }
    let ver = u32::from_le_bytes([receipt[8], receipt[9], receipt[10], receipt[11]]);
    if ver != CRNVTX37_VERSION {
        return Err(Receipt37Error::UnsupportedVersion);
    }
    let nonce = Nonce::from_slice(&receipt[12..24]);
    let tag = Tag::from_slice(&receipt[144..160]);
    let mut plain = [0u8; 120];
    plain.copy_from_slice(&receipt[24..144]);
    cipher
        .decrypt_in_place_detached(nonce, &receipt[0..24], &mut plain, tag)
        .map_err(|_| Receipt37Error::AuthFailed)?;

    if plain[1..4] != [0u8; 3]
        || (plain[0] & !0x0F) != 0
        || plain[40..48] != [0u8; 8]
        || plain[112..116] != [0u8; 4]
    {
        return Err(Receipt37Error::CorruptPayload);
    }
    let stored_crc = u32::from_le_bytes([plain[116], plain[117], plain[118], plain[119]]);
    if stored_crc != crc32_ieee_fast(&plain[0..116]) {
        return Err(Receipt37Error::CorruptPayload);
    }
    let mut base_identity_sha256 = [0u8; 32];
    base_identity_sha256.copy_from_slice(&plain[64..96]);
    let mut peer_digest_lo = [0u8; 16];
    peer_digest_lo.copy_from_slice(&plain[96..112]);
    let flags = plain[0];
    Ok(CrnVtx37Telemetry {
        all_4_simultaneous: (flags & 1) != 0,
        vtx_rcu_expedited_parity_ok: (flags & 2) != 0,
        prefix_json_preserved_ok: (flags & 4) != 0,
        multiprotocol_isolated_ok: (flags & 8) != 0,
        cold_vk_starts_ok: u32::from_le_bytes([plain[4], plain[5], plain[6], plain[7]]),
        warm_vk_starts_ok: u32::from_le_bytes([plain[8], plain[9], plain[10], plain[11]]),
        x11_direct_starts_ok: u32::from_le_bytes([plain[12], plain[13], plain[14], plain[15]]),
        max_warm_vk_wait_us: u32::from_le_bytes([plain[16], plain[17], plain[18], plain[19]]),
        identity_hits_ok: u32::from_le_bytes([plain[20], plain[21], plain[22], plain[23]]),
        invalidation_recaptures_ok: u32::from_le_bytes([
            plain[24], plain[25], plain[26], plain[27],
        ]),
        surface_routes_verified_ok: u32::from_le_bytes([
            plain[28], plain[29], plain[30], plain[31],
        ]),
        clean_teardowns_ok: u32::from_le_bytes([plain[32], plain[33], plain[34], plain[35]]),
        max_desktop_read_wait_us: u32::from_le_bytes([plain[36], plain[37], plain[38], plain[39]]),
        interactive_p99_us: u64::from_le_bytes([
            plain[48], plain[49], plain[50], plain[51], plain[52], plain[53], plain[54], plain[55],
        ]),
        total_invalid_probes_rejected: u64::from_le_bytes([
            plain[56], plain[57], plain[58], plain[59], plain[60], plain[61], plain[62], plain[63],
        ]),
        base_identity_sha256,
        peer_digest_lo,
    })
}

// ============================================================================
// Part 5: End-to-End Phase 37 Summary & Prefix-Safe Zero-Alloc JSON Serializer
// ============================================================================

/// Fail-closed 4-core simultaneous Phase 37 summary (`CRNVTX37`, Probe #36).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVkInitCmdlineMultiProtoSummary {
    /// True if embedded real Linux 6.18.65 `bzImage` booted in Stage 1.
    pub real_linux_present: bool,
    /// True if embedded unmodified 4 MiB EDK2 `OVMF.4m.fd` booted in Stage 1.
    pub ovmf_present: bool,
    /// True if live Intel `vtx.rs` program-guest cmdlines carry `rcupdate.rcu_expedited=1`
    /// and cmdline-bound stored-base identity invalidates stale snapshots.
    pub vtx_rcu_expedited_parity_ok: bool,
    /// VM arena bytes after Stage 1 teardown (`== 0`).
    pub arena_bytes_mid: u64,
    /// True when all 4 physical Intel cores entered the live simultaneous barrier.
    pub all_4_simultaneous: bool,
    /// Physical LAPIC ID executing Core 0 `vk_init` warm-card gate.
    pub vkinit_host_apic: u32,
    /// Physical LAPIC ID executing Core 1 OVMF + stored-base cmdline identity gate.
    pub ovmf_cmdline_host_apic: u32,
    /// Physical LAPIC ID executing Core 2 multi-protocol launch isolation gate.
    pub multiprotocol_host_apic: u32,
    /// Physical LAPIC ID executing Core 3 real Linux 6.18.65 interactive pacing.
    pub linux_interactive_host_apic: u32,
    /// Distinct VPID assigned to Core 3 Linux guest.
    pub interactive_vpid: u16,
    /// Distinct VPID assigned to Core 1 OVMF guest.
    pub ovmf_vpid: u16,
    /// True if Core 3 Linux interactive clone succeeded.
    pub interactive_ok: bool,
    /// True if Core 1 OVMF clone succeeded.
    pub ovmf_ok: bool,
    /// Live PID reported by OVMF Windows-agent clone (`== 4001`).
    pub ovmf_pid: u32,
    /// Measured 120 Hz interactive p99 latency in microseconds (`< 8,333 us`).
    pub interactive_p99_us: u64,
    /// Count of interactive 120 Hz budget violations (`== 0`).
    pub interactive_budget_violations: u32,
    /// Passing cold-card Vulkan starts (`<= 220 ms`).
    pub cold_vk_starts_ok: u32,
    /// Passing warm-card Vulkan starts (`<= 140 ms`, `< cold`).
    pub warm_vk_starts_ok: u32,
    /// Passing direct X11 starts (`0 us` `vk_init`).
    pub x11_direct_starts_ok: u32,
    /// Max accepted cold-card `vk_init` wait (`<= 220,000 us`).
    pub max_cold_vk_wait_us: u64,
    /// Max accepted warm-card `vk_init` wait (`<= 140,000 us`).
    pub max_warm_vk_wait_us: u64,
    /// Max observed X11 `vk_init` stall (`== 0`).
    pub max_x11_vk_stall_us: u64,
    /// Rejected unattributed `> 160 ms` compositor init stalls.
    pub unattributed_stall_rejects: u32,
    /// Rejected warm-card regressions.
    pub warm_regression_rejects: u32,
    /// Rejected misattributed waits / X11 non-zero `vk_init`.
    pub misattributed_wait_rejects: u32,
    /// Rejected `> 220 ms` cold-card overruns.
    pub cold_overrun_rejects: u32,
    /// Verified stored-base cmdline identity hits.
    pub identity_hits_ok: u32,
    /// Verified cmdline-upgrade invalidations forcing clean re-capture.
    pub invalidation_recaptures_ok: u32,
    /// Rejected cmdline-blind digest collisions / forged digests.
    pub cmdline_blind_collision_rejects: u32,
    /// Rejected stale-snapshot reuse attempts across cmdline upgrades.
    pub stale_reuse_rejects: u32,
    /// Rejected forged `/sys/kernel/rcu_expedited == 0` claims.
    pub forged_rcu_zero_rejects: u32,
    /// Successful concurrent Wayland launches.
    pub wayland_launches_ok: u32,
    /// Successful concurrent X11 launches.
    pub x11_launches_ok: u32,
    /// Successful concurrent Windows UEFI launches.
    pub windows_uefi_launches_ok: u32,
    /// Verified same-owner surface routes.
    pub surface_routes_verified_ok: u32,
    /// Clean multi-protocol teardowns (`0` leaked GPU leases).
    pub clean_teardowns_ok: u32,
    /// Max accepted desktop-core read wait (`<= 15,000 us`).
    pub max_desktop_read_wait_us: u64,
    /// Rejected cross-protocol surface bleed probes.
    pub surface_bleed_rejects: u32,
    /// Rejected GPU lease overlap / teardown leak probes.
    pub gpu_lease_rejects: u32,
    /// Rejected desktop-core read starvation (`> 15 ms` / `> 25 ms`) probes.
    pub read_starvation_rejects: u32,
    /// Active leaked containers remaining (`== 0`).
    pub leaked_containers: u32,
    /// Active leaked GPU leases remaining (`== 0`).
    pub leaked_gpu_leases: u32,
    /// Total fail-closed adversarial rejections across Cores 0–2 (`>= 1,000`).
    pub total_invalid_probes_rejected: u64,
    /// True when prefix-safe `append_json_into` preserved prior prefix bytes.
    pub prefix_json_preserved_ok: bool,
    /// True when 160-byte AEAD `CRNVTX37` receipt sealed & verified (cached + cold).
    pub crnvtx37_receipt_ok: bool,
    /// True when 1-bit tamper on `CRNVTX37` receipt was rejected fail-closed.
    pub crnvtx37_tamper_rejected: bool,
    /// VM arena bytes remaining after full teardown (`== 0`).
    pub arena_bytes_after: u64,
}

impl VtxVkInitCmdlineMultiProtoSummary {
    /// Fail-closed verification across every Phase 37 bare-metal invariant.
    pub fn verify(&self) -> bool {
        let apics = [
            self.vkinit_host_apic,
            self.ovmf_cmdline_host_apic,
            self.multiprotocol_host_apic,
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
        self.vtx_rcu_expedited_parity_ok
            && self.arena_bytes_mid == 0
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
            && self.cold_vk_starts_ok >= 40
            && self.warm_vk_starts_ok >= 80
            && self.x11_direct_starts_ok >= 80
            && self.max_cold_vk_wait_us > 0
            && self.max_cold_vk_wait_us <= VTX_MAX_COLD_VK_INIT_WAIT_US
            && self.max_warm_vk_wait_us > 0
            && self.max_warm_vk_wait_us <= VTX_MAX_WARM_VK_INIT_WAIT_US
            && self.max_warm_vk_wait_us < self.max_cold_vk_wait_us
            && self.max_x11_vk_stall_us == 0
            && self.unattributed_stall_rejects >= 80
            && self.warm_regression_rejects >= 80
            && self.misattributed_wait_rejects >= 160
            && self.cold_overrun_rejects >= 80
            && self.identity_hits_ok >= 80
            && self.invalidation_recaptures_ok >= 80
            && self.cmdline_blind_collision_rejects >= 160
            && self.stale_reuse_rejects >= 80
            && self.forged_rcu_zero_rejects >= 80
            && self.wayland_launches_ok >= 60
            && self.x11_launches_ok >= 60
            && self.windows_uefi_launches_ok >= 60
            && self.surface_routes_verified_ok >= 180
            && self.clean_teardowns_ok >= 180
            && self.max_desktop_read_wait_us > 0
            && self.max_desktop_read_wait_us <= VTX_MAX_DESKTOP_READ_WAIT_US
            && self.surface_bleed_rejects >= 160
            && self.gpu_lease_rejects >= 160
            && self.read_starvation_rejects >= 80
            && self.leaked_containers == 0
            && self.leaked_gpu_leases == 0
            && self.total_invalid_probes_rejected >= 1_000
            && self.prefix_json_preserved_ok
            && self.crnvtx37_receipt_ok
            && self.crnvtx37_tamper_rejected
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
        w.push_str(", \"vtx_rcu_expedited_parity_ok\": ")?;
        w.push_bool(self.vtx_rcu_expedited_parity_ok)?;
        w.push_str(", \"arena_bytes_mid\": ")?;
        w.push_u64(self.arena_bytes_mid)?;
        w.push_str(", \"all_4_simultaneous\": ")?;
        w.push_bool(self.all_4_simultaneous)?;
        w.push_str(", \"vkinit_host_apic\": ")?;
        w.push_u64(u64::from(self.vkinit_host_apic))?;
        w.push_str(", \"ovmf_cmdline_host_apic\": ")?;
        w.push_u64(u64::from(self.ovmf_cmdline_host_apic))?;
        w.push_str(", \"multiprotocol_host_apic\": ")?;
        w.push_u64(u64::from(self.multiprotocol_host_apic))?;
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
        w.push_str(", \"cold_vk_starts_ok\": ")?;
        w.push_u64(u64::from(self.cold_vk_starts_ok))?;
        w.push_str(", \"warm_vk_starts_ok\": ")?;
        w.push_u64(u64::from(self.warm_vk_starts_ok))?;
        w.push_str(", \"x11_direct_starts_ok\": ")?;
        w.push_u64(u64::from(self.x11_direct_starts_ok))?;
        w.push_str(", \"max_cold_vk_wait_us\": ")?;
        w.push_u64(self.max_cold_vk_wait_us)?;
        w.push_str(", \"max_warm_vk_wait_us\": ")?;
        w.push_u64(self.max_warm_vk_wait_us)?;
        w.push_str(", \"max_x11_vk_stall_us\": ")?;
        w.push_u64(self.max_x11_vk_stall_us)?;
        w.push_str(", \"unattributed_stall_rejects\": ")?;
        w.push_u64(u64::from(self.unattributed_stall_rejects))?;
        w.push_str(", \"warm_regression_rejects\": ")?;
        w.push_u64(u64::from(self.warm_regression_rejects))?;
        w.push_str(", \"misattributed_wait_rejects\": ")?;
        w.push_u64(u64::from(self.misattributed_wait_rejects))?;
        w.push_str(", \"cold_overrun_rejects\": ")?;
        w.push_u64(u64::from(self.cold_overrun_rejects))?;
        w.push_str(", \"identity_hits_ok\": ")?;
        w.push_u64(u64::from(self.identity_hits_ok))?;
        w.push_str(", \"invalidation_recaptures_ok\": ")?;
        w.push_u64(u64::from(self.invalidation_recaptures_ok))?;
        w.push_str(", \"cmdline_blind_collision_rejects\": ")?;
        w.push_u64(u64::from(self.cmdline_blind_collision_rejects))?;
        w.push_str(", \"stale_reuse_rejects\": ")?;
        w.push_u64(u64::from(self.stale_reuse_rejects))?;
        w.push_str(", \"forged_rcu_zero_rejects\": ")?;
        w.push_u64(u64::from(self.forged_rcu_zero_rejects))?;
        w.push_str(", \"wayland_launches_ok\": ")?;
        w.push_u64(u64::from(self.wayland_launches_ok))?;
        w.push_str(", \"x11_launches_ok\": ")?;
        w.push_u64(u64::from(self.x11_launches_ok))?;
        w.push_str(", \"windows_uefi_launches_ok\": ")?;
        w.push_u64(u64::from(self.windows_uefi_launches_ok))?;
        w.push_str(", \"surface_routes_verified_ok\": ")?;
        w.push_u64(u64::from(self.surface_routes_verified_ok))?;
        w.push_str(", \"clean_teardowns_ok\": ")?;
        w.push_u64(u64::from(self.clean_teardowns_ok))?;
        w.push_str(", \"max_desktop_read_wait_us\": ")?;
        w.push_u64(self.max_desktop_read_wait_us)?;
        w.push_str(", \"surface_bleed_rejects\": ")?;
        w.push_u64(u64::from(self.surface_bleed_rejects))?;
        w.push_str(", \"gpu_lease_rejects\": ")?;
        w.push_u64(u64::from(self.gpu_lease_rejects))?;
        w.push_str(", \"read_starvation_rejects\": ")?;
        w.push_u64(u64::from(self.read_starvation_rejects))?;
        w.push_str(", \"leaked_containers\": ")?;
        w.push_u64(u64::from(self.leaked_containers))?;
        w.push_str(", \"leaked_gpu_leases\": ")?;
        w.push_u64(u64::from(self.leaked_gpu_leases))?;
        w.push_str(", \"total_invalid_probes_rejected\": ")?;
        w.push_u64(self.total_invalid_probes_rejected)?;
        w.push_str(", \"prefix_json_preserved_ok\": ")?;
        w.push_bool(self.prefix_json_preserved_ok)?;
        w.push_str(", \"crnvtx37_receipt_ok\": ")?;
        w.push_bool(self.crnvtx37_receipt_ok)?;
        w.push_str(", \"crnvtx37_tamper_rejected\": ")?;
        w.push_bool(self.crnvtx37_tamper_rejected)?;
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
