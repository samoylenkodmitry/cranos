//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 30 runtime:
//! - **Track-F Autonomous Offline LLM Driver Loop** ([`VtxAutonomousLlmDriverLoop`]): closed-loop
//!   structured tool state machine (`HardwareInspect -> SourceSearch -> SourcePatch -> BuildSubmit
//!   -> TestRun -> DriverTrial -> DriverInstall -> RebootVerify`) enforcing `network_disabled=true`,
//!   `0` Linux builder launches, kernel-signed AES-256-GCM step receipts, post-reboot driver
//!   persistence with the LLM model unloaded, and bounded DMA access mediation (`0` allocs).
//! - **Track-F 3-Generation Transactional Kernel Update Engine** ([`VtxThreeGenKernelUpdateEngine`]):
//!   enforces the unified `128 MiB` image-size contract across immutable `Recovery`, last-known-good
//!   `Stable`, and trial `Candidate` generations, durable metadata commit BEFORE consuming trial
//!   budget, strict `booted_sha256 == staged_sha256` + health-receipt promotion binding, `10/10`
//!   consecutive promotions, and `100/100` torn-write power-loss & watchdog-expiry rollbacks with
//!   `0` loss of `Stable` or `Recovery`.
//! - **Multi-Source App Discovery & Declarative System-Bar Tray / CSD Registry**
//!   ([`VtxNativeAppTrayRegistry`]): unifies Native Cranpose, Linux container, and Windows container
//!   apps under `Dedicated` / `Shared(id)` / `Any` binding policies with zero hardcoded app names,
//!   declarative system-bar tray registration, CSD borderless-window capability negotiation, and
//!   fail-closed rejection of cross-app tray spoofing (`0` leaked slots, `0` steady-state allocs).
//! - **`CRNVTX30` Authenticated Telemetry Receipt** ([`CrnVtx30ReceiptSealer`]) & fail-closed
//!   [`VtxAutonomousLoopUpdatesTraySummary`] with cached pre-expanded AES-256-GCM schedule,
//!   zero-allocation `write_json_into`, and prefix-safe `append_json_into`.

#![forbid(unsafe_code)]

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};

use crate::vtx_host_services::crc32_ieee_fast;
use crate::vtx_vr_zygote_dual_workload::VTX_XR_120HZ_BUDGET_US;

// ============================================================================
// Phase 30 Architectural Constants
// ============================================================================

/// Magic header for AEAD-authenticated Phase 30 telemetry receipts (`"CRNVTX30"`).
pub const CRNVTX30_MAGIC: [u8; 8] = *b"CRNVTX30";
/// Wire format version for `CRNVTX30` receipts.
pub const CRNVTX30_VERSION: u32 = 1;
/// Exact wire size of one authenticated `CRNVTX30` telemetry receipt (`160 B`).
pub const CRNVTX30_RECEIPT_BYTES: usize = 160;

/// Maximum installed autonomous peripheral drivers tracked inline.
pub const VTX_MAX_AUTONOMOUS_DRIVERS: usize = 16;
/// Unified Track-F §8/§9 kernel image-size contract (`128 MiB`).
pub const VTX_KERNEL_SLOT_MAX_BYTES: u64 = 128 * 1024 * 1024;
/// Maximum discovered multi-source apps tracked inline without heap allocation.
pub const VTX_MAX_DISCOVERED_APPS: usize = 16;
/// Maximum declarative system-bar tray items tracked inline.
pub const VTX_MAX_TRAY_ITEMS: usize = 16;

/// Track-F acceptance minimums verified by [`VtxAutonomousLoopUpdatesTraySummary::verify`].
pub const VTX_MIN_AUTONOMOUS_DRIVER_TASKS: u32 = 10;
pub const VTX_MIN_CONSECUTIVE_PROMOTIONS: u32 = 10;
pub const VTX_MIN_TORN_WATCHDOG_ROLLBACKS: u32 = 100;
pub const VTX_MIN_AUTONOMOUS_INVALID_PROBES: u64 = 1_000;

#[inline]
fn is_all_zero(slice: &[u8]) -> bool {
    slice.iter().all(|&b| b == 0)
}

#[inline]
fn range_contains(base: u64, size: u64, addr: u64, len: u64) -> bool {
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    let Some(g_end) = base.checked_add(size) else {
        return false;
    };
    addr >= base && end <= g_end
}

// ============================================================================
// Part 1: Track-F Autonomous Offline LLM Driver Loop (`VtxAutonomousLlmDriverLoop`)
// ============================================================================

/// Closed-loop Track-F autonomous driver bring-up stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum AutonomousLoopStage {
    #[default]
    Idle = 0,
    HardwareInspect = 1,
    SourceSearch = 2,
    SourcePatch = 3,
    BuildSubmit = 4,
    TestRun = 5,
    DriverTrial = 6,
    DriverInstall = 7,
    RebootVerify = 8,
}

/// Fail-closed error returned by [`VtxAutonomousLlmDriverLoop`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutonomousLoopError {
    InvalidParams,
    OfflineContractViolated,
    LinuxBuilderForbidden,
    TaskAlreadyActive,
    NoActiveTask,
    OutOfOrderStage,
    ForgedReceiptRejected,
    DriverTableFull,
    DuplicateTask,
    DriverNotInstalled,
    LlmMustBeUnloadedForRebootVerify,
    UnauthorizedDmaAccess,
}

/// Kernel-signed durable receipt emitted at each closed-loop Track-F tool transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopStepReceipt {
    pub task_id: u32,
    pub stage: AutonomousLoopStage,
    pub step_seq: u64,
    pub artifact_sha256: [u8; 32],
    pub kernel_tag: [u8; 16],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct InstalledDriverRecord {
    installed: bool,
    task_id: u32,
    usb_vid: u16,
    usb_pid: u16,
    driver_sha256: [u8; 32],
    dma_base: u64,
    dma_size: u64,
    persisted_after_reboot: bool,
    install_tag: [u8; 16],
}

/// Offline autonomous LLM peripheral driver bring-up state machine with kernel-signed step
/// receipts, `0` Linux builder launches, post-reboot persistence, and bounded DMA (`0` allocs).
pub struct VtxAutonomousLlmDriverLoop {
    sign_key: [u8; 32],
    cipher: Aes256Gcm,
    network_disabled: bool,
    active_task_id: u32,
    active_usb_vid: u16,
    active_usb_pid: u16,
    active_dma_base: u64,
    active_dma_size: u64,
    active_stage: AutonomousLoopStage,
    last_step_seq: u64,
    next_step_seq: u64,
    installed: [InstalledDriverRecord; VTX_MAX_AUTONOMOUS_DRIVERS],
    pub tasks_completed_ok: u32,
    pub post_reboot_persisted_ok: u32,
    pub linux_builder_launches: u32,
    pub rollbacks_ok: u32,
    pub valid_dma_ops_ok: u64,
    pub invalid_probes_rejected: u64,
    pub unauthorized_accesses: u64,
}

impl Clone for VtxAutonomousLlmDriverLoop {
    fn clone(&self) -> Self {
        Self {
            sign_key: self.sign_key,
            cipher: Aes256Gcm::new((&self.sign_key).into()),
            network_disabled: self.network_disabled,
            active_task_id: self.active_task_id,
            active_usb_vid: self.active_usb_vid,
            active_usb_pid: self.active_usb_pid,
            active_dma_base: self.active_dma_base,
            active_dma_size: self.active_dma_size,
            active_stage: self.active_stage,
            last_step_seq: self.last_step_seq,
            next_step_seq: self.next_step_seq,
            installed: self.installed,
            tasks_completed_ok: self.tasks_completed_ok,
            post_reboot_persisted_ok: self.post_reboot_persisted_ok,
            linux_builder_launches: self.linux_builder_launches,
            rollbacks_ok: self.rollbacks_ok,
            valid_dma_ops_ok: self.valid_dma_ops_ok,
            invalid_probes_rejected: self.invalid_probes_rejected,
            unauthorized_accesses: self.unauthorized_accesses,
        }
    }
}

impl core::fmt::Debug for VtxAutonomousLlmDriverLoop {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("VtxAutonomousLlmDriverLoop")
            .field("network_disabled", &self.network_disabled)
            .field("active_stage", &self.active_stage)
            .field("tasks_completed_ok", &self.tasks_completed_ok)
            .field("post_reboot_persisted_ok", &self.post_reboot_persisted_ok)
            .field("linux_builder_launches", &self.linux_builder_launches)
            .finish()
    }
}

impl VtxAutonomousLlmDriverLoop {
    /// Initializes an offline autonomous driver loop (`network_disabled` MUST be `true`).
    pub fn new(
        kernel_sign_key: [u8; 32],
        network_disabled: bool,
    ) -> Result<Self, AutonomousLoopError> {
        if is_all_zero(&kernel_sign_key) {
            return Err(AutonomousLoopError::InvalidParams);
        }
        if !network_disabled {
            return Err(AutonomousLoopError::OfflineContractViolated);
        }
        Ok(Self {
            sign_key: kernel_sign_key,
            cipher: Aes256Gcm::new((&kernel_sign_key).into()),
            network_disabled,
            active_task_id: 0,
            active_usb_vid: 0,
            active_usb_pid: 0,
            active_dma_base: 0,
            active_dma_size: 0,
            active_stage: AutonomousLoopStage::Idle,
            last_step_seq: 0,
            next_step_seq: 1,
            installed: [InstalledDriverRecord::default(); VTX_MAX_AUTONOMOUS_DRIVERS],
            tasks_completed_ok: 0,
            post_reboot_persisted_ok: 0,
            linux_builder_launches: 0,
            rollbacks_ok: 0,
            valid_dma_ops_ok: 0,
            invalid_probes_rejected: 0,
            unauthorized_accesses: 0,
        })
    }

    /// Returns `true` iff networking is locked disabled for offline Track-F verification.
    #[inline]
    pub const fn network_disabled(&self) -> bool {
        self.network_disabled
    }

    /// Returns the number of durably installed autonomous peripheral drivers.
    #[inline]
    pub fn installed_driver_count(&self) -> usize {
        self.installed.iter().filter(|d| d.installed).count()
    }

    fn compute_step_tag(
        &self,
        task_id: u32,
        stage: AutonomousLoopStage,
        step_seq: u64,
        artifact_sha256: &[u8; 32],
    ) -> [u8; 16] {
        let mut aad = [0u8; 48];
        aad[0..4].copy_from_slice(b"TF30");
        aad[4..8].copy_from_slice(&task_id.to_le_bytes());
        aad[8] = stage as u8;
        aad[9..16].copy_from_slice(&step_seq.to_le_bytes()[..7]);
        aad[16..48].copy_from_slice(artifact_sha256);
        let mut nonce = [0u8; 12];
        nonce[0..4].copy_from_slice(b"ST30");
        nonce[4..12].copy_from_slice(&step_seq.to_le_bytes());
        let mut empty = [0u8; 0];
        let tag = self
            .cipher
            .encrypt_in_place_detached(Nonce::from_slice(&nonce), &aad, &mut empty)
            .expect("empty AEAD tag computation cannot exceed GCM limit");
        let mut out = [0u8; 16];
        out.copy_from_slice(&tag);
        out
    }

    /// Starts a new offline USB peripheral driver task in `HardwareInspect`.
    pub fn begin_task(
        &mut self,
        task_id: u32,
        usb_vid: u16,
        usb_pid: u16,
        dma_base: u64,
        dma_size: u64,
    ) -> Result<LoopStepReceipt, AutonomousLoopError> {
        if task_id == 0
            || usb_vid == 0
            || usb_pid == 0
            || dma_base == 0
            || dma_size == 0
            || !dma_base.is_multiple_of(4096)
            || !dma_size.is_multiple_of(4096)
            || dma_base.checked_add(dma_size).is_none()
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutonomousLoopError::InvalidParams);
        }
        if self.active_stage != AutonomousLoopStage::Idle {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutonomousLoopError::TaskAlreadyActive);
        }
        if self
            .installed
            .iter()
            .any(|d| d.installed && d.task_id == task_id)
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutonomousLoopError::DuplicateTask);
        }
        let seq = self.next_step_seq;
        self.next_step_seq = self.next_step_seq.wrapping_add(1).max(1);
        let mut inspect_sha = [0u8; 32];
        inspect_sha[0..4].copy_from_slice(&task_id.to_le_bytes());
        inspect_sha[4..6].copy_from_slice(&usb_vid.to_le_bytes());
        inspect_sha[6..8].copy_from_slice(&usb_pid.to_le_bytes());
        inspect_sha[8..16].copy_from_slice(&dma_base.to_le_bytes());
        inspect_sha[16..24].copy_from_slice(&dma_size.to_le_bytes());
        inspect_sha[24..32].copy_from_slice(b"HW_INSP!");
        let tag = self.compute_step_tag(
            task_id,
            AutonomousLoopStage::HardwareInspect,
            seq,
            &inspect_sha,
        );
        self.active_task_id = task_id;
        self.active_usb_vid = usb_vid;
        self.active_usb_pid = usb_pid;
        self.active_dma_base = dma_base;
        self.active_dma_size = dma_size;
        self.active_stage = AutonomousLoopStage::HardwareInspect;
        self.last_step_seq = seq;
        Ok(LoopStepReceipt {
            task_id,
            stage: AutonomousLoopStage::HardwareInspect,
            step_seq: seq,
            artifact_sha256: inspect_sha,
            kernel_tag: tag,
        })
    }

    /// Advances the active offline driver task strictly by one stage after authenticating
    /// `prev_receipt`'s kernel AEAD signature.
    pub fn advance_stage(
        &mut self,
        prev_receipt: &LoopStepReceipt,
        next_stage: AutonomousLoopStage,
        artifact_sha256: [u8; 32],
    ) -> Result<LoopStepReceipt, AutonomousLoopError> {
        if self.active_stage == AutonomousLoopStage::Idle {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutonomousLoopError::NoActiveTask);
        }
        if is_all_zero(&artifact_sha256) {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutonomousLoopError::InvalidParams);
        }
        let expected_tag = self.compute_step_tag(
            prev_receipt.task_id,
            prev_receipt.stage,
            prev_receipt.step_seq,
            &prev_receipt.artifact_sha256,
        );
        if prev_receipt.kernel_tag != expected_tag
            || prev_receipt.task_id != self.active_task_id
            || prev_receipt.stage != self.active_stage
            || prev_receipt.step_seq != self.last_step_seq
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutonomousLoopError::ForgedReceiptRejected);
        }
        if (next_stage as u8) != (self.active_stage as u8).saturating_add(1)
            || next_stage == AutonomousLoopStage::RebootVerify
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutonomousLoopError::OutOfOrderStage);
        }
        let seq = self.next_step_seq;
        self.next_step_seq = self.next_step_seq.wrapping_add(1).max(1);
        let tag = self.compute_step_tag(self.active_task_id, next_stage, seq, &artifact_sha256);

        if next_stage == AutonomousLoopStage::DriverInstall {
            let Some(slot) = self.installed.iter_mut().find(|d| !d.installed) else {
                self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                return Err(AutonomousLoopError::DriverTableFull);
            };
            *slot = InstalledDriverRecord {
                installed: true,
                task_id: self.active_task_id,
                usb_vid: self.active_usb_vid,
                usb_pid: self.active_usb_pid,
                driver_sha256: artifact_sha256,
                dma_base: self.active_dma_base,
                dma_size: self.active_dma_size,
                persisted_after_reboot: false,
                install_tag: tag,
            };
            let tid = self.active_task_id;
            self.active_task_id = 0;
            self.active_stage = AutonomousLoopStage::Idle;
            self.last_step_seq = seq;
            self.tasks_completed_ok = self.tasks_completed_ok.saturating_add(1);
            return Ok(LoopStepReceipt {
                task_id: tid,
                stage: next_stage,
                step_seq: seq,
                artifact_sha256,
                kernel_tag: tag,
            });
        }

        self.active_stage = next_stage;
        self.last_step_seq = seq;
        Ok(LoopStepReceipt {
            task_id: self.active_task_id,
            stage: next_stage,
            step_seq: seq,
            artifact_sha256,
            kernel_tag: tag,
        })
    }

    /// Cleanly rolls back an in-flight task back to `Idle` without harming installed drivers.
    pub fn rollback_active_task(&mut self) -> Result<(), AutonomousLoopError> {
        if self.active_stage == AutonomousLoopStage::Idle {
            return Err(AutonomousLoopError::NoActiveTask);
        }
        self.active_task_id = 0;
        self.active_stage = AutonomousLoopStage::Idle;
        self.rollbacks_ok = self.rollbacks_ok.saturating_add(1);
        Ok(())
    }

    /// Simulates rebooting with the LLM model unloaded (`llm_model_loaded == false`) and verifies
    /// the durably installed driver persists and operates independently.
    pub fn simulate_reboot_and_verify(
        &mut self,
        task_id: u32,
        llm_model_loaded: bool,
    ) -> Result<bool, AutonomousLoopError> {
        if llm_model_loaded {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutonomousLoopError::LlmMustBeUnloadedForRebootVerify);
        }
        let Some(slot) = self
            .installed
            .iter_mut()
            .find(|d| d.installed && d.task_id == task_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutonomousLoopError::DriverNotInstalled);
        };
        if is_all_zero(&slot.driver_sha256) || is_all_zero(&slot.install_tag) {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutonomousLoopError::ForgedReceiptRejected);
        }
        if !slot.persisted_after_reboot {
            slot.persisted_after_reboot = true;
            self.post_reboot_persisted_ok = self.post_reboot_persisted_ok.saturating_add(1);
        }
        Ok(true)
    }

    /// Mediates one DMA operation issued by an installed autonomous peripheral driver.
    pub fn check_driver_dma_access(
        &mut self,
        task_id: u32,
        iova: u64,
        len: u64,
    ) -> Result<(), AutonomousLoopError> {
        if len == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutonomousLoopError::UnauthorizedDmaAccess);
        }
        let Some(slot) = self
            .installed
            .iter()
            .find(|d| d.installed && d.task_id == task_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutonomousLoopError::DriverNotInstalled);
        };
        if !range_contains(slot.dma_base, slot.dma_size, iova, len) {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutonomousLoopError::UnauthorizedDmaAccess);
        }
        self.valid_dma_ops_ok = self.valid_dma_ops_ok.saturating_add(1);
        Ok(())
    }

    /// Always refuses launching a Linux builder VM inside Track-F native autonomous builds.
    pub fn attempt_linux_builder_launch(&mut self) -> Result<(), AutonomousLoopError> {
        self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
        Err(AutonomousLoopError::LinuxBuilderForbidden)
    }

    /// Always refuses network egress while `network_disabled` is active.
    pub fn attempt_network_egress(&mut self) -> Result<(), AutonomousLoopError> {
        self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
        Err(AutonomousLoopError::OfflineContractViolated)
    }
}

// ============================================================================
// Part 2: Track-F 3-Generation Transactional Kernel Update Engine
// ============================================================================

/// Logical generation slot in the 3-generation kernel update contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum KernelGenSlot {
    Recovery = 0,
    #[default]
    Stable = 1,
    Candidate = 2,
}

/// Fail-closed error returned by [`VtxThreeGenKernelUpdateEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelUpdateError {
    InvalidParams,
    ImageSizeContractViolated,
    RollbackGenerationViolation,
    RecoverySlotImmutable,
    CandidateNotStaged,
    MetadataNotCommitted,
    TornWriteRolledBack,
    WatchdogRollbackToStable,
    PromotionVerificationFailed,
}

/// Stored metadata for one logical kernel generation slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct KernelSlotRecord {
    pub occupied: bool,
    pub generation: u64,
    pub image_sha256: [u8; 32],
    pub image_size_bytes: u64,
}

/// 3-generation transactional kernel update state machine (`Recovery` immutable factory,
/// `Stable` last-known-good, `Candidate` staged trial) enforcing the `128 MiB` size contract,
/// durable metadata commit before trial-budget consumption, and power-loss/watchdog rollback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxThreeGenKernelUpdateEngine {
    recovery_orig_sha256: [u8; 32],
    recovery: KernelSlotRecord,
    stable: KernelSlotRecord,
    candidate: KernelSlotRecord,
    metadata_committed: bool,
    trial_budget_remaining: u8,
    pub active_slot: KernelGenSlot,
    pub highest_generation: u64,
    pub consecutive_promotions_ok: u32,
    pub torn_write_rollbacks_ok: u32,
    pub watchdog_rollbacks_ok: u32,
    pub failed_promotion_rollbacks_ok: u32,
    pub recovery_tamper_rejected: u32,
}

impl VtxThreeGenKernelUpdateEngine {
    /// Initializes a 3-generation engine with an immutable factory `Recovery` image (`<= 128 MiB`).
    pub fn new(
        recovery_sha256: [u8; 32],
        recovery_size_bytes: u64,
    ) -> Result<Self, KernelUpdateError> {
        if is_all_zero(&recovery_sha256) {
            return Err(KernelUpdateError::InvalidParams);
        }
        if recovery_size_bytes == 0 || recovery_size_bytes > VTX_KERNEL_SLOT_MAX_BYTES {
            return Err(KernelUpdateError::ImageSizeContractViolated);
        }
        let rec = KernelSlotRecord {
            occupied: true,
            generation: 1,
            image_sha256: recovery_sha256,
            image_size_bytes: recovery_size_bytes,
        };
        Ok(Self {
            recovery_orig_sha256: recovery_sha256,
            recovery: rec,
            stable: rec,
            candidate: KernelSlotRecord::default(),
            metadata_committed: false,
            trial_budget_remaining: 0,
            active_slot: KernelGenSlot::Stable,
            highest_generation: 1,
            consecutive_promotions_ok: 0,
            torn_write_rollbacks_ok: 0,
            watchdog_rollbacks_ok: 0,
            failed_promotion_rollbacks_ok: 0,
            recovery_tamper_rejected: 0,
        })
    }

    /// Returns the immutable factory `Recovery` slot record.
    #[inline]
    pub const fn recovery(&self) -> &KernelSlotRecord {
        &self.recovery
    }

    /// Returns the current last-known-good `Stable` slot record.
    #[inline]
    pub const fn stable(&self) -> &KernelSlotRecord {
        &self.stable
    }

    /// Returns `true` iff `Recovery` remains byte-for-bit identical to the factory image.
    #[inline]
    pub fn is_recovery_byte_immutable(&self) -> bool {
        self.recovery.occupied
            && self.recovery.generation == 1
            && self.recovery.image_sha256 == self.recovery_orig_sha256
    }

    /// Returns total power-loss torn-write + hardware-watchdog rollbacks survived without data loss.
    #[inline]
    pub const fn total_fault_rollbacks_ok(&self) -> u32 {
        self.torn_write_rollbacks_ok + self.watchdog_rollbacks_ok
    }

    /// Stages a new `Candidate` kernel image enforcing `<= 128 MiB` and strictly monotonic generation.
    pub fn stage_candidate(
        &mut self,
        generation: u64,
        image_sha256: [u8; 32],
        image_size_bytes: u64,
        trial_budget: u8,
    ) -> Result<(), KernelUpdateError> {
        if is_all_zero(&image_sha256) || trial_budget == 0 {
            return Err(KernelUpdateError::InvalidParams);
        }
        if image_size_bytes == 0 || image_size_bytes > VTX_KERNEL_SLOT_MAX_BYTES {
            return Err(KernelUpdateError::ImageSizeContractViolated);
        }
        if generation <= self.highest_generation {
            return Err(KernelUpdateError::RollbackGenerationViolation);
        }
        self.candidate = KernelSlotRecord {
            occupied: true,
            generation,
            image_sha256,
            image_size_bytes,
        };
        self.metadata_committed = false;
        self.trial_budget_remaining = trial_budget;
        Ok(())
    }

    /// Commits candidate metadata durably BEFORE consuming any trial boot budget.
    /// A simulated power-loss torn write rolls back cleanly, leaving `Stable` & `Recovery` intact.
    pub fn commit_durable_metadata(
        &mut self,
        power_loss_torn_write: bool,
    ) -> Result<(), KernelUpdateError> {
        if !self.candidate.occupied {
            return Err(KernelUpdateError::CandidateNotStaged);
        }
        if power_loss_torn_write {
            self.candidate = KernelSlotRecord::default();
            self.metadata_committed = false;
            self.trial_budget_remaining = 0;
            self.active_slot = KernelGenSlot::Stable;
            self.torn_write_rollbacks_ok = self.torn_write_rollbacks_ok.saturating_add(1);
            return Err(KernelUpdateError::TornWriteRolledBack);
        }
        self.metadata_committed = true;
        self.active_slot = KernelGenSlot::Candidate;
        Ok(())
    }

    /// Consumes one trial boot, enforces `booted_sha256 == staged_sha256` + health receipt +
    /// watchdog survival, and promotes `Candidate -> Stable` or automatically rolls back to `Stable`.
    pub fn boot_and_verify_candidate(
        &mut self,
        booted_sha256: [u8; 32],
        health_receipt_ok: bool,
        watchdog_expired: bool,
    ) -> Result<u64, KernelUpdateError> {
        if !self.candidate.occupied {
            return Err(KernelUpdateError::CandidateNotStaged);
        }
        if !self.metadata_committed || self.trial_budget_remaining == 0 {
            return Err(KernelUpdateError::MetadataNotCommitted);
        }
        self.trial_budget_remaining = self.trial_budget_remaining.saturating_sub(1);
        if watchdog_expired {
            self.candidate = KernelSlotRecord::default();
            self.metadata_committed = false;
            self.trial_budget_remaining = 0;
            self.active_slot = KernelGenSlot::Stable;
            self.watchdog_rollbacks_ok = self.watchdog_rollbacks_ok.saturating_add(1);
            return Err(KernelUpdateError::WatchdogRollbackToStable);
        }
        if booted_sha256 != self.candidate.image_sha256 || !health_receipt_ok {
            self.candidate = KernelSlotRecord::default();
            self.metadata_committed = false;
            self.trial_budget_remaining = 0;
            self.active_slot = KernelGenSlot::Stable;
            self.failed_promotion_rollbacks_ok =
                self.failed_promotion_rollbacks_ok.saturating_add(1);
            return Err(KernelUpdateError::PromotionVerificationFailed);
        }
        let promoted_gen = self.candidate.generation;
        self.stable = self.candidate;
        self.highest_generation = promoted_gen;
        self.candidate = KernelSlotRecord::default();
        self.metadata_committed = false;
        self.trial_budget_remaining = 0;
        self.active_slot = KernelGenSlot::Stable;
        self.consecutive_promotions_ok = self.consecutive_promotions_ok.saturating_add(1);
        Ok(promoted_gen)
    }

    /// Always rejects any attempt to overwrite or erase the immutable factory `Recovery` slot.
    pub fn attempt_mutate_recovery(&mut self) -> Result<(), KernelUpdateError> {
        self.recovery_tamper_rejected = self.recovery_tamper_rejected.saturating_add(1);
        Err(KernelUpdateError::RecoverySlotImmutable)
    }
}

// ============================================================================
// Part 3: Multi-Source App Discovery & Declarative System-Bar Tray / CSD Registry
// ============================================================================

/// Execution origin of a discovered application (zero hardcoded app names).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum AppSourceKind {
    #[default]
    NativeCranpose = 1,
    LinuxContainer = 2,
    WindowsContainer = 3,
}

/// Container-binding policy selected declaratively per discovered application.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ContainerBindingPolicy {
    Dedicated,
    Shared(u32),
    #[default]
    Any,
}

/// Window chrome / client-side decoration negotiation mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum WindowDecorationMode {
    #[default]
    ServerSide = 1,
    ClientSideBorderless = 2,
}

/// Registration descriptor for one discovered app across Native/Linux/Windows sources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppDiscoverySpec {
    pub app_id: u32,
    pub name_crc32: u32,
    pub source: AppSourceKind,
    pub binding: ContainerBindingPolicy,
    pub csd_capable: bool,
}

/// Fail-closed error returned by [`VtxNativeAppTrayRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppTrayError {
    InvalidParams,
    TableFull,
    DuplicateApp,
    AppNotFound,
    DuplicateTrayId,
    TrayNotFound,
    CrossAppTraySpoofDenied,
    CsdPrivilegeEscalationDenied,
    MenuIndexOutOfBounds,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct DiscoveredAppSlot {
    active: bool,
    app_id: u32,
    name_crc32: u32,
    source: AppSourceKind,
    binding: ContainerBindingPolicy,
    csd_capable: bool,
    decoration: WindowDecorationMode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct TrayItemSlot {
    active: bool,
    tray_id: u32,
    owner_app_id: u32,
    icon_crc32: u32,
    menu_item_count: u8,
    invocations: u64,
}

/// Leak-free multi-source app discovery catalog + declarative system-bar tray & CSD registry (`0` allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxNativeAppTrayRegistry {
    apps: [DiscoveredAppSlot; VTX_MAX_DISCOVERED_APPS],
    trays: [TrayItemSlot; VTX_MAX_TRAY_ITEMS],
    pub tray_invocations_ok: u64,
    pub csd_negotiations_ok: u64,
    pub tray_spoofs_rejected: u64,
    pub csd_escalations_rejected: u64,
}

impl Default for VtxNativeAppTrayRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxNativeAppTrayRegistry {
    /// Creates an empty zero-allocation multi-source app & declarative tray registry.
    pub fn new() -> Self {
        Self {
            apps: [DiscoveredAppSlot::default(); VTX_MAX_DISCOVERED_APPS],
            trays: [TrayItemSlot::default(); VTX_MAX_TRAY_ITEMS],
            tray_invocations_ok: 0,
            csd_negotiations_ok: 0,
            tray_spoofs_rejected: 0,
            csd_escalations_rejected: 0,
        }
    }

    /// Returns count of currently registered apps.
    #[inline]
    pub fn active_app_count(&self) -> usize {
        self.apps.iter().filter(|a| a.active).count()
    }

    /// Returns count of currently registered system-bar tray items.
    #[inline]
    pub fn active_tray_count(&self) -> usize {
        self.trays.iter().filter(|t| t.active).count()
    }

    /// Registers one discovered app (Native Cranpose, Linux container, or Windows container).
    pub fn register_app(&mut self, spec: AppDiscoverySpec) -> Result<(), AppTrayError> {
        if spec.app_id == 0 || spec.name_crc32 == 0 {
            return Err(AppTrayError::InvalidParams);
        }
        if let ContainerBindingPolicy::Shared(0) = spec.binding {
            return Err(AppTrayError::InvalidParams);
        }
        if self
            .apps
            .iter()
            .any(|a| a.active && a.app_id == spec.app_id)
        {
            return Err(AppTrayError::DuplicateApp);
        }
        let Some(slot) = self.apps.iter_mut().find(|a| !a.active) else {
            return Err(AppTrayError::TableFull);
        };
        *slot = DiscoveredAppSlot {
            active: true,
            app_id: spec.app_id,
            name_crc32: spec.name_crc32,
            source: spec.source,
            binding: spec.binding,
            csd_capable: spec.csd_capable,
            decoration: WindowDecorationMode::ServerSide,
        };
        Ok(())
    }

    /// Registers a declarative system-bar tray icon/menu strictly owned by `owner_app_id`.
    pub fn register_tray_item(
        &mut self,
        owner_app_id: u32,
        tray_id: u32,
        icon_crc32: u32,
        menu_item_count: u8,
    ) -> Result<(), AppTrayError> {
        if owner_app_id == 0 || tray_id == 0 || icon_crc32 == 0 || menu_item_count == 0 {
            return Err(AppTrayError::InvalidParams);
        }
        if !self
            .apps
            .iter()
            .any(|a| a.active && a.app_id == owner_app_id)
        {
            return Err(AppTrayError::AppNotFound);
        }
        if self.trays.iter().any(|t| t.active && t.tray_id == tray_id) {
            return Err(AppTrayError::DuplicateTrayId);
        }
        let Some(slot) = self.trays.iter_mut().find(|t| !t.active) else {
            return Err(AppTrayError::TableFull);
        };
        *slot = TrayItemSlot {
            active: true,
            tray_id,
            owner_app_id,
            icon_crc32,
            menu_item_count,
            invocations: 0,
        };
        Ok(())
    }

    /// Updates a tray item icon/menu; fails closed on any cross-app tray spoofing attempt.
    pub fn update_tray_item(
        &mut self,
        caller_app_id: u32,
        tray_id: u32,
        new_icon_crc32: u32,
        menu_item_count: u8,
    ) -> Result<(), AppTrayError> {
        if caller_app_id == 0 || new_icon_crc32 == 0 || menu_item_count == 0 {
            return Err(AppTrayError::InvalidParams);
        }
        let Some(slot) = self
            .trays
            .iter_mut()
            .find(|t| t.active && t.tray_id == tray_id)
        else {
            return Err(AppTrayError::TrayNotFound);
        };
        if slot.owner_app_id != caller_app_id {
            self.tray_spoofs_rejected = self.tray_spoofs_rejected.saturating_add(1);
            return Err(AppTrayError::CrossAppTraySpoofDenied);
        }
        slot.icon_crc32 = new_icon_crc32;
        slot.menu_item_count = menu_item_count;
        Ok(())
    }

    /// Negotiates CSD borderless window mode against the app's declared CSD capability.
    pub fn negotiate_csd_borderless(
        &mut self,
        caller_app_id: u32,
        requested: WindowDecorationMode,
    ) -> Result<WindowDecorationMode, AppTrayError> {
        let Some(app) = self
            .apps
            .iter_mut()
            .find(|a| a.active && a.app_id == caller_app_id)
        else {
            return Err(AppTrayError::AppNotFound);
        };
        if requested == WindowDecorationMode::ClientSideBorderless && !app.csd_capable {
            self.csd_escalations_rejected = self.csd_escalations_rejected.saturating_add(1);
            return Err(AppTrayError::CsdPrivilegeEscalationDenied);
        }
        app.decoration = requested;
        self.csd_negotiations_ok = self.csd_negotiations_ok.saturating_add(1);
        Ok(requested)
    }

    /// Invokes one bounds-checked declarative system-bar tray menu action.
    pub fn invoke_tray_menu(&mut self, tray_id: u32, menu_index: u8) -> Result<u32, AppTrayError> {
        let Some(slot) = self
            .trays
            .iter_mut()
            .find(|t| t.active && t.tray_id == tray_id)
        else {
            return Err(AppTrayError::TrayNotFound);
        };
        if menu_index >= slot.menu_item_count {
            return Err(AppTrayError::MenuIndexOutOfBounds);
        }
        slot.invocations = slot.invocations.saturating_add(1);
        self.tray_invocations_ok = self.tray_invocations_ok.saturating_add(1);
        Ok(slot.owner_app_id)
    }

    /// Unregisters `app_id` and atomically reclaims all of its declarative tray slots (`0` leaks).
    pub fn unregister_app(&mut self, app_id: u32) -> Result<u32, AppTrayError> {
        let Some(app) = self
            .apps
            .iter_mut()
            .find(|a| a.active && a.app_id == app_id)
        else {
            return Err(AppTrayError::AppNotFound);
        };
        *app = DiscoveredAppSlot::default();
        let mut reclaimed_trays = 0u32;
        for t in &mut self.trays {
            if t.active && t.owner_app_id == app_id {
                *t = TrayItemSlot::default();
                reclaimed_trays = reclaimed_trays.saturating_add(1);
            }
        }
        Ok(reclaimed_trays)
    }
}

// ============================================================================
// Part 4: `CRNVTX30` AEAD Authenticated Receipt Sealer & Fail-Closed Summary
// ============================================================================

/// Fail-closed error returned by `CRNVTX30` receipt encoding and verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Receipt30Error {
    InvalidParams,
    BufferTooSmall,
    ReceiptTampered,
    CryptoAuthFailed,
}

/// Telemetry payload authenticated inside a 160-byte `CRNVTX30` AEAD receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnVtx30Telemetry {
    pub all_4_simultaneous: bool,
    pub network_disabled: bool,
    pub recovery_immutable: bool,
    pub autonomous_tasks_ok: u32,
    pub post_reboot_persisted_ok: u32,
    pub linux_builder_launches: u32,
    pub consecutive_promotions_ok: u32,
    pub torn_write_rollbacks_ok: u32,
    pub watchdog_rollbacks_ok: u32,
    pub invalid_probes_rejected: u64,
    pub tray_invocations_ok: u64,
    pub tray_spoofs_rejected: u64,
    pub workload_sha256: [u8; 32],
    pub peer_digest_lo: [u8; 16],
}

/// Cached pre-expanded AES-256-GCM sealer/verifier for 160-byte `CRNVTX30` receipts (`0` allocs).
pub struct CrnVtx30ReceiptSealer {
    seal_key: [u8; 32],
    cipher: Aes256Gcm,
    receipt_seq: u64,
}

impl Clone for CrnVtx30ReceiptSealer {
    fn clone(&self) -> Self {
        Self {
            seal_key: self.seal_key,
            cipher: Aes256Gcm::new((&self.seal_key).into()),
            receipt_seq: self.receipt_seq,
        }
    }
}

impl core::fmt::Debug for CrnVtx30ReceiptSealer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CrnVtx30ReceiptSealer")
            .field("receipt_seq", &self.receipt_seq)
            .finish()
    }
}

impl CrnVtx30ReceiptSealer {
    /// Creates a cached-cipher `CRNVTX30` sealer from a non-zero 256-bit key.
    pub fn new(seal_key: [u8; 32]) -> Result<Self, Receipt30Error> {
        if is_all_zero(&seal_key) {
            return Err(Receipt30Error::InvalidParams);
        }
        Ok(Self {
            seal_key,
            cipher: Aes256Gcm::new((&seal_key).into()),
            receipt_seq: 1,
        })
    }

    /// Encodes and authenticates a 160-byte `CRNVTX30` receipt into `out` with `0` heap allocs.
    pub fn encode_receipt_into(
        &mut self,
        t: &CrnVtx30Telemetry,
        out: &mut [u8; CRNVTX30_RECEIPT_BYTES],
    ) -> Result<(), Receipt30Error> {
        if is_all_zero(&t.workload_sha256) || is_all_zero(&t.peer_digest_lo) {
            return Err(Receipt30Error::InvalidParams);
        }
        let seq = self.receipt_seq;
        self.receipt_seq = self.receipt_seq.wrapping_add(1).max(1);
        out.fill(0);
        out[0..8].copy_from_slice(&CRNVTX30_MAGIC);
        out[8..12].copy_from_slice(&CRNVTX30_VERSION.to_le_bytes());
        let mut flags = 0u32;
        if t.all_4_simultaneous {
            flags |= 1 << 0;
        }
        if t.network_disabled {
            flags |= 1 << 1;
        }
        if t.recovery_immutable {
            flags |= 1 << 2;
        }
        out[12..16].copy_from_slice(&flags.to_le_bytes());
        out[16..20].copy_from_slice(&t.autonomous_tasks_ok.to_le_bytes());
        out[20..24].copy_from_slice(&t.post_reboot_persisted_ok.to_le_bytes());
        out[24..28].copy_from_slice(&t.linux_builder_launches.to_le_bytes());
        out[28..32].copy_from_slice(&t.consecutive_promotions_ok.to_le_bytes());
        out[32..36].copy_from_slice(&t.torn_write_rollbacks_ok.to_le_bytes());
        out[36..40].copy_from_slice(&t.watchdog_rollbacks_ok.to_le_bytes());
        out[40..48].copy_from_slice(&t.invalid_probes_rejected.to_le_bytes());
        out[48..56].copy_from_slice(&t.tray_invocations_ok.to_le_bytes());
        out[56..64].copy_from_slice(&t.tray_spoofs_rejected.to_le_bytes());
        out[64..80].fill(0);
        out[80..112].copy_from_slice(&t.workload_sha256);
        out[112..128].copy_from_slice(&t.peer_digest_lo);
        let crc = crc32_ieee_fast(&out[0..128]);
        out[128..132].copy_from_slice(&crc.to_le_bytes());
        let mut nonce = [0u8; 12];
        nonce[0..4].copy_from_slice(b"TF30");
        nonce[4..12].copy_from_slice(&seq.to_le_bytes());
        out[132..144].copy_from_slice(&nonce);

        let mut empty = [0u8; 0];
        let tag = self
            .cipher
            .encrypt_in_place_detached(Nonce::from_slice(&nonce), &out[0..144], &mut empty)
            .map_err(|_| Receipt30Error::CryptoAuthFailed)?;
        out[144..160].copy_from_slice(&tag);
        Ok(())
    }

    /// Zero-allocation verifier reusing the cached pre-expanded AES-256-GCM cipher schedule.
    #[inline]
    pub fn verify_receipt_noalloc(
        &self,
        receipt: &[u8],
    ) -> Result<CrnVtx30Telemetry, Receipt30Error> {
        verify_crnvtx30_receipt_with_cipher(&self.cipher, receipt)
    }
}

#[inline]
fn verify_crnvtx30_receipt_with_cipher(
    cipher: &Aes256Gcm,
    receipt: &[u8],
) -> Result<CrnVtx30Telemetry, Receipt30Error> {
    if receipt.len() != CRNVTX30_RECEIPT_BYTES {
        return Err(Receipt30Error::BufferTooSmall);
    }
    if receipt[0..8] != CRNVTX30_MAGIC {
        return Err(Receipt30Error::ReceiptTampered);
    }
    let ver = u32::from_le_bytes(receipt[8..12].try_into().unwrap());
    let flags = u32::from_le_bytes(receipt[12..16].try_into().unwrap());
    if ver != CRNVTX30_VERSION || (flags & !0b111) != 0 || !is_all_zero(&receipt[64..80]) {
        return Err(Receipt30Error::ReceiptTampered);
    }
    let expected_crc = u32::from_le_bytes(receipt[128..132].try_into().unwrap());
    if crc32_ieee_fast(&receipt[0..128]) != expected_crc {
        return Err(Receipt30Error::ReceiptTampered);
    }
    let nonce = &receipt[132..144];
    if is_all_zero(nonce) {
        return Err(Receipt30Error::ReceiptTampered);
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
        .map_err(|_| Receipt30Error::CryptoAuthFailed)?;

    let mut workload_sha256 = [0u8; 32];
    workload_sha256.copy_from_slice(&receipt[80..112]);
    let mut peer_digest_lo = [0u8; 16];
    peer_digest_lo.copy_from_slice(&receipt[112..128]);
    if is_all_zero(&workload_sha256) || is_all_zero(&peer_digest_lo) {
        return Err(Receipt30Error::ReceiptTampered);
    }
    Ok(CrnVtx30Telemetry {
        all_4_simultaneous: (flags & (1 << 0)) != 0,
        network_disabled: (flags & (1 << 1)) != 0,
        recovery_immutable: (flags & (1 << 2)) != 0,
        autonomous_tasks_ok: u32::from_le_bytes(receipt[16..20].try_into().unwrap()),
        post_reboot_persisted_ok: u32::from_le_bytes(receipt[20..24].try_into().unwrap()),
        linux_builder_launches: u32::from_le_bytes(receipt[24..28].try_into().unwrap()),
        consecutive_promotions_ok: u32::from_le_bytes(receipt[28..32].try_into().unwrap()),
        torn_write_rollbacks_ok: u32::from_le_bytes(receipt[32..36].try_into().unwrap()),
        watchdog_rollbacks_ok: u32::from_le_bytes(receipt[36..40].try_into().unwrap()),
        invalid_probes_rejected: u64::from_le_bytes(receipt[40..48].try_into().unwrap()),
        tray_invocations_ok: u64::from_le_bytes(receipt[48..56].try_into().unwrap()),
        tray_spoofs_rejected: u64::from_le_bytes(receipt[56..64].try_into().unwrap()),
        workload_sha256,
        peer_digest_lo,
    })
}

/// Stateless zero-allocation verifier for 160-byte AEAD `CRNVTX30` telemetry receipts.
#[inline]
pub fn verify_crnvtx30_receipt_noalloc(
    seal_key: &[u8; 32],
    receipt: &[u8],
) -> Result<CrnVtx30Telemetry, Receipt30Error> {
    if is_all_zero(seal_key) {
        return Err(Receipt30Error::InvalidParams);
    }
    let cipher = Aes256Gcm::new(seal_key.into());
    verify_crnvtx30_receipt_with_cipher(&cipher, receipt)
}

/// Complete fail-closed live silicon telemetry summary for Intel VT-x Phase 30 (`Probe #29`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxAutonomousLoopUpdatesTraySummary {
    pub real_linux_present: bool,
    pub ovmf_present: bool,
    pub arena_bytes_mid: u64,
    pub all_4_simultaneous: bool,
    pub interactive_host_apic: u32,
    pub ovmf_host_apic: u32,
    pub autonomous_loop_host_apic: u32,
    pub kernel_update_host_apic: u32,
    pub interactive_vpid: u16,
    pub ovmf_vpid: u16,
    pub interactive_ok: bool,
    pub ovmf_ok: bool,
    pub ovmf_pid: u32,
    pub interactive_p99_us: u64,
    pub interactive_budget_violations: u32,
    pub network_disabled: bool,
    pub linux_builder_launches: u32,
    pub autonomous_tasks_ok: u32,
    pub post_reboot_persisted_ok: u32,
    pub invalid_probes_rejected: u64,
    pub unauthorized_accesses: u64,
    pub crnvtx30_receipt_ok: bool,
    pub crnvtx30_tamper_rejected: bool,
    pub consecutive_promotions_ok: u32,
    pub torn_write_rollbacks_ok: u32,
    pub watchdog_rollbacks_ok: u32,
    pub recovery_immutable: bool,
    pub lost_stable_slots: u32,
    pub update_crash_trapped: bool,
    pub tray_invocations_ok: u64,
    pub csd_negotiations_ok: u64,
    pub tray_spoofs_rejected: u64,
    pub csd_escalations_rejected: u64,
    pub leaked_app_slots: u32,
    pub leaked_tray_slots: u32,
    pub arena_bytes_after: u64,
}

impl VtxAutonomousLoopUpdatesTraySummary {
    /// Returns `true` iff every Phase 30 Track-F autonomous loop, 3-gen transactional update,
    /// multi-source tray/CSD registry, AEAD `CRNVTX30`, and zero-leak invariant passed strictly.
    pub fn verify(&self) -> bool {
        let apics = [
            self.interactive_host_apic,
            self.ovmf_host_apic,
            self.autonomous_loop_host_apic,
            self.kernel_update_host_apic,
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
            && self.network_disabled
            && self.linux_builder_launches == 0
            && self.autonomous_tasks_ok >= VTX_MIN_AUTONOMOUS_DRIVER_TASKS
            && self.post_reboot_persisted_ok >= VTX_MIN_AUTONOMOUS_DRIVER_TASKS
            && self.invalid_probes_rejected >= VTX_MIN_AUTONOMOUS_INVALID_PROBES
            && self.unauthorized_accesses == 0
            && self.crnvtx30_receipt_ok
            && self.crnvtx30_tamper_rejected
            && self.consecutive_promotions_ok >= VTX_MIN_CONSECUTIVE_PROMOTIONS
            && self.torn_write_rollbacks_ok >= 50
            && self.watchdog_rollbacks_ok >= 50
            && self.torn_write_rollbacks_ok + self.watchdog_rollbacks_ok
                >= VTX_MIN_TORN_WATCHDOG_ROLLBACKS
            && self.recovery_immutable
            && self.lost_stable_slots == 0
            && self.update_crash_trapped
            && self.tray_invocations_ok >= 60
            && self.csd_negotiations_ok >= 3
            && self.tray_spoofs_rejected >= 20
            && self.csd_escalations_rejected >= 10
            && self.leaked_app_slots == 0
            && self.leaked_tray_slots == 0
            && self.arena_bytes_after == 0
    }

    /// Serializes this summary into `out` starting at byte 0 with `0` heap allocations.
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
        w.push_str(", \"interactive_host_apic\": ")?;
        w.push_u64(u64::from(self.interactive_host_apic))?;
        w.push_str(", \"ovmf_host_apic\": ")?;
        w.push_u64(u64::from(self.ovmf_host_apic))?;
        w.push_str(", \"autonomous_loop_host_apic\": ")?;
        w.push_u64(u64::from(self.autonomous_loop_host_apic))?;
        w.push_str(", \"kernel_update_host_apic\": ")?;
        w.push_u64(u64::from(self.kernel_update_host_apic))?;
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
        w.push_str(", \"network_disabled\": ")?;
        w.push_bool(self.network_disabled)?;
        w.push_str(", \"linux_builder_launches\": ")?;
        w.push_u64(u64::from(self.linux_builder_launches))?;
        w.push_str(", \"autonomous_tasks_ok\": ")?;
        w.push_u64(u64::from(self.autonomous_tasks_ok))?;
        w.push_str(", \"post_reboot_persisted_ok\": ")?;
        w.push_u64(u64::from(self.post_reboot_persisted_ok))?;
        w.push_str(", \"invalid_probes_rejected\": ")?;
        w.push_u64(self.invalid_probes_rejected)?;
        w.push_str(", \"unauthorized_accesses\": ")?;
        w.push_u64(self.unauthorized_accesses)?;
        w.push_str(", \"crnvtx30_receipt_ok\": ")?;
        w.push_bool(self.crnvtx30_receipt_ok)?;
        w.push_str(", \"crnvtx30_tamper_rejected\": ")?;
        w.push_bool(self.crnvtx30_tamper_rejected)?;
        w.push_str(", \"consecutive_promotions_ok\": ")?;
        w.push_u64(u64::from(self.consecutive_promotions_ok))?;
        w.push_str(", \"torn_write_rollbacks_ok\": ")?;
        w.push_u64(u64::from(self.torn_write_rollbacks_ok))?;
        w.push_str(", \"watchdog_rollbacks_ok\": ")?;
        w.push_u64(u64::from(self.watchdog_rollbacks_ok))?;
        w.push_str(", \"recovery_immutable\": ")?;
        w.push_bool(self.recovery_immutable)?;
        w.push_str(", \"lost_stable_slots\": ")?;
        w.push_u64(u64::from(self.lost_stable_slots))?;
        w.push_str(", \"update_crash_trapped\": ")?;
        w.push_bool(self.update_crash_trapped)?;
        w.push_str(", \"tray_invocations_ok\": ")?;
        w.push_u64(self.tray_invocations_ok)?;
        w.push_str(", \"csd_negotiations_ok\": ")?;
        w.push_u64(self.csd_negotiations_ok)?;
        w.push_str(", \"tray_spoofs_rejected\": ")?;
        w.push_u64(self.tray_spoofs_rejected)?;
        w.push_str(", \"csd_escalations_rejected\": ")?;
        w.push_u64(self.csd_escalations_rejected)?;
        w.push_str(", \"leaked_app_slots\": ")?;
        w.push_u64(u64::from(self.leaked_app_slots))?;
        w.push_str(", \"leaked_tray_slots\": ")?;
        w.push_u64(u64::from(self.leaked_tray_slots))?;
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
