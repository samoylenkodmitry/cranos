//! Pure-safe multi-vCPU Intel VT-x SMP coordinator (`INIT`/`SIPI` AP bring-up and cross-vCPU
//! LAPIC ICR IPI fan-out), CRC32-verified SMP cluster snapshot (`CRNVTXM1`), 2-vCPU shared-EPT
//! SMP probe image, and minimal static x86-64 Linux userspace `/init` CPIO initramfs builder.
//!
//! Zero `unsafe` code (`#![forbid(unsafe_code)]`, `#![no_std]` + `alloc`).

#![forbid(unsafe_code)]

use alloc::format;
use alloc::vec::Vec;

use crate::npt_plan::{PAGE_2M, PAGE_4K};
use crate::vlapic::{IcrAction, IpiDest};
use crate::vtx_ept::{
    DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, VmcsGuestState, VmcsValidationError, VmxCapabilities,
};
use crate::vtx_mmio::{VtxIrqInjector, crc32_ieee};
use crate::win_snapshot::bin::{BinReader, BinWriter};

// ============================================================================
// Multi-vCPU SMP Coordinator Constants & Types
// ============================================================================

/// Maximum supported virtual CPUs per Intel VT-x SMP guest cluster.
pub const MAX_VTX_VCPUS: usize = 8;
/// Magic header for serialized [`VtxSmpSnapshot`] payloads (`CRNVTXM1`).
pub const VTX_SMP_SNAPSHOT_MAGIC: [u8; 8] = *b"CRNVTXM1";
/// Binary schema version for [`VtxSmpSnapshot`].
pub const VTX_SMP_SNAPSHOT_VERSION: u32 = 1;

/// Execution lifecycle state of a single virtual CPU inside [`VtxSmpCoordinator`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxVcpuRunState {
    /// Application Processor waiting for a Startup IPI (`SIPI`) after reset or `INIT`.
    WaitForSipi = 0,
    /// Virtual CPU is runnable in VMX non-root mode.
    Running = 1,
    /// Virtual CPU executed `HLT` and awaits an interrupt, `NMI`, or `INIT`.
    Halted = 2,
}

impl VtxVcpuRunState {
    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::WaitForSipi),
            1 => Some(Self::Running),
            2 => Some(Self::Halted),
            _ => None,
        }
    }
}

/// Decoded LAPIC ICR delivery command routed across vCPUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IcrCommand {
    /// Resets target AP into [`VtxVcpuRunState::WaitForSipi`].
    Init,
    /// Starts target AP in [`VtxVcpuRunState::WaitForSipi`] at physical address `vector << 12`.
    Startup { vector: u8 },
    /// Injects a fixed external interrupt vector (`0x10..=0xFF`) into target vCPU(s).
    FixedIpi { vector: u8 },
    /// Injects a non-maskable interrupt into target vCPU(s).
    Nmi,
}

/// Destination filter for a LAPIC ICR command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IcrTarget {
    /// Specific APIC ID (`0xFF` = physical broadcast to all vCPUs).
    Physical(u8),
    /// All vCPUs in the cluster except the sending vCPU.
    AllExcludingSelf,
    /// Every vCPU in the cluster including the sending vCPU.
    AllIncludingSelf,
    /// Sending vCPU only.
    SelfOnly,
}

/// Summary produced by [`VtxSmpCoordinator::dispatch_icr`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IcrDeliveryResult {
    pub targets_hit: usize,
    pub woken_vcpus: Vec<u8>,
    pub reset_vcpus: Vec<u8>,
    pub ipis_queued: usize,
    pub sipis_ignored: usize,
}

/// Errors returned by [`VtxSmpCoordinator`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxSmpError {
    InvalidVcpuCount(usize),
    InvalidApicId(u8),
    InvalidVector(u8),
    UnsupportedIcrDestination,
}

/// Errors returned while decoding or restoring a [`VtxSmpSnapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxSmpSnapshotError {
    TooShort,
    InvalidMagic,
    UnsupportedVersion(u32),
    LengthMismatch,
    ChecksumMismatch { expected: u32, actual: u32 },
    InvalidPayload(&'static str),
    InvalidVcpuCount(usize),
    InvalidRunState(u8),
    DuplicateApicId(u8),
}

/// Per-vCPU runtime coordination record owned by [`VtxSmpCoordinator`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxSmpVcpuSlot {
    pub apic_id: u8,
    pub vpid: u16,
    pub state: VtxVcpuRunState,
    pub startup_vector: Option<u8>,
    pub startup_gpa: Option<u64>,
    pub injector: VtxIrqInjector,
    pub init_count: u64,
    pub sipi_count: u64,
    pub sipi_ignored_count: u64,
    pub ipis_received: u64,
    pub nmis_received: u64,
}

/// Cumulative cluster-level ICR counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxSmpStats {
    pub total_inits: u64,
    pub total_sipis: u64,
    pub total_sipis_ignored: u64,
    pub total_fixed_ipis: u64,
    pub total_nmis: u64,
}

/// Pure-safe multi-vCPU Intel VT-x SMP coordinator enforcing x86-64 `INIT` -> `SIPI` state
/// transitions and bidirectional LAPIC ICR IPI fan-out across up to [`MAX_VTX_VCPUS`] vCPUs.
#[derive(Clone, Debug)]
pub struct VtxSmpCoordinator {
    slots: Vec<VtxSmpVcpuSlot>,
    stats: VtxSmpStats,
}

impl VtxSmpCoordinator {
    /// Creates an SMP cluster with `vcpu_count` vCPUs (`1..=MAX_VTX_VCPUS`): BSP (`apic_id = 0`)
    /// starts [`VtxVcpuRunState::Running`] while APs (`1..vcpu_count`) start
    /// [`VtxVcpuRunState::WaitForSipi`].
    pub fn new(vcpu_count: usize) -> Result<Self, VtxSmpError> {
        if vcpu_count == 0 || vcpu_count > MAX_VTX_VCPUS {
            return Err(VtxSmpError::InvalidVcpuCount(vcpu_count));
        }
        let mut slots = Vec::with_capacity(vcpu_count);
        for idx in 0..vcpu_count {
            slots.push(VtxSmpVcpuSlot {
                apic_id: idx as u8,
                vpid: (idx + 1) as u16,
                state: if idx == 0 {
                    VtxVcpuRunState::Running
                } else {
                    VtxVcpuRunState::WaitForSipi
                },
                startup_vector: None,
                startup_gpa: None,
                injector: VtxIrqInjector::new(),
                init_count: 0,
                sipi_count: 0,
                sipi_ignored_count: 0,
                ipis_received: 0,
                nmis_received: 0,
            });
        }
        Ok(Self {
            slots,
            stats: VtxSmpStats::default(),
        })
    }

    /// Number of vCPUs configured in this cluster.
    pub fn vcpu_count(&self) -> usize {
        self.slots.len()
    }

    /// Returns an immutable reference to the vCPU slot with `apic_id`.
    pub fn vcpu(&self, apic_id: u8) -> Option<&VtxSmpVcpuSlot> {
        self.slots.iter().find(|s| s.apic_id == apic_id)
    }

    /// Returns a mutable reference to the vCPU slot with `apic_id`.
    pub fn vcpu_mut(&mut self, apic_id: u8) -> Option<&mut VtxSmpVcpuSlot> {
        self.slots.iter_mut().find(|s| s.apic_id == apic_id)
    }

    /// Assigns a hardware `VPID` to `apic_id`.
    pub fn set_vpid(&mut self, apic_id: u8, vpid: u16) -> Result<(), VtxSmpError> {
        let slot = self
            .vcpu_mut(apic_id)
            .ok_or(VtxSmpError::InvalidApicId(apic_id))?;
        slot.vpid = vpid;
        Ok(())
    }

    /// Transitions `apic_id` to [`VtxVcpuRunState::Halted`].
    pub fn mark_halted(&mut self, apic_id: u8) -> Result<(), VtxSmpError> {
        let slot = self
            .vcpu_mut(apic_id)
            .ok_or(VtxSmpError::InvalidApicId(apic_id))?;
        slot.state = VtxVcpuRunState::Halted;
        Ok(())
    }

    /// Resets BSP to `Running`, all APs to `WaitForSipi`, and clears every injector and counter.
    pub fn reset(&mut self) {
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            slot.state = if idx == 0 {
                VtxVcpuRunState::Running
            } else {
                VtxVcpuRunState::WaitForSipi
            };
            slot.startup_vector = None;
            slot.startup_gpa = None;
            slot.injector = VtxIrqInjector::new();
            slot.init_count = 0;
            slot.sipi_count = 0;
            slot.sipi_ignored_count = 0;
            slot.ipis_received = 0;
            slot.nmis_received = 0;
        }
        self.stats = VtxSmpStats::default();
    }

    /// Cumulative cluster-wide ICR delivery statistics.
    pub const fn stats(&self) -> VtxSmpStats {
        self.stats
    }

    /// Routes an x86-64 LAPIC ICR command from `sender_apic_id` to matching target vCPU(s).
    pub fn dispatch_icr(
        &mut self,
        sender_apic_id: u8,
        target: IcrTarget,
        cmd: IcrCommand,
    ) -> Result<IcrDeliveryResult, VtxSmpError> {
        if self.vcpu(sender_apic_id).is_none() {
            return Err(VtxSmpError::InvalidApicId(sender_apic_id));
        }
        if let IcrCommand::FixedIpi { vector } = cmd
            && vector < 0x10
        {
            return Err(VtxSmpError::InvalidVector(vector));
        }
        if let IcrTarget::Physical(dest) = target
            && dest != 0xFF
            && self.vcpu(dest).is_none()
        {
            return Err(VtxSmpError::InvalidApicId(dest));
        }

        let mut res = IcrDeliveryResult::default();
        for slot in &mut self.slots {
            let matches = match target {
                IcrTarget::Physical(dest) => dest == 0xFF || slot.apic_id == dest,
                IcrTarget::AllExcludingSelf => slot.apic_id != sender_apic_id,
                IcrTarget::AllIncludingSelf => true,
                IcrTarget::SelfOnly => slot.apic_id == sender_apic_id,
            };
            if !matches {
                continue;
            }
            res.targets_hit += 1;
            match cmd {
                IcrCommand::Init => {
                    slot.state = VtxVcpuRunState::WaitForSipi;
                    slot.startup_vector = None;
                    slot.startup_gpa = None;
                    slot.injector = VtxIrqInjector::new();
                    slot.init_count = slot.init_count.saturating_add(1);
                    self.stats.total_inits = self.stats.total_inits.saturating_add(1);
                    res.reset_vcpus.push(slot.apic_id);
                }
                IcrCommand::Startup { vector } => {
                    if slot.state == VtxVcpuRunState::WaitForSipi {
                        slot.state = VtxVcpuRunState::Running;
                        slot.startup_vector = Some(vector);
                        slot.startup_gpa = Some(u64::from(vector) << 12);
                        slot.sipi_count = slot.sipi_count.saturating_add(1);
                        self.stats.total_sipis = self.stats.total_sipis.saturating_add(1);
                        res.woken_vcpus.push(slot.apic_id);
                    } else {
                        // Intel SDM Vol. 3A §10.4.4: SIPI is ignored when AP is not in Wait-for-SIPI.
                        slot.sipi_ignored_count = slot.sipi_ignored_count.saturating_add(1);
                        self.stats.total_sipis_ignored =
                            self.stats.total_sipis_ignored.saturating_add(1);
                        res.sipis_ignored += 1;
                    }
                }
                IcrCommand::FixedIpi { vector } => {
                    if slot.state != VtxVcpuRunState::WaitForSipi
                        && slot.injector.enqueue_external_irq(vector).is_ok()
                    {
                        if slot.state == VtxVcpuRunState::Halted {
                            slot.state = VtxVcpuRunState::Running;
                        }
                        slot.ipis_received = slot.ipis_received.saturating_add(1);
                        self.stats.total_fixed_ipis = self.stats.total_fixed_ipis.saturating_add(1);
                        res.ipis_queued += 1;
                    }
                }
                IcrCommand::Nmi => {
                    if slot.state != VtxVcpuRunState::WaitForSipi {
                        slot.injector.enqueue_nmi();
                        if slot.state == VtxVcpuRunState::Halted {
                            slot.state = VtxVcpuRunState::Running;
                        }
                        slot.nmis_received = slot.nmis_received.saturating_add(1);
                        self.stats.total_nmis = self.stats.total_nmis.saturating_add(1);
                        res.ipis_queued += 1;
                    }
                }
            }
        }
        Ok(res)
    }

    /// Converts a [`crate::vlapic::IcrAction`] emitted by a vCPU's LAPIC into an SMP ICR dispatch.
    pub fn dispatch_vlapic_icr(
        &mut self,
        sender_apic_id: u8,
        action: IcrAction,
    ) -> Result<IcrDeliveryResult, VtxSmpError> {
        let map_dest = |dest: IpiDest| -> Result<IcrTarget, VtxSmpError> {
            match dest {
                IpiDest::Physical(id) => Ok(IcrTarget::Physical(id)),
                IpiDest::SelfOnly => Ok(IcrTarget::SelfOnly),
                IpiDest::AllIncludingSelf => Ok(IcrTarget::AllIncludingSelf),
                IpiDest::AllExcludingSelf => Ok(IcrTarget::AllExcludingSelf),
                IpiDest::Logical(_) | IpiDest::LogicalX2(_) => {
                    Err(VtxSmpError::UnsupportedIcrDestination)
                }
            }
        };
        match action {
            IcrAction::None => Ok(IcrDeliveryResult::default()),
            IcrAction::Init { dest } => {
                self.dispatch_icr(sender_apic_id, map_dest(dest)?, IcrCommand::Init)
            }
            IcrAction::Sipi { dest, vector } => self.dispatch_icr(
                sender_apic_id,
                map_dest(dest)?,
                IcrCommand::Startup { vector },
            ),
            IcrAction::Fixed { dest, vector } => self.dispatch_icr(
                sender_apic_id,
                map_dest(dest)?,
                IcrCommand::FixedIpi { vector },
            ),
            IcrAction::Nmi { dest } => {
                self.dispatch_icr(sender_apic_id, map_dest(dest)?, IcrCommand::Nmi)
            }
        }
    }

    /// Builds an Intel Unrestricted Guest 16-bit real-mode startup [`VmcsGuestState`] for an AP
    /// woken by `SIPI(vector)` (`CS.selector = vector << 8`, `CS.base = vector << 12`, `RIP = 0`).
    pub const fn ap_startup_guest_state(
        caps: &VmxCapabilities,
        sipi_vector: u8,
    ) -> Result<VmcsGuestState, VmcsValidationError> {
        VmcsGuestState::unrestricted_real_mode(caps, (sipi_vector as u16) << 8, 0, 0, 0)
    }

    /// Captures a serializable [`VtxSmpSnapshot`] (`CRNVTXM1`).
    pub fn capture_snapshot(&self) -> VtxSmpSnapshot {
        let vcpus = self
            .slots
            .iter()
            .map(|s| VtxSmpSlotSnapshot {
                apic_id: s.apic_id,
                vpid: s.vpid,
                state: s.state,
                startup_vector: s.startup_vector,
                pending_irqs: s.injector.raw_pending_irqs(),
                pending_nmi: s.injector.pending_nmi(),
                init_count: s.init_count,
                sipi_count: s.sipi_count,
                sipi_ignored_count: s.sipi_ignored_count,
                ipis_received: s.ipis_received,
                nmis_received: s.nmis_received,
            })
            .collect();
        VtxSmpSnapshot {
            vcpus,
            stats: self.stats,
        }
    }

    /// Restores this SMP coordinator from a validated [`VtxSmpSnapshot`].
    pub fn restore_snapshot(&mut self, snap: &VtxSmpSnapshot) -> Result<(), VtxSmpSnapshotError> {
        if snap.vcpus.is_empty() || snap.vcpus.len() > MAX_VTX_VCPUS {
            return Err(VtxSmpSnapshotError::InvalidVcpuCount(snap.vcpus.len()));
        }
        let mut seen = [false; 256];
        let mut restored = Vec::with_capacity(snap.vcpus.len());
        for s in &snap.vcpus {
            if seen[usize::from(s.apic_id)] {
                return Err(VtxSmpSnapshotError::DuplicateApicId(s.apic_id));
            }
            seen[usize::from(s.apic_id)] = true;
            restored.push(VtxSmpVcpuSlot {
                apic_id: s.apic_id,
                vpid: s.vpid,
                state: s.state,
                startup_vector: s.startup_vector,
                startup_gpa: s.startup_vector.map(|v| u64::from(v) << 12),
                injector: VtxIrqInjector::from_raw(s.pending_irqs, s.pending_nmi),
                init_count: s.init_count,
                sipi_count: s.sipi_count,
                sipi_ignored_count: s.sipi_ignored_count,
                ipis_received: s.ipis_received,
                nmis_received: s.nmis_received,
            });
        }
        self.slots = restored;
        self.stats = snap.stats;
        Ok(())
    }
}

// ============================================================================
// CRC32-Verified SMP Cluster Snapshot (`CRNVTXM1`)
// ============================================================================

/// Serializable snapshot of a single vCPU slot inside [`VtxSmpSnapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxSmpSlotSnapshot {
    pub apic_id: u8,
    pub vpid: u16,
    pub state: VtxVcpuRunState,
    pub startup_vector: Option<u8>,
    pub pending_irqs: [u64; 4],
    pub pending_nmi: bool,
    pub init_count: u64,
    pub sipi_count: u64,
    pub sipi_ignored_count: u64,
    pub ipis_received: u64,
    pub nmis_received: u64,
}

/// Serializable CRC32-verified snapshot of [`VtxSmpCoordinator`] (`CRNVTXM1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxSmpSnapshot {
    pub vcpus: Vec<VtxSmpSlotSnapshot>,
    pub stats: VtxSmpStats,
}

impl VtxSmpSnapshot {
    /// Serializes this cluster snapshot into the `CRNVTXM1` binary format with trailing CRC32.
    pub fn encode(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(128 + self.vcpus.len() * 96);
        w.put_u32(self.vcpus.len() as u32);
        for s in &self.vcpus {
            w.put_u8(s.apic_id);
            w.put_u16(s.vpid);
            w.put_u8(s.state as u8);
            w.put_bool(s.startup_vector.is_some());
            w.put_u8(s.startup_vector.unwrap_or(0));
            for &word in &s.pending_irqs {
                w.put_u64(word);
            }
            w.put_bool(s.pending_nmi);
            w.put_u64(s.init_count);
            w.put_u64(s.sipi_count);
            w.put_u64(s.sipi_ignored_count);
            w.put_u64(s.ipis_received);
            w.put_u64(s.nmis_received);
        }
        for v in [
            self.stats.total_inits,
            self.stats.total_sipis,
            self.stats.total_sipis_ignored,
            self.stats.total_fixed_ipis,
            self.stats.total_nmis,
        ] {
            w.put_u64(v);
        }
        let payload = w.into_vec();
        let mut out = Vec::with_capacity(16 + payload.len() + 4);
        out.extend_from_slice(&VTX_SMP_SNAPSHOT_MAGIC);
        out.extend_from_slice(&VTX_SMP_SNAPSHOT_VERSION.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and CRC32-verifies a `CRNVTXM1` snapshot payload.
    pub fn decode(bytes: &[u8]) -> Result<Self, VtxSmpSnapshotError> {
        if bytes.len() < 20 {
            return Err(VtxSmpSnapshotError::TooShort);
        }
        if bytes[0..8] != VTX_SMP_SNAPSHOT_MAGIC {
            return Err(VtxSmpSnapshotError::InvalidMagic);
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != VTX_SMP_SNAPSHOT_VERSION {
            return Err(VtxSmpSnapshotError::UnsupportedVersion(version));
        }
        let payload_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        if bytes.len() != 16 + payload_len + 4 {
            return Err(VtxSmpSnapshotError::LengthMismatch);
        }
        let crc_off = 16 + payload_len;
        let expected_crc = u32::from_le_bytes([
            bytes[crc_off],
            bytes[crc_off + 1],
            bytes[crc_off + 2],
            bytes[crc_off + 3],
        ]);
        let actual_crc = crc32_ieee(&bytes[..crc_off]);
        if actual_crc != expected_crc {
            return Err(VtxSmpSnapshotError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let mut r = BinReader::new(&bytes[16..crc_off]);
        let err = VtxSmpSnapshotError::InvalidPayload;
        let count = r.take_u32().map_err(err)? as usize;
        if count == 0 || count > MAX_VTX_VCPUS {
            return Err(VtxSmpSnapshotError::InvalidVcpuCount(count));
        }
        let mut seen = [false; 256];
        let mut vcpus = Vec::with_capacity(count);
        for _ in 0..count {
            let apic_id = r.take_u8().map_err(err)?;
            if seen[usize::from(apic_id)] {
                return Err(VtxSmpSnapshotError::DuplicateApicId(apic_id));
            }
            seen[usize::from(apic_id)] = true;
            let vpid = r.take_u16().map_err(err)?;
            let raw_state = r.take_u8().map_err(err)?;
            let state = VtxVcpuRunState::from_u8(raw_state)
                .ok_or(VtxSmpSnapshotError::InvalidRunState(raw_state))?;
            let has_vec = r.take_bool().map_err(err)?;
            let vec_val = r.take_u8().map_err(err)?;
            let mut pending_irqs = [0u64; 4];
            for slot in &mut pending_irqs {
                *slot = r.take_u64().map_err(err)?;
            }
            let pending_nmi = r.take_bool().map_err(err)?;
            let init_count = r.take_u64().map_err(err)?;
            let sipi_count = r.take_u64().map_err(err)?;
            let sipi_ignored_count = r.take_u64().map_err(err)?;
            let ipis_received = r.take_u64().map_err(err)?;
            let nmis_received = r.take_u64().map_err(err)?;
            vcpus.push(VtxSmpSlotSnapshot {
                apic_id,
                vpid,
                state,
                startup_vector: has_vec.then_some(vec_val),
                pending_irqs,
                pending_nmi,
                init_count,
                sipi_count,
                sipi_ignored_count,
                ipis_received,
                nmis_received,
            });
        }
        let stats = VtxSmpStats {
            total_inits: r.take_u64().map_err(err)?,
            total_sipis: r.take_u64().map_err(err)?,
            total_sipis_ignored: r.take_u64().map_err(err)?,
            total_fixed_ipis: r.take_u64().map_err(err)?,
            total_nmis: r.take_u64().map_err(err)?,
        };
        r.finish().map_err(err)?;
        Ok(Self { vcpus, stats })
    }
}

// ============================================================================
// Verified 2-vCPU Shared-EPT SMP Probe Image (`POST /vm/vtx_smp_probe`)
// ============================================================================

/// Size of shared guest RAM used by `POST /vm/vtx_smp_probe` (2 MiB).
pub const VTX_SMP_RAM_BYTES: usize = PAGE_2M as usize;
/// Shared guest PML4 GPA.
pub const VTX_SMP_PML4_GPA: u64 = 0x0000_1000;
/// Shared guest PDPT GPA.
pub const VTX_SMP_PDPT_GPA: u64 = 0x0000_2000;
/// Base GPA of 4 guest PD pages mapping `[0, 4 GiB)` via 2 MiB identity pages.
pub const VTX_SMP_PD_BASE_GPA: u64 = 0x0000_3000;
/// Shared 64-bit GDT GPA (with 6-byte GDTR descriptor at `0x7040` for AP real-mode `lgdt`).
pub const VTX_SMP_GDT_GPA: u64 = 0x0000_7000;
/// AP real-mode 6-byte GDTR descriptor GPA (`limit=0x37`, `base=0x7000`).
pub const VTX_SMP_GDTR_DESC_GPA: u64 = 0x0000_7040;
/// SIPI vector sent by BSP to AP (`0x08` -> physical startup GPA `0x8000`).
pub const VTX_SMP_AP_SIPI_VECTOR: u8 = 0x08;
/// AP 16-bit real-mode startup trampoline GPA (`VTX_SMP_AP_SIPI_VECTOR << 12 = 0x8000`).
pub const VTX_SMP_AP_TRAMPOLINE_GPA: u64 = 0x0000_8000;
/// AP 64-bit long-mode continuation GPA jumped to via `ljmp 0x08:0x8040`.
pub const VTX_SMP_AP_LONG64_GPA: u64 = 0x0000_8040;
/// BSP 64-bit Busy TSS GPA.
pub const VTX_SMP_BSP_TSS_GPA: u64 = 0x0000_9000;
/// BSP 64-bit IDT GPA.
pub const VTX_SMP_BSP_IDT_GPA: u64 = 0x0000_A000;
/// Shared SMP mailbox scratch page GPA:
/// `[+0x00]=bsp_mailbox`, `[+0x08]=ap_echo_of_bsp`, `[+0x10]=ap_reply`, `[+0x18]=bsp_ipi_count`.
pub const VTX_SMP_MAILBOX_GPA: u64 = 0x0000_B000;
/// BSP 64-bit main entry point GPA.
pub const VTX_SMP_BSP_CODE_GPA: u64 = 0x0001_0000;
/// BSP 64-bit ISR GPA for fixed-vector IPI `0x61` (`VTX_SMP_IPI_VECTOR`).
pub const VTX_SMP_BSP_ISR_GPA: u64 = 0x0001_0200;
/// Initial BSP stack top GPA.
pub const VTX_SMP_BSP_STACK_TOP_GPA: u64 = 0x0002_0000;
/// Initial AP 64-bit stack top GPA.
pub const VTX_SMP_AP_STACK_TOP_GPA: u64 = 0x0002_2000;

/// Fixed IPI vector sent by AP (vCPU 1) back to BSP (vCPU 0) after writing shared RAM.
pub const VTX_SMP_IPI_VECTOR: u8 = 0x61;
/// Mailbox sentinel written by BSP before sending `INIT` + `SIPI(0x08)`.
pub const VTX_SMP_BSP_MAILBOX_VAL: u64 = 0x0000_0000_C4A0_0001;
/// Reply sentinel written by AP after waking under Unrestricted Guest and entering 64-bit mode.
pub const VTX_SMP_AP_REPLY_VAL: u64 = 0x0000_0000_C4A0_BEEF;
/// `VMCALL` number reporting `(rdi=ipi_count, rsi=ap_reply, rdx=ap_echo)` before BSP halts.
pub const VTX_SMP_VMCALL_REPORT: u64 = 60;

/// Verified 64-bit BSP ISR at `VTX_SMP_BSP_ISR_GPA` for fixed-vector IPI `0x61`:
/// increments `[0xB018]` (`bsp_ipi_count`), acknowledges BSP LAPIC EOI (`[0xFEE0_00B0] = 0`),
/// and returns via `iretq`.
pub const VTX_SMP_BSP_ISR_CODE: &[u8] = &[
    0x50, // push rax
    0x48, 0xFF, 0x04, 0x25, 0x18, 0xB0, 0x00, 0x00, // inc qword ptr [0x0000B018]
    0xB8, 0xB0, 0x00, 0xE0, 0xFE, // mov eax, 0xFEE000B0
    0xC7, 0x00, 0x00, 0x00, 0x00, 0x00, // mov dword ptr [rax], 0 (LAPIC EOI)
    0x58, // pop rax
    0x48, 0xCF, // iretq
];

/// Verified 64-bit BSP (vCPU 0) program at `VTX_SMP_BSP_CODE_GPA`:
/// writes `0xC4A0_0001` to `[0xB000]`, enables LAPIC SVR, sends `INIT` + `SIPI(0x08)` to APIC 1,
/// waits via `sti; hlt` for AP's fixed IPI `0x61`, reports counters via `VMCALL(60)`, and halts.
pub const VTX_SMP_BSP_CODE: &[u8] = &[
    // Write BSP shared-RAM mailbox [0xB000] = 0xC4A0_0001.
    0x48, 0xB8, 0x01, 0x00, 0xA0, 0xC4, 0x00, 0x00, 0x00, 0x00, // mov rax, 0xC4A00001
    0x48, 0x89, 0x04, 0x25, 0x00, 0xB0, 0x00, 0x00, // mov [0xB000], rax
    // Enable BSP LAPIC SVR = 0x1FF.
    0xBD, 0x00, 0x00, 0xE0, 0xFE, // mov ebp, 0xFEE00000
    0xC7, 0x85, 0xF0, 0x00, 0x00, 0x00, 0xFF, 0x01, 0x00, 0x00, // [rbp+0xF0] = 0x1FF
    // Send INIT then SIPI(0x08) to APIC ID 1 via ICR_HI (0x310) / ICR_LO (0x300).
    0xC7, 0x85, 0x10, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, // [rbp+0x310] = 1 << 24
    0xC7, 0x85, 0x00, 0x03, 0x00, 0x00, 0x00, 0x45, 0x00, 0x00, // [rbp+0x300] = INIT
    0xC7, 0x85, 0x00, 0x03, 0x00, 0x00, 0x08, 0x46, 0x00, 0x00, // [rbp+0x300] = SIPI(0x08)
    // Wait with IF=1 for AP's fixed IPI 0x61.
    0xFB, // sti
    0xF4, // hlt
    0xFA, // cli
    // Report (rdi=ipi_count, rsi=ap_reply, rdx=ap_echo) via VMCALL(60) and halt with IF=0.
    0x48, 0x8B, 0x3C, 0x25, 0x18, 0xB0, 0x00, 0x00, // mov rdi, [0xB018]
    0x48, 0x8B, 0x34, 0x25, 0x10, 0xB0, 0x00, 0x00, // mov rsi, [0xB010]
    0x48, 0x8B, 0x14, 0x25, 0x08, 0xB0, 0x00, 0x00, // mov rdx, [0xB008]
    0xB8, 0x3C, 0x00, 0x00, 0x00, // mov eax, 60 (REPORT)
    0x0F, 0x01, 0xC1, // vmcall
    0xF4, // hlt (IF=0 -> done)
    0xEB, 0xFD, // jmp short -3
];

/// Verified 16-bit Real-Mode AP (vCPU 1) startup trampoline placed at `0x8000` (`SIPI = 0x08`):
/// loads shared GDT at `0x7040`, enables `CR4.PAE`, loads shared `CR3 = 0x1000`, sets
/// `IA32_EFER.LME`, enables `CR0.PE | CR0.PG`, and far-jumps to 64-bit `0x08:0x8040`.
pub const VTX_SMP_AP_REAL16_CODE: &[u8] = &[
    0xFA, // cli
    0x31, 0xC0, // xor ax, ax
    0x8E, 0xD8, // mov ds, ax
    0x0F, 0x01, 0x16, 0x40, 0x70, // lgdt [0x7040]
    0x0F, 0x20, 0xE0, // mov eax, cr4
    0x66, 0x83, 0xC8, 0x20, // or eax, 0x20 (PAE)
    0x0F, 0x22, 0xE0, // mov cr4, eax
    0x66, 0xB8, 0x00, 0x10, 0x00, 0x00, // mov eax, 0x1000 (shared PML4)
    0x0F, 0x22, 0xD8, // mov cr3, eax
    0x66, 0xB9, 0x80, 0x00, 0x00, 0xC0, // mov ecx, 0xC0000080 (IA32_EFER)
    0x0F, 0x32, // rdmsr
    0x66, 0x0D, 0x00, 0x01, 0x00, 0x00, // or eax, 0x100 (LME)
    0x0F, 0x30, // wrmsr
    0x0F, 0x20, 0xC0, // mov eax, cr0
    0x66, 0x0D, 0x01, 0x00, 0x00, 0x80, // or eax, 0x80000001 (PE | PG)
    0x0F, 0x22, 0xC0, // mov cr0, eax
    0xEA, 0x40, 0x80, 0x08, 0x00, // ljmp 0x0008:0x8040 (64-bit long mode)
];

/// Verified 64-bit AP (vCPU 1) continuation at `VTX_SMP_AP_LONG64_GPA` (`0x8040`):
/// reloads flat segments, echoes BSP's `[0xB000]` mailbox into `[0xB008]`, writes `0xC4A0_BEEF`
/// into `[0xB010]`, sends fixed-vector IPI `0x61` back to BSP (APIC 0), and halts cleanly.
pub const VTX_SMP_AP_LONG64_CODE: &[u8] = &[
    0xB8, 0x10, 0x00, 0x00, 0x00, // mov eax, 0x10
    0x8E, 0xD8, // mov ds, eax
    0x8E, 0xC0, // mov es, eax
    0x8E, 0xD0, // mov ss, eax
    0xBC, 0x00, 0x20, 0x02, 0x00, // mov esp, 0x22000
    0x48, 0x8B, 0x04, 0x25, 0x00, 0xB0, 0x00, 0x00, // mov rax, [0xB000]
    0x48, 0x89, 0x04, 0x25, 0x08, 0xB0, 0x00, 0x00, // mov [0xB008], rax (echo BSP mailbox)
    0x48, 0xB8, 0xEF, 0xBE, 0xA0, 0xC4, 0x00, 0x00, 0x00, 0x00, // mov rax, 0xC4A0BEEF
    0x48, 0x89, 0x04, 0x25, 0x10, 0xB0, 0x00, 0x00, // mov [0xB010], rax (AP reply)
    0xBD, 0x00, 0x00, 0xE0, 0xFE, // mov ebp, 0xFEE00000
    0xC7, 0x85, 0x10, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // [rbp+0x310] = APIC 0
    0xC7, 0x85, 0x00, 0x03, 0x00, 0x00, 0x61, 0x40, 0x00, 0x00, // [rbp+0x300] = IPI 0x61
    0xF4, // hlt (IF=0 -> AP done)
    0xEB, 0xFD, // jmp short -3
];

/// Populates a 2 MiB shared-EPT guest RAM buffer with 4-level identity page tables (`0..4 GiB`),
/// shared 64-bit GDT + GDTR descriptor at `0x7040`, BSP IDT gate `0x61`, BSP 64-bit program + ISR,
/// and AP 16-bit real-mode -> 64-bit long-mode startup trampoline at `0x8000` / `0x8040`.
pub fn populate_vtx_smp_probe_ram(buf: &mut [u8]) -> Result<(), VtxSmpSnapshotError> {
    if buf.len() < VTX_SMP_RAM_BYTES {
        return Err(VtxSmpSnapshotError::TooShort);
    }
    buf[..VTX_SMP_RAM_BYTES].fill(0);

    let write_u64 = |mem: &mut [u8], off: u64, val: u64| {
        let idx = off as usize;
        mem[idx..idx + 8].copy_from_slice(&val.to_le_bytes());
    };
    let write_u32 = |mem: &mut [u8], off: u64, val: u32| {
        let idx = off as usize;
        mem[idx..idx + 4].copy_from_slice(&val.to_le_bytes());
    };
    let write_u16 = |mem: &mut [u8], off: u64, val: u16| {
        let idx = off as usize;
        mem[idx..idx + 2].copy_from_slice(&val.to_le_bytes());
    };

    // Shared 4-level identity page tables mapping [0, 4 GiB) via 2 MiB pages.
    write_u64(buf, VTX_SMP_PML4_GPA, VTX_SMP_PDPT_GPA | 0x3);
    for gib in 0u64..4 {
        let pd_gpa = VTX_SMP_PD_BASE_GPA + gib * PAGE_4K;
        write_u64(buf, VTX_SMP_PDPT_GPA + gib * 8, pd_gpa | 0x3);
        for pde_idx in 0u64..512 {
            let phys = (gib << 30) | (pde_idx << 21);
            write_u64(buf, pd_gpa + pde_idx * 8, phys | 0x83);
        }
    }

    // Shared 64-bit GDT at 0x7000 + 6-byte GDTR descriptor at 0x7040 for AP real-mode lgdt.
    let tss_limit = 0x67u64;
    let tss_low = (tss_limit & 0xFFFF)
        | ((VTX_SMP_BSP_TSS_GPA & 0x00FF_FFFF) << 16)
        | (0x8Bu64 << 40)
        | (((tss_limit >> 16) & 0xF) << 48)
        | (((VTX_SMP_BSP_TSS_GPA >> 24) & 0xFF) << 56);
    let tss_high = VTX_SMP_BSP_TSS_GPA >> 32;
    write_u64(buf, VTX_SMP_GDT_GPA, 0);
    write_u64(buf, VTX_SMP_GDT_GPA + 8, 0x00AF_9B00_0000_FFFF);
    write_u64(buf, VTX_SMP_GDT_GPA + 16, 0x00CF_9300_0000_FFFF);
    write_u64(buf, VTX_SMP_GDT_GPA + 24, tss_low);
    write_u64(buf, VTX_SMP_GDT_GPA + 32, tss_high);
    write_u16(buf, VTX_SMP_BSP_TSS_GPA + 102, 0x0068);
    write_u16(buf, VTX_SMP_GDTR_DESC_GPA, 0x0027);
    write_u32(buf, VTX_SMP_GDTR_DESC_GPA + 2, VTX_SMP_GDT_GPA as u32);

    // BSP 64-bit IDT gate for vector 0x61 -> VTX_SMP_BSP_ISR_GPA.
    let gate_off = (VTX_SMP_BSP_IDT_GPA as usize) + usize::from(VTX_SMP_IPI_VECTOR) * 16;
    buf[gate_off..gate_off + 2]
        .copy_from_slice(&((VTX_SMP_BSP_ISR_GPA & 0xFFFF) as u16).to_le_bytes());
    buf[gate_off + 2..gate_off + 4].copy_from_slice(&0x0008u16.to_le_bytes());
    buf[gate_off + 4] = 0;
    buf[gate_off + 5] = 0x8E;
    buf[gate_off + 6..gate_off + 8]
        .copy_from_slice(&(((VTX_SMP_BSP_ISR_GPA >> 16) & 0xFFFF) as u16).to_le_bytes());
    buf[gate_off + 8..gate_off + 12]
        .copy_from_slice(&((VTX_SMP_BSP_ISR_GPA >> 32) as u32).to_le_bytes());

    let copy_at = |mem: &mut [u8], gpa: u64, src: &[u8]| {
        let off = gpa as usize;
        mem[off..off + src.len()].copy_from_slice(src);
    };
    copy_at(buf, VTX_SMP_BSP_CODE_GPA, VTX_SMP_BSP_CODE);
    copy_at(buf, VTX_SMP_BSP_ISR_GPA, VTX_SMP_BSP_ISR_CODE);
    copy_at(buf, VTX_SMP_AP_TRAMPOLINE_GPA, VTX_SMP_AP_REAL16_CODE);
    copy_at(buf, VTX_SMP_AP_LONG64_GPA, VTX_SMP_AP_LONG64_CODE);
    Ok(())
}

/// Builds the initial validated 64-bit BSP (vCPU 0) [`VmcsGuestState`] for
/// `POST /vm/vtx_smp_probe` with IDTR installed at [`VTX_SMP_BSP_IDT_GPA`].
pub fn smp_probe_bsp_state(caps: &VmxCapabilities) -> Result<VmcsGuestState, VmcsValidationError> {
    let mut state = VmcsGuestState::identity_long_mode_64(
        caps,
        VTX_SMP_PML4_GPA,
        VTX_SMP_GDT_GPA,
        VTX_SMP_BSP_TSS_GPA,
        VTX_SMP_BSP_CODE_GPA,
        VTX_SMP_BSP_STACK_TOP_GPA,
    )?;
    state.idtr_base = VTX_SMP_BSP_IDT_GPA;
    state.idtr_limit = 0x0FFF;
    state.ia32_pat = DEFAULT_GUEST_PAT;
    state.ia32_efer = EFER_LME | EFER_LMA;
    state.validate(caps)?;
    Ok(state)
}

// ============================================================================
// Minimal Static x86-64 Linux Userspace `/init` Newc CPIO Initramfs Builder
// ============================================================================

/// Banner printed to `/dev/console` by the embedded Ring-3 Linux `/init` binary.
pub const VTX_LINUX_USERSPACE_BANNER: &str = "CRANOS_VTX_USERSPACE_OK\n";

/// Builds a tiny static 64-bit x86-64 Linux ELF `/init` executable that writes
/// [`VTX_LINUX_USERSPACE_BANNER`] to fd 1 (`/dev/console`) via `SYS_write` and invokes
/// `SYS_reboot(LINUX_REBOOT_CMD_RESTART)` so the guest exits cleanly after proving Ring-3 execution.
pub fn build_vtx_linux_init_elf() -> Vec<u8> {
    const BASE_VADDR: u64 = 0x0040_0000;
    const CODE_OFF: usize = 64 + 56; // ELF64 header + 1 PT_LOAD program header = 0x78
    let msg = VTX_LINUX_USERSPACE_BANNER.as_bytes();
    // Machine code:
    //   b8 01 00 00 00       mov eax, 1 (SYS_write)
    //   bf 01 00 00 00       mov edi, 1 (stdout)
    //   48 8d 35 28 00 00 00 lea rsi, [rip + 40] -> message right after jmp
    //   ba <len32>           mov edx, msg.len()
    //   0f 05                syscall
    //   b8 a9 00 00 00       mov eax, 169 (SYS_reboot)
    //   bf ad de e1 fe       mov edi, 0xfee1dead (LINUX_REBOOT_MAGIC1)
    //   be 69 19 12 28       mov esi, 0x28121969 (LINUX_REBOOT_MAGIC2)
    //   ba 67 45 23 01       mov edx, 0x01234567 (LINUX_REBOOT_CMD_RESTART)
    //   45 31 d2             xor r10d, r10d
    //   0f 05                syscall
    //   b8 3c 00 00 00       mov eax, 60 (SYS_exit)
    //   31 ff                xor edi, edi
    //   0f 05                syscall
    //   eb fe                jmp $-2
    let mut code = Vec::with_capacity(64 + msg.len());
    code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1
    code.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]); // mov edi, 1
    code.extend_from_slice(&[0x48, 0x8D, 0x35, 0x00, 0x00, 0x00, 0x00]); // lea rsi, [rip + disp32]
    let lea_disp_off = code.len() - 4;
    let lea_next_rip = code.len();
    code.push(0xBA);
    code.extend_from_slice(&(msg.len() as u32).to_le_bytes()); // mov edx, len
    code.extend_from_slice(&[0x0F, 0x05]); // syscall (write)
    // Wait for ttyS0 TX ring buffer to flush all bytes to COM1 before rebooting (`tcdrain(1)`).
    code.extend_from_slice(&[0xB8, 0x10, 0x00, 0x00, 0x00]); // mov eax, 16 (SYS_ioctl)
    code.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]); // mov edi, 1 (stdout)
    code.extend_from_slice(&[0xBE, 0x09, 0x54, 0x00, 0x00]); // mov esi, 0x5409 (TCSBRK)
    code.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]); // mov edx, 1 (drain TX)
    code.extend_from_slice(&[0x0F, 0x05]); // syscall (ioctl)
    code.extend_from_slice(&[0xB8, 0xA9, 0x00, 0x00, 0x00]); // mov eax, 169 (SYS_reboot)
    code.extend_from_slice(&[0xBF, 0xAD, 0xDE, 0xE1, 0xFE]); // mov edi, 0xfee1dead
    code.extend_from_slice(&[0xBE, 0x69, 0x19, 0x12, 0x28]); // mov esi, 0x28121969
    code.extend_from_slice(&[0xBA, 0x67, 0x45, 0x23, 0x01]); // mov edx, 0x01234567
    code.extend_from_slice(&[0x45, 0x31, 0xD2]); // xor r10d, r10d
    code.extend_from_slice(&[0x0F, 0x05]); // syscall (reboot)
    code.extend_from_slice(&[0xB8, 0x3C, 0x00, 0x00, 0x00]); // mov eax, 60 (SYS_exit)
    code.extend_from_slice(&[0x31, 0xFF]); // xor edi, edi
    code.extend_from_slice(&[0x0F, 0x05]); // syscall (exit)
    code.extend_from_slice(&[0xEB, 0xFE]); // jmp short -2

    let msg_rel = (code.len() - lea_next_rip) as u32;
    code[lea_disp_off..lea_disp_off + 4].copy_from_slice(&msg_rel.to_le_bytes());
    code.extend_from_slice(msg);

    let total_len = (CODE_OFF + code.len()) as u64;
    let mut elf = Vec::with_capacity(total_len as usize);

    // 64-byte ELF64 header (ET_EXEC, EM_X86_64, entry = BASE_VADDR + CODE_OFF).
    elf.extend_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    elf.extend_from_slice(&2u16.to_le_bytes()); // e_type = ET_EXEC
    elf.extend_from_slice(&62u16.to_le_bytes()); // e_machine = EM_X86_64
    elf.extend_from_slice(&1u32.to_le_bytes()); // e_version
    elf.extend_from_slice(&(BASE_VADDR + CODE_OFF as u64).to_le_bytes()); // e_entry
    elf.extend_from_slice(&64u64.to_le_bytes()); // e_phoff
    elf.extend_from_slice(&0u64.to_le_bytes()); // e_shoff
    elf.extend_from_slice(&0u32.to_le_bytes()); // e_flags
    elf.extend_from_slice(&64u16.to_le_bytes()); // e_ehsize
    elf.extend_from_slice(&56u16.to_le_bytes()); // e_phentsize
    elf.extend_from_slice(&1u16.to_le_bytes()); // e_phnum
    elf.extend_from_slice(&0u16.to_le_bytes()); // e_shentsize
    elf.extend_from_slice(&0u16.to_le_bytes()); // e_shnum
    elf.extend_from_slice(&0u16.to_le_bytes()); // e_shstrndx

    // 56-byte PT_LOAD program header (PF_R | PF_X).
    elf.extend_from_slice(&1u32.to_le_bytes()); // p_type = PT_LOAD
    elf.extend_from_slice(&5u32.to_le_bytes()); // p_flags = PF_R | PF_X
    elf.extend_from_slice(&0u64.to_le_bytes()); // p_offset
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes()); // p_vaddr
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes()); // p_paddr
    elf.extend_from_slice(&total_len.to_le_bytes()); // p_filesz
    elf.extend_from_slice(&total_len.to_le_bytes()); // p_memsz
    elf.extend_from_slice(&PAGE_4K.to_le_bytes()); // p_align

    elf.extend_from_slice(&code);
    elf
}

struct CpioEntry<'a> {
    ino: u32,
    mode: u32,
    nlink: u32,
    rdev_maj: u32,
    rdev_min: u32,
    name: &'a str,
    data: &'a [u8],
}

fn push_cpio_newc_entry(out: &mut Vec<u8>, entry: CpioEntry<'_>) {
    let namesize = (entry.name.len() + 1) as u32;
    let filesize = entry.data.len() as u32;
    let hdr = format!(
        "070701{:08X}{:08X}0000000000000000{:08X}00000000{filesize:08X}0000000000000000{:08X}{:08X}{namesize:08X}00000000",
        entry.ino, entry.mode, entry.nlink, entry.rdev_maj, entry.rdev_min
    );
    out.extend_from_slice(hdr.as_bytes());
    out.extend_from_slice(entry.name.as_bytes());
    out.push(0);
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
    out.extend_from_slice(entry.data);
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
}

/// Builds a minimal SVR4 `070701` newc CPIO initramfs containing `/dev`, `/dev/console` (`c 5 1`),
/// and the provided static x86-64 ELF `/init` executable.
pub fn build_vtx_initramfs_with_init(init_elf: &[u8]) -> Vec<u8> {
    let mut cpio = Vec::with_capacity(init_elf.len().saturating_add(512));
    push_cpio_newc_entry(
        &mut cpio,
        CpioEntry {
            ino: 1,
            mode: 0o040755,
            nlink: 2,
            rdev_maj: 0,
            rdev_min: 0,
            name: "dev",
            data: &[],
        },
    );
    push_cpio_newc_entry(
        &mut cpio,
        CpioEntry {
            ino: 2,
            mode: 0o020600,
            nlink: 1,
            rdev_maj: 5,
            rdev_min: 1,
            name: "dev/console",
            data: &[],
        },
    );
    push_cpio_newc_entry(
        &mut cpio,
        CpioEntry {
            ino: 3,
            mode: 0o100755,
            nlink: 1,
            rdev_maj: 0,
            rdev_min: 0,
            name: "init",
            data: init_elf,
        },
    );
    push_cpio_newc_entry(
        &mut cpio,
        CpioEntry {
            ino: 0,
            mode: 0,
            nlink: 1,
            rdev_maj: 0,
            rdev_min: 0,
            name: "TRAILER!!!",
            data: &[],
        },
    );
    cpio
}

/// Builds a minimal SVR4 `070701` newc CPIO initramfs containing `/dev`, `/dev/console` (`c 5 1`),
/// and a static x86-64 ELF `/init` binary for live Intel VT-x Linux userspace verification.
pub fn build_vtx_linux_probe_initramfs() -> Vec<u8> {
    build_vtx_initramfs_with_init(&build_vtx_linux_init_elf())
}
