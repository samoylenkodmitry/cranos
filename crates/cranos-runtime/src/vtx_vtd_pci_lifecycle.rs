//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 24 runtime:
//! - **Intel VT-d Second-Level Page Table (SLPT) + Root/Context + IRTE + PCIe FLR Engine**
//!   ([`VtxVtdEngine`]): authentic 128-bit Intel VT-d Root/Context entries, 4-level SLPT (`R/W/SNP/SP`),
//!   128-bit Interrupt Remapping Table Entries (IRTEs with strict `SVT=01b` requester SID verification),
//!   PCIe Function-Level Reset (FLR) quarantine & revocation state machine, and fail-closed DMA/MSI
//!   mediation with `0` steady-state heap allocations.
//! - **AEAD-Sealed Snapshot Envelope (`CRNVTX24`)**: AES-256-GCM authenticated encryption + SHA-256
//!   lineage binding wrapping `CRNVTXL2`/`CRNVTXW2`/`CRNVTXH2` state with zero-allocation header/AAD
//!   verification ([`verify_crnvtx24_header_noalloc`]) and zero-allocation in-place decryption
//!   ([`open_crnvtx24_into`]), rejecting every-byte header, nonce, ciphertext, and tag tampering.
//! - **Unified 4-Container Production Manager & S3 Quiesce/Resume Coordinator**
//!   ([`VtxContainerManager`]): schedules concurrent Linux 6.18.65 + 2-vCPU OVMF containers under
//!   strict memory/core quotas, refuses S3 quiesce while unrevoked PCIe DMA is live, seals quiesced
//!   multi-container state into `CRNVTX24`, enforces monotonic anti-rollback epoch on cold S3 resume,
//!   and validates complete end-to-end invariants via fail-closed [`VtxVtdPciLifecycleSummary`].

#![forbid(unsafe_code)]

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};
use alloc::vec;
use alloc::vec::Vec;
use cranos_boot_info::board_key::wipe;
use sha2::{Digest, Sha256};

use crate::npt_plan::{PAGE_2M, PAGE_4K};
use crate::pci_passthrough::PciAddress;
use crate::vtx_host_services::crc32_ieee_fast;
use crate::win_snapshot::bin::{BinReader, BinWriter};

// ============================================================================
// Intel VT-d Hardware Architectural Constants (Intel VT-d Spec Rev 4.1)
// ============================================================================

/// Intel VT-d Root Entry: Present bit (`bit 0`).
pub const VTD_ROOT_PRESENT: u64 = 1 << 0;
/// Intel VT-d Context Entry low qword: Present bit (`bit 0`).
pub const VTD_CTX_PRESENT: u64 = 1 << 0;
/// Intel VT-d Context Entry low qword: Fault Processing Disable (`bit 1`, always 0 for fail-closed).
pub const VTD_CTX_FPD: u64 = 1 << 1;
/// Intel VT-d Context Entry high qword: 4-level 48-bit AGAW (`010b` in bits `2:0`).
pub const VTD_CTX_AW_48BIT_4LEVEL: u64 = 0b010;
/// Intel VT-d Context Entry high qword: Domain ID shift (`bits 23:8`).
pub const VTD_CTX_DID_SHIFT: u32 = 8;

/// Intel VT-d Second-Level Page Table (SLPT) Read permission (`bit 0`).
pub const VTD_SLPT_READ: u64 = 1 << 0;
/// Intel VT-d Second-Level Page Table (SLPT) Write permission (`bit 1`).
pub const VTD_SLPT_WRITE: u64 = 1 << 1;
/// Intel VT-d SLPT Super-Page (`2 MiB` PDE leaf, `bit 7`).
pub const VTD_SLPT_SUPER_PAGE_2M: u64 = 1 << 7;
/// Intel VT-d SLPT Snoop Behavior (`bit 11`, coherent DMA).
pub const VTD_SLPT_SNP: u64 = 1 << 11;

/// Intel VT-d IRTE low qword: Present (`bit 0`).
pub const VTD_IRTE_PRESENT: u64 = 1 << 0;
/// Intel VT-d IRTE low qword: Trigger Mode level (`bit 4`; 0 = edge).
pub const VTD_IRTE_TM_LEVEL: u64 = 1 << 4;
/// Intel VT-d IRTE low qword: Vector field shift (`bits 23:16`).
pub const VTD_IRTE_VECTOR_SHIFT: u32 = 16;
/// Intel VT-d IRTE low qword: xAPIC Destination ID shift (`bits 47:40`, physical mode).
pub const VTD_IRTE_DST_SHIFT: u32 = 40;
/// Intel VT-d IRTE high qword: Source Validation Type = Verify Requester SID (`01b` in bits `19:18`).
pub const VTD_IRTE_SVT_VERIFY_SID: u64 = 0b01 << 18;

/// Maximum 52-bit Intel physical address exclusive ceiling (`4 PiB`).
pub const VTD_MAX_PHYS_ADDR: u64 = 1u64 << 52;
/// Maximum inline VT-d DMA domains (zero steady-state allocs).
pub const VTD_MAX_DOMAINS: usize = 8;
/// Maximum inline DMA grants per VT-d domain.
pub const VTD_MAX_GRANTS_PER_DOMAIN: usize = 16;
/// Maximum inline mediated PCIe devices.
pub const VTD_MAX_DEVICES: usize = 8;
/// Maximum inline Interrupt Remapping Table Entries (IRTEs).
pub const VTD_MAX_IRTES: usize = 32;
/// Maximum inline fault records retained in the VT-d fault log ring.
pub const VTD_FAULT_LOG_CAP: usize = 16;

/// Magic header for AEAD-sealed Phase 24 S3 lifecycle envelope (`"CRNVTX24"`).
pub const CRNVTX24_MAGIC: [u8; 8] = *b"CRNVTX24";
/// Current `CRNVTX24` format version.
pub const CRNVTX24_VERSION: u32 = 1;
/// Fixed authenticated header length (`80 B`, used as AES-256-GCM AAD).
pub const CRNVTX24_HEADER_BYTES: usize = 80;
/// AES-256-GCM authentication tag length (`16 B`).
pub const CRNVTX24_TAG_BYTES: usize = 16;
/// Maximum plaintext bytes allowed inside one `CRNVTX24` manager envelope (`64 KiB`).
pub const CRNVTX24_MAX_PLAINTEXT: usize = 65_536;
/// `CRNVTX24` flag: all active containers cleanly quiesced for ACPI S3.
pub const CRNVTX24_FLAG_S3_QUIESCED: u32 = 1 << 0;
/// `CRNVTX24` flag: zero active VT-d PCIe DMA domains/devices at seal time.
pub const CRNVTX24_FLAG_VTD_CLEAN: u32 = 1 << 1;

/// Maximum concurrent managed containers tracked inline in [`VtxContainerManager`].
pub const VTX_MGR_MAX_CONTAINERS: usize = 8;

/// Phase 24 default mediated PCIe BDF (`00:07.0`).
pub const VTX_P24_PCI_BUS: u8 = 0;
/// Phase 24 default mediated PCIe device (`07`).
pub const VTX_P24_PCI_DEV: u8 = 7;
/// Phase 24 default mediated PCIe function (`0`).
pub const VTX_P24_PCI_FUNC: u8 = 0;
/// Phase 24 mediated PCIe IRTE MSI vector (`0x45` = 69).
pub const VTX_P24_MSI_VECTOR: u8 = 0x45;

// ============================================================================
// Part 1: Intel VT-d SLPT, Root/Context, IRTE & FLR Mediation Engine
// ============================================================================

/// Converts a validated [`PciAddress`] to its 16-bit VT-d Requester Source ID (`BDF`).
#[inline]
pub const fn pci_bdf_u16(addr: PciAddress) -> u16 {
    ((addr.bus as u16) << 8) | ((addr.dev as u16) << 3) | (addr.func as u16)
}

/// Encodes a 128-bit Intel VT-d Root Entry (`[lo, hi]`) pointing to a 4 KiB-aligned Context Table.
#[inline]
pub fn encode_vtd_root_entry(context_table_hpa: u64, present: bool) -> Option<[u64; 2]> {
    if !present {
        return Some([0, 0]);
    }
    if context_table_hpa == 0
        || (context_table_hpa & (PAGE_4K - 1)) != 0
        || context_table_hpa >= VTD_MAX_PHYS_ADDR
    {
        return None;
    }
    Some([(context_table_hpa & !0xFFF) | VTD_ROOT_PRESENT, 0])
}

/// Encodes a 128-bit Intel VT-d Context Entry (`[lo, hi]`) with 48-bit 4-level SLPT (`FPD = 0`).
#[inline]
pub fn encode_vtd_context_entry(
    slpt_root_hpa: u64,
    domain_id: u16,
    present: bool,
) -> Option<[u64; 2]> {
    if !present {
        return Some([0, 0]);
    }
    if domain_id == 0
        || slpt_root_hpa == 0
        || (slpt_root_hpa & (PAGE_4K - 1)) != 0
        || slpt_root_hpa >= VTD_MAX_PHYS_ADDR
    {
        return None;
    }
    let lo = (slpt_root_hpa & !0xFFF) | VTD_CTX_PRESENT;
    let hi = VTD_CTX_AW_48BIT_4LEVEL | (u64::from(domain_id) << VTD_CTX_DID_SHIFT);
    Some([lo, hi])
}

/// Encodes a 64-bit Intel VT-d 4-level SLPT entry (4 KiB leaf/non-leaf or 2 MiB superpage leaf).
#[inline]
pub fn encode_vtd_slpt_entry(
    hpa: u64,
    read: bool,
    write: bool,
    super_2m: bool,
    snoop: bool,
) -> Option<u64> {
    if (!read && !write) || hpa == 0 || hpa >= VTD_MAX_PHYS_ADDR {
        return None;
    }
    let align = if super_2m { PAGE_2M } else { PAGE_4K };
    if (hpa & (align - 1)) != 0 {
        return None;
    }
    let mut entry = hpa & 0x000F_FFFF_FFFF_F000;
    if read {
        entry |= VTD_SLPT_READ;
    }
    if write {
        entry |= VTD_SLPT_WRITE;
    }
    if super_2m {
        entry |= VTD_SLPT_SUPER_PAGE_2M;
    }
    if snoop {
        entry |= VTD_SLPT_SNP;
    }
    Some(entry)
}

/// Encodes a 128-bit Intel VT-d Interrupt Remapping Table Entry (`[lo, hi]`) with strict requester
/// SID validation (`SVT = 01b`, `SQ = 00b`, `FPD = 0`, vector `32..=254`).
#[inline]
pub fn encode_vtd_irte(
    requester_bdf: u16,
    dest_apic_id: u8,
    vector: u8,
    level_triggered: bool,
    present: bool,
) -> Option<[u64; 2]> {
    if !present {
        return Some([0, 0]);
    }
    if !(32..=254).contains(&vector) {
        return None;
    }
    let mut lo = VTD_IRTE_PRESENT
        | (u64::from(vector) << VTD_IRTE_VECTOR_SHIFT)
        | (u64::from(dest_apic_id) << VTD_IRTE_DST_SHIFT);
    if level_triggered {
        lo |= VTD_IRTE_TM_LEVEL;
    }
    let hi = u64::from(requester_bdf) | VTD_IRTE_SVT_VERIFY_SID;
    Some([lo, hi])
}

/// Structured fail-closed Intel VT-d DMA / Interrupt-Remapping / FLR fault reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtdFaultReason {
    InvalidParams,
    DomainCapacityFull,
    DomainNotFound,
    DomainBusy,
    GrantCapacityFull,
    GrantOverlap,
    DeviceCapacityFull,
    DeviceAlreadyAttached,
    DeviceNotAttached,
    DeviceQuarantined,
    UnmappedIova,
    WritePermissionDenied,
    ReadPermissionDenied,
    AddressOverflow,
    IrteOutOfRange,
    IrteNotPresent,
    IrteSidMismatch,
    IrteDomainMismatch,
    InvalidVector,
}

/// PCIe device passthrough lifecycle state inside [`VtxVtdEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VtdDeviceLifecycleState {
    #[default]
    Unbound,
    AttachedLive,
    FlrQuarantined,
}

/// Request descriptor for mapping a non-overlapping VT-d SLPT DMA grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtdGrantSpec {
    pub iova: u64,
    pub hpa: u64,
    pub size: u64,
    pub read: bool,
    pub write: bool,
    pub super_2m: bool,
}

/// Verified DMA grant mapped inside a VT-d SLPT domain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtdSlptGrant {
    pub active: bool,
    pub iova: u64,
    pub hpa: u64,
    pub size: u64,
    pub read: bool,
    pub write: bool,
    pub super_2m: bool,
    pub slpt_pte: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VtdDomainSlot {
    active: bool,
    domain_id: u16,
    owner_container_id: u32,
    slpt_root_hpa: u64,
    grants: [VtdSlptGrant; VTD_MAX_GRANTS_PER_DOMAIN],
}

impl Default for VtdDomainSlot {
    fn default() -> Self {
        Self {
            active: false,
            domain_id: 0,
            owner_container_id: 0,
            slpt_root_hpa: 0,
            grants: [VtdSlptGrant::default(); VTD_MAX_GRANTS_PER_DOMAIN],
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct VtdDeviceSlot {
    state: VtdDeviceLifecycleState,
    bdf: u16,
    domain_id: u16,
    root_entry: [u64; 2],
    context_entry: [u64; 2],
}

/// Inline VT-d Interrupt Remapping Table Entry (IRTE) record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtdIrteSlot {
    pub present: bool,
    pub requester_bdf: u16,
    pub domain_id: u16,
    pub dest_apic_id: u8,
    pub vector: u8,
    pub level_triggered: bool,
    pub raw: [u64; 2],
}

/// Verified MSI/MSI-X delivery returned by [`VtxVtdEngine::validate_and_deliver_msi`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtdMsiDelivery {
    pub handle: u16,
    pub domain_id: u16,
    pub dest_apic_id: u8,
    pub vector: u8,
    pub level_triggered: bool,
}

/// Inline VT-d DMA / IRTE fault audit record (`0` heap allocations).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtdFaultRecord {
    pub valid: bool,
    pub bdf: u16,
    pub domain_id: u16,
    pub iova: u64,
    pub len: u64,
    pub is_write: bool,
    pub reason_code: u8,
}

impl VtdFaultReason {
    const fn code(self) -> u8 {
        match self {
            Self::InvalidParams => 1,
            Self::DomainCapacityFull => 2,
            Self::DomainNotFound => 3,
            Self::DomainBusy => 4,
            Self::GrantCapacityFull => 5,
            Self::GrantOverlap => 6,
            Self::DeviceCapacityFull => 7,
            Self::DeviceAlreadyAttached => 8,
            Self::DeviceNotAttached => 9,
            Self::DeviceQuarantined => 10,
            Self::UnmappedIova => 11,
            Self::WritePermissionDenied => 12,
            Self::ReadPermissionDenied => 13,
            Self::AddressOverflow => 14,
            Self::IrteOutOfRange => 15,
            Self::IrteNotPresent => 16,
            Self::IrteSidMismatch => 17,
            Self::IrteDomainMismatch => 18,
            Self::InvalidVector => 19,
        }
    }
}

/// Pure-safe, zero-steady-state-allocation Intel VT-d SLPT, Root/Context, IRTE, and PCIe FLR
/// mediation engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVtdEngine {
    context_table_hpa: u64,
    domains: [VtdDomainSlot; VTD_MAX_DOMAINS],
    devices: [VtdDeviceSlot; VTD_MAX_DEVICES],
    irtes: [VtdIrteSlot; VTD_MAX_IRTES],
    fault_ring: [VtdFaultRecord; VTD_FAULT_LOG_CAP],
    fault_head: usize,
    pub dma_translations_ok: u64,
    pub dma_faults_trapped: u64,
    pub msi_deliveries_ok: u64,
    pub msi_faults_trapped: u64,
    pub flr_resets_completed: u64,
    pub iotlb_invalidations: u64,
    pub iec_invalidations: u64,
}

impl VtxVtdEngine {
    /// Creates an empty zero-allocation VT-d engine with a validated 4 KiB context table HPA.
    pub fn new(context_table_hpa: u64) -> Option<Self> {
        encode_vtd_root_entry(context_table_hpa, true)?;
        Some(Self {
            context_table_hpa,
            domains: [VtdDomainSlot::default(); VTD_MAX_DOMAINS],
            devices: [VtdDeviceSlot::default(); VTD_MAX_DEVICES],
            irtes: [VtdIrteSlot::default(); VTD_MAX_IRTES],
            fault_ring: [VtdFaultRecord::default(); VTD_FAULT_LOG_CAP],
            fault_head: 0,
            dma_translations_ok: 0,
            dma_faults_trapped: 0,
            msi_deliveries_ok: 0,
            msi_faults_trapped: 0,
            flr_resets_completed: 0,
            iotlb_invalidations: 0,
            iec_invalidations: 0,
        })
    }

    /// Returns the number of active VT-d DMA domains.
    #[inline]
    pub fn active_domain_count(&self) -> usize {
        self.domains.iter().filter(|d| d.active).count()
    }

    /// Returns the number of non-`Unbound` PCIe devices (`AttachedLive` or `FlrQuarantined`).
    #[inline]
    pub fn active_device_count(&self) -> usize {
        self.devices
            .iter()
            .filter(|d| d.state != VtdDeviceLifecycleState::Unbound)
            .count()
    }

    /// Returns the number of currently present IRTEs.
    #[inline]
    pub fn active_irte_count(&self) -> usize {
        self.irtes.iter().filter(|i| i.present).count()
    }

    /// Returns the latest recorded fault entry (if any).
    pub fn last_fault(&self) -> Option<VtdFaultRecord> {
        let idx = self.fault_head.wrapping_sub(1) % VTD_FAULT_LOG_CAP;
        let rec = self.fault_ring[idx];
        rec.valid.then_some(rec)
    }

    fn record_fault(
        &mut self,
        bdf: u16,
        domain_id: u16,
        iova: u64,
        len: u64,
        is_write: bool,
        reason: VtdFaultReason,
    ) {
        self.fault_ring[self.fault_head] = VtdFaultRecord {
            valid: true,
            bdf,
            domain_id,
            iova,
            len,
            is_write,
            reason_code: reason.code(),
        };
        self.fault_head = (self.fault_head + 1) % VTD_FAULT_LOG_CAP;
    }

    /// Creates a new isolated VT-d DMA domain bound to `owner_container_id` and `slpt_root_hpa`.
    pub fn create_domain(
        &mut self,
        domain_id: u16,
        owner_container_id: u32,
        slpt_root_hpa: u64,
    ) -> Result<(), VtdFaultReason> {
        if domain_id == 0
            || owner_container_id == 0
            || encode_vtd_context_entry(slpt_root_hpa, domain_id, true).is_none()
        {
            return Err(VtdFaultReason::InvalidParams);
        }
        if self
            .domains
            .iter()
            .any(|d| d.active && d.domain_id == domain_id)
        {
            return Err(VtdFaultReason::InvalidParams);
        }
        let Some(slot) = self.domains.iter_mut().find(|d| !d.active) else {
            return Err(VtdFaultReason::DomainCapacityFull);
        };
        *slot = VtdDomainSlot {
            active: true,
            domain_id,
            owner_container_id,
            slpt_root_hpa,
            grants: [VtdSlptGrant::default(); VTD_MAX_GRANTS_PER_DOMAIN],
        };
        Ok(())
    }

    /// Maps a non-overlapping 4 KiB or 2 MiB-aligned DMA grant into `domain_id`'s SLPT.
    pub fn map_slpt_grant(
        &mut self,
        domain_id: u16,
        spec: VtdGrantSpec,
    ) -> Result<u64, VtdFaultReason> {
        let align = if spec.super_2m { PAGE_2M } else { PAGE_4K };
        if spec.size == 0
            || (spec.iova & (align - 1)) != 0
            || (spec.size & (align - 1)) != 0
            || spec
                .iova
                .checked_add(spec.size)
                .is_none_or(|e| e > VTD_MAX_PHYS_ADDR)
            || spec
                .hpa
                .checked_add(spec.size)
                .is_none_or(|e| e > VTD_MAX_PHYS_ADDR)
        {
            return Err(VtdFaultReason::InvalidParams);
        }
        let Some(pte) = encode_vtd_slpt_entry(spec.hpa, spec.read, spec.write, spec.super_2m, true)
        else {
            return Err(VtdFaultReason::InvalidParams);
        };
        let Some(dom) = self
            .domains
            .iter_mut()
            .find(|d| d.active && d.domain_id == domain_id)
        else {
            return Err(VtdFaultReason::DomainNotFound);
        };
        let end = spec.iova + spec.size;
        if dom
            .grants
            .iter()
            .any(|g| g.active && spec.iova < g.iova + g.size && g.iova < end)
        {
            return Err(VtdFaultReason::GrantOverlap);
        }
        let Some(slot) = dom.grants.iter_mut().find(|g| !g.active) else {
            return Err(VtdFaultReason::GrantCapacityFull);
        };
        *slot = VtdSlptGrant {
            active: true,
            iova: spec.iova,
            hpa: spec.hpa,
            size: spec.size,
            read: spec.read,
            write: spec.write,
            super_2m: spec.super_2m,
            slpt_pte: pte,
        };
        self.iotlb_invalidations = self.iotlb_invalidations.saturating_add(1);
        Ok(pte)
    }

    /// Attaches a PCIe BDF to `domain_id`, programming its 128-bit VT-d Root & Context entries.
    pub fn attach_pci_device(
        &mut self,
        addr: PciAddress,
        domain_id: u16,
    ) -> Result<([u64; 2], [u64; 2]), VtdFaultReason> {
        let bdf = pci_bdf_u16(addr);
        let Some(dom) = self
            .domains
            .iter()
            .find(|d| d.active && d.domain_id == domain_id)
        else {
            return Err(VtdFaultReason::DomainNotFound);
        };
        if self
            .devices
            .iter()
            .any(|d| d.state != VtdDeviceLifecycleState::Unbound && d.bdf == bdf)
        {
            return Err(VtdFaultReason::DeviceAlreadyAttached);
        }
        let root_entry = encode_vtd_root_entry(self.context_table_hpa, true)
            .ok_or(VtdFaultReason::InvalidParams)?;
        let context_entry = encode_vtd_context_entry(dom.slpt_root_hpa, domain_id, true)
            .ok_or(VtdFaultReason::InvalidParams)?;
        let Some(slot) = self
            .devices
            .iter_mut()
            .find(|d| d.state == VtdDeviceLifecycleState::Unbound)
        else {
            return Err(VtdFaultReason::DeviceCapacityFull);
        };
        *slot = VtdDeviceSlot {
            state: VtdDeviceLifecycleState::AttachedLive,
            bdf,
            domain_id,
            root_entry,
            context_entry,
        };
        self.iotlb_invalidations = self.iotlb_invalidations.saturating_add(1);
        Ok((root_entry, context_entry))
    }

    /// Translates and enforces a PCIe DMA access `[iova .. iova + len)` through the device's
    /// bound VT-d SLPT domain with `0` heap allocations (fail-closed on any violation).
    #[inline]
    pub fn translate_dma(
        &mut self,
        addr: PciAddress,
        iova: u64,
        len: u64,
        is_write: bool,
    ) -> Result<u64, VtdFaultReason> {
        let bdf = pci_bdf_u16(addr);
        if len == 0 {
            self.dma_faults_trapped = self.dma_faults_trapped.saturating_add(1);
            self.record_fault(bdf, 0, iova, len, is_write, VtdFaultReason::InvalidParams);
            return Err(VtdFaultReason::InvalidParams);
        }
        let Some(end) = iova.checked_add(len) else {
            self.dma_faults_trapped = self.dma_faults_trapped.saturating_add(1);
            self.record_fault(bdf, 0, iova, len, is_write, VtdFaultReason::AddressOverflow);
            return Err(VtdFaultReason::AddressOverflow);
        };
        let Some(dev) = self
            .devices
            .iter()
            .find(|d| d.state != VtdDeviceLifecycleState::Unbound && d.bdf == bdf)
        else {
            self.dma_faults_trapped = self.dma_faults_trapped.saturating_add(1);
            self.record_fault(
                bdf,
                0,
                iova,
                len,
                is_write,
                VtdFaultReason::DeviceNotAttached,
            );
            return Err(VtdFaultReason::DeviceNotAttached);
        };
        if dev.state != VtdDeviceLifecycleState::AttachedLive
            || (dev.context_entry[0] & VTD_CTX_PRESENT) == 0
        {
            let dom_id = dev.domain_id;
            self.dma_faults_trapped = self.dma_faults_trapped.saturating_add(1);
            self.record_fault(
                bdf,
                dom_id,
                iova,
                len,
                is_write,
                VtdFaultReason::DeviceQuarantined,
            );
            return Err(VtdFaultReason::DeviceQuarantined);
        }
        let dom_id = dev.domain_id;
        let Some(dom) = self
            .domains
            .iter()
            .find(|d| d.active && d.domain_id == dom_id)
        else {
            self.dma_faults_trapped = self.dma_faults_trapped.saturating_add(1);
            self.record_fault(
                bdf,
                dom_id,
                iova,
                len,
                is_write,
                VtdFaultReason::DomainNotFound,
            );
            return Err(VtdFaultReason::DomainNotFound);
        };
        for g in &dom.grants {
            if g.active && iova >= g.iova && end <= g.iova + g.size {
                if is_write && !g.write {
                    self.dma_faults_trapped = self.dma_faults_trapped.saturating_add(1);
                    self.record_fault(
                        bdf,
                        dom_id,
                        iova,
                        len,
                        is_write,
                        VtdFaultReason::WritePermissionDenied,
                    );
                    return Err(VtdFaultReason::WritePermissionDenied);
                }
                if !is_write && !g.read {
                    self.dma_faults_trapped = self.dma_faults_trapped.saturating_add(1);
                    self.record_fault(
                        bdf,
                        dom_id,
                        iova,
                        len,
                        is_write,
                        VtdFaultReason::ReadPermissionDenied,
                    );
                    return Err(VtdFaultReason::ReadPermissionDenied);
                }
                let hpa = g.hpa + (iova - g.iova);
                self.dma_translations_ok = self.dma_translations_ok.saturating_add(1);
                return Ok(hpa);
            }
        }
        self.dma_faults_trapped = self.dma_faults_trapped.saturating_add(1);
        self.record_fault(
            bdf,
            dom_id,
            iova,
            len,
            is_write,
            VtdFaultReason::UnmappedIova,
        );
        Err(VtdFaultReason::UnmappedIova)
    }

    /// Programs a 128-bit Intel VT-d IRTE (`SVT = 01b` strict requester SID verification).
    pub fn program_irte(
        &mut self,
        handle: u16,
        addr: PciAddress,
        dest_apic_id: u8,
        vector: u8,
        level_triggered: bool,
    ) -> Result<[u64; 2], VtdFaultReason> {
        let idx = usize::from(handle);
        if idx >= VTD_MAX_IRTES {
            return Err(VtdFaultReason::IrteOutOfRange);
        }
        let bdf = pci_bdf_u16(addr);
        let Some(dev) = self
            .devices
            .iter()
            .find(|d| d.state == VtdDeviceLifecycleState::AttachedLive && d.bdf == bdf)
        else {
            return Err(VtdFaultReason::DeviceNotAttached);
        };
        let raw = encode_vtd_irte(bdf, dest_apic_id, vector, level_triggered, true)
            .ok_or(VtdFaultReason::InvalidVector)?;
        self.irtes[idx] = VtdIrteSlot {
            present: true,
            requester_bdf: bdf,
            domain_id: dev.domain_id,
            dest_apic_id,
            vector,
            level_triggered,
            raw,
        };
        self.iec_invalidations = self.iec_invalidations.saturating_add(1);
        Ok(raw)
    }

    /// Validates an inbound remappable MSI/MSI-X request against its programmed IRTE (strictly
    /// checking `P=1`, `SVT=01b`, requester `SID == requester_bdf`, `domain_id`, and live device).
    #[inline]
    pub fn validate_and_deliver_msi(
        &mut self,
        handle: u16,
        requester_addr: PciAddress,
        expected_domain_id: u16,
    ) -> Result<VtdMsiDelivery, VtdFaultReason> {
        let bdf = pci_bdf_u16(requester_addr);
        let idx = usize::from(handle);
        if idx >= VTD_MAX_IRTES {
            self.msi_faults_trapped = self.msi_faults_trapped.saturating_add(1);
            self.record_fault(
                bdf,
                expected_domain_id,
                u64::from(handle),
                0,
                false,
                VtdFaultReason::IrteOutOfRange,
            );
            return Err(VtdFaultReason::IrteOutOfRange);
        }
        let slot = self.irtes[idx];
        if !slot.present || (slot.raw[0] & VTD_IRTE_PRESENT) == 0 {
            self.msi_faults_trapped = self.msi_faults_trapped.saturating_add(1);
            self.record_fault(
                bdf,
                expected_domain_id,
                u64::from(handle),
                0,
                false,
                VtdFaultReason::IrteNotPresent,
            );
            return Err(VtdFaultReason::IrteNotPresent);
        }
        let programmed_sid = (slot.raw[1] & 0xFFFF) as u16;
        if programmed_sid != bdf || (slot.raw[1] & VTD_IRTE_SVT_VERIFY_SID) == 0 {
            self.msi_faults_trapped = self.msi_faults_trapped.saturating_add(1);
            self.record_fault(
                bdf,
                expected_domain_id,
                u64::from(handle),
                0,
                false,
                VtdFaultReason::IrteSidMismatch,
            );
            return Err(VtdFaultReason::IrteSidMismatch);
        }
        if slot.domain_id != expected_domain_id {
            self.msi_faults_trapped = self.msi_faults_trapped.saturating_add(1);
            self.record_fault(
                bdf,
                expected_domain_id,
                u64::from(handle),
                0,
                false,
                VtdFaultReason::IrteDomainMismatch,
            );
            return Err(VtdFaultReason::IrteDomainMismatch);
        }
        let dev_live = self.devices.iter().any(|d| {
            d.state == VtdDeviceLifecycleState::AttachedLive
                && d.bdf == bdf
                && d.domain_id == expected_domain_id
        });
        if !dev_live {
            self.msi_faults_trapped = self.msi_faults_trapped.saturating_add(1);
            self.record_fault(
                bdf,
                expected_domain_id,
                u64::from(handle),
                0,
                false,
                VtdFaultReason::DeviceQuarantined,
            );
            return Err(VtdFaultReason::DeviceQuarantined);
        }
        self.msi_deliveries_ok = self.msi_deliveries_ok.saturating_add(1);
        Ok(VtdMsiDelivery {
            handle,
            domain_id: slot.domain_id,
            dest_apic_id: slot.dest_apic_id,
            vector: slot.vector,
            level_triggered: slot.level_triggered,
        })
    }

    /// Initiates PCIe Function-Level Reset (FLR) quarantine on `addr`: immediately clears its
    /// Context Present bit (`P = 0`), invalidates all IRTEs belonging to `addr`, and bumps IOTLB
    /// & IEC invalidation counters.
    pub fn begin_flr_detach(&mut self, addr: PciAddress) -> Result<u32, VtdFaultReason> {
        let bdf = pci_bdf_u16(addr);
        let Some(dev) = self
            .devices
            .iter_mut()
            .find(|d| d.state == VtdDeviceLifecycleState::AttachedLive && d.bdf == bdf)
        else {
            return Err(VtdFaultReason::DeviceNotAttached);
        };
        dev.state = VtdDeviceLifecycleState::FlrQuarantined;
        dev.context_entry = [0, 0];
        let mut invalidated_irtes = 0u32;
        for irte in &mut self.irtes {
            if irte.present && irte.requester_bdf == bdf {
                *irte = VtdIrteSlot::default();
                invalidated_irtes += 1;
            }
        }
        self.iotlb_invalidations = self.iotlb_invalidations.saturating_add(1);
        self.iec_invalidations = self.iec_invalidations.saturating_add(1);
        Ok(invalidated_irtes)
    }

    /// Completes PCIe FLR reset on a quarantined device and releases its BDF back to `Unbound`.
    pub fn complete_flr_and_unbind(&mut self, addr: PciAddress) -> Result<(), VtdFaultReason> {
        let bdf = pci_bdf_u16(addr);
        let Some(dev) = self
            .devices
            .iter_mut()
            .find(|d| d.state == VtdDeviceLifecycleState::FlrQuarantined && d.bdf == bdf)
        else {
            return Err(VtdFaultReason::DeviceNotAttached);
        };
        *dev = VtdDeviceSlot::default();
        self.flr_resets_completed = self.flr_resets_completed.saturating_add(1);
        self.iotlb_invalidations = self.iotlb_invalidations.saturating_add(1);
        Ok(())
    }

    /// Tears down a VT-d domain once ZERO PCIe devices remain bound to it (fail-closed if busy!).
    pub fn destroy_domain(&mut self, domain_id: u16) -> Result<(), VtdFaultReason> {
        if self
            .devices
            .iter()
            .any(|d| d.state != VtdDeviceLifecycleState::Unbound && d.domain_id == domain_id)
        {
            return Err(VtdFaultReason::DomainBusy);
        }
        let Some(dom) = self
            .domains
            .iter_mut()
            .find(|d| d.active && d.domain_id == domain_id)
        else {
            return Err(VtdFaultReason::DomainNotFound);
        };
        *dom = VtdDomainSlot::default();
        self.iotlb_invalidations = self.iotlb_invalidations.saturating_add(1);
        Ok(())
    }
}

// ============================================================================
// Part 2: AEAD-Sealed Snapshot Envelope (`CRNVTX24` — AES-256-GCM + SHA-256)
// ============================================================================

/// Decoded and CRC32-authenticated 80-byte `CRNVTX24` envelope header (AAD).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crnvtx24Header {
    pub version: u32,
    pub container_count: u32,
    pub epoch: u64,
    pub nonce: [u8; 12],
    pub lineage_sha256: [u8; 32],
    pub ciphertext_len: u32,
    pub flags: u32,
    pub header_crc32: u32,
}

/// Fail-closed error returned while sealing, verifying, or opening `CRNVTX24` envelopes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Crnvtx24Error {
    BufferTooShort,
    BadMagic,
    UnsupportedVersion(u32),
    InvalidHeader(&'static str),
    HeaderCrcMismatch { expected: u32, actual: u32 },
    LengthMismatch,
    InvalidKey,
    InvalidNonce,
    PlaintextInvalid,
    AuthenticationFailed,
    OutputBufferTooSmall,
    RollbackEpoch { seen: u64, min_required: u64 },
}

fn is_all_zero(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b == 0)
}

fn encode_crnvtx24_header(
    container_count: u32,
    epoch: u64,
    nonce: [u8; 12],
    lineage_sha256: [u8; 32],
    ciphertext_len: u32,
    flags: u32,
) -> [u8; CRNVTX24_HEADER_BYTES] {
    let mut hdr = [0u8; CRNVTX24_HEADER_BYTES];
    hdr[0..8].copy_from_slice(&CRNVTX24_MAGIC);
    hdr[8..12].copy_from_slice(&CRNVTX24_VERSION.to_le_bytes());
    hdr[12..16].copy_from_slice(&container_count.to_le_bytes());
    hdr[16..24].copy_from_slice(&epoch.to_le_bytes());
    hdr[24..36].copy_from_slice(&nonce);
    hdr[36..68].copy_from_slice(&lineage_sha256);
    hdr[68..72].copy_from_slice(&ciphertext_len.to_le_bytes());
    hdr[72..76].copy_from_slice(&flags.to_le_bytes());
    let crc = crc32_ieee_fast(&hdr[0..76]);
    hdr[76..80].copy_from_slice(&crc.to_le_bytes());
    hdr
}

/// Zero-allocation verifier for the 80-byte `CRNVTX24` header, nonce, length bounds, and CRC32.
#[inline]
pub fn verify_crnvtx24_header_noalloc(envelope: &[u8]) -> Result<Crnvtx24Header, Crnvtx24Error> {
    if envelope.len() < CRNVTX24_HEADER_BYTES + 1 + CRNVTX24_TAG_BYTES {
        return Err(Crnvtx24Error::BufferTooShort);
    }
    if envelope[0..8] != CRNVTX24_MAGIC {
        return Err(Crnvtx24Error::BadMagic);
    }
    let version = u32::from_le_bytes(envelope[8..12].try_into().unwrap());
    if version != CRNVTX24_VERSION {
        return Err(Crnvtx24Error::UnsupportedVersion(version));
    }
    let expected_crc = u32::from_le_bytes(envelope[76..80].try_into().unwrap());
    let actual_crc = crc32_ieee_fast(&envelope[0..76]);
    if expected_crc != actual_crc {
        return Err(Crnvtx24Error::HeaderCrcMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }
    let container_count = u32::from_le_bytes(envelope[12..16].try_into().unwrap());
    if container_count == 0 || (container_count as usize) > VTX_MGR_MAX_CONTAINERS {
        return Err(Crnvtx24Error::InvalidHeader("container_count"));
    }
    let epoch = u64::from_le_bytes(envelope[16..24].try_into().unwrap());
    if epoch == 0 {
        return Err(Crnvtx24Error::InvalidHeader("epoch"));
    }
    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(&envelope[24..36]);
    if is_all_zero(&nonce) {
        return Err(Crnvtx24Error::InvalidNonce);
    }
    let mut lineage_sha256 = [0u8; 32];
    lineage_sha256.copy_from_slice(&envelope[36..68]);
    let ciphertext_len = u32::from_le_bytes(envelope[68..72].try_into().unwrap());
    if ciphertext_len == 0 || (ciphertext_len as usize) > CRNVTX24_MAX_PLAINTEXT {
        return Err(Crnvtx24Error::InvalidHeader("ciphertext_len"));
    }
    let expected_total = CRNVTX24_HEADER_BYTES + (ciphertext_len as usize) + CRNVTX24_TAG_BYTES;
    if envelope.len() != expected_total {
        return Err(Crnvtx24Error::LengthMismatch);
    }
    let flags = u32::from_le_bytes(envelope[72..76].try_into().unwrap());
    Ok(Crnvtx24Header {
        version,
        container_count,
        epoch,
        nonce,
        lineage_sha256,
        ciphertext_len,
        flags,
        header_crc32: expected_crc,
    })
}

/// Seals `plaintext` with AES-256-GCM using the 80-byte `CRNVTX24` header as AAD.
pub fn seal_crnvtx24(
    key: &[u8; 32],
    container_count: u32,
    epoch: u64,
    nonce: [u8; 12],
    lineage_sha256: [u8; 32],
    flags: u32,
    plaintext: &[u8],
) -> Result<Vec<u8>, Crnvtx24Error> {
    if is_all_zero(key) {
        return Err(Crnvtx24Error::InvalidKey);
    }
    if is_all_zero(&nonce) {
        return Err(Crnvtx24Error::InvalidNonce);
    }
    if container_count == 0 || (container_count as usize) > VTX_MGR_MAX_CONTAINERS || epoch == 0 {
        return Err(Crnvtx24Error::InvalidHeader("params"));
    }
    if plaintext.is_empty() || plaintext.len() > CRNVTX24_MAX_PLAINTEXT {
        return Err(Crnvtx24Error::PlaintextInvalid);
    }
    let hdr = encode_crnvtx24_header(
        container_count,
        epoch,
        nonce,
        lineage_sha256,
        plaintext.len() as u32,
        flags,
    );
    let mut out = Vec::with_capacity(CRNVTX24_HEADER_BYTES + plaintext.len() + CRNVTX24_TAG_BYTES);
    out.extend_from_slice(&hdr);
    out.extend_from_slice(plaintext);
    let cipher = Aes256Gcm::new(key.into());
    let tag = cipher
        .encrypt_in_place_detached(
            Nonce::from_slice(&nonce),
            &hdr,
            &mut out[CRNVTX24_HEADER_BYTES..],
        )
        .map_err(|_| Crnvtx24Error::AuthenticationFailed)?;
    out.extend_from_slice(&tag);
    Ok(out)
}

/// Zero-allocation AEAD authentication and in-place decryption of a `CRNVTX24` envelope into
/// caller-provided `out_buf`, wiping `out_buf` on failure.
pub fn open_crnvtx24_into(
    key: &[u8; 32],
    envelope: &[u8],
    out_buf: &mut [u8],
) -> Result<(Crnvtx24Header, usize), Crnvtx24Error> {
    if is_all_zero(key) {
        return Err(Crnvtx24Error::InvalidKey);
    }
    let hdr = verify_crnvtx24_header_noalloc(envelope)?;
    let clen = hdr.ciphertext_len as usize;
    if out_buf.len() < clen {
        return Err(Crnvtx24Error::OutputBufferTooSmall);
    }
    let aad = &envelope[0..CRNVTX24_HEADER_BYTES];
    let ct = &envelope[CRNVTX24_HEADER_BYTES..CRNVTX24_HEADER_BYTES + clen];
    let tag = &envelope[CRNVTX24_HEADER_BYTES + clen..];
    out_buf[..clen].copy_from_slice(ct);
    let cipher = Aes256Gcm::new(key.into());
    if cipher
        .decrypt_in_place_detached(
            Nonce::from_slice(&hdr.nonce),
            aad,
            &mut out_buf[..clen],
            Tag::from_slice(tag),
        )
        .is_err()
    {
        wipe(&mut out_buf[..clen]);
        return Err(Crnvtx24Error::AuthenticationFailed);
    }
    Ok((hdr, clen))
}

/// Authenticates and decrypts a `CRNVTX24` envelope into a freshly allocated `Vec<u8>`.
pub fn open_crnvtx24(
    key: &[u8; 32],
    envelope: &[u8],
) -> Result<(Crnvtx24Header, Vec<u8>), Crnvtx24Error> {
    let hdr = verify_crnvtx24_header_noalloc(envelope)?;
    let mut plain = vec![0u8; hdr.ciphertext_len as usize];
    let (h, n) = open_crnvtx24_into(key, envelope, &mut plain)?;
    plain.truncate(n);
    Ok((h, plain))
}

/// Computes the deterministic SHA-256 lineage root binding `CRNVTXL2`, `CRNVTXW2`, and `CRNVTXH2`.
pub fn compute_dual_os_lineage_sha256(
    linux_sha256: &[u8; 32],
    ovmf_sha256: &[u8; 32],
    host_services_crc32: u32,
    epoch: u64,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(CRNVTX24_MAGIC);
    hasher.update(linux_sha256);
    hasher.update(ovmf_sha256);
    hasher.update(host_services_crc32.to_le_bytes());
    hasher.update(epoch.to_le_bytes());
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

// ============================================================================
// Part 3: Unified 4-Container Production Manager & S3 Quiesce/Resume
// ============================================================================

/// Managed container guest OS flavor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ContainerOsKind {
    #[default]
    Linux,
    OvmfWindows,
}

/// Managed container runtime lifecycle state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ContainerLifecycleState {
    #[default]
    Stopped,
    Running,
    Quiesced,
}

/// Per-container memory and vCPU quota contract.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContainerQuota {
    pub mem_bytes: u64,
    pub vcpus: u8,
}

/// Inline descriptor of one managed VMX container inside [`VtxContainerManager`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ManagedContainerSlot {
    pub active: bool,
    pub container_id: u32,
    pub os_kind: ContainerOsKind,
    pub state: ContainerLifecycleState,
    pub quota: ContainerQuota,
    pub vtd_domain_id: u16,
    pub host_apic: u32,
    pub vpid: u16,
    pub eptp: u64,
    pub lineage_sha256: [u8; 32],
    pub s3_resume_count: u32,
}

/// Fail-closed error returned by [`VtxContainerManager`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxManagerError {
    InvalidParams,
    DuplicateContainer,
    CapacityFull,
    MemoryQuotaExceeded,
    CoreQuotaExceeded,
    ContainerNotFound,
    LivePciDmaBlocksS3,
    NotQuiesced,
    CryptoError(Crnvtx24Error),
    CorruptStatePayload,
}

/// Unified zero-steady-state-allocation multi-container production manager combining quota
/// accounting, Intel VT-d PCI passthrough mediation, fail-closed S3 quiesce, and AEAD-sealed
/// `CRNVTX24` cold-resume with anti-rollback epoch enforcement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxContainerManager {
    pub mem_quota_bytes: u64,
    pub core_quota: u16,
    pub mem_used_bytes: u64,
    pub cores_used: u16,
    pub seal_epoch: u64,
    pub last_resumed_epoch: u64,
    pub s3_quiesce_cycles: u32,
    pub s3_refused_live_dma_count: u32,
    pub quota_overruns_rejected: u32,
    pub vtd: VtxVtdEngine,
    containers: [ManagedContainerSlot; VTX_MGR_MAX_CONTAINERS],
}

impl VtxContainerManager {
    /// Creates a new manager enforcing `mem_quota_bytes`, `core_quota`, and owning a VT-d engine.
    pub fn new(mem_quota_bytes: u64, core_quota: u16, vtd_ctx_table_hpa: u64) -> Option<Self> {
        if mem_quota_bytes < PAGE_2M || core_quota == 0 {
            return None;
        }
        let vtd = VtxVtdEngine::new(vtd_ctx_table_hpa)?;
        Some(Self {
            mem_quota_bytes,
            core_quota,
            mem_used_bytes: 0,
            cores_used: 0,
            seal_epoch: 0,
            last_resumed_epoch: 0,
            s3_quiesce_cycles: 0,
            s3_refused_live_dma_count: 0,
            quota_overruns_rejected: 0,
            vtd,
            containers: [ManagedContainerSlot::default(); VTX_MGR_MAX_CONTAINERS],
        })
    }

    /// Returns the number of active managed containers.
    #[inline]
    pub fn active_container_count(&self) -> usize {
        self.containers.iter().filter(|c| c.active).count()
    }

    /// Returns a snapshot copy of container `container_id` if active.
    pub fn container(&self, container_id: u32) -> Option<ManagedContainerSlot> {
        self.containers
            .iter()
            .copied()
            .find(|c| c.active && c.container_id == container_id)
    }

    /// Registers and starts a container after enforcing memory and vCPU quota caps (0 allocs).
    pub fn register_and_start(
        &mut self,
        container_id: u32,
        os_kind: ContainerOsKind,
        quota: ContainerQuota,
        lineage_sha256: [u8; 32],
    ) -> Result<(), VtxManagerError> {
        if container_id == 0 || quota.mem_bytes == 0 || quota.vcpus == 0 {
            return Err(VtxManagerError::InvalidParams);
        }
        if self
            .containers
            .iter()
            .any(|c| c.active && c.container_id == container_id)
        {
            return Err(VtxManagerError::DuplicateContainer);
        }
        let next_mem = self
            .mem_used_bytes
            .checked_add(quota.mem_bytes)
            .ok_or(VtxManagerError::MemoryQuotaExceeded)?;
        if next_mem > self.mem_quota_bytes {
            self.quota_overruns_rejected = self.quota_overruns_rejected.saturating_add(1);
            return Err(VtxManagerError::MemoryQuotaExceeded);
        }
        let next_cores = self
            .cores_used
            .checked_add(u16::from(quota.vcpus))
            .ok_or(VtxManagerError::CoreQuotaExceeded)?;
        if next_cores > self.core_quota {
            self.quota_overruns_rejected = self.quota_overruns_rejected.saturating_add(1);
            return Err(VtxManagerError::CoreQuotaExceeded);
        }
        let Some(slot) = self.containers.iter_mut().find(|c| !c.active) else {
            return Err(VtxManagerError::CapacityFull);
        };
        *slot = ManagedContainerSlot {
            active: true,
            container_id,
            os_kind,
            state: ContainerLifecycleState::Running,
            quota,
            vtd_domain_id: 0,
            host_apic: 0,
            vpid: 0,
            eptp: 0,
            lineage_sha256,
            s3_resume_count: 0,
        };
        self.mem_used_bytes = next_mem;
        self.cores_used = next_cores;
        Ok(())
    }

    /// Records live VMX execution identifiers (`host_apic`, `vpid`, `eptp`) for `container_id`.
    pub fn record_vmx_binding(
        &mut self,
        container_id: u32,
        host_apic: u32,
        vpid: u16,
        eptp: u64,
    ) -> Result<(), VtxManagerError> {
        if vpid == 0 || eptp == 0 {
            return Err(VtxManagerError::InvalidParams);
        }
        let Some(slot) = self
            .containers
            .iter_mut()
            .find(|c| c.active && c.container_id == container_id)
        else {
            return Err(VtxManagerError::ContainerNotFound);
        };
        slot.host_apic = host_apic;
        slot.vpid = vpid;
        slot.eptp = eptp;
        Ok(())
    }

    /// Associates a created VT-d domain ID with `container_id`.
    pub fn bind_vtd_domain(
        &mut self,
        container_id: u32,
        domain_id: u16,
    ) -> Result<(), VtxManagerError> {
        let Some(slot) = self
            .containers
            .iter_mut()
            .find(|c| c.active && c.container_id == container_id)
        else {
            return Err(VtxManagerError::ContainerNotFound);
        };
        slot.vtd_domain_id = domain_id;
        Ok(())
    }

    /// Stops and removes `container_id`, refunding 100% of its memory and vCPU quota.
    pub fn stop_and_reclaim(
        &mut self,
        container_id: u32,
    ) -> Result<ContainerQuota, VtxManagerError> {
        let Some(slot) = self
            .containers
            .iter_mut()
            .find(|c| c.active && c.container_id == container_id)
        else {
            return Err(VtxManagerError::ContainerNotFound);
        };
        let q = slot.quota;
        *slot = ManagedContainerSlot::default();
        self.mem_used_bytes = self.mem_used_bytes.saturating_sub(q.mem_bytes);
        self.cores_used = self.cores_used.saturating_sub(u16::from(q.vcpus));
        Ok(q)
    }

    /// Attempts ACPI S3 quiesce across all managed containers.
    /// **FAIL-CLOSED**: refuses with [`VtxManagerError::LivePciDmaBlocksS3`] whenever ANY VT-d
    /// PCIe passthrough device or active DMA domain remains attached!
    pub fn begin_s3_quiesce(&mut self) -> Result<u32, VtxManagerError> {
        if self.vtd.active_device_count() > 0 || self.vtd.active_domain_count() > 0 {
            self.s3_refused_live_dma_count = self.s3_refused_live_dma_count.saturating_add(1);
            return Err(VtxManagerError::LivePciDmaBlocksS3);
        }
        let mut quiesced = 0u32;
        for c in &mut self.containers {
            if c.active && c.state == ContainerLifecycleState::Running {
                c.state = ContainerLifecycleState::Quiesced;
                quiesced += 1;
            }
        }
        if quiesced == 0 {
            return Err(VtxManagerError::NotQuiesced);
        }
        self.s3_quiesce_cycles = self.s3_quiesce_cycles.saturating_add(1);
        Ok(quiesced)
    }

    /// Computes a deterministic SHA-256 over all active managed containers' lineages and quotas.
    pub fn compute_fleet_lineage_sha256(&self, epoch: u64) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(CRNVTX24_MAGIC);
        h.update(self.mem_quota_bytes.to_le_bytes());
        h.update(self.core_quota.to_le_bytes());
        h.update(epoch.to_le_bytes());
        for c in &self.containers {
            if c.active {
                h.update(c.container_id.to_le_bytes());
                h.update([u8::from(c.os_kind == ContainerOsKind::OvmfWindows)]);
                h.update(c.quota.mem_bytes.to_le_bytes());
                h.update([c.quota.vcpus]);
                h.update(c.lineage_sha256);
            }
        }
        let digest = h.finalize();
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest);
        out
    }

    /// Seals the quiesced multi-container state into an AES-256-GCM authenticated `CRNVTX24`
    /// envelope (fails closed if any VT-d DMA is still active or containers are not quiesced!).
    pub fn seal_s3_state(
        &mut self,
        key: &[u8; 32],
        nonce: [u8; 12],
    ) -> Result<Vec<u8>, VtxManagerError> {
        if self.vtd.active_device_count() > 0 || self.vtd.active_domain_count() > 0 {
            self.s3_refused_live_dma_count = self.s3_refused_live_dma_count.saturating_add(1);
            return Err(VtxManagerError::LivePciDmaBlocksS3);
        }
        let count = self
            .containers
            .iter()
            .filter(|c| c.active && c.state == ContainerLifecycleState::Quiesced)
            .count() as u32;
        if count == 0 || count as usize != self.active_container_count() {
            return Err(VtxManagerError::NotQuiesced);
        }
        self.seal_epoch = self.seal_epoch.saturating_add(1).max(1);
        let epoch = self.seal_epoch;
        let lineage = self.compute_fleet_lineage_sha256(epoch);

        let mut w = BinWriter::with_capacity(512);
        w.put_u64(self.mem_quota_bytes);
        w.put_u16(self.core_quota);
        w.put_u32(self.s3_quiesce_cycles);
        w.put_u32(count);
        for c in &self.containers {
            if c.active {
                w.put_u32(c.container_id);
                w.put_u8(u8::from(c.os_kind == ContainerOsKind::OvmfWindows));
                w.put_u64(c.quota.mem_bytes);
                w.put_u8(c.quota.vcpus);
                w.put_u32(c.s3_resume_count);
                w.put_raw(&c.lineage_sha256);
            }
        }
        let plaintext = w.into_vec();
        seal_crnvtx24(
            key,
            count,
            epoch,
            nonce,
            lineage,
            CRNVTX24_FLAG_S3_QUIESCED | CRNVTX24_FLAG_VTD_CLEAN,
            &plaintext,
        )
        .map_err(VtxManagerError::CryptoError)
    }

    /// Cold-resumes the managed container fleet from an AEAD-sealed `CRNVTX24` envelope, enforcing
    /// authentication, `S3_QUIESCED | VTD_CLEAN` flags, monotonic anti-rollback epoch, and lineage
    /// SHA-256 verification.
    pub fn resume_from_crnvtx24(
        &mut self,
        key: &[u8; 32],
        envelope: &[u8],
    ) -> Result<u32, VtxManagerError> {
        let mut plain_buf = [0u8; 2048];
        let (hdr, plen) = open_crnvtx24_into(key, envelope, &mut plain_buf)
            .map_err(VtxManagerError::CryptoError)?;
        let req_flags = CRNVTX24_FLAG_S3_QUIESCED | CRNVTX24_FLAG_VTD_CLEAN;
        if (hdr.flags & req_flags) != req_flags {
            return Err(VtxManagerError::NotQuiesced);
        }
        if hdr.epoch <= self.last_resumed_epoch {
            return Err(VtxManagerError::CryptoError(Crnvtx24Error::RollbackEpoch {
                seen: hdr.epoch,
                min_required: self.last_resumed_epoch + 1,
            }));
        }

        let mut r = BinReader::new(&plain_buf[..plen]);
        let mem_q = r
            .take_u64()
            .map_err(|_| VtxManagerError::CorruptStatePayload)?;
        let core_q = r
            .take_u16()
            .map_err(|_| VtxManagerError::CorruptStatePayload)?;
        let q_cycles = r
            .take_u32()
            .map_err(|_| VtxManagerError::CorruptStatePayload)?;
        let count = r
            .take_u32()
            .map_err(|_| VtxManagerError::CorruptStatePayload)?;
        if count != hdr.container_count || (count as usize) > VTX_MGR_MAX_CONTAINERS {
            return Err(VtxManagerError::CorruptStatePayload);
        }

        let mut restored = [ManagedContainerSlot::default(); VTX_MGR_MAX_CONTAINERS];
        let mut total_mem = 0u64;
        let mut total_cores = 0u16;
        for slot in restored.iter_mut().take(count as usize) {
            let cid = r
                .take_u32()
                .map_err(|_| VtxManagerError::CorruptStatePayload)?;
            let os_b = r
                .take_u8()
                .map_err(|_| VtxManagerError::CorruptStatePayload)?;
            let mem_b = r
                .take_u64()
                .map_err(|_| VtxManagerError::CorruptStatePayload)?;
            let vcpus = r
                .take_u8()
                .map_err(|_| VtxManagerError::CorruptStatePayload)?;
            let res_cnt = r
                .take_u32()
                .map_err(|_| VtxManagerError::CorruptStatePayload)?;
            let lin_raw = r
                .take_slice(32)
                .map_err(|_| VtxManagerError::CorruptStatePayload)?;
            if cid == 0 || os_b > 1 || mem_b == 0 || vcpus == 0 {
                return Err(VtxManagerError::CorruptStatePayload);
            }
            let mut lin = [0u8; 32];
            lin.copy_from_slice(lin_raw);
            total_mem = total_mem
                .checked_add(mem_b)
                .ok_or(VtxManagerError::MemoryQuotaExceeded)?;
            total_cores = total_cores
                .checked_add(u16::from(vcpus))
                .ok_or(VtxManagerError::CoreQuotaExceeded)?;
            *slot = ManagedContainerSlot {
                active: true,
                container_id: cid,
                os_kind: if os_b == 1 {
                    ContainerOsKind::OvmfWindows
                } else {
                    ContainerOsKind::Linux
                },
                state: ContainerLifecycleState::Running,
                quota: ContainerQuota {
                    mem_bytes: mem_b,
                    vcpus,
                },
                vtd_domain_id: 0,
                host_apic: 0,
                vpid: 0,
                eptp: 0,
                lineage_sha256: lin,
                s3_resume_count: res_cnt.saturating_add(1),
            };
        }
        if r.remaining() != 0 || total_mem > mem_q || total_cores > core_q {
            return Err(VtxManagerError::CorruptStatePayload);
        }

        // Verify lineage SHA-256 matches the authenticated header!
        let mut h = Sha256::new();
        h.update(CRNVTX24_MAGIC);
        h.update(mem_q.to_le_bytes());
        h.update(core_q.to_le_bytes());
        h.update(hdr.epoch.to_le_bytes());
        for c in restored.iter().take(count as usize) {
            h.update(c.container_id.to_le_bytes());
            h.update([u8::from(c.os_kind == ContainerOsKind::OvmfWindows)]);
            h.update(c.quota.mem_bytes.to_le_bytes());
            h.update([c.quota.vcpus]);
            h.update(c.lineage_sha256);
        }
        let digest = h.finalize();
        if digest.as_slice() != hdr.lineage_sha256 {
            return Err(VtxManagerError::CorruptStatePayload);
        }

        self.mem_quota_bytes = mem_q;
        self.core_quota = core_q;
        self.mem_used_bytes = total_mem;
        self.cores_used = total_cores;
        self.s3_quiesce_cycles = q_cycles;
        self.seal_epoch = self.seal_epoch.max(hdr.epoch);
        self.last_resumed_epoch = hdr.epoch;
        self.containers = restored;
        Ok(count)
    }
}

// ============================================================================
// Part 4: Fail-Closed Phase 24 Production Lifecycle Verdict Summary
// ============================================================================

/// Complete fail-closed verdict summary for Intel VT-x Phase 24
/// (`POST /vm/vtx_vtd_pci_lifecycle_probe`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVtdPciLifecycleSummary {
    pub real_linux_present: bool,
    pub ovmf_present: bool,
    pub arena_bytes_mid: u64,
    pub quota_overrun_rejected: bool,
    pub vtd_attach_ok: bool,
    pub vtd_dma_ok: bool,
    pub vtd_irte_msi_ok: bool,
    pub vtd_rogue_dma_rejected: u32,
    pub vtd_forged_irte_rejected: u32,
    pub all_4_simultaneous: bool,
    pub host_apics: [u32; 4],
    pub vpids: [u16; 4],
    pub eptps: [u64; 4],
    pub linux1_ok: bool,
    pub linux2_ok: bool,
    pub ovmf1_ok: bool,
    pub ovmf2_ok: bool,
    pub ovmf1_pid: u32,
    pub ovmf2_pid: u32,
    pub s3_refused_with_live_dma: bool,
    pub flr_detach_ok: bool,
    pub post_flr_dma_rejected: bool,
    pub crnvtx24_bytes: usize,
    pub crnvtx24_header_noalloc_ok: bool,
    pub crnvtx24_tamper_rejected: bool,
    pub crnvtx24_rollback_rejected: bool,
    pub arena_bytes_s3_cold: u64,
    pub s3_resumed_containers: u32,
    pub post_s3_linux_ok: bool,
    pub post_s3_ovmf_ok: bool,
    pub vtd_active_domains_after: u32,
    pub vtd_active_devices_after: u32,
    pub arena_bytes_after: u64,
}

impl VtxVtdPciLifecycleSummary {
    /// Returns `true` ONLY when every VT-d SLPT/IRTE/FLR, 4-container simultaneous Dual-OS,
    /// quota enforcement, fail-closed S3 quiesce, AEAD `CRNVTX24` seal/tamper/rollback/resume,
    /// and zero-leak invariant passes.
    pub fn passed(&self) -> bool {
        let mut distinct_apics = true;
        let mut distinct_vpids = true;
        let mut distinct_eptps = true;
        for i in 0..4 {
            if self.vpids[i] == 0 || self.eptps[i] == 0 {
                distinct_vpids = false;
                distinct_eptps = false;
            }
            for j in (i + 1)..4 {
                if self.host_apics[i] == self.host_apics[j] {
                    distinct_apics = false;
                }
                if self.vpids[i] == self.vpids[j] {
                    distinct_vpids = false;
                }
                if self.eptps[i] == self.eptps[j] {
                    distinct_eptps = false;
                }
            }
        }
        self.arena_bytes_mid == 0
            && self.quota_overrun_rejected
            && self.vtd_attach_ok
            && self.vtd_dma_ok
            && self.vtd_irte_msi_ok
            && self.vtd_rogue_dma_rejected >= 2
            && self.vtd_forged_irte_rejected >= 2
            && self.all_4_simultaneous
            && distinct_apics
            && distinct_vpids
            && distinct_eptps
            && self.linux1_ok
            && self.linux2_ok
            && self.ovmf1_ok
            && self.ovmf2_ok
            && self.ovmf1_pid == 4001
            && self.ovmf2_pid == 4002
            && self.s3_refused_with_live_dma
            && self.flr_detach_ok
            && self.post_flr_dma_rejected
            && self.crnvtx24_bytes > CRNVTX24_HEADER_BYTES + CRNVTX24_TAG_BYTES
            && self.crnvtx24_header_noalloc_ok
            && self.crnvtx24_tamper_rejected
            && self.crnvtx24_rollback_rejected
            && self.arena_bytes_s3_cold == 0
            && self.s3_resumed_containers == 4
            && self.post_s3_linux_ok
            && self.post_s3_ovmf_ok
            && self.vtd_active_domains_after == 0
            && self.vtd_active_devices_after == 0
            && self.arena_bytes_after == 0
    }
}
