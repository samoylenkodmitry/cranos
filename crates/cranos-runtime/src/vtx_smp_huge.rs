//! Pure-safe Intel VT-x Phase 14 runtime:
//! - 2 MiB EPT hugepage planner & lazy 2 MiB -> 4 KiB CoW split state machine
//!   (`VtxLazyCowEptModel`, `VtxEptHugepageStats`, `encode_ept_2m_hugepage`).
//! - Complete zero-allocation Virtual Local APIC (`VtxVirtualLapic`) and simultaneous multi-vCPU
//!   SMP guest coordinator (`VtxSmpGuest`, `INIT -> SIPI -> SIPI`, Fixed IPI, NMI, `CRNVTXH1`).
//! - Verified 2-vCPU shared-EPT simultaneous SMP probe guest image (`populate_vtx_smp_huge_ram`)
//!   exercising real-mode SIPI bring-up, duplicate-SIPI ignore, concurrent cross-core `lock xadd`,
//!   and 4-round bidirectional Fixed IPI ping-pong (`0x60 <-> 0x61`).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::npt_plan::{PAGE_2M, PAGE_4K};
use crate::vtx_ept::{
    DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, EPT_ADDR_MASK_2M, EPT_ADDR_MASK_4K, EPT_PRESENT_MASK,
    EPT_PS_2M_BIT, EptMemoryType, EptPermissions, VmcsGuestState, VmcsValidationError,
    VmxCapabilities, ept_entry_make_read_only, split_ept_2m_leaf_into_4k,
};
use crate::vtx_mmio::crc32_ieee;

// ============================================================================
// 2 MiB EPT Hugepage Planner & Lazy 2 MiB -> 4 KiB CoW Split Model
// ============================================================================

/// EPT leaf bit 6: Ignore PAT memory type (`IPAT`).
pub const EPT_IPAT_BIT: u64 = 1 << 6;
/// EPT leaf write permission bit (`W = bit 1`).
pub const EPT_WRITE_BIT: u64 = 1 << 1;
/// Number of 4 KiB pages covered by one 2 MiB EPT hugepage (`512`).
pub const EPT_4K_PER_2M: usize = 512;
// Maximum physical address width architectural bound (2^52).
const MAX_PHYS_ADDR: u64 = 1u64 << 52;

/// Errors returned by 2 MiB EPT hugepage planning, CoW splitting, or SMP guest operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxSmpHugeError {
    MisalignedAddress(u64),
    AddressOutOfRange(u64),
    InvalidRamSize(u64),
    InvalidPermissions,
    UnmappedGpa(u64),
    InvalidVcpuCount(usize),
    InvalidApicId(u8),
    BufferTooShort,
    SnapshotTooShort,
    SnapshotBadMagic,
    SnapshotUnsupportedVersion(u32),
    SnapshotCrcMismatch { expected: u32, actual: u32 },
    SnapshotInvalidPayload,
}

/// Encodes a single 2 MiB EPT PDE hugepage leaf (`PS=1`, `MT`, optional `IPAT`, `R|W|X`).
pub fn encode_ept_2m_hugepage(
    hpa: u64,
    perms: EptPermissions,
    mem_type: EptMemoryType,
    ignore_pat: bool,
) -> Result<u64, VtxSmpHugeError> {
    if !hpa.is_multiple_of(PAGE_2M) {
        return Err(VtxSmpHugeError::MisalignedAddress(hpa));
    }
    if hpa >= MAX_PHYS_ADDR {
        return Err(VtxSmpHugeError::AddressOutOfRange(hpa));
    }
    let perm_bits = perms.bits();
    if perm_bits == 0 {
        return Err(VtxSmpHugeError::InvalidPermissions);
    }
    let mut entry = (hpa & EPT_ADDR_MASK_2M) | perm_bits | ((mem_type as u64) << 3) | EPT_PS_2M_BIT;
    if ignore_pat {
        entry |= EPT_IPAT_BIT;
    }
    Ok(entry)
}

/// Encodes a single 4 KiB EPT PTE leaf (`MT`, optional `IPAT`, `R|W|X`).
pub fn encode_ept_4k_leaf(
    hpa: u64,
    perms: EptPermissions,
    mem_type: EptMemoryType,
    ignore_pat: bool,
) -> Result<u64, VtxSmpHugeError> {
    if !hpa.is_multiple_of(PAGE_4K) {
        return Err(VtxSmpHugeError::MisalignedAddress(hpa));
    }
    if hpa >= MAX_PHYS_ADDR {
        return Err(VtxSmpHugeError::AddressOutOfRange(hpa));
    }
    let perm_bits = perms.bits();
    if perm_bits == 0 {
        return Err(VtxSmpHugeError::InvalidPermissions);
    }
    let mut entry = (hpa & EPT_ADDR_MASK_4K) | perm_bits | ((mem_type as u64) << 3);
    if ignore_pat {
        entry |= EPT_IPAT_BIT;
    }
    Ok(entry)
}

/// Page-table and hugepage utilization telemetry for an EPT address space.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxEptHugepageStats {
    pub ram_bytes: u64,
    pub huge_2m_leaves: usize,
    pub leaf_4k_entries: usize,
    pub table_pages_4k: usize,
    pub split_pt_pages: usize,
    pub cow_4k_pages: usize,
    pub lazy_splits_2m_to_4k: usize,
}

impl VtxEptHugepageStats {
    /// Total number of 4 KiB leaves required if the same RAM were mapped strictly at 4 KiB.
    pub const fn equivalent_4k_leaves(&self) -> usize {
        (self.ram_bytes / PAGE_4K) as usize
    }

    /// Active leaf entry count (`huge_2m_leaves + leaf_4k_entries`).
    pub const fn total_active_leaves(&self) -> usize {
        self.huge_2m_leaves + self.leaf_4k_entries
    }

    /// Integer reduction ratio compared to a 4 KiB-only mapping (`512` when 100% 2 MiB hugepages).
    pub const fn leaf_reduction_factor(&self) -> usize {
        let active = self.total_active_leaves();
        match self.equivalent_4k_leaves().checked_div(active) {
            Some(v) => v,
            None => 0,
        }
    }
}

/// Result of resolving a single GPA in [`VtxLazyCowEptModel::lookup_gpa`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EptLookupResult {
    pub hpa: u64,
    pub is_2m_huge: bool,
    pub writable: bool,
    pub raw_entry: u64,
}

/// Outcome of handling a guest write fault in [`VtxLazyCowEptModel::handle_write_fault`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LazyCowFaultOutcome {
    pub split_2m_to_4k: bool,
    pub allocated_cow_4k: bool,
    pub needs_invept: bool,
    pub old_hpa: u64,
    pub new_hpa: u64,
}

#[derive(Clone, Debug)]
enum PdSlot {
    Huge2M(u64),
    Split4K(Box<[u64; EPT_4K_PER_2M]>),
}

/// Pure-safe model of a 2 MiB EPT hugepage hierarchy with lazy 2 MiB -> 4 KiB CoW splitting.
///
/// Mirrors the Ring-0 `EptTable` CoW semantics exactly so every split, untouched-hugepage
/// invariant, clone isolation property, and 4 KiB-vs-2 MiB setup benchmark is host-verified.
#[derive(Clone, Debug)]
pub struct VtxLazyCowEptModel {
    ram_bytes: u64,
    ignore_pat: bool,
    slots: Vec<PdSlot>,
    split_pt_pages: usize,
    cow_4k_pages: usize,
    lazy_splits_2m_to_4k: usize,
}

impl VtxLazyCowEptModel {
    /// Builds a 2 MiB hugepage RWX EPT mapping `[0, ram_bytes)` -> `[base_hpa, base_hpa+ram_bytes)`.
    pub fn new_base_2m(
        ram_bytes: u64,
        base_hpa: u64,
        ignore_pat: bool,
    ) -> Result<Self, VtxSmpHugeError> {
        Self::build_2m_inner(ram_bytes, base_hpa, EptPermissions::RWX, ignore_pat)
    }

    /// Builds a read-only (`R|X`) 2 MiB hugepage CoW clone mapping `[0, ram_bytes)` with zero
    /// upfront 4 KiB PT allocations; 2 MiB windows split lazily on first write fault.
    pub fn new_cow_clone_2m(
        ram_bytes: u64,
        base_hpa: u64,
        ignore_pat: bool,
    ) -> Result<Self, VtxSmpHugeError> {
        Self::build_2m_inner(ram_bytes, base_hpa, EptPermissions::RX, ignore_pat)
    }

    fn build_2m_inner(
        ram_bytes: u64,
        base_hpa: u64,
        perms: EptPermissions,
        ignore_pat: bool,
    ) -> Result<Self, VtxSmpHugeError> {
        if ram_bytes == 0 || !ram_bytes.is_multiple_of(PAGE_2M) {
            return Err(VtxSmpHugeError::InvalidRamSize(ram_bytes));
        }
        if !base_hpa.is_multiple_of(PAGE_2M) {
            return Err(VtxSmpHugeError::MisalignedAddress(base_hpa));
        }
        let Some(end_hpa) = base_hpa.checked_add(ram_bytes) else {
            return Err(VtxSmpHugeError::AddressOutOfRange(base_hpa));
        };
        if end_hpa > MAX_PHYS_ADDR {
            return Err(VtxSmpHugeError::AddressOutOfRange(end_hpa));
        }
        let count_2m = (ram_bytes / PAGE_2M) as usize;
        let mut slots = Vec::with_capacity(count_2m);
        for idx in 0..count_2m {
            let hpa = base_hpa + (idx as u64) * PAGE_2M;
            let entry = encode_ept_2m_hugepage(hpa, perms, EptMemoryType::WriteBack, ignore_pat)?;
            slots.push(PdSlot::Huge2M(entry));
        }
        Ok(Self {
            ram_bytes,
            ignore_pat,
            slots,
            split_pt_pages: 0,
            cow_4k_pages: 0,
            lazy_splits_2m_to_4k: 0,
        })
    }

    /// Builds a strictly 4 KiB-leaf EPT mapping `[0, ram_bytes)` for paired hugepage comparison.
    pub fn new_4k_only(
        ram_bytes: u64,
        base_hpa: u64,
        perms: EptPermissions,
        ignore_pat: bool,
    ) -> Result<Self, VtxSmpHugeError> {
        if ram_bytes == 0 || !ram_bytes.is_multiple_of(PAGE_2M) {
            return Err(VtxSmpHugeError::InvalidRamSize(ram_bytes));
        }
        if !base_hpa.is_multiple_of(PAGE_4K) {
            return Err(VtxSmpHugeError::MisalignedAddress(base_hpa));
        }
        let Some(end_hpa) = base_hpa.checked_add(ram_bytes) else {
            return Err(VtxSmpHugeError::AddressOutOfRange(base_hpa));
        };
        if end_hpa > MAX_PHYS_ADDR {
            return Err(VtxSmpHugeError::AddressOutOfRange(end_hpa));
        }
        let count_2m = (ram_bytes / PAGE_2M) as usize;
        let mut slots = Vec::with_capacity(count_2m);
        for pd_idx in 0..count_2m {
            let mut pt = [0u64; EPT_4K_PER_2M];
            let pd_base_hpa = base_hpa + (pd_idx as u64) * PAGE_2M;
            for (pt_idx, slot) in pt.iter_mut().enumerate() {
                let hpa = pd_base_hpa + (pt_idx as u64) * PAGE_4K;
                *slot = encode_ept_4k_leaf(hpa, perms, EptMemoryType::WriteBack, ignore_pat)?;
            }
            slots.push(PdSlot::Split4K(Box::new(pt)));
        }
        Ok(Self {
            ram_bytes,
            ignore_pat,
            slots,
            split_pt_pages: count_2m,
            cow_4k_pages: 0,
            lazy_splits_2m_to_4k: 0,
        })
    }

    /// Marks every leaf inside this mapping read-only (`W = 0`) without splitting 2 MiB hugepages.
    pub fn mark_all_read_only(&mut self) {
        for slot in &mut self.slots {
            match slot {
                PdSlot::Huge2M(entry) => {
                    if let Some(ro) = ept_entry_make_read_only(*entry) {
                        *entry = ro;
                    }
                }
                PdSlot::Split4K(pt) => {
                    for pte in pt.iter_mut() {
                        if let Some(ro) = ept_entry_make_read_only(*pte) {
                            *pte = ro;
                        }
                    }
                }
            }
        }
    }

    /// Resolves `gpa` without allocating.
    #[inline]
    pub fn lookup_gpa(&self, gpa: u64) -> Option<EptLookupResult> {
        if gpa >= self.ram_bytes {
            return None;
        }
        let pd_idx = (gpa / PAGE_2M) as usize;
        let slot = self.slots.get(pd_idx)?;
        match slot {
            PdSlot::Huge2M(entry) => {
                if (*entry & EPT_PRESENT_MASK) == 0 {
                    return None;
                }
                let base_hpa = *entry & EPT_ADDR_MASK_2M;
                let off = gpa & (PAGE_2M - 1);
                Some(EptLookupResult {
                    hpa: base_hpa + off,
                    is_2m_huge: true,
                    writable: (*entry & EPT_WRITE_BIT) != 0,
                    raw_entry: *entry,
                })
            }
            PdSlot::Split4K(pt) => {
                let pt_idx = ((gpa >> 12) & 0x1FF) as usize;
                let entry = pt[pt_idx];
                if (entry & EPT_PRESENT_MASK) == 0 {
                    return None;
                }
                let base_hpa = entry & EPT_ADDR_MASK_4K;
                let off = gpa & (PAGE_4K - 1);
                Some(EptLookupResult {
                    hpa: base_hpa + off,
                    is_2m_huge: false,
                    writable: (entry & EPT_WRITE_BIT) != 0,
                    raw_entry: entry,
                })
            }
        }
    }

    /// Resolves a write-protection EPT fault at `gpa` by lazily splitting a read-only 2 MiB leaf
    /// into one 512-entry 4 KiB PT (511 read-only aliases + 1 writable `private_hpa`), or updating
    /// an already-split 4 KiB slot in place with zero duplicate PT allocations.
    pub fn handle_write_fault(
        &mut self,
        gpa: u64,
        private_hpa: u64,
    ) -> Result<LazyCowFaultOutcome, VtxSmpHugeError> {
        if gpa >= self.ram_bytes {
            return Err(VtxSmpHugeError::UnmappedGpa(gpa));
        }
        if !private_hpa.is_multiple_of(PAGE_4K) {
            return Err(VtxSmpHugeError::MisalignedAddress(private_hpa));
        }
        if private_hpa >= MAX_PHYS_ADDR {
            return Err(VtxSmpHugeError::AddressOutOfRange(private_hpa));
        }
        let pd_idx = (gpa / PAGE_2M) as usize;
        let pt_idx = ((gpa >> 12) & 0x1FF) as usize;
        let writable_leaf = encode_ept_4k_leaf(
            private_hpa,
            EptPermissions::RWX,
            EptMemoryType::WriteBack,
            self.ignore_pat,
        )?;

        match &mut self.slots[pd_idx] {
            PdSlot::Huge2M(entry) => {
                let raw = *entry;
                if (raw & EPT_PRESENT_MASK) == 0 {
                    return Err(VtxSmpHugeError::UnmappedGpa(gpa));
                }
                let old_hpa = (raw & EPT_ADDR_MASK_2M) + ((pt_idx as u64) * PAGE_4K);
                if (raw & EPT_WRITE_BIT) != 0 {
                    return Ok(LazyCowFaultOutcome {
                        split_2m_to_4k: false,
                        allocated_cow_4k: false,
                        needs_invept: false,
                        old_hpa,
                        new_hpa: old_hpa,
                    });
                }
                let mut pt = Box::new(
                    split_ept_2m_leaf_into_4k(raw)
                        .map_err(|_| VtxSmpHugeError::UnmappedGpa(gpa))?,
                );
                pt[pt_idx] = writable_leaf;
                self.slots[pd_idx] = PdSlot::Split4K(pt);
                self.split_pt_pages += 1;
                self.lazy_splits_2m_to_4k += 1;
                self.cow_4k_pages += 1;
                Ok(LazyCowFaultOutcome {
                    split_2m_to_4k: true,
                    allocated_cow_4k: true,
                    needs_invept: true,
                    old_hpa,
                    new_hpa: private_hpa,
                })
            }
            PdSlot::Split4K(pt) => {
                let raw = pt[pt_idx];
                if (raw & EPT_PRESENT_MASK) == 0 {
                    return Err(VtxSmpHugeError::UnmappedGpa(gpa));
                }
                let old_hpa = raw & EPT_ADDR_MASK_4K;
                if (raw & EPT_WRITE_BIT) != 0 {
                    return Ok(LazyCowFaultOutcome {
                        split_2m_to_4k: false,
                        allocated_cow_4k: false,
                        needs_invept: false,
                        old_hpa,
                        new_hpa: old_hpa,
                    });
                }
                pt[pt_idx] = writable_leaf;
                self.cow_4k_pages += 1;
                Ok(LazyCowFaultOutcome {
                    split_2m_to_4k: false,
                    allocated_cow_4k: true,
                    needs_invept: true,
                    old_hpa,
                    new_hpa: private_hpa,
                })
            }
        }
    }

    /// Computes live hugepage, split-PT, and CoW 4 KiB page statistics.
    pub fn stats(&self) -> VtxEptHugepageStats {
        let mut huge_2m_leaves = 0usize;
        let mut leaf_4k_entries = 0usize;
        for slot in &self.slots {
            match slot {
                PdSlot::Huge2M(_) => huge_2m_leaves += 1,
                PdSlot::Split4K(_) => leaf_4k_entries += EPT_4K_PER_2M,
            }
        }
        // 1 PML4 + 1 PDPT + ceil(count_2m / 512) PDs + split_pt_pages.
        let pd_pages = self.slots.len().div_ceil(512).max(1);
        let table_pages_4k = 2 + pd_pages + self.split_pt_pages;
        VtxEptHugepageStats {
            ram_bytes: self.ram_bytes,
            huge_2m_leaves,
            leaf_4k_entries,
            table_pages_4k,
            split_pt_pages: self.split_pt_pages,
            cow_4k_pages: self.cow_4k_pages,
            lazy_splits_2m_to_4k: self.lazy_splits_2m_to_4k,
        }
    }
}

// ============================================================================
// Pure-Safe Virtual Local APIC (`VtxVirtualLapic`) & SMP Guest Coordinator
// ============================================================================

/// Architectural xAPIC MMIO base GPA (`0xFEE0_0000`).
pub const VTX_LAPIC_MMIO_BASE: u64 = 0xFEE0_0000;
/// Size of the xAPIC MMIO register window (`4 KiB`).
pub const VTX_LAPIC_MMIO_SIZE: u64 = PAGE_4K;

/// xAPIC register offset: Local APIC ID (`0x020`).
pub const LAPIC_REG_ID: u64 = 0x020;
/// xAPIC register offset: Local APIC Version (`0x030`).
pub const LAPIC_REG_VERSION: u64 = 0x030;
/// xAPIC register offset: Task Priority Register (`0x080`).
pub const LAPIC_REG_TPR: u64 = 0x080;
/// xAPIC register offset: End of Interrupt (`0x0B0`).
pub const LAPIC_REG_EOI: u64 = 0x0B0;
/// xAPIC register offset: Spurious Interrupt Vector Register (`0x0F0`).
pub const LAPIC_REG_SVR: u64 = 0x0F0;
/// xAPIC register base: In-Service Register (`0x100..=0x170`).
pub const LAPIC_REG_ISR_BASE: u64 = 0x100;
/// xAPIC register base: Interrupt Request Register (`0x200..=0x270`).
pub const LAPIC_REG_IRR_BASE: u64 = 0x200;
/// xAPIC register offset: Interrupt Command Register Low (`0x300`).
pub const LAPIC_REG_ICR_LOW: u64 = 0x300;
/// xAPIC register offset: Interrupt Command Register High (`0x310`).
pub const LAPIC_REG_ICR_HIGH: u64 = 0x310;
/// xAPIC register offset: LVT Timer Register (`0x320`).
pub const LAPIC_REG_LVT_TIMER: u64 = 0x320;
/// xAPIC register offset: Timer Initial Count (`0x380`).
pub const LAPIC_REG_TIMER_INITIAL: u64 = 0x380;
/// xAPIC register offset: Timer Current Count (`0x390`).
pub const LAPIC_REG_TIMER_CURRENT: u64 = 0x390;
/// xAPIC register offset: Timer Divide Configuration (`0x3E0`).
pub const LAPIC_REG_TIMER_DIVIDE: u64 = 0x3E0;

/// Maximum vCPUs supported by [`VtxSmpGuest`].
pub const MAX_VTX_SMP_VCPUS: usize = 8;
/// Snapshot header magic for [`VtxSmpGuest`] (`CRNVTXH1`).
pub const VTX_SMP_HUGE_SNAPSHOT_MAGIC: [u8; 8] = *b"CRNVTXH1";
/// Snapshot format version for [`VtxSmpGuest`].
pub const VTX_SMP_HUGE_SNAPSHOT_VERSION: u32 = 1;

/// ICR destination mode decoded from `ICR_LOW[19:18]` and `ICR_HIGH[31:24]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LapicIcrDest {
    Physical(u8),
    SelfOnly,
    AllIncludingSelf,
    AllExcludingSelf,
}

/// ICR delivery mode decoded from `ICR_LOW[10:8]` and `ICR_LOW[7:0]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LapicIcrDelivery {
    Fixed(u8),
    Nmi,
    Init,
    Startup(u8),
}

/// Event emitted when a guest writes `LAPIC_REG_ICR_LOW`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LapicIcrEvent {
    pub dest: LapicIcrDest,
    pub delivery: LapicIcrDelivery,
}

/// Pure-safe, zero-allocation Virtual Local APIC (`0xFEE0_0000`, 4 KiB MMIO window).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtualLapic {
    apic_id: u8,
    tpr: u32,
    svr: u32,
    icr_low: u32,
    icr_high: u32,
    lvt_timer: u32,
    timer_initial: u32,
    timer_current: u32,
    timer_divide: u32,
    timer_frac: u64,
    isr: [u32; 8],
    irr: [u32; 8],
    eoi_count: u64,
}

impl VtxVirtualLapic {
    /// Creates a power-on reset Virtual Local APIC for `apic_id`.
    pub const fn new(apic_id: u8) -> Self {
        Self {
            apic_id,
            tpr: 0,
            svr: 0x0000_00FF, // software-disabled on reset until bit 8 is set
            icr_low: 0,
            icr_high: 0,
            lvt_timer: 1 << 16, // masked on reset
            timer_initial: 0,
            timer_current: 0,
            timer_divide: 0,
            timer_frac: 0,
            isr: [0; 8],
            irr: [0; 8],
            eoi_count: 0,
        }
    }

    /// Returns this LAPIC's architectural 8-bit ID.
    pub const fn apic_id(&self) -> u8 {
        self.apic_id
    }

    /// Returns `true` when `SVR[8]` (APIC software enable) is set.
    pub const fn software_enabled(&self) -> bool {
        (self.svr & 0x100) != 0
    }

    /// Returns total EOI writes acknowledged on this LAPIC.
    pub const fn eoi_count(&self) -> u64 {
        self.eoi_count
    }

    /// Returns the raw 8-word IRR bitmap.
    pub const fn irr(&self) -> [u32; 8] {
        self.irr
    }

    /// Returns the raw 8-word ISR bitmap.
    pub const fn isr(&self) -> [u32; 8] {
        self.isr
    }

    /// Returns `true` when `gpa` falls inside the 4 KiB xAPIC MMIO page (`0xFEE0_0000`).
    pub const fn contains_gpa(gpa: u64) -> bool {
        gpa >= VTX_LAPIC_MMIO_BASE && gpa < VTX_LAPIC_MMIO_BASE + VTX_LAPIC_MMIO_SIZE
    }

    /// Resets volatile LAPIC delivery state while preserving `apic_id` (used on `INIT`).
    pub fn reset_on_init(&mut self) {
        let id = self.apic_id;
        *self = Self::new(id);
    }

    /// Reads a 32-bit xAPIC register at `offset` (`0..0x1000`) with zero heap allocations.
    #[inline]
    pub fn mmio_read(&self, offset: u64) -> u32 {
        let reg = offset & !0xF;
        match reg {
            LAPIC_REG_ID => u32::from(self.apic_id) << 24,
            LAPIC_REG_VERSION => 0x0005_0014,
            LAPIC_REG_TPR => self.tpr,
            LAPIC_REG_SVR => self.svr,
            LAPIC_REG_ICR_LOW => self.icr_low & !(1 << 12), // delivery status always idle
            LAPIC_REG_ICR_HIGH => self.icr_high,
            LAPIC_REG_LVT_TIMER => self.lvt_timer,
            LAPIC_REG_TIMER_INITIAL => self.timer_initial,
            LAPIC_REG_TIMER_CURRENT => self.timer_current,
            LAPIC_REG_TIMER_DIVIDE => self.timer_divide,
            r if (LAPIC_REG_ISR_BASE..=LAPIC_REG_ISR_BASE + 0x70).contains(&r) => {
                let idx = ((r - LAPIC_REG_ISR_BASE) >> 4) as usize;
                self.isr[idx]
            }
            r if (LAPIC_REG_IRR_BASE..=LAPIC_REG_IRR_BASE + 0x70).contains(&r) => {
                let idx = ((r - LAPIC_REG_IRR_BASE) >> 4) as usize;
                self.irr[idx]
            }
            _ => 0,
        }
    }

    /// Writes a 32-bit xAPIC register at `offset` (`0..0x1000`) with zero heap allocations.
    /// Returns `Some(LapicIcrEvent)` when `LAPIC_REG_ICR_LOW` dispatches an IPI/INIT/SIPI.
    #[inline]
    pub fn mmio_write(&mut self, offset: u64, val: u32) -> Option<LapicIcrEvent> {
        let reg = offset & !0xF;
        match reg {
            LAPIC_REG_TPR => self.tpr = val & 0xFF,
            LAPIC_REG_EOI => {
                self.eoi_count = self.eoi_count.saturating_add(1);
                if let Some(vec) = highest_set_vector(&self.isr) {
                    clear_vector_bit(&mut self.isr, vec);
                }
            }
            LAPIC_REG_SVR => self.svr = val & 0x1FFF,
            LAPIC_REG_ICR_HIGH => self.icr_high = val & 0xFF00_0000,
            LAPIC_REG_ICR_LOW => {
                self.icr_low = val & !(1 << 12);
                return self.decode_icr(val);
            }
            LAPIC_REG_LVT_TIMER => self.lvt_timer = val & 0x0007_00FF,
            LAPIC_REG_TIMER_INITIAL => {
                self.timer_initial = val;
                self.timer_current = val;
                self.timer_frac = 0;
            }
            LAPIC_REG_TIMER_DIVIDE => self.timer_divide = val & 0xB,
            _ => {}
        }
        None
    }

    fn decode_icr(&self, low: u32) -> Option<LapicIcrEvent> {
        let vector = (low & 0xFF) as u8;
        let delivery_mode = (low >> 8) & 0x7;
        let level_assert = (low & (1 << 14)) != 0;
        let shorthand = (low >> 18) & 0x3;
        let dest = match shorthand {
            0 => LapicIcrDest::Physical((self.icr_high >> 24) as u8),
            1 => LapicIcrDest::SelfOnly,
            2 => LapicIcrDest::AllIncludingSelf,
            _ => LapicIcrDest::AllExcludingSelf,
        };
        let delivery = match delivery_mode {
            0 => {
                if vector < 0x10 {
                    return None;
                }
                LapicIcrDelivery::Fixed(vector)
            }
            4 => LapicIcrDelivery::Nmi,
            5 => {
                // INIT de-assert (level=0) is a legacy no-op on modern x86-64 APICs.
                let trigger_level = (low & (1 << 15)) != 0;
                if trigger_level && !level_assert {
                    return None;
                }
                LapicIcrDelivery::Init
            }
            6 => LapicIcrDelivery::Startup(vector),
            _ => return None,
        };
        Some(LapicIcrEvent { dest, delivery })
    }

    /// Latches external vector `vector` (`0x10..=0xFF`) into `IRR`.
    #[inline]
    pub fn latch_vector(&mut self, vector: u8) {
        if vector >= 0x10 {
            set_vector_bit(&mut self.irr, vector);
        }
    }

    /// Returns `true` if any vector in `IRR` is currently eligible for delivery.
    #[inline]
    pub fn has_deliverable_vector(&self) -> bool {
        self.peek_deliverable_vector().is_some()
    }

    #[inline]
    fn peek_deliverable_vector(&self) -> Option<u8> {
        let irr_vec = highest_set_vector(&self.irr)?;
        let irr_class = irr_vec >> 4;
        let tpr_class = ((self.tpr & 0xF0) >> 4) as u8;
        if irr_class <= tpr_class {
            return None;
        }
        if let Some(isr_vec) = highest_set_vector(&self.isr)
            && irr_class <= (isr_vec >> 4)
        {
            return None;
        }
        Some(irr_vec)
    }

    /// Pops the highest-priority deliverable vector from `IRR`, marks it in-service in `ISR`,
    /// and returns it for `VM_ENTRY_INTR_INFO_FIELD` injection (zero allocations).
    #[inline]
    pub fn pop_deliverable_vector(&mut self) -> Option<u8> {
        let vec = self.peek_deliverable_vector()?;
        clear_vector_bit(&mut self.irr, vec);
        set_vector_bit(&mut self.isr, vec);
        Some(vec)
    }

    /// Re-queues `vector` from `ISR` back to `IRR` if VM-entry aborted delivery.
    #[inline]
    pub fn requeue_aborted_vector(&mut self, vector: u8) {
        if vector >= 0x10 {
            clear_vector_bit(&mut self.isr, vector);
            set_vector_bit(&mut self.irr, vector);
        }
    }

    /// Decodes the architectural timer divider (`1, 2, 4, 8, 16, 32, 64, 128`).
    pub const fn timer_divisor(&self) -> u64 {
        let bits = ((self.timer_divide & 0x8) >> 1) | (self.timer_divide & 0x3);
        match bits {
            0 => 2,
            1 => 4,
            2 => 8,
            3 => 16,
            4 => 32,
            5 => 64,
            6 => 128,
            _ => 1,
        }
    }

    /// Advances the LAPIC countdown timer by `bus_ticks`, latching the LVT timer vector if unmasked.
    pub fn advance_timer(&mut self, bus_ticks: u64) -> Option<u8> {
        if self.timer_initial == 0 || self.timer_current == 0 || bus_ticks == 0 {
            return None;
        }
        let div = self.timer_divisor();
        let total = self.timer_frac.saturating_add(bus_ticks);
        let dec = total / div;
        self.timer_frac = total % div;
        if dec == 0 {
            return None;
        }
        if dec < u64::from(self.timer_current) {
            self.timer_current -= dec as u32;
            return None;
        }
        let periodic = (self.lvt_timer & (1 << 17)) != 0;
        let masked = (self.lvt_timer & (1 << 16)) != 0;
        let vec = (self.lvt_timer & 0xFF) as u8;
        if periodic {
            let rem = dec - u64::from(self.timer_current);
            let period = u64::from(self.timer_initial);
            let into = rem % period;
            self.timer_current = if into == 0 {
                self.timer_initial
            } else {
                (period - into) as u32
            };
        } else {
            self.timer_current = 0;
        }
        if !masked && vec >= 0x10 && self.software_enabled() {
            self.latch_vector(vec);
            return Some(vec);
        }
        None
    }
}

#[inline]
fn set_vector_bit(words: &mut [u32; 8], vector: u8) {
    words[usize::from(vector >> 5)] |= 1u32 << (vector & 31);
}

#[inline]
fn clear_vector_bit(words: &mut [u32; 8], vector: u8) {
    words[usize::from(vector >> 5)] &= !(1u32 << (vector & 31));
}

#[inline]
fn highest_set_vector(words: &[u32; 8]) -> Option<u8> {
    for idx in (0..8).rev() {
        let w = words[idx];
        if w != 0 {
            let bit = 31 - w.leading_zeros() as u8;
            return Some(((idx as u8) << 5) | bit);
        }
    }
    None
}

/// Run state of a single vCPU inside [`VtxSmpGuest`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxSmpRunState {
    WaitForSipi = 0,
    Running = 1,
    Halted = 2,
}

impl VtxSmpRunState {
    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::WaitForSipi),
            1 => Some(Self::Running),
            2 => Some(Self::Halted),
            _ => None,
        }
    }
}

/// Summary of an ICR write handled by [`VtxSmpGuest::mmio_write`] (zero allocations).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SmpIcrEffect {
    pub targets_hit: u8,
    pub inits_delivered: u8,
    pub sipis_accepted: u8,
    pub sipis_ignored: u8,
    pub fixed_ipis_queued: u8,
    pub nmis_queued: u8,
}

/// Per-vCPU virtual LAPIC and SMP bring-up state owned inline by [`VtxSmpGuest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxSmpVcpu {
    pub apic_id: u8,
    pub state: VtxSmpRunState,
    pub lapic: VtxVirtualLapic,
    pub pending_sipi_vector: Option<u8>,
    pub startup_vector: Option<u8>,
    pub pending_nmi: bool,
    pub init_count: u64,
    pub sipi_accepted_count: u64,
    pub sipi_ignored_count: u64,
    pub ipis_sent: u64,
    pub ipis_received: u64,
    pub nmis_received: u64,
}

/// Pure-safe, zero-steady-state-allocation multi-vCPU SMP coordinator for simultaneous physical
/// Intel AP execution sharing one EPT address space.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxSmpGuest {
    vcpu_count: usize,
    vcpus: [Option<VtxSmpVcpu>; MAX_VTX_SMP_VCPUS],
}

impl VtxSmpGuest {
    /// Creates an SMP guest with `vcpu_count` (`1..=MAX_VTX_SMP_VCPUS`) vCPUs: vCPU 0 starts
    /// [`VtxSmpRunState::Running`] and vCPUs `1..vcpu_count` start [`VtxSmpRunState::WaitForSipi`].
    pub fn new(vcpu_count: usize) -> Result<Self, VtxSmpHugeError> {
        if vcpu_count == 0 || vcpu_count > MAX_VTX_SMP_VCPUS {
            return Err(VtxSmpHugeError::InvalidVcpuCount(vcpu_count));
        }
        let mut vcpus = [const { None }; MAX_VTX_SMP_VCPUS];
        for (idx, slot) in vcpus.iter_mut().take(vcpu_count).enumerate() {
            *slot = Some(VtxSmpVcpu {
                apic_id: idx as u8,
                state: if idx == 0 {
                    VtxSmpRunState::Running
                } else {
                    VtxSmpRunState::WaitForSipi
                },
                lapic: VtxVirtualLapic::new(idx as u8),
                pending_sipi_vector: None,
                startup_vector: None,
                pending_nmi: false,
                init_count: 0,
                sipi_accepted_count: 0,
                sipi_ignored_count: 0,
                ipis_sent: 0,
                ipis_received: 0,
                nmis_received: 0,
            });
        }
        Ok(Self { vcpu_count, vcpus })
    }

    /// Number of configured vCPUs in this SMP guest.
    pub const fn vcpu_count(&self) -> usize {
        self.vcpu_count
    }

    /// Immutable accessor for `apic_id`.
    #[inline]
    pub fn vcpu(&self, apic_id: u8) -> Option<&VtxSmpVcpu> {
        self.vcpus.get(usize::from(apic_id))?.as_ref()
    }

    /// Mutable accessor for `apic_id`.
    #[inline]
    pub fn vcpu_mut(&mut self, apic_id: u8) -> Option<&mut VtxSmpVcpu> {
        self.vcpus.get_mut(usize::from(apic_id))?.as_mut()
    }

    /// Handles a guest LAPIC MMIO read from `src_apic` at `offset` (zero allocations).
    #[inline]
    pub fn mmio_read(&self, src_apic: u8, offset: u64) -> u32 {
        self.vcpu(src_apic).map_or(0, |v| v.lapic.mmio_read(offset))
    }

    /// Handles a guest LAPIC MMIO write from `src_apic` at `offset`, routing `INIT`, `SIPI`,
    /// `FixedIpi`, and `Nmi` across target vCPUs with zero heap allocations.
    #[inline]
    pub fn mmio_write(&mut self, src_apic: u8, offset: u64, val: u32) -> SmpIcrEffect {
        let Some(event) = self
            .vcpu_mut(src_apic)
            .and_then(|v| v.lapic.mmio_write(offset, val))
        else {
            return SmpIcrEffect::default();
        };
        let mut eff = SmpIcrEffect::default();
        if matches!(event.delivery, LapicIcrDelivery::Fixed(_))
            && let Some(src) = self.vcpu_mut(src_apic)
        {
            src.ipis_sent = src.ipis_sent.saturating_add(1);
        }

        for idx in 0..self.vcpu_count {
            let Some(target) = self.vcpus[idx].as_mut() else {
                continue;
            };
            let matches_dest = match event.dest {
                LapicIcrDest::Physical(id) => id == 0xFF || target.apic_id == id,
                LapicIcrDest::SelfOnly => target.apic_id == src_apic,
                LapicIcrDest::AllIncludingSelf => true,
                LapicIcrDest::AllExcludingSelf => target.apic_id != src_apic,
            };
            if !matches_dest {
                continue;
            }
            eff.targets_hit = eff.targets_hit.saturating_add(1);
            match event.delivery {
                LapicIcrDelivery::Init => {
                    target.state = VtxSmpRunState::WaitForSipi;
                    target.pending_sipi_vector = None;
                    target.startup_vector = None;
                    target.pending_nmi = false;
                    target.lapic.reset_on_init();
                    target.init_count = target.init_count.saturating_add(1);
                    eff.inits_delivered = eff.inits_delivered.saturating_add(1);
                }
                LapicIcrDelivery::Startup(vec) => {
                    if target.state == VtxSmpRunState::WaitForSipi {
                        target.state = VtxSmpRunState::Running;
                        target.pending_sipi_vector = Some(vec);
                        target.startup_vector = Some(vec);
                        target.sipi_accepted_count = target.sipi_accepted_count.saturating_add(1);
                        eff.sipis_accepted = eff.sipis_accepted.saturating_add(1);
                    } else {
                        // Intel SDM Vol 3A §10.4.7: duplicate SIPI ignored once AP is active!
                        target.sipi_ignored_count = target.sipi_ignored_count.saturating_add(1);
                        eff.sipis_ignored = eff.sipis_ignored.saturating_add(1);
                    }
                }
                LapicIcrDelivery::Fixed(vec) => {
                    target.lapic.latch_vector(vec);
                    target.ipis_received = target.ipis_received.saturating_add(1);
                    if target.state == VtxSmpRunState::Halted {
                        target.state = VtxSmpRunState::Running;
                    }
                    eff.fixed_ipis_queued = eff.fixed_ipis_queued.saturating_add(1);
                }
                LapicIcrDelivery::Nmi => {
                    target.pending_nmi = true;
                    target.nmis_received = target.nmis_received.saturating_add(1);
                    if target.state == VtxSmpRunState::Halted {
                        target.state = VtxSmpRunState::Running;
                    }
                    eff.nmis_queued = eff.nmis_queued.saturating_add(1);
                }
            }
        }
        eff
    }

    /// Consumes a pending SIPI startup vector for `apic_id` once it transitions `WaitForSipi -> Running`.
    #[inline]
    pub fn take_sipi_startup(&mut self, apic_id: u8) -> Option<u8> {
        self.vcpu_mut(apic_id)?.pending_sipi_vector.take()
    }

    /// Marks `apic_id` halted while awaiting an interrupt or NMI.
    #[inline]
    pub fn mark_halted(&mut self, apic_id: u8) {
        if let Some(v) = self.vcpu_mut(apic_id)
            && !v.lapic.has_deliverable_vector()
            && !v.pending_nmi
        {
            v.state = VtxSmpRunState::Halted;
        }
    }

    /// Pops the next deliverable external vector for `apic_id` (moves `IRR -> ISR`, zero allocs).
    #[inline]
    pub fn pop_pending_irq(&mut self, apic_id: u8) -> Option<u8> {
        let v = self.vcpu_mut(apic_id)?;
        let vec = v.lapic.pop_deliverable_vector()?;
        if v.state == VtxSmpRunState::Halted {
            v.state = VtxSmpRunState::Running;
        }
        Some(vec)
    }

    /// Re-queues an aborted VM-entry interrupt back into `IRR`.
    #[inline]
    pub fn requeue_aborted_irq(&mut self, apic_id: u8, vector: u8) {
        if let Some(v) = self.vcpu_mut(apic_id) {
            v.lapic.requeue_aborted_vector(vector);
        }
    }

    /// Serializes this SMP guest cluster into a CRC32-authenticated `CRNVTXH1` snapshot.
    pub fn encode_snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.vcpu_count * 128);
        out.extend_from_slice(&VTX_SMP_HUGE_SNAPSHOT_MAGIC);
        out.extend_from_slice(&VTX_SMP_HUGE_SNAPSHOT_VERSION.to_le_bytes());
        out.push(self.vcpu_count as u8);
        for v in self.vcpus.iter().take(self.vcpu_count).flatten() {
            out.push(v.apic_id);
            out.push(v.state as u8);
            out.push(u8::from(v.pending_sipi_vector.is_some()));
            out.push(v.pending_sipi_vector.unwrap_or(0));
            out.push(u8::from(v.startup_vector.is_some()));
            out.push(v.startup_vector.unwrap_or(0));
            out.push(u8::from(v.pending_nmi));
            out.extend_from_slice(&v.init_count.to_le_bytes());
            out.extend_from_slice(&v.sipi_accepted_count.to_le_bytes());
            out.extend_from_slice(&v.sipi_ignored_count.to_le_bytes());
            out.extend_from_slice(&v.ipis_sent.to_le_bytes());
            out.extend_from_slice(&v.ipis_received.to_le_bytes());
            out.extend_from_slice(&v.nmis_received.to_le_bytes());
            out.extend_from_slice(&v.lapic.tpr.to_le_bytes());
            out.extend_from_slice(&v.lapic.svr.to_le_bytes());
            out.extend_from_slice(&v.lapic.icr_low.to_le_bytes());
            out.extend_from_slice(&v.lapic.icr_high.to_le_bytes());
            out.extend_from_slice(&v.lapic.lvt_timer.to_le_bytes());
            out.extend_from_slice(&v.lapic.timer_initial.to_le_bytes());
            out.extend_from_slice(&v.lapic.timer_current.to_le_bytes());
            out.extend_from_slice(&v.lapic.timer_divide.to_le_bytes());
            out.extend_from_slice(&v.lapic.timer_frac.to_le_bytes());
            out.extend_from_slice(&v.lapic.eoi_count.to_le_bytes());
            for w in v.lapic.isr {
                out.extend_from_slice(&w.to_le_bytes());
            }
            for w in v.lapic.irr {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and authenticates a `CRNVTXH1` SMP cluster snapshot.
    pub fn decode_snapshot(bytes: &[u8]) -> Result<Self, VtxSmpHugeError> {
        if bytes.len() < 17 {
            return Err(VtxSmpHugeError::SnapshotTooShort);
        }
        if bytes[0..8] != VTX_SMP_HUGE_SNAPSHOT_MAGIC {
            return Err(VtxSmpHugeError::SnapshotBadMagic);
        }
        let crc_off = bytes.len() - 4;
        let expected = u32::from_le_bytes(bytes[crc_off..].try_into().unwrap());
        let actual = crc32_ieee(&bytes[..crc_off]);
        if expected != actual {
            return Err(VtxSmpHugeError::SnapshotCrcMismatch { expected, actual });
        }
        let mut s = &bytes[8..crc_off];
        let version = take_h_u32(&mut s)?;
        if version != VTX_SMP_HUGE_SNAPSHOT_VERSION {
            return Err(VtxSmpHugeError::SnapshotUnsupportedVersion(version));
        }
        let vcpu_count = usize::from(take_h_u8(&mut s)?);
        if vcpu_count == 0 || vcpu_count > MAX_VTX_SMP_VCPUS {
            return Err(VtxSmpHugeError::InvalidVcpuCount(vcpu_count));
        }
        let mut vcpus = [const { None }; MAX_VTX_SMP_VCPUS];
        for (idx, slot) in vcpus.iter_mut().take(vcpu_count).enumerate() {
            let apic_id = take_h_u8(&mut s)?;
            if usize::from(apic_id) != idx {
                return Err(VtxSmpHugeError::SnapshotInvalidPayload);
            }
            let state = VtxSmpRunState::from_u8(take_h_u8(&mut s)?)
                .ok_or(VtxSmpHugeError::SnapshotInvalidPayload)?;
            let has_pend = take_h_bool(&mut s)?;
            let pend_vec = take_h_u8(&mut s)?;
            let has_start = take_h_bool(&mut s)?;
            let start_vec = take_h_u8(&mut s)?;
            let pending_nmi = take_h_bool(&mut s)?;
            let init_count = take_h_u64(&mut s)?;
            let sipi_accepted_count = take_h_u64(&mut s)?;
            let sipi_ignored_count = take_h_u64(&mut s)?;
            let ipis_sent = take_h_u64(&mut s)?;
            let ipis_received = take_h_u64(&mut s)?;
            let nmis_received = take_h_u64(&mut s)?;
            let tpr = take_h_u32(&mut s)?;
            let svr = take_h_u32(&mut s)?;
            let icr_low = take_h_u32(&mut s)?;
            let icr_high = take_h_u32(&mut s)?;
            let lvt_timer = take_h_u32(&mut s)?;
            let timer_initial = take_h_u32(&mut s)?;
            let timer_current = take_h_u32(&mut s)?;
            let timer_divide = take_h_u32(&mut s)?;
            let timer_frac = take_h_u64(&mut s)?;
            let eoi_count = take_h_u64(&mut s)?;
            let mut isr = [0u32; 8];
            for w in &mut isr {
                *w = take_h_u32(&mut s)?;
            }
            let mut irr = [0u32; 8];
            for w in &mut irr {
                *w = take_h_u32(&mut s)?;
            }
            *slot = Some(VtxSmpVcpu {
                apic_id,
                state,
                lapic: VtxVirtualLapic {
                    apic_id,
                    tpr,
                    svr,
                    icr_low,
                    icr_high,
                    lvt_timer,
                    timer_initial,
                    timer_current,
                    timer_divide,
                    timer_frac,
                    isr,
                    irr,
                    eoi_count,
                },
                pending_sipi_vector: has_pend.then_some(pend_vec),
                startup_vector: has_start.then_some(start_vec),
                pending_nmi,
                init_count,
                sipi_accepted_count,
                sipi_ignored_count,
                ipis_sent,
                ipis_received,
                nmis_received,
            });
        }
        if !s.is_empty() {
            return Err(VtxSmpHugeError::SnapshotInvalidPayload);
        }
        Ok(Self { vcpu_count, vcpus })
    }
}

fn take_h<'a>(s: &mut &'a [u8], n: usize) -> Result<&'a [u8], VtxSmpHugeError> {
    if s.len() < n {
        return Err(VtxSmpHugeError::SnapshotTooShort);
    }
    let (h, rest) = s.split_at(n);
    *s = rest;
    Ok(h)
}

fn take_h_u8(s: &mut &[u8]) -> Result<u8, VtxSmpHugeError> {
    Ok(take_h(s, 1)?[0])
}

fn take_h_bool(s: &mut &[u8]) -> Result<bool, VtxSmpHugeError> {
    match take_h_u8(s)? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(VtxSmpHugeError::SnapshotInvalidPayload),
    }
}

fn take_h_u32(s: &mut &[u8]) -> Result<u32, VtxSmpHugeError> {
    Ok(u32::from_le_bytes(take_h(s, 4)?.try_into().unwrap()))
}

fn take_h_u64(s: &mut &[u8]) -> Result<u64, VtxSmpHugeError> {
    Ok(u64::from_le_bytes(take_h(s, 8)?.try_into().unwrap()))
}

// ============================================================================
// Verified Simultaneous 2-vCPU Shared-EPT SMP Probe Guest (`POST /vm/vtx_smp_huge_probe`)
// ============================================================================

/// Shared guest RAM size for the simultaneous 2-vCPU SMP probe (`2 MiB` = 1 EPT hugepage).
pub const VTX_SH_RAM_BYTES: usize = PAGE_2M as usize;
/// Shared guest 4-level identity page tables (`0..4 GiB`).
pub const VTX_SH_PML4_GPA: u64 = 0x0000_1000;
pub const VTX_SH_PDPT_GPA: u64 = 0x0000_2000;
pub const VTX_SH_PD_BASE_GPA: u64 = 0x0000_3000;
/// Shared 64-bit GDT + GDTR (6B at `0x7040`) + AP IDTR (10B at `0x7060`).
pub const VTX_SH_GDT_GPA: u64 = 0x0000_7000;
pub const VTX_SH_GDTR_DESC_GPA: u64 = 0x0000_7040;
pub const VTX_SH_AP_IDTR_DESC_GPA: u64 = 0x0000_7060;
/// AP SIPI startup vector (`0x08` -> real-mode GPA `0x8000`).
pub const VTX_SH_SIPI_VECTOR: u8 = 0x08;
/// AP 16-bit real-mode trampoline GPA (`0x8000`).
pub const VTX_SH_AP_REAL16_GPA: u64 = 0x0000_8000;
/// AP 64-bit long-mode continuation GPA (`0x8050`).
pub const VTX_SH_AP_LONG64_GPA: u64 = 0x0000_8050;
/// vCPU 0 and vCPU 1 64-bit TSS GPAs.
pub const VTX_SH_VCPU0_TSS_GPA: u64 = 0x0000_9000;
pub const VTX_SH_VCPU1_TSS_GPA: u64 = 0x0000_9100;
/// vCPU 0 and vCPU 1 64-bit IDT GPAs.
pub const VTX_SH_VCPU0_IDT_GPA: u64 = 0x0000_A000;
pub const VTX_SH_VCPU1_IDT_GPA: u64 = 0x0000_A800;
/// Shared SMP telemetry mailbox page GPA (`0xB000`).
pub const VTX_SH_MAILBOX_GPA: u64 = 0x0000_B000;
/// vCPU 0 (BSP) 64-bit code GPA (`0x10000`).
pub const VTX_SH_VCPU0_CODE_GPA: u64 = 0x0001_0000;
/// vCPU 0 Fixed IPI `0x61` ISR GPA (`0x10200`).
pub const VTX_SH_VCPU0_ISR_GPA: u64 = 0x0001_0200;
/// vCPU 1 Fixed IPI `0x60` ISR GPA (`0x10300`).
pub const VTX_SH_VCPU1_ISR_GPA: u64 = 0x0001_0300;
/// vCPU 0 initial 64-bit stack top GPA (`0x20000`).
pub const VTX_SH_VCPU0_STACK_TOP: u64 = 0x0002_0000;
/// vCPU 1 initial 64-bit stack top GPA (`0x22000`).
pub const VTX_SH_VCPU1_STACK_TOP: u64 = 0x0002_2000;

/// Fixed IPI vector sent by vCPU 0 -> vCPU 1 (`0x60`).
pub const VTX_SH_IPI_VEC_0_TO_1: u8 = 0x60;
/// Fixed IPI vector sent by vCPU 1 -> vCPU 0 (`0x61`).
pub const VTX_SH_IPI_VEC_1_TO_0: u8 = 0x61;
/// Number of hardware `lock xadd` increments executed by EACH vCPU concurrently (`1000` each -> `2000`).
pub const VTX_SH_ATOMIC_ITERS_PER_VCPU: u64 = 1000;
/// Expected total shared atomic counter (`2000`).
pub const VTX_SH_EXPECTED_ATOMIC_TOTAL: u64 = VTX_SH_ATOMIC_ITERS_PER_VCPU * 2;
/// Number of bidirectional cross-vCPU Fixed IPI ping-pong rounds (`4` each way).
pub const VTX_SH_IPI_ROUNDS: u64 = 4;
/// Real-mode magic written by vCPU 1 before entering long mode (`"SMP1"` = `0x534D_5031`).
pub const VTX_SH_AP_REALMODE_MAGIC: u32 = 0x534D_5031;
/// `VMCALL` number executed by each vCPU upon completion (`rdi = apic_id`, `rsi = ipi_rx`, `rdx = atomic_counter`).
pub const VTX_SH_VMCALL_DONE: u64 = 0xC4A0_0600;

/// Builds a 64-bit ISR that increments `[mailbox_counter_gpa]`, writes LAPIC EOI (`0xFEE0_00B0`),
/// and returns via `iretq`.
pub fn build_smp_ipi_isr(mailbox_counter_gpa: u32) -> Vec<u8> {
    let mut c = Vec::with_capacity(32);
    c.push(0x50); // push rax
    c.extend_from_slice(&[0x48, 0xFF, 0x04, 0x25]); // inc qword ptr [disp32]
    c.extend_from_slice(&mailbox_counter_gpa.to_le_bytes());
    c.push(0xB8); // mov eax, 0xFEE000B0
    c.extend_from_slice(&((VTX_LAPIC_MMIO_BASE + LAPIC_REG_EOI) as u32).to_le_bytes());
    c.extend_from_slice(&[0xC7, 0x00, 0x00, 0x00, 0x00, 0x00]); // mov dword ptr [rax], 0 (EOI)
    c.push(0x58); // pop rax
    c.extend_from_slice(&[0x48, 0xCF]); // iretq
    c
}

/// Builds the 16-bit Real-Mode AP trampoline at `0x8000` (`SIPI = 0x08`):
/// writes `VTX_SH_AP_REALMODE_MAGIC` into `[0xB030]` in real mode, loads shared GDT `[0x7040]`,
/// enables `CR4.PAE`, loads `CR3 = 0x1000`, sets `IA32_EFER.LME`, sets `CR0.PE | CR0.PG`,
/// and far-jumps `0x0008:0x8050` into 64-bit long mode.
pub fn build_ap_real16_trampoline() -> Vec<u8> {
    let mut c = Vec::with_capacity(80);
    c.push(0xFA); // cli
    c.extend_from_slice(&[0x31, 0xC0]); // xor ax, ax
    c.extend_from_slice(&[0x8E, 0xD8]); // mov ds, ax
    // mov dword ptr [0xB030], VTX_SH_AP_REALMODE_MAGIC (real-mode proof!)
    c.extend_from_slice(&[0x66, 0xC7, 0x06]);
    c.extend_from_slice(&((VTX_SH_MAILBOX_GPA + 0x30) as u16).to_le_bytes());
    c.extend_from_slice(&VTX_SH_AP_REALMODE_MAGIC.to_le_bytes());
    // lgdt [0x7040]
    c.extend_from_slice(&[0x0F, 0x01, 0x16]);
    c.extend_from_slice(&(VTX_SH_GDTR_DESC_GPA as u16).to_le_bytes());
    // CR4 |= PAE (0x20)
    c.extend_from_slice(&[0x0F, 0x20, 0xE0]);
    c.extend_from_slice(&[0x66, 0x83, 0xC8, 0x20]);
    c.extend_from_slice(&[0x0F, 0x22, 0xE0]);
    // CR3 = 0x1000
    c.extend_from_slice(&[0x66, 0xB8]);
    c.extend_from_slice(&(VTX_SH_PML4_GPA as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x22, 0xD8]);
    // IA32_EFER |= LME (0x100)
    c.extend_from_slice(&[0x66, 0xB9, 0x80, 0x00, 0x00, 0xC0]);
    c.extend_from_slice(&[0x0F, 0x32]);
    c.extend_from_slice(&[0x66, 0x0D, 0x00, 0x01, 0x00, 0x00]);
    c.extend_from_slice(&[0x0F, 0x30]);
    // CR0 |= PE | PG (0x8000_0001)
    c.extend_from_slice(&[0x0F, 0x20, 0xC0]);
    c.extend_from_slice(&[0x66, 0x0D, 0x01, 0x00, 0x00, 0x80]);
    c.extend_from_slice(&[0x0F, 0x22, 0xC0]);
    // ljmp 0x0008:0x8050
    c.push(0xEA);
    c.extend_from_slice(&(VTX_SH_AP_LONG64_GPA as u16).to_le_bytes());
    c.extend_from_slice(&0x0008u16.to_le_bytes());
    c
}

/// Builds the 64-bit AP (vCPU 1) program at `0x8050`:
/// loads flat segments/stack/IDT, enables LAPIC SVR, signals `ap_online_flag`, runs 1000 hardware
/// `lock xadd` increments concurrently with vCPU 0, completes 4 ping-pong IPI rounds (`0x60 -> 0x61`),
/// signals `vcpu1_done`, and exits via `VTX_SH_VMCALL_DONE`.
pub fn build_ap_long64_code() -> Vec<u8> {
    let mut c = Vec::with_capacity(256);
    // Flat segments + stack.
    c.extend_from_slice(&[0xB8, 0x10, 0x00, 0x00, 0x00]); // mov eax, 0x10
    c.extend_from_slice(&[0x8E, 0xD8, 0x8E, 0xC0, 0x8E, 0xD0]); // mov ds/es/ss, eax
    c.push(0xBC); // mov esp, VTX_SH_VCPU1_STACK_TOP
    c.extend_from_slice(&(VTX_SH_VCPU1_STACK_TOP as u32).to_le_bytes());
    // lidt [0x7060]
    c.push(0xB8);
    c.extend_from_slice(&(VTX_SH_AP_IDTR_DESC_GPA as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0x18]); // lidt [rax]

    // Enable LAPIC SVR = 0x1FF.
    c.push(0xBD); // mov ebp, 0xFEE00000
    c.extend_from_slice(&(VTX_LAPIC_MMIO_BASE as u32).to_le_bytes());
    c.extend_from_slice(&[0xC7, 0x85, 0xF0, 0x00, 0x00, 0x00, 0xFF, 0x01, 0x00, 0x00]);
    c.push(0xFB); // sti

    // rbx = VTX_SH_MAILBOX_GPA (0xB000); set ap_online_flag [rbx+8] = 1.
    c.push(0xBB);
    c.extend_from_slice(&(VTX_SH_MAILBOX_GPA as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0xC7, 0x43, 0x08, 0x01, 0x00, 0x00, 0x00]);

    // 1000 concurrent hardware `lock xadd qword ptr [rbx], rax` (rax=1).
    c.push(0xB9); // mov ecx, 1000
    c.extend_from_slice(&(VTX_SH_ATOMIC_ITERS_PER_VCPU as u32).to_le_bytes());
    let xadd_loop = c.len();
    c.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1
    c.extend_from_slice(&[0xF0, 0x48, 0x0F, 0xC1, 0x03]); // lock xadd [rbx], rax
    c.extend_from_slice(&[0xFF, 0xC9]); // dec ecx
    let jnz_rel = ((xadd_loop as isize) - ((c.len() + 2) as isize)) as i8;
    c.extend_from_slice(&[0x75, jnz_rel as u8]);

    // 4 ping-pong IPI rounds: wait for vcpu1_ipi_rx ([rbx+0x18]) >= r12, then send IPI 0x61 to APIC 0.
    c.extend_from_slice(&[0x41, 0xBC, 0x01, 0x00, 0x00, 0x00]); // mov r12d, 1
    let round_loop = c.len();
    let wait_loop = c.len();
    c.push(0xFA); // cli
    c.extend_from_slice(&[0x4C, 0x39, 0x63, 0x18]); // cmp [rbx+0x18], r12
    c.extend_from_slice(&[0x73, 0x04]); // jae +4 (skip sti; hlt; jmp)
    c.push(0xFB); // sti (interrupt shadow covers hlt!)
    c.push(0xF4); // hlt
    let jmp_wait = ((wait_loop as isize) - ((c.len() + 2) as isize)) as i8;
    c.extend_from_slice(&[0xEB, jmp_wait as u8]);
    c.push(0xFB); // sti

    // Reply Fixed IPI 0x61 to APIC 0 via [rbp+0x310]=0, [rbp+0x300]=0x4061.
    c.extend_from_slice(&[0xC7, 0x85, 0x10, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0xC7, 0x85, 0x00, 0x03, 0x00, 0x00]);
    c.extend_from_slice(&(0x0000_4000u32 | u32::from(VTX_SH_IPI_VEC_1_TO_0)).to_le_bytes());

    c.extend_from_slice(&[0x49, 0xFF, 0xC4]); // inc r12
    c.extend_from_slice(&[0x49, 0x83, 0xFC, VTX_SH_IPI_ROUNDS as u8]); // cmp r12, 4
    let jbe_round = ((round_loop as isize) - ((c.len() + 2) as isize)) as i8;
    c.extend_from_slice(&[0x76, jbe_round as u8]);

    // Signal vcpu1_done ([rbx+0x28] = 1) and exit via VMCALL(VTX_SH_VMCALL_DONE, 1, ipi_rx, counter).
    c.push(0xFA); // cli
    c.extend_from_slice(&[0x48, 0xC7, 0x43, 0x28, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]); // mov edi, 1 (apic_id)
    c.extend_from_slice(&[0x48, 0x8B, 0x73, 0x18]); // mov rsi, [rbx+0x18] (ipi_rx)
    c.extend_from_slice(&[0x48, 0x8B, 0x13]); // mov rdx, [rbx] (atomic counter)
    c.push(0xB8); // mov eax, VTX_SH_VMCALL_DONE
    c.extend_from_slice(&(VTX_SH_VMCALL_DONE as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall
    c.push(0xF4); // hlt
    c.extend_from_slice(&[0xEB, 0xFD]);
    c
}

/// Builds the 64-bit BSP (vCPU 0) program at `0x10000`:
/// enables LAPIC SVR, sends `INIT` + `SIPI #1(0x08)`, waits for `ap_online_flag`, sends duplicate
/// `SIPI #2(0x08)` (proving duplicate-SIPI ignore!), executes 1000 concurrent `lock xadd`
/// increments, completes 4 ping-pong IPI rounds (`0x60 -> 0x61`), waits for `vcpu1_done`,
/// and exits via `VTX_SH_VMCALL_DONE`.
pub fn build_bsp_long64_code() -> Vec<u8> {
    let mut c = Vec::with_capacity(256);
    c.push(0xBD); // mov ebp, 0xFEE00000
    c.extend_from_slice(&(VTX_LAPIC_MMIO_BASE as u32).to_le_bytes());
    c.push(0xBB); // mov ebx, 0xB000
    c.extend_from_slice(&(VTX_SH_MAILBOX_GPA as u32).to_le_bytes());
    // Enable LAPIC SVR = 0x1FF.
    c.extend_from_slice(&[0xC7, 0x85, 0xF0, 0x00, 0x00, 0x00, 0xFF, 0x01, 0x00, 0x00]);
    c.push(0xFB); // sti

    // Send INIT then SIPI #1(0x08) to APIC ID 1.
    c.extend_from_slice(&[0xC7, 0x85, 0x10, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01]);
    c.extend_from_slice(&[0xC7, 0x85, 0x00, 0x03, 0x00, 0x00, 0x00, 0x45, 0x00, 0x00]);
    c.extend_from_slice(&[0xC7, 0x85, 0x00, 0x03, 0x00, 0x00]);
    c.extend_from_slice(&(0x0000_4600u32 | u32::from(VTX_SH_SIPI_VECTOR)).to_le_bytes());

    // Wait for AP online ([rbx+0x08] == 1).
    let online_loop = c.len();
    c.extend_from_slice(&[0xF3, 0x90]); // pause
    c.extend_from_slice(&[0x48, 0x83, 0x7B, 0x08, 0x00]); // cmp qword ptr [rbx+8], 0
    let je_online = ((online_loop as isize) - ((c.len() + 2) as isize)) as i8;
    c.extend_from_slice(&[0x74, je_online as u8]);

    // Send duplicate SIPI #2(0x08) to APIC ID 1 (must be ignored now that AP is Running!).
    c.extend_from_slice(&[0xC7, 0x85, 0x10, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01]);
    c.extend_from_slice(&[0xC7, 0x85, 0x00, 0x03, 0x00, 0x00]);
    c.extend_from_slice(&(0x0000_4600u32 | u32::from(VTX_SH_SIPI_VECTOR)).to_le_bytes());

    // 1000 concurrent hardware `lock xadd qword ptr [rbx], rax` (rax=1).
    c.push(0xB9);
    c.extend_from_slice(&(VTX_SH_ATOMIC_ITERS_PER_VCPU as u32).to_le_bytes());
    let xadd_loop = c.len();
    c.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0xF0, 0x48, 0x0F, 0xC1, 0x03]); // lock xadd [rbx], rax
    c.extend_from_slice(&[0xFF, 0xC9]);
    let jnz_rel = ((xadd_loop as isize) - ((c.len() + 2) as isize)) as i8;
    c.extend_from_slice(&[0x75, jnz_rel as u8]);

    // 4 ping-pong IPI rounds: send Fixed IPI 0x60 to APIC 1, wait for vcpu0_ipi_rx ([rbx+0x10]) >= r12.
    c.extend_from_slice(&[0x41, 0xBC, 0x01, 0x00, 0x00, 0x00]); // mov r12d, 1
    let round_loop = c.len();
    c.extend_from_slice(&[0xC7, 0x85, 0x10, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01]);
    c.extend_from_slice(&[0xC7, 0x85, 0x00, 0x03, 0x00, 0x00]);
    c.extend_from_slice(&(0x0000_4000u32 | u32::from(VTX_SH_IPI_VEC_0_TO_1)).to_le_bytes());

    let wait_loop = c.len();
    c.push(0xFA); // cli
    c.extend_from_slice(&[0x4C, 0x39, 0x63, 0x10]); // cmp [rbx+0x10], r12
    c.extend_from_slice(&[0x73, 0x04]); // jae +4
    c.push(0xFB); // sti
    c.push(0xF4); // hlt
    let jmp_wait = ((wait_loop as isize) - ((c.len() + 2) as isize)) as i8;
    c.extend_from_slice(&[0xEB, jmp_wait as u8]);
    c.push(0xFB); // sti

    c.extend_from_slice(&[0x49, 0xFF, 0xC4]); // inc r12
    c.extend_from_slice(&[0x49, 0x83, 0xFC, VTX_SH_IPI_ROUNDS as u8]);
    let jbe_round = ((round_loop as isize) - ((c.len() + 2) as isize)) as i8;
    c.extend_from_slice(&[0x76, jbe_round as u8]);

    // Wait for vcpu1_done ([rbx+0x28] == 1) so shared counter is quiescent!
    let done_loop = c.len();
    c.extend_from_slice(&[0xF3, 0x90]); // pause
    c.extend_from_slice(&[0x48, 0x83, 0x7B, 0x28, 0x00]); // cmp qword ptr [rbx+0x28], 0
    let je_done = ((done_loop as isize) - ((c.len() + 2) as isize)) as i8;
    c.extend_from_slice(&[0x74, je_done as u8]);

    c.push(0xFA); // cli
    c.extend_from_slice(&[0x48, 0xC7, 0x43, 0x20, 0x01, 0x00, 0x00, 0x00]); // vcpu0_done = 1
    c.extend_from_slice(&[0x31, 0xFF]); // xor edi, edi (apic_id = 0)
    c.extend_from_slice(&[0x48, 0x8B, 0x73, 0x10]); // mov rsi, [rbx+0x10] (ipi_rx)
    c.extend_from_slice(&[0x48, 0x8B, 0x13]); // mov rdx, [rbx] (atomic counter)
    c.push(0xB8);
    c.extend_from_slice(&(VTX_SH_VMCALL_DONE as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall
    c.push(0xF4); // hlt
    c.extend_from_slice(&[0xEB, 0xFD]);
    c
}

/// Populates a 2 MiB shared-EPT guest RAM image for the simultaneous 2-vCPU SMP probe.
pub fn populate_vtx_smp_huge_ram(buf: &mut [u8]) -> Result<(), VtxSmpHugeError> {
    if buf.len() < VTX_SH_RAM_BYTES {
        return Err(VtxSmpHugeError::BufferTooShort);
    }
    buf[..VTX_SH_RAM_BYTES].fill(0);

    let write_u64 = |mem: &mut [u8], off: u64, val: u64| {
        let idx = off as usize;
        mem[idx..idx + 8].copy_from_slice(&val.to_le_bytes());
    };
    let write_u16 = |mem: &mut [u8], off: u64, val: u16| {
        let idx = off as usize;
        mem[idx..idx + 2].copy_from_slice(&val.to_le_bytes());
    };
    let write_idt_gate = |mem: &mut [u8], idt_gpa: u64, vec: u8, isr_gpa: u64| {
        let off = idt_gpa + u64::from(vec) * 16;
        let lo = (isr_gpa & 0xFFFF)
            | (0x0008u64 << 16)
            | (0x8E00u64 << 32)
            | (((isr_gpa >> 16) & 0xFFFF) << 48);
        let hi = isr_gpa >> 32;
        write_u64(mem, off, lo);
        write_u64(mem, off + 8, hi);
    };

    // Identity-map [0, 4 GiB) via 2 MiB guest pages (includes 0xFEE0_0000 LAPIC MMIO).
    write_u64(buf, VTX_SH_PML4_GPA, VTX_SH_PDPT_GPA | 0x3);
    for gib in 0u64..4 {
        let pd_gpa = VTX_SH_PD_BASE_GPA + gib * PAGE_4K;
        write_u64(buf, VTX_SH_PDPT_GPA + gib * 8, pd_gpa | 0x3);
        for pde_idx in 0u64..512 {
            let phys = (gib << 30) | (pde_idx << 21);
            write_u64(buf, pd_gpa + pde_idx * 8, phys | 0x83);
        }
    }

    // Shared 64-bit GDT at 0x7000 + 6-byte GDTR at 0x7040 + 10-byte AP IDTR at 0x7060.
    let encode_tss = |tss_gpa: u64| -> (u64, u64) {
        let lim = 0x67u64;
        let lo = (lim & 0xFFFF)
            | ((tss_gpa & 0x00FF_FFFF) << 16)
            | (0x8Bu64 << 40)
            | (((lim >> 16) & 0xF) << 48)
            | (((tss_gpa >> 24) & 0xFF) << 56);
        (lo, tss_gpa >> 32)
    };
    let (tss0_lo, tss0_hi) = encode_tss(VTX_SH_VCPU0_TSS_GPA);
    let (tss1_lo, tss1_hi) = encode_tss(VTX_SH_VCPU1_TSS_GPA);
    write_u64(buf, VTX_SH_GDT_GPA, 0);
    write_u64(buf, VTX_SH_GDT_GPA + 8, 0x00AF_9B00_0000_FFFF);
    write_u64(buf, VTX_SH_GDT_GPA + 16, 0x00CF_9300_0000_FFFF);
    write_u64(buf, VTX_SH_GDT_GPA + 24, tss0_lo);
    write_u64(buf, VTX_SH_GDT_GPA + 32, tss0_hi);
    write_u64(buf, VTX_SH_GDT_GPA + 40, tss1_lo);
    write_u64(buf, VTX_SH_GDT_GPA + 48, tss1_hi);

    // 6-byte GDTR for AP real-mode lgdt [0x7040].
    write_u16(buf, VTX_SH_GDTR_DESC_GPA, 0x37);
    buf[(VTX_SH_GDTR_DESC_GPA as usize + 2)..(VTX_SH_GDTR_DESC_GPA as usize + 6)]
        .copy_from_slice(&(VTX_SH_GDT_GPA as u32).to_le_bytes());

    // 10-byte IDTR for AP 64-bit lidt [0x7060].
    write_u16(buf, VTX_SH_AP_IDTR_DESC_GPA, 0x0FFF);
    write_u64(buf, VTX_SH_AP_IDTR_DESC_GPA + 2, VTX_SH_VCPU1_IDT_GPA);

    // Install IDT gates for both vCPUs.
    write_idt_gate(
        buf,
        VTX_SH_VCPU0_IDT_GPA,
        VTX_SH_IPI_VEC_1_TO_0,
        VTX_SH_VCPU0_ISR_GPA,
    );
    write_idt_gate(
        buf,
        VTX_SH_VCPU1_IDT_GPA,
        VTX_SH_IPI_VEC_0_TO_1,
        VTX_SH_VCPU1_ISR_GPA,
    );

    // Place AP real-mode trampoline, AP 64-bit code, BSP 64-bit code, and both ISRs.
    let ap_real16 = build_ap_real16_trampoline();
    let ap_long64 = build_ap_long64_code();
    let bsp_code = build_bsp_long64_code();
    let isr0 = build_smp_ipi_isr((VTX_SH_MAILBOX_GPA + 0x10) as u32);
    let isr1 = build_smp_ipi_isr((VTX_SH_MAILBOX_GPA + 0x18) as u32);

    assert!(ap_real16.len() <= (VTX_SH_AP_LONG64_GPA - VTX_SH_AP_REAL16_GPA) as usize);
    buf[VTX_SH_AP_REAL16_GPA as usize..VTX_SH_AP_REAL16_GPA as usize + ap_real16.len()]
        .copy_from_slice(&ap_real16);
    buf[VTX_SH_AP_LONG64_GPA as usize..VTX_SH_AP_LONG64_GPA as usize + ap_long64.len()]
        .copy_from_slice(&ap_long64);
    buf[VTX_SH_VCPU0_CODE_GPA as usize..VTX_SH_VCPU0_CODE_GPA as usize + bsp_code.len()]
        .copy_from_slice(&bsp_code);
    buf[VTX_SH_VCPU0_ISR_GPA as usize..VTX_SH_VCPU0_ISR_GPA as usize + isr0.len()]
        .copy_from_slice(&isr0);
    buf[VTX_SH_VCPU1_ISR_GPA as usize..VTX_SH_VCPU1_ISR_GPA as usize + isr1.len()]
        .copy_from_slice(&isr1);

    Ok(())
}

/// Builds the initial 64-bit VMCS guest state for vCPU 0 (BSP) in the simultaneous SMP probe.
pub fn smp_huge_bsp_guest_state(
    caps: &VmxCapabilities,
) -> Result<VmcsGuestState, VmcsValidationError> {
    let mut state = VmcsGuestState::identity_long_mode_64(
        caps,
        VTX_SH_PML4_GPA,
        VTX_SH_GDT_GPA,
        VTX_SH_VCPU0_TSS_GPA,
        VTX_SH_VCPU0_CODE_GPA,
        VTX_SH_VCPU0_STACK_TOP,
    )?;
    state.gdtr_limit = 0x37;
    state.idtr_base = VTX_SH_VCPU0_IDT_GPA;
    state.idtr_limit = 0x0FFF;
    state.ia32_pat = DEFAULT_GUEST_PAT;
    state.ia32_efer = EFER_LME | EFER_LMA;
    state.validate(caps)?;
    Ok(state)
}

/// Pure host-testable verdict evaluating ALL Phase 14 simultaneous SMP + 2 MiB EPT hugepage CoW invariants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxSmpHugeProbeSummary {
    pub vcpu0_host_apic: u32,
    pub vcpu1_host_apic: u32,
    pub both_in_vmx_simultaneously: bool,
    pub init_sipi_booted: bool,
    pub sipi_ignored_count: u64,
    pub ap_realmode_magic: u32,
    pub shared_atomic_counter: u64,
    pub ipi_0_to_1: u64,
    pub ipi_1_to_0: u64,
    pub smp_snapshot_crc_ok: bool,
    pub huge_2m_pages_base: usize,
    pub huge_2m_pages_before_cow: usize,
    pub clone_a_lazy_splits_2m_to_4k: usize,
    pub clone_a_cow_4k_pages: usize,
    pub clone_a_huge_2m_preserved: usize,
    pub clone_b_lazy_splits_2m_to_4k: usize,
    pub clone_b_cow_4k_pages: usize,
    pub clone_b_huge_2m_preserved: usize,
    pub clones_isolated: bool,
    pub arena_bytes_after: usize,
}

impl VtxSmpHugeProbeSummary {
    /// Returns `true` when every simultaneous SMP, cross-core IPI, 2 MiB EPT hugepage,
    /// lazy 2 MiB -> 4 KiB CoW split, isolation, and zero-leak invariant holds.
    pub fn all_passed(&self) -> bool {
        self.vcpu0_host_apic != self.vcpu1_host_apic
            && self.both_in_vmx_simultaneously
            && self.init_sipi_booted
            && self.sipi_ignored_count >= 1
            && self.ap_realmode_magic == VTX_SH_AP_REALMODE_MAGIC
            && self.shared_atomic_counter == VTX_SH_EXPECTED_ATOMIC_TOTAL
            && self.ipi_0_to_1 == VTX_SH_IPI_ROUNDS
            && self.ipi_1_to_0 == VTX_SH_IPI_ROUNDS
            && self.smp_snapshot_crc_ok
            && self.huge_2m_pages_base > 0
            && self.huge_2m_pages_before_cow == self.huge_2m_pages_base
            && self.clone_a_lazy_splits_2m_to_4k > 0
            && self.clone_a_cow_4k_pages > self.clone_a_lazy_splits_2m_to_4k
            && self.clone_a_huge_2m_preserved > 0
            && self.clone_a_huge_2m_preserved + self.clone_a_lazy_splits_2m_to_4k
                == self.huge_2m_pages_before_cow
            && self.clone_b_lazy_splits_2m_to_4k > 0
            && self.clone_b_cow_4k_pages > self.clone_b_lazy_splits_2m_to_4k
            && self.clone_b_huge_2m_preserved > 0
            && self.clone_b_huge_2m_preserved + self.clone_b_lazy_splits_2m_to_4k
                == self.huge_2m_pages_before_cow
            && self.clones_isolated
            && self.arena_bytes_after == 0
    }
}
