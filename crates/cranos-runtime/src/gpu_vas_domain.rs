#![forbid(unsafe_code)]
//! Per-client GPU Virtual Address Space domain combining real 5-level Turing `MMU VER2`
//! hardware page-table trees and walking (`PD3 -> PD2 -> PD1 -> PD0 (Dual-PDE) -> PT_4K/PT_64K/2M`),
//! monotonic generation tokens, per-client byte/mapping/channel quotas, channel-to-PDB
//! instance-block binding, explicit revocable read-only surface export/import grants, and
//! single-client MMU fault quarantine with zero-leak teardown.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::gpu_vas::{
    GpuAccessKind, GpuClientId, GpuMapFlags, GpuMapRequest, GpuMemAperture, GpuPageSize,
    GpuPhysSpan, GpuVasConfig, GpuVasError, GpuVasHandle, GpuVasId, GpuVasManager, TlbFlushReclaim,
    TlbInvalidateTicket, TuringDualPde, TuringPde, TuringPte, TuringVaIndices,
    encode_instance_block_pdb, encode_tlb_invalidate_pdb,
};

const PAGE_4K: u64 = 4 * 1024;
const PAGE_64K: u64 = 64 * 1024;
const PAGE_2M: u64 = 2 * 1024 * 1024;
const TABLE_ENTRIES_512: usize = 512;

/// Default maximum mapped bytes allowed per client VAS (512 MiB).
pub const DEFAULT_CLIENT_MAX_MAPPED_BYTES: u64 = 512 * 1024 * 1024;
/// Default maximum active mappings allowed per client VAS.
pub const DEFAULT_CLIENT_MAX_MAPPINGS: usize = 256;
/// Default maximum concurrent GPU channels allowed per client VAS.
pub const DEFAULT_CLIENT_MAX_CHANNELS: usize = 16;
/// Default maximum concurrent RO export grants owned per client VAS.
pub const DEFAULT_CLIENT_MAX_EXPORTS: usize = 16;

/// Per-client resource quotas enforced fail-closed by [`PerClientGpuVasDomain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuClientQuota {
    /// Maximum total mapped virtual bytes for this client's VAS.
    pub max_mapped_bytes: u64,
    /// Maximum active mappings for this client's VAS.
    pub max_mappings: usize,
    /// Maximum concurrent channels bound to this client's VAS.
    pub max_channels: usize,
    /// Maximum concurrent revocable RO export grants created by this client's VAS.
    pub max_exports: usize,
}

impl Default for GpuClientQuota {
    fn default() -> Self {
        Self {
            max_mapped_bytes: DEFAULT_CLIENT_MAX_MAPPED_BYTES,
            max_mappings: DEFAULT_CLIENT_MAX_MAPPINGS,
            max_channels: DEFAULT_CLIENT_MAX_CHANNELS,
            max_exports: DEFAULT_CLIENT_MAX_EXPORTS,
        }
    }
}

/// Generation-tagged capability token representing one isolated client GPU VAS.
///
/// The monotonic `generation` prevents stale-handle reuse across client destroy/recreate cycles
/// even when backing PDB physical pages are recycled by the pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GpuVasToken {
    /// Owning client identifier.
    pub client_id: GpuClientId,
    /// Underlying VAS identifier.
    pub vas_id: GpuVasId,
    /// Globally monotonic non-zero generation counter.
    pub generation: u64,
    /// Physical address of this client's isolated Turing Level-0 (`PD3`) root PDB page.
    pub pdb_phys: u64,
    /// Pre-encoded Turing channel instance-block `PDB_LO` word (`VER2 | 64K`).
    pub inst_block_pdb_lo: u32,
    /// Pre-encoded Turing channel instance-block `PDB_HI` word.
    pub inst_block_pdb_hi: u32,
}

/// Isolated GPU channel bound strictly to one client's VAS and Turing PDB.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GpuChannelHandle {
    /// Unique monotonic channel identifier.
    pub channel_id: u64,
    /// Owning client identifier.
    pub client_id: GpuClientId,
    /// Bound VAS identifier.
    pub vas_id: GpuVasId,
    /// Bound VAS generation (must match live VAS generation on every submission).
    pub generation: u64,
    /// Root PDB physical address programmed into this channel's instance block.
    pub pdb_phys: u64,
    /// Pre-encoded Turing instance-block `PDB_LO` word.
    pub inst_block_pdb_lo: u32,
    /// Pre-encoded Turing instance-block `PDB_HI` word.
    pub inst_block_pdb_hi: u32,
}

/// Unique revocable capability identifier for an explicit cross-client read-only surface export.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GpuExportGrantId(pub u64);

impl GpuExportGrantId {
    /// Returns the raw numeric export grant identifier.
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Result of a real 5-level Turing `MMU VER2` hardware page-table walk from a root PDB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GmmuWalkResult {
    /// Root `PD3` physical address where the walk started.
    pub pdb_phys: u64,
    /// Translated physical address (base frame + in-page offset).
    pub phys_addr: u64,
    /// Backing memory aperture decoded from the leaf PTE.
    pub aperture: GpuMemAperture,
    /// Leaf page granularity (`4 KiB`, `64 KiB`, or `2 MiB`).
    pub page_size: GpuPageSize,
    /// Hardware `RO` bit decoded from the leaf PTE.
    pub read_only: bool,
    /// Hardware `PRIV` bit decoded from the leaf PTE.
    pub privileged: bool,
    /// 8-bit Turing memory kind decoded from the leaf PTE.
    pub kind: u8,
    /// Raw encoded 64-bit leaf PTE word stored in the page table.
    pub pte_raw: u64,
}

/// Hardware-accurate MMU page-table walk fault returned by [`TuringGmmuTablePool::walk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GmmuWalkFault {
    /// Root PDB physical address is not an active page-directory page in the pool.
    InvalidRootPdb(u64),
    /// Virtual address exceeds 49-bit Turing VA space.
    AddressOverflow,
    /// Page-table walk hit an empty/invalid directory or leaf entry at `level` (`0..=4`).
    Unmapped { level: u8, gpu_va: u64 },
    /// Write or DMA-write hit a leaf PTE with `RO=1`.
    WriteToReadOnly { gpu_va: u64, phys_addr: u64 },
    /// Execute access hit a leaf PTE with `PRIV=1`.
    PrivilegedExecute { gpu_va: u64, phys_addr: u64 },
    /// Corrupt or illegal hardware PDE/PTE bitfield encountered during walk.
    CorruptEntry(&'static str),
}

struct TablePage {
    owner_vas: Option<GpuVasId>,
    words: [u64; TABLE_ENTRIES_512],
}

impl TablePage {
    fn new() -> Self {
        Self {
            owner_vas: None,
            words: [0u64; TABLE_ENTRIES_512],
        }
    }
}

/// Backing 4 KiB page-table pool storing real Turing 5-level `MMU VER2` page directories and
/// page tables (`PD3 -> PD2 -> PD1 -> PD0 (128-bit Dual-PDE) -> PT_4K / PT_64K / 2M leaf`).
///
/// Every allocated table page is strictly attributed to one [`GpuVasId`], zeroed before allocation
/// and upon reclamation, and walked using the exact hardware bitfields decoded by [`TuringPde`],
/// [`TuringDualPde`], and [`TuringPte`].
pub struct TuringGmmuTablePool {
    base_phys: u64,
    pages: Vec<TablePage>,
    free_indices: Vec<usize>,
    allocated_count: usize,
    walks_ok: u64,
    walks_faulted: u64,
}

impl TuringGmmuTablePool {
    /// Creates a table pool of `page_count` 4 KiB pages starting at `base_phys`.
    pub fn new(base_phys: u64, page_count: usize) -> Result<Self, GpuVasError> {
        if base_phys == 0 || (base_phys & (PAGE_4K - 1)) != 0 || page_count == 0 {
            return Err(GpuVasError::InvalidConfig("invalid GMMU table pool"));
        }
        let end = base_phys
            .checked_add((page_count as u64).saturating_mul(PAGE_4K))
            .ok_or(GpuVasError::AddressOverflow)?;
        if end > crate::gpu_vas::TURING_PA_LIMIT {
            return Err(GpuVasError::AddressOverflow);
        }
        let mut pages = Vec::with_capacity(page_count);
        let mut free_indices = Vec::with_capacity(page_count);
        for idx in 0..page_count {
            pages.push(TablePage::new());
            free_indices.push(page_count - 1 - idx);
        }
        Ok(Self {
            base_phys,
            pages,
            free_indices,
            allocated_count: 0,
            walks_ok: 0,
            walks_faulted: 0,
        })
    }

    /// Returns total pool capacity in 4 KiB table pages.
    pub fn capacity_pages(&self) -> usize {
        self.pages.len()
    }

    /// Returns currently allocated 4 KiB page-table pages across all active VASes.
    pub const fn allocated_pages(&self) -> usize {
        self.allocated_count
    }

    /// Returns currently free 4 KiB page-table pages available in the pool.
    pub fn free_pages(&self) -> usize {
        self.free_indices.len()
    }

    /// Returns the number of allocated page-table pages owned by `vas_id`.
    pub fn vas_allocated_pages(&self, vas_id: GpuVasId) -> usize {
        self.pages
            .iter()
            .filter(|p| p.owner_vas == Some(vas_id))
            .count()
    }

    /// Returns cumulative successful hardware walks.
    pub const fn walks_ok(&self) -> u64 {
        self.walks_ok
    }

    /// Returns cumulative faulting hardware walks.
    pub const fn walks_faulted(&self) -> u64 {
        self.walks_faulted
    }

    #[inline]
    fn phys_of(&self, idx: usize) -> u64 {
        self.base_phys + (idx as u64) * PAGE_4K
    }

    #[inline]
    fn index_of(&self, phys: u64) -> Option<usize> {
        if phys < self.base_phys || (phys & (PAGE_4K - 1)) != 0 {
            return None;
        }
        let idx = ((phys - self.base_phys) / PAGE_4K) as usize;
        (idx < self.pages.len()).then_some(idx)
    }

    fn alloc_page(&mut self, owner_vas: GpuVasId) -> Result<u64, GpuVasError> {
        let idx = self
            .free_indices
            .pop()
            .ok_or(GpuVasError::PdbPoolExhausted)?;
        let page = &mut self.pages[idx];
        page.words.fill(0);
        page.owner_vas = Some(owner_vas);
        self.allocated_count += 1;
        Ok(self.phys_of(idx))
    }

    fn free_page(&mut self, phys: u64) {
        if let Some(idx) = self.index_of(phys)
            && self.pages[idx].owner_vas.is_some()
        {
            self.pages[idx].words.fill(0);
            self.pages[idx].owner_vas = None;
            self.allocated_count = self.allocated_count.saturating_sub(1);
            self.free_indices.push(idx);
        }
    }

    /// Allocates a fresh zeroed Level-0 (`PD3`) root page directory for `owner_vas`.
    pub fn alloc_root_pdb(&mut self, owner_vas: GpuVasId) -> Result<u64, GpuVasError> {
        self.alloc_page(owner_vas)
    }

    fn ensure_pde_child(
        &mut self,
        owner_vas: GpuVasId,
        parent_phys: u64,
        slot: usize,
    ) -> Result<u64, GpuVasError> {
        let parent_idx = self
            .index_of(parent_phys)
            .ok_or(GpuVasError::InvalidPdb(parent_phys))?;
        let raw = self.pages[parent_idx].words[slot];
        if let Some(pde) = TuringPde::decode(raw)? {
            return Ok(pde.phys_addr);
        }
        let child_phys = self.alloc_page(owner_vas)?;
        let encoded = TuringPde {
            aperture: GpuMemAperture::Vram,
            phys_addr: child_phys,
            volatile: false,
        }
        .encode()?;
        self.pages[parent_idx].words[slot] = encoded;
        Ok(child_phys)
    }

    fn ensure_pd0_page(
        &mut self,
        owner_vas: GpuVasId,
        pdb_phys: u64,
        idx: TuringVaIndices,
    ) -> Result<u64, GpuVasError> {
        let pd2 = self.ensure_pde_child(owner_vas, pdb_phys, idx.pd3 as usize)?;
        let pd1 = self.ensure_pde_child(owner_vas, pd2, idx.pd2 as usize)?;
        self.ensure_pde_child(owner_vas, pd1, idx.pd1 as usize)
    }

    fn ensure_subtable(
        &mut self,
        owner_vas: GpuVasId,
        pd0_phys: u64,
        pd0_slot: usize,
        is_64k: bool,
    ) -> Result<u64, GpuVasError> {
        let pd0_idx = self
            .index_of(pd0_phys)
            .ok_or(GpuVasError::InvalidPdb(pd0_phys))?;
        let lo = self.pages[pd0_idx].words[pd0_slot * 2];
        let hi = self.pages[pd0_idx].words[pd0_slot * 2 + 1];
        let dual = TuringDualPde::decode(lo, hi)?;
        let (mut big, mut small) = match dual {
            TuringDualPde::Empty => (None, None),
            TuringDualPde::SubTables {
                big_64k_pt,
                small_4k_pt,
            } => (big_64k_pt, small_4k_pt),
            TuringDualPde::Huge2M(_) => {
                return Err(GpuVasError::InvalidPageTableEntry(
                    "cannot install sub-table over live 2 MiB huge-page leaf",
                ));
            }
        };
        if is_64k {
            if let Some(pde) = big {
                return Ok(pde.phys_addr);
            }
            let pt_phys = self.alloc_page(owner_vas)?;
            big = Some(TuringPde {
                aperture: GpuMemAperture::Vram,
                phys_addr: pt_phys,
                volatile: false,
            });
            let (new_lo, new_hi) = TuringDualPde::SubTables {
                big_64k_pt: big,
                small_4k_pt: small,
            }
            .encode()?;
            self.pages[pd0_idx].words[pd0_slot * 2] = new_lo;
            self.pages[pd0_idx].words[pd0_slot * 2 + 1] = new_hi;
            Ok(pt_phys)
        } else {
            if let Some(pde) = small {
                return Ok(pde.phys_addr);
            }
            let pt_phys = self.alloc_page(owner_vas)?;
            small = Some(TuringPde {
                aperture: GpuMemAperture::Vram,
                phys_addr: pt_phys,
                volatile: false,
            });
            let (new_lo, new_hi) = TuringDualPde::SubTables {
                big_64k_pt: big,
                small_4k_pt: small,
            }
            .encode()?;
            self.pages[pd0_idx].words[pd0_slot * 2] = new_lo;
            self.pages[pd0_idx].words[pd0_slot * 2 + 1] = new_hi;
            Ok(pt_phys)
        }
    }

    /// Installs real Turing `MMU VER2` PDEs, Dual-PDEs, and leaf PTEs for one mapping inside
    /// `owner_vas`'s 5-level table tree rooted at `pdb_phys`.
    pub fn map_range(
        &mut self,
        owner_vas: GpuVasId,
        pdb_phys: u64,
        gpu_va: u64,
        phys: GpuPhysSpan,
        page_size: GpuPageSize,
        flags: GpuMapFlags,
    ) -> Result<usize, GpuVasError> {
        let step = page_size.bytes();
        let count = (phys.size / step) as usize;
        for i in 0..count {
            let off = (i as u64) * step;
            let va = gpu_va + off;
            let pa = phys.phys_base + off;
            let idx = TuringVaIndices::from_va(va)?;
            let pd0_phys = self.ensure_pd0_page(owner_vas, pdb_phys, idx)?;
            let pte = TuringPte {
                phys_addr: pa,
                aperture: phys.aperture,
                volatile: flags.uncached || phys.aperture != GpuMemAperture::Vram,
                privileged: flags.privileged,
                read_only: !flags.writable,
                atomic_disable: false,
                kind: flags.kind,
            };
            match page_size {
                GpuPageSize::Page2M => {
                    let pd0_idx = self
                        .index_of(pd0_phys)
                        .ok_or(GpuVasError::InvalidPdb(pd0_phys))?;
                    let slot = (idx.pd0 as usize) * 2;
                    let (lo, hi) = TuringDualPde::Huge2M(pte).encode()?;
                    self.pages[pd0_idx].words[slot] = lo;
                    self.pages[pd0_idx].words[slot + 1] = hi;
                }
                GpuPageSize::Page64K => {
                    let pt_phys =
                        self.ensure_subtable(owner_vas, pd0_phys, idx.pd0 as usize, true)?;
                    let pt_idx = self
                        .index_of(pt_phys)
                        .ok_or(GpuVasError::InvalidPdb(pt_phys))?;
                    self.pages[pt_idx].words[idx.pt_64k as usize] = pte.encode()?;
                }
                GpuPageSize::Page4K => {
                    let pt_phys =
                        self.ensure_subtable(owner_vas, pd0_phys, idx.pd0 as usize, false)?;
                    let pt_idx = self
                        .index_of(pt_phys)
                        .ok_or(GpuVasError::InvalidPdb(pt_phys))?;
                    self.pages[pt_idx].words[idx.pt_4k as usize] = pte.encode()?;
                }
            }
        }
        Ok(count)
    }

    /// Clears leaf PTE / Dual-PDE entries for an unmapped range so subsequent hardware walks fault
    /// immediately as `Unmapped`.
    pub fn unmap_range(
        &mut self,
        pdb_phys: u64,
        gpu_va: u64,
        size: u64,
        page_size: GpuPageSize,
    ) -> Result<usize, GpuVasError> {
        let step = page_size.bytes();
        let count = (size / step) as usize;
        for i in 0..count {
            let va = gpu_va + (i as u64) * step;
            let idx = TuringVaIndices::from_va(va)?;
            let Some(pd3_i) = self.index_of(pdb_phys) else {
                continue;
            };
            let Some(pd2_pde) = TuringPde::decode(self.pages[pd3_i].words[idx.pd3 as usize])?
            else {
                continue;
            };
            let Some(pd2_i) = self.index_of(pd2_pde.phys_addr) else {
                continue;
            };
            let Some(pd1_pde) = TuringPde::decode(self.pages[pd2_i].words[idx.pd2 as usize])?
            else {
                continue;
            };
            let Some(pd1_i) = self.index_of(pd1_pde.phys_addr) else {
                continue;
            };
            let Some(pd0_pde) = TuringPde::decode(self.pages[pd1_i].words[idx.pd1 as usize])?
            else {
                continue;
            };
            let Some(pd0_i) = self.index_of(pd0_pde.phys_addr) else {
                continue;
            };
            let slot = (idx.pd0 as usize) * 2;
            let lo = self.pages[pd0_i].words[slot];
            let hi = self.pages[pd0_i].words[slot + 1];
            match TuringDualPde::decode(lo, hi)? {
                TuringDualPde::Empty => {}
                TuringDualPde::Huge2M(_) => {
                    self.pages[pd0_i].words[slot] = 0;
                    self.pages[pd0_i].words[slot + 1] = 0;
                }
                TuringDualPde::SubTables {
                    big_64k_pt,
                    small_4k_pt,
                } => match page_size {
                    GpuPageSize::Page64K => {
                        if let Some(pde) = big_64k_pt
                            && let Some(pt_i) = self.index_of(pde.phys_addr)
                        {
                            self.pages[pt_i].words[idx.pt_64k as usize] = 0;
                        }
                    }
                    GpuPageSize::Page4K => {
                        if let Some(pde) = small_4k_pt
                            && let Some(pt_i) = self.index_of(pde.phys_addr)
                        {
                            self.pages[pt_i].words[idx.pt_4k as usize] = 0;
                        }
                    }
                    GpuPageSize::Page2M => {}
                },
            }
        }
        Ok(count)
    }

    /// Reclaims 100% of page-directory and page-table pages owned by `owner_vas`, zeroing each
    /// page before returning it to the free pool.
    pub fn free_all_for_vas(&mut self, owner_vas: GpuVasId) -> usize {
        let mut freed = 0usize;
        for idx in 0..self.pages.len() {
            if self.pages[idx].owner_vas == Some(owner_vas) {
                self.pages[idx].words.fill(0);
                self.pages[idx].owner_vas = None;
                self.allocated_count = self.allocated_count.saturating_sub(1);
                self.free_indices.push(idx);
                freed += 1;
            }
        }
        freed
    }

    /// Performs a hardware-accurate 5-level Turing `MMU VER2` page-table walk starting strictly
    /// from `pdb_phys` (`PD3 -> PD2 -> PD1 -> PD0 -> PT_64K / PT_4K / 2M leaf`) and enforces
    /// `RO` and `PRIV` bits against `access`.
    pub fn walk(
        &mut self,
        pdb_phys: u64,
        gpu_va: u64,
        access: GpuAccessKind,
    ) -> Result<GmmuWalkResult, GmmuWalkFault> {
        let res = self.walk_readonly(pdb_phys, gpu_va, access);
        if res.is_ok() {
            self.walks_ok = self.walks_ok.saturating_add(1);
        } else {
            self.walks_faulted = self.walks_faulted.saturating_add(1);
        }
        res
    }

    /// Side-effect-free 5-level Turing `MMU VER2` hardware page-table walk from `pdb_phys`.
    pub fn walk_readonly(
        &self,
        pdb_phys: u64,
        gpu_va: u64,
        access: GpuAccessKind,
    ) -> Result<GmmuWalkResult, GmmuWalkFault> {
        let idx = TuringVaIndices::from_va(gpu_va).map_err(|_| GmmuWalkFault::AddressOverflow)?;
        let pd3_i = self
            .index_of(pdb_phys)
            .filter(|&i| self.pages[i].owner_vas.is_some())
            .ok_or(GmmuWalkFault::InvalidRootPdb(pdb_phys))?;

        let pd2_pde = decode_pde_walk(self.pages[pd3_i].words[idx.pd3 as usize])?
            .ok_or(GmmuWalkFault::Unmapped { level: 0, gpu_va })?;
        let pd2_i = self
            .index_of(pd2_pde.phys_addr)
            .ok_or(GmmuWalkFault::CorruptEntry("PD2 phys outside table pool"))?;

        let pd1_pde = decode_pde_walk(self.pages[pd2_i].words[idx.pd2 as usize])?
            .ok_or(GmmuWalkFault::Unmapped { level: 1, gpu_va })?;
        let pd1_i = self
            .index_of(pd1_pde.phys_addr)
            .ok_or(GmmuWalkFault::CorruptEntry("PD1 phys outside table pool"))?;

        let pd0_pde = decode_pde_walk(self.pages[pd1_i].words[idx.pd1 as usize])?
            .ok_or(GmmuWalkFault::Unmapped { level: 2, gpu_va })?;
        let pd0_i = self
            .index_of(pd0_pde.phys_addr)
            .ok_or(GmmuWalkFault::CorruptEntry("PD0 phys outside table pool"))?;

        let slot = (idx.pd0 as usize) * 2;
        let lo = self.pages[pd0_i].words[slot];
        let hi = self.pages[pd0_i].words[slot + 1];
        let dual = TuringDualPde::decode(lo, hi)
            .map_err(|_| GmmuWalkFault::CorruptEntry("malformed Level-3 DUAL_PDE"))?;

        let (pte, pte_raw, page_size, page_mask) = match dual {
            TuringDualPde::Empty => return Err(GmmuWalkFault::Unmapped { level: 3, gpu_va }),
            TuringDualPde::Huge2M(pte) => (pte, lo, GpuPageSize::Page2M, PAGE_2M - 1),
            TuringDualPde::SubTables {
                big_64k_pt,
                small_4k_pt,
            } => {
                // Check 4 KiB small page table first, then 64 KiB big page table (matching Turing lookup).
                let mut resolved: Option<(TuringPte, u64, GpuPageSize, u64)> = None;
                if let Some(small_pde) = small_4k_pt {
                    let pt_i = self
                        .index_of(small_pde.phys_addr)
                        .ok_or(GmmuWalkFault::CorruptEntry("PT4K phys outside table pool"))?;
                    let raw = self.pages[pt_i].words[idx.pt_4k as usize];
                    if let Some(pte) = decode_pte_walk(raw)? {
                        resolved = Some((pte, raw, GpuPageSize::Page4K, PAGE_4K - 1));
                    }
                }
                if resolved.is_none()
                    && let Some(big_pde) = big_64k_pt
                {
                    let pt_i = self
                        .index_of(big_pde.phys_addr)
                        .ok_or(GmmuWalkFault::CorruptEntry("PT64K phys outside table pool"))?;
                    let raw = self.pages[pt_i].words[idx.pt_64k as usize];
                    if let Some(pte) = decode_pte_walk(raw)? {
                        resolved = Some((pte, raw, GpuPageSize::Page64K, PAGE_64K - 1));
                    }
                }
                resolved.ok_or(GmmuWalkFault::Unmapped { level: 4, gpu_va })?
            }
        };

        let phys_addr = pte.phys_addr + (gpu_va & page_mask);
        if access.is_write() && pte.read_only {
            return Err(GmmuWalkFault::WriteToReadOnly { gpu_va, phys_addr });
        }
        if access == GpuAccessKind::Execute && pte.privileged {
            return Err(GmmuWalkFault::PrivilegedExecute { gpu_va, phys_addr });
        }
        Ok(GmmuWalkResult {
            pdb_phys,
            phys_addr,
            aperture: pte.aperture,
            page_size,
            read_only: pte.read_only,
            privileged: pte.privileged,
            kind: pte.kind,
            pte_raw,
        })
    }
}

fn decode_pde_walk(raw: u64) -> Result<Option<TuringPde>, GmmuWalkFault> {
    TuringPde::decode(raw).map_err(|_| GmmuWalkFault::CorruptEntry("malformed Turing PDE"))
}

fn decode_pte_walk(raw: u64) -> Result<Option<TuringPte>, GmmuWalkFault> {
    TuringPte::decode(raw).map_err(|_| GmmuWalkFault::CorruptEntry("malformed Turing PTE"))
}

/// Fail-closed error returned by [`PerClientGpuVasDomain`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuDomainError {
    /// Underlying VAS interval, lease, or TLB error.
    Vas(GpuVasError),
    /// Hardware 5-level GMMU page-table walk fault.
    Walk(GmmuWalkFault),
    /// Caller presented a token or channel owned by a different client.
    ClientMismatch {
        expected: GpuClientId,
        actual: GpuClientId,
    },
    /// Token or channel generation is stale (VAS was destroyed or quarantined).
    StaleGeneration { expected: u64, got: u64 },
    /// Client VAS was quarantined due to an MMU/GPU fault.
    ClientQuarantined(GpuClientId),
    /// Mapping would exceed this client's configured byte or mapping quota.
    QuotaExceeded {
        client_id: GpuClientId,
        limit: u64,
        requested: u64,
    },
    /// Channel identifier is unknown or already destroyed.
    UnknownChannel(u64),
    /// Export requires a read-only mapping (`!writable && allow_shared_ro`).
    ExportRequiresReadOnly,
    /// Export grant identifier is unknown or already revoked.
    UnknownExportGrant(GpuExportGrantId),
    /// Importer client is not the authorized target of the export grant.
    UnauthorizedImporter {
        grant: GpuExportGrantId,
        expected: GpuClientId,
        actual: GpuClientId,
    },
}

impl From<GpuVasError> for GpuDomainError {
    fn from(value: GpuVasError) -> Self {
        Self::Vas(value)
    }
}

impl From<GmmuWalkFault> for GpuDomainError {
    fn from(value: GmmuWalkFault) -> Self {
        Self::Walk(value)
    }
}

impl fmt::Display for GpuDomainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

/// Audited zero-leak receipt emitted when a client GPU VAS is destroyed or fault-quarantined.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClientTeardownReceipt {
    /// Destroyed or quarantined client identifier.
    pub client_id: GpuClientId,
    /// Destroyed VAS identifier.
    pub vas_id: GpuVasId,
    /// Generation invalidated by teardown.
    pub generation: u64,
    /// Root PDB physical address freed after TLB invalidation.
    pub pdb_phys: u64,
    /// Active mappings removed.
    pub reclaimed_mappings: usize,
    /// Channels torn down.
    pub reclaimed_channels: usize,
    /// Owned export grants revoked (and unmapped from importers).
    pub revoked_exports: usize,
    /// 4 KiB 5-level Turing page-table pages freed back to the table pool.
    pub reclaimed_table_pages: usize,
    /// Remaining leaked page-table pages attributed to this VAS (always `0`).
    pub leaked_table_pages: usize,
    /// Physical VRAM/sysmem bytes reclaimed.
    pub reclaimed_phys_bytes: u64,
    /// Encoded hardware `NV_VFN_PRIV_MMU_INVALIDATE_PDB` words issued for this PDB.
    pub tlb_invalidate_words: (u32, u32, u32),
    /// Healthy sibling client VASes preserved uninterrupted.
    pub siblings_preserved: usize,
}

/// Cumulative read-only telemetry snapshot from [`PerClientGpuVasDomain`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuDomainTelemetry {
    pub active_clients: usize,
    pub active_vases: usize,
    pub active_channels: usize,
    pub active_exports: usize,
    pub table_pool_capacity_pages: usize,
    pub allocated_table_pages: usize,
    pub free_table_pages: usize,
    pub active_mappings: usize,
    pub active_phys_leases: usize,
    pub quarantined_phys_leases: usize,
    pub total_mapped_bytes: u64,
    pub gmmu_walks_ok: u64,
    pub gmmu_walks_faulted: u64,
    pub cross_client_denials: u64,
    pub quota_denials: u64,
    pub fault_isolations: u64,
    pub total_clients_created: u64,
    pub total_clients_destroyed: u64,
    pub total_tlb_flushes: u64,
}

struct MappingRecord {
    gpu_va: u64,
    phys: GpuPhysSpan,
    page_size: GpuPageSize,
    flags: GpuMapFlags,
    allow_shared_ro: bool,
    from_export: Option<GpuExportGrantId>,
}

struct ClientRecord {
    token: GpuVasToken,
    quota: GpuClientQuota,
    mappings: BTreeMap<u64, MappingRecord>,
    channels: Vec<u64>,
    owned_exports: Vec<GpuExportGrantId>,
    mapped_bytes: u64,
}

struct ExportGrantRecord {
    id: GpuExportGrantId,
    owner_client: GpuClientId,
    owner_vas: GpuVasId,
    target_client: GpuClientId,
    phys: GpuPhysSpan,
    page_size: GpuPageSize,
    kind: u8,
    imported_into: Option<(GpuVasId, u64)>,
}

/// Complete per-client GPU Virtual Address Space domain managing isolated 5-level Turing GMMU
/// page tables, generation-checked VAS tokens, channel-to-PDB bindings, per-client quotas,
/// explicit revocable RO surface export/import grants, and single-client fault quarantine.
pub struct PerClientGpuVasDomain {
    vas_mgr: GpuVasManager,
    tables: TuringGmmuTablePool,
    next_generation: u64,
    next_channel_id: u64,
    next_export_id: u64,
    clients: BTreeMap<u64, ClientRecord>,
    channels: BTreeMap<u64, GpuChannelHandle>,
    exports: BTreeMap<u64, ExportGrantRecord>,
    quarantined_clients: Vec<GpuClientId>,
    cross_client_denials: u64,
    quota_denials: u64,
    fault_isolations: u64,
    total_clients_created: u64,
    total_clients_destroyed: u64,
    total_tlb_flushes: u64,
}

impl PerClientGpuVasDomain {
    /// Creates a new per-client GPU VAS domain backed by `vas_config` and a `table_pages`-page
    /// Turing 5-level `MMU VER2` page-table pool starting at `table_pool_base`.
    pub fn new(
        vas_config: GpuVasConfig,
        table_pool_base: u64,
        table_pages: usize,
    ) -> Result<Self, GpuDomainError> {
        let vas_mgr = GpuVasManager::new(vas_config)?;
        let tables = TuringGmmuTablePool::new(table_pool_base, table_pages)?;
        Ok(Self {
            vas_mgr,
            tables,
            next_generation: 1,
            next_channel_id: 1,
            next_export_id: 1,
            clients: BTreeMap::new(),
            channels: BTreeMap::new(),
            exports: BTreeMap::new(),
            quarantined_clients: Vec::new(),
            cross_client_denials: 0,
            quota_denials: 0,
            fault_isolations: 0,
            total_clients_created: 0,
            total_clients_destroyed: 0,
            total_tlb_flushes: 0,
        })
    }

    /// Returns an immutable reference to the underlying [`GpuVasManager`].
    pub const fn vas_manager(&self) -> &GpuVasManager {
        &self.vas_mgr
    }

    /// Returns an immutable reference to the underlying [`TuringGmmuTablePool`].
    pub const fn table_pool(&self) -> &TuringGmmuTablePool {
        &self.tables
    }

    /// Creates a new isolated GPU virtual address space for `client_id` with its own 5-level
    /// Turing `PD3` root PDB, monotonic generation, and per-client quota.
    pub fn create_client_vas(
        &mut self,
        client_id: GpuClientId,
        label: impl Into<String>,
        quota: GpuClientQuota,
    ) -> Result<GpuVasToken, GpuDomainError> {
        if client_id.raw() == 0 {
            return Err(GpuDomainError::Vas(GpuVasError::InvalidClientId));
        }
        if self.quarantined_clients.contains(&client_id) {
            return Err(GpuDomainError::ClientQuarantined(client_id));
        }
        // Reserve a provisional VAS ID by allocating a fresh root PDB page and registering it.
        let generation = self.next_generation;
        self.next_generation = self.next_generation.wrapping_add(1).max(1);

        let provisional_owner = GpuVasId(generation);
        let pdb_phys = self.tables.alloc_root_pdb(provisional_owner)?;
        let vas_id = match self.vas_mgr.create_vas(client_id, pdb_phys, label) {
            Ok(id) => id,
            Err(err) => {
                self.tables.free_page(pdb_phys);
                return Err(GpuDomainError::Vas(err));
            }
        };
        // Re-attribute the root PDB page to the exact `GpuVasId` allocated by `GpuVasManager`.
        if let Some(idx) = self.tables.index_of(pdb_phys) {
            self.tables.pages[idx].owner_vas = Some(vas_id);
        }
        let (inst_block_pdb_lo, inst_block_pdb_hi) = encode_instance_block_pdb(pdb_phys)?;
        let token = GpuVasToken {
            client_id,
            vas_id,
            generation,
            pdb_phys,
            inst_block_pdb_lo,
            inst_block_pdb_hi,
        };
        self.clients.insert(
            vas_id.raw(),
            ClientRecord {
                token,
                quota,
                mappings: BTreeMap::new(),
                channels: Vec::new(),
                owned_exports: Vec::new(),
                mapped_bytes: 0,
            },
        );
        self.total_clients_created = self.total_clients_created.saturating_add(1);
        Ok(token)
    }

    fn verify_token(
        &mut self,
        caller_client: GpuClientId,
        token: GpuVasToken,
    ) -> Result<(), GpuDomainError> {
        if caller_client != token.client_id {
            self.cross_client_denials = self.cross_client_denials.saturating_add(1);
            return Err(GpuDomainError::ClientMismatch {
                expected: token.client_id,
                actual: caller_client,
            });
        }
        let Some(rec) = self.clients.get(&token.vas_id.raw()) else {
            self.cross_client_denials = self.cross_client_denials.saturating_add(1);
            return Err(GpuDomainError::StaleGeneration {
                expected: 0,
                got: token.generation,
            });
        };
        if rec.token.client_id != caller_client {
            self.cross_client_denials = self.cross_client_denials.saturating_add(1);
            return Err(GpuDomainError::ClientMismatch {
                expected: rec.token.client_id,
                actual: caller_client,
            });
        }
        if rec.token.generation != token.generation || rec.token.pdb_phys != token.pdb_phys {
            self.cross_client_denials = self.cross_client_denials.saturating_add(1);
            return Err(GpuDomainError::StaleGeneration {
                expected: rec.token.generation,
                got: token.generation,
            });
        }
        Ok(())
    }

    fn check_quota(&mut self, vas_id: GpuVasId, add_bytes: u64) -> Result<(), GpuDomainError> {
        let Some(rec) = self.clients.get(&vas_id.raw()) else {
            return Err(GpuDomainError::Vas(GpuVasError::UnknownVas(vas_id)));
        };
        if rec.mappings.len() >= rec.quota.max_mappings {
            self.quota_denials = self.quota_denials.saturating_add(1);
            return Err(GpuDomainError::QuotaExceeded {
                client_id: rec.token.client_id,
                limit: rec.quota.max_mappings as u64,
                requested: (rec.mappings.len() + 1) as u64,
            });
        }
        let next_bytes = rec.mapped_bytes.saturating_add(add_bytes);
        if next_bytes > rec.quota.max_mapped_bytes {
            self.quota_denials = self.quota_denials.saturating_add(1);
            return Err(GpuDomainError::QuotaExceeded {
                client_id: rec.token.client_id,
                limit: rec.quota.max_mapped_bytes,
                requested: next_bytes,
            });
        }
        Ok(())
    }

    /// Maps a physical span into `token`'s isolated GPU VAS at an auto-allocated aligned VA and
    /// populates the client's 5-level Turing `MMU VER2` hardware page tables.
    pub fn map_auto(
        &mut self,
        caller_client: GpuClientId,
        token: GpuVasToken,
        phys: GpuPhysSpan,
        page_size: GpuPageSize,
        flags: GpuMapFlags,
        allow_shared_ro: bool,
    ) -> Result<GpuVasHandle, GpuDomainError> {
        self.verify_token(caller_client, token)?;
        self.check_quota(token.vas_id, phys.size)?;
        let req = GpuMapRequest {
            vas_id: token.vas_id,
            phys,
            page_size,
            flags,
            allow_shared_ro,
        };
        let handle = self.vas_mgr.map_auto(&req)?;
        if let Err(err) = self.tables.map_range(
            token.vas_id,
            token.pdb_phys,
            handle.gpu_va,
            phys,
            page_size,
            flags,
        ) {
            if let Ok(ticket) = self.vas_mgr.begin_unmap(token.vas_id, handle.gpu_va) {
                let _ = self.vas_mgr.confirm_tlb_invalidate(ticket);
            }
            return Err(GpuDomainError::Vas(err));
        }
        if let Some(rec) = self.clients.get_mut(&token.vas_id.raw()) {
            rec.mapped_bytes = rec.mapped_bytes.saturating_add(phys.size);
            rec.mappings.insert(
                handle.gpu_va,
                MappingRecord {
                    gpu_va: handle.gpu_va,
                    phys,
                    page_size,
                    flags,
                    allow_shared_ro,
                    from_export: None,
                },
            );
        }
        Ok(handle)
    }

    /// Maps a physical span at an explicit `gpu_va` inside `token`'s isolated GPU VAS and
    /// populates its 5-level Turing `MMU VER2` page tables.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors explicit client-scoped fixed GPU VA mapping parameters"
    )]
    pub fn map_fixed(
        &mut self,
        caller_client: GpuClientId,
        token: GpuVasToken,
        gpu_va: u64,
        phys: GpuPhysSpan,
        page_size: GpuPageSize,
        flags: GpuMapFlags,
        allow_shared_ro: bool,
    ) -> Result<GpuVasHandle, GpuDomainError> {
        self.verify_token(caller_client, token)?;
        self.check_quota(token.vas_id, phys.size)?;
        let req = GpuMapRequest {
            vas_id: token.vas_id,
            phys,
            page_size,
            flags,
            allow_shared_ro,
        };
        let handle = self.vas_mgr.map_fixed(gpu_va, &req)?;
        if let Err(err) = self.tables.map_range(
            token.vas_id,
            token.pdb_phys,
            handle.gpu_va,
            phys,
            page_size,
            flags,
        ) {
            if let Ok(ticket) = self.vas_mgr.begin_unmap(token.vas_id, handle.gpu_va) {
                let _ = self.vas_mgr.confirm_tlb_invalidate(ticket);
            }
            return Err(GpuDomainError::Vas(err));
        }
        if let Some(rec) = self.clients.get_mut(&token.vas_id.raw()) {
            rec.mapped_bytes = rec.mapped_bytes.saturating_add(phys.size);
            rec.mappings.insert(
                handle.gpu_va,
                MappingRecord {
                    gpu_va: handle.gpu_va,
                    phys,
                    page_size,
                    flags,
                    allow_shared_ro,
                    from_export: None,
                },
            );
        }
        Ok(handle)
    }

    /// Begins two-phase TLB-fenced unmap of `gpu_va`, immediately clearing its hardware PTEs
    /// so any subsequent walk faults as `Unmapped` while quarantining the physical span until
    /// [`Self::confirm_tlb_invalidate`] completes.
    pub fn begin_unmap(
        &mut self,
        caller_client: GpuClientId,
        token: GpuVasToken,
        gpu_va: u64,
    ) -> Result<TlbInvalidateTicket, GpuDomainError> {
        self.verify_token(caller_client, token)?;
        let ticket = self.vas_mgr.begin_unmap(token.vas_id, gpu_va)?;
        if let Some(rec) = self.clients.get_mut(&token.vas_id.raw())
            && let Some(removed) = rec.mappings.remove(&gpu_va)
        {
            rec.mapped_bytes = rec.mapped_bytes.saturating_sub(removed.phys.size);
            let _ = self.tables.unmap_range(
                token.pdb_phys,
                removed.gpu_va,
                removed.phys.size,
                removed.page_size,
            );
        }
        Ok(ticket)
    }

    /// Confirms hardware PDB TLB invalidation for `ticket`, releasing quarantined VA and physical
    /// leases back for reuse.
    pub fn confirm_tlb_invalidate(
        &mut self,
        ticket: TlbInvalidateTicket,
    ) -> Result<TlbFlushReclaim, GpuDomainError> {
        let reclaim = self.vas_mgr.confirm_tlb_invalidate(ticket)?;
        self.total_tlb_flushes = self.total_tlb_flushes.saturating_add(1);
        Ok(reclaim)
    }

    /// Opens a GPU channel bound strictly to `token`'s isolated Turing PDB and instance block.
    pub fn open_channel(
        &mut self,
        caller_client: GpuClientId,
        token: GpuVasToken,
    ) -> Result<GpuChannelHandle, GpuDomainError> {
        self.verify_token(caller_client, token)?;
        let rec = self
            .clients
            .get(&token.vas_id.raw())
            .ok_or(GpuDomainError::Vas(GpuVasError::UnknownVas(token.vas_id)))?;
        if rec.channels.len() >= rec.quota.max_channels {
            self.quota_denials = self.quota_denials.saturating_add(1);
            return Err(GpuDomainError::QuotaExceeded {
                client_id: caller_client,
                limit: rec.quota.max_channels as u64,
                requested: (rec.channels.len() + 1) as u64,
            });
        }
        let channel_id = self.next_channel_id;
        self.next_channel_id = self.next_channel_id.wrapping_add(1).max(1);
        let handle = GpuChannelHandle {
            channel_id,
            client_id: caller_client,
            vas_id: token.vas_id,
            generation: token.generation,
            pdb_phys: token.pdb_phys,
            inst_block_pdb_lo: token.inst_block_pdb_lo,
            inst_block_pdb_hi: token.inst_block_pdb_hi,
        };
        if let Some(rec) = self.clients.get_mut(&token.vas_id.raw()) {
            rec.channels.push(channel_id);
        }
        self.channels.insert(channel_id, handle);
        Ok(handle)
    }

    /// Validates a batch of GPU memory accesses on `channel` for `caller_client` against BOTH
    /// `GpuVasManager` interval confinement AND a real 5-level Turing GMMU hardware page-table
    /// walk from `channel.pdb_phys`.
    pub fn submit_channel(
        &mut self,
        caller_client: GpuClientId,
        channel: GpuChannelHandle,
        accesses: &[(u64, u64, GpuAccessKind)],
    ) -> Result<Vec<GmmuWalkResult>, GpuDomainError> {
        if caller_client != channel.client_id {
            self.cross_client_denials = self.cross_client_denials.saturating_add(1);
            return Err(GpuDomainError::ClientMismatch {
                expected: channel.client_id,
                actual: caller_client,
            });
        }
        let Some(&live_ch) = self.channels.get(&channel.channel_id) else {
            self.cross_client_denials = self.cross_client_denials.saturating_add(1);
            return Err(GpuDomainError::UnknownChannel(channel.channel_id));
        };
        if live_ch != channel {
            self.cross_client_denials = self.cross_client_denials.saturating_add(1);
            return Err(GpuDomainError::StaleGeneration {
                expected: live_ch.generation,
                got: channel.generation,
            });
        }
        let Some(rec) = self.clients.get(&channel.vas_id.raw()) else {
            self.cross_client_denials = self.cross_client_denials.saturating_add(1);
            return Err(GpuDomainError::StaleGeneration {
                expected: 0,
                got: channel.generation,
            });
        };
        if rec.token.generation != channel.generation || rec.token.client_id != caller_client {
            self.cross_client_denials = self.cross_client_denials.saturating_add(1);
            return Err(GpuDomainError::StaleGeneration {
                expected: rec.token.generation,
                got: channel.generation,
            });
        }

        let pdb_phys = self.vas_mgr.validate_submission(channel.vas_id, accesses)?;
        let mut walks = Vec::with_capacity(accesses.len());
        for &(gpu_va, len, kind) in accesses {
            let start_walk = self.tables.walk(pdb_phys, gpu_va, kind)?;
            let last_va = gpu_va
                .checked_add(len.saturating_sub(1))
                .ok_or(GpuDomainError::Vas(GpuVasError::AddressOverflow))?;
            if last_va != gpu_va {
                let _end_walk = self.tables.walk(pdb_phys, last_va, kind)?;
            }
            walks.push(start_walk);
        }
        Ok(walks)
    }

    /// Walks `token`'s 5-level Turing `MMU VER2` hardware page tables for `(gpu_va, access)`
    /// after verifying client ownership and live generation.
    pub fn walk_client_va(
        &mut self,
        caller_client: GpuClientId,
        token: GpuVasToken,
        gpu_va: u64,
        access: GpuAccessKind,
    ) -> Result<GmmuWalkResult, GpuDomainError> {
        self.verify_token(caller_client, token)?;
        Ok(self.tables.walk(token.pdb_phys, gpu_va, access)?)
    }

    /// Exports an explicit, revocable **read-only** surface capability from `owner_client` to
    /// `target_client` (fails closed if the mapping is writable or not owned by `owner_client`).
    pub fn export_ro_surface(
        &mut self,
        owner_client: GpuClientId,
        owner_token: GpuVasToken,
        handle: GpuVasHandle,
        target_client: GpuClientId,
    ) -> Result<GpuExportGrantId, GpuDomainError> {
        self.verify_token(owner_client, owner_token)?;
        if handle.vas_id != owner_token.vas_id {
            self.cross_client_denials = self.cross_client_denials.saturating_add(1);
            return Err(GpuDomainError::Vas(GpuVasError::ForeignVasHandle {
                expected: owner_token.vas_id,
                actual: handle.vas_id,
            }));
        }
        if target_client.raw() == 0 {
            return Err(GpuDomainError::Vas(GpuVasError::InvalidClientId));
        }
        let (phys, page_size, kind) = {
            let rec = self
                .clients
                .get(&owner_token.vas_id.raw())
                .ok_or(GpuDomainError::Vas(GpuVasError::UnknownVas(
                    owner_token.vas_id,
                )))?;
            if rec.owned_exports.len() >= rec.quota.max_exports {
                self.quota_denials = self.quota_denials.saturating_add(1);
                return Err(GpuDomainError::QuotaExceeded {
                    client_id: owner_client,
                    limit: rec.quota.max_exports as u64,
                    requested: (rec.owned_exports.len() + 1) as u64,
                });
            }
            let Some(m) = rec.mappings.get(&handle.gpu_va) else {
                return Err(GpuDomainError::Vas(GpuVasError::UnmappedAddress {
                    vas_id: owner_token.vas_id,
                    gpu_va: handle.gpu_va,
                }));
            };
            if m.flags.writable || !m.allow_shared_ro {
                self.cross_client_denials = self.cross_client_denials.saturating_add(1);
                return Err(GpuDomainError::ExportRequiresReadOnly);
            }
            (m.phys, m.page_size, m.flags.kind)
        };
        let grant_id = GpuExportGrantId(self.next_export_id);
        self.next_export_id = self.next_export_id.wrapping_add(1).max(1);
        self.exports.insert(
            grant_id.raw(),
            ExportGrantRecord {
                id: grant_id,
                owner_client,
                owner_vas: owner_token.vas_id,
                target_client,
                phys,
                page_size,
                kind,
                imported_into: None,
            },
        );
        if let Some(rec) = self.clients.get_mut(&owner_token.vas_id.raw()) {
            rec.owned_exports.push(grant_id);
        }
        Ok(grant_id)
    }

    /// Imports an explicit read-only surface capability into `importer_client`'s isolated VAS
    /// (fails closed if `importer_client != grant.target_client` or grant was revoked).
    pub fn import_ro_surface(
        &mut self,
        importer_client: GpuClientId,
        importer_token: GpuVasToken,
        grant_id: GpuExportGrantId,
    ) -> Result<GpuVasHandle, GpuDomainError> {
        self.verify_token(importer_client, importer_token)?;
        let (phys, page_size, kind) = {
            let grant = self
                .exports
                .get(&grant_id.raw())
                .ok_or(GpuDomainError::UnknownExportGrant(grant_id))?;
            if grant.target_client != importer_client {
                self.cross_client_denials = self.cross_client_denials.saturating_add(1);
                return Err(GpuDomainError::UnauthorizedImporter {
                    grant: grant_id,
                    expected: grant.target_client,
                    actual: importer_client,
                });
            }
            (grant.phys, grant.page_size, grant.kind)
        };
        let handle = self.map_auto(
            importer_client,
            importer_token,
            phys,
            page_size,
            GpuMapFlags::read_only(kind),
            true,
        )?;
        if let Some(rec) = self.clients.get_mut(&importer_token.vas_id.raw())
            && let Some(m) = rec.mappings.get_mut(&handle.gpu_va)
        {
            m.from_export = Some(grant_id);
        }
        if let Some(grant) = self.exports.get_mut(&grant_id.raw()) {
            grant.imported_into = Some((importer_token.vas_id, handle.gpu_va));
        }
        Ok(handle)
    }

    /// Revokes an explicit RO export grant owned by `owner_client`, immediately unmapping any
    /// imported RO PTEs from the importer's Turing GMMU page tables and flushing TLB.
    pub fn revoke_export(
        &mut self,
        owner_client: GpuClientId,
        grant_id: GpuExportGrantId,
    ) -> Result<bool, GpuDomainError> {
        let grant = self
            .exports
            .get(&grant_id.raw())
            .ok_or(GpuDomainError::UnknownExportGrant(grant_id))?;
        if grant.owner_client != owner_client {
            self.cross_client_denials = self.cross_client_denials.saturating_add(1);
            return Err(GpuDomainError::ClientMismatch {
                expected: grant.owner_client,
                actual: owner_client,
            });
        }
        let removed = self.revoke_export_inner(grant_id);
        Ok(removed)
    }

    fn revoke_export_inner(&mut self, grant_id: GpuExportGrantId) -> bool {
        let Some(grant) = self.exports.remove(&grant_id.raw()) else {
            return false;
        };
        if let Some(owner_rec) = self.clients.get_mut(&grant.owner_vas.raw()) {
            owner_rec.owned_exports.retain(|&g| g != grant.id);
        }
        if let Some((imp_vas, imp_va)) = grant.imported_into
            && let Some(imp_rec) = self.clients.get_mut(&imp_vas.raw())
            && let Some(mapping) = imp_rec.mappings.remove(&imp_va)
        {
            imp_rec.mapped_bytes = imp_rec.mapped_bytes.saturating_sub(mapping.phys.size);
            let _ = self.tables.unmap_range(
                imp_rec.token.pdb_phys,
                mapping.gpu_va,
                mapping.phys.size,
                mapping.page_size,
            );
            if let Ok(ticket) = self.vas_mgr.begin_unmap(imp_vas, imp_va) {
                let _ = self.vas_mgr.confirm_tlb_invalidate(ticket);
                self.total_tlb_flushes = self.total_tlb_flushes.saturating_add(1);
            }
            return true;
        }
        false
    }

    /// Isolates and quarantines a single faulting client (`Xid 31` / MMU fault), performing
    /// two-phase TLB-fenced teardown of ONLY the offending client's VAS, channels, export grants,
    /// and 5-level Turing page tables while preserving all sibling clients completely intact.
    pub fn isolate_faulting_client(
        &mut self,
        client_id: GpuClientId,
        token: GpuVasToken,
        quarantine_client: bool,
    ) -> Result<ClientTeardownReceipt, GpuDomainError> {
        self.verify_token(client_id, token)?;
        self.fault_isolations = self.fault_isolations.saturating_add(1);
        if quarantine_client && !self.quarantined_clients.contains(&client_id) {
            self.quarantined_clients.push(client_id);
        }
        self.teardown_vas_inner(token)
    }

    /// Atomically tears down a client's VAS, channels, export grants, physical leases, and 5-level
    /// Turing GMMU page tables with zero leaks.
    pub fn destroy_client_vas(
        &mut self,
        caller_client: GpuClientId,
        token: GpuVasToken,
    ) -> Result<ClientTeardownReceipt, GpuDomainError> {
        self.verify_token(caller_client, token)?;
        self.teardown_vas_inner(token)
    }

    fn teardown_vas_inner(
        &mut self,
        token: GpuVasToken,
    ) -> Result<ClientTeardownReceipt, GpuDomainError> {
        let rec = self
            .clients
            .remove(&token.vas_id.raw())
            .ok_or(GpuDomainError::Vas(GpuVasError::UnknownVas(token.vas_id)))?;

        // 1. Revoke all export grants owned by this client (unmapping them from any importers).
        let revoked_exports = rec.owned_exports.len();
        for grant_id in rec.owned_exports {
            self.revoke_export_inner(grant_id);
        }

        // 2. Detach any exports this client had imported so their owner records stay consistent.
        for mapping in rec.mappings.values() {
            if let Some(grant_id) = mapping.from_export
                && let Some(grant) = self.exports.get_mut(&grant_id.raw())
            {
                grant.imported_into = None;
            }
        }

        // 3. Tear down all GPU channels bound to this VAS.
        let reclaimed_channels = rec.channels.len();
        for ch_id in rec.channels {
            self.channels.remove(&ch_id);
        }

        // 4. Two-phase TLB-fenced VAS destruction + hardware PDB invalidation words.
        let tlb_invalidate_words = encode_tlb_invalidate_pdb(token.pdb_phys)?;
        let ticket = self.vas_mgr.begin_destroy_vas(token.vas_id)?;
        let reclaim = self.vas_mgr.confirm_tlb_invalidate(ticket)?;
        self.total_tlb_flushes = self.total_tlb_flushes.saturating_add(1);

        // 5. Free 100% of this VAS's 5-level Turing page-directory & page-table pages.
        let reclaimed_table_pages = self.tables.free_all_for_vas(token.vas_id);
        let leaked_table_pages = self.tables.vas_allocated_pages(token.vas_id);
        self.total_clients_destroyed = self.total_clients_destroyed.saturating_add(1);

        Ok(ClientTeardownReceipt {
            client_id: token.client_id,
            vas_id: token.vas_id,
            generation: token.generation,
            pdb_phys: token.pdb_phys,
            reclaimed_mappings: rec.mappings.len(),
            reclaimed_channels,
            revoked_exports,
            reclaimed_table_pages,
            leaked_table_pages,
            reclaimed_phys_bytes: reclaim.reclaimed_phys_bytes,
            tlb_invalidate_words,
            siblings_preserved: self.clients.len(),
        })
    }

    /// Returns a live read-only telemetry snapshot of the entire per-client GPU VAS domain.
    pub fn telemetry(&self) -> GpuDomainTelemetry {
        let sum = self.vas_mgr.summary();
        GpuDomainTelemetry {
            active_clients: self.clients.len(),
            active_vases: sum.active_vases,
            active_channels: self.channels.len(),
            active_exports: self.exports.len(),
            table_pool_capacity_pages: self.tables.capacity_pages(),
            allocated_table_pages: self.tables.allocated_pages(),
            free_table_pages: self.tables.free_pages(),
            active_mappings: sum.total_active_mappings,
            active_phys_leases: sum.total_active_phys_leases,
            quarantined_phys_leases: sum.total_quarantined_phys_leases,
            total_mapped_bytes: sum.total_mapped_va_bytes,
            gmmu_walks_ok: self.tables.walks_ok(),
            gmmu_walks_faulted: self.tables.walks_faulted(),
            cross_client_denials: self.cross_client_denials,
            quota_denials: self.quota_denials,
            fault_isolations: self.fault_isolations,
            total_clients_created: self.total_clients_created,
            total_clients_destroyed: self.total_clients_destroyed,
            total_tlb_flushes: self.total_tlb_flushes,
        }
    }
}
